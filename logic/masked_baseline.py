"""Masked baseline: a stiff smoother fitted only where there is no peak.

A detector's background (offset plus column bleed) changes over minutes; peaks
rise and fall over seconds. This baseline is a Whittaker smoother whose
stiffness is given in minutes, fitted with zero weight on every region that
rises clearly above the noise. Because those regions carry no weight, the curve
cannot bend up into a peak, however small the peak is relative to the noise.

The fit alternates two steps until the mask stops changing:

1. Fit the smoother to the unmasked points.
2. Mask every point whose lightly smoothed residual exceeds ``mask_sigma``
   times the residual's robust spread, widened by ``margin_min`` on each side.

What counts as "background" is set by ``stiffness_min``: a broad hump that
varies more slowly than that is followed as baseline; anything faster that rises
above the noise is masked and treated as signal.

Fitting a smoother only through points classified as baseline is an established
approach (Dietrich et al. 1991; Cobas et al. 2006, "fabc", in pybaselines).
pybaselines' ``fabc`` classifies points by slope in a single pass, with its
settings in points. On real FID background it took 4.6 % of an S/N-10 peak
when tuned (this function: 2.5 %) and 47 % with its default ``min_length``,
because near-zero-slope points inside a peak count as baseline. This version
classifies by height above the fitted curve, iterates, and takes its settings
in minutes.

References:
    Eilers, P. A Perfect Smoother. Analytical Chemistry, 2003, 75(14), 3631-3636.
    Dietrich, W., et al. Fast and Precise Automatic Baseline Correction of One-
    and Two-Dimensional NMR Spectra. Journal of Magnetic Resonance, 1991, 91, 1-11.
    Cobas, J., et al. A new general-purpose fully automatic baseline-correction
    procedure for 1D and 2D NMR data. Journal of Magnetic Resonance, 2006,
    183(1), 145-151.
"""
import logging

import numpy as np
from scipy import sparse
from scipy.ndimage import binary_dilation, uniform_filter1d
from scipy.sparse.linalg import spsolve

logger = logging.getLogger(__name__)

# Width of the moving average applied to the residual before thresholding: wide
# enough to average point-to-point noise, narrow next to any GC peak.
_DETECT_WIDTH_MIN = 0.005


def _robust_sigma(r):
    """Standard deviation estimated from the median absolute deviation."""
    return 1.4826 * float(np.median(np.abs(r - np.median(r))))


def _whittaker(y, w, lam):
    """Minimise sum(w * (y - z)^2) + lam * sum(diff(z, 2)^2) for z.

    The normal matrix W + lam * D'D is pentadiagonal; a sparse LU solve takes
    about 20 ms at 49,000 points. (scipy.linalg.solveh_banded gave the same
    answer but took ~2.6 s per solve on the lab Mac.)
    """
    n = len(y)
    d = sparse.diags([1.0, -2.0, 1.0], [0, 1, 2], shape=(n - 2, n))
    return spsolve((sparse.diags(w) + lam * (d.T @ d)).tocsc(), w * y)


def masked_baseline(x, y, stiffness_min=0.5, mask_sigma=4.0, margin_min=0.05, max_iter=50):
    """Fit a baseline that ignores peaks.

    Args:
        x: Retention times in minutes, strictly increasing and evenly spaced.
        y: Signal, same length as x.
        stiffness_min: Shortest period, in minutes, the baseline can follow. The
            smoother passes slower variation and suppresses faster variation, so
            peaks (seconds wide) cannot pull it up. Independent of data rate.
        mask_sigma: Mask threshold in units of the residual's robust spread.
        margin_min: Minutes added to each side of a masked region, to keep the
            peak's foot and tail out of the fit.
        max_iter: Maximum fit/mask rounds.

    Returns:
        (baseline, mask): the baseline, and a boolean array that is True where
        points were excluded from the fit as peak.

    Raises:
        ValueError: On bad settings or axis, or if nearly the whole trace is
            masked (no background left to fit).
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if len(x) != len(y):
        raise ValueError(f"x and y must be the same length (got {len(x)} and {len(y)})")
    if len(x) < 5:
        raise ValueError("need at least 5 points to fit a baseline")
    if not np.all(np.diff(x) > 0):
        raise ValueError("x must be strictly increasing")
    if not stiffness_min > 0:
        raise ValueError(f"stiffness_min must be > 0 minutes (got {stiffness_min})")
    if not mask_sigma > 0:
        raise ValueError(f"mask_sigma must be > 0 (got {mask_sigma})")
    if not margin_min >= 0:
        raise ValueError(f"margin_min must be >= 0 minutes (got {margin_min})")

    dx = float(np.median(np.diff(x)))
    # Half-power period of the second-difference Whittaker smoother is
    # 2*pi*lam^(1/4) points, so lam = (period_in_points / 2 pi)^4.
    lam = (stiffness_min / dx / (2 * np.pi)) ** 4
    detect_w = max(1, int(round(_DETECT_WIDTH_MIN / dx)))
    margin = int(round(margin_min / dx))
    grow = np.ones(2 * margin + 1, dtype=bool) if margin > 0 else None

    mask = np.zeros(len(y), dtype=bool)
    history = []                       # earlier masks, to spot a cycle
    for _ in range(max_iter):
        keep = ~mask
        if keep.sum() < max(5, 0.02 * len(y)):
            raise ValueError(
                f"masked_baseline: {keep.sum()} of {len(y)} points left unmasked; "
                "raise mask_sigma or stiffness_min, or split the trace at the step")
        baseline = _whittaker(y, keep.astype(float), lam)
        r = uniform_filter1d(y - baseline, detect_w, mode='nearest')
        spread = _robust_sigma(r[keep])
        new = r > mask_sigma * spread if spread > 0 else np.zeros_like(mask)
        if grow is not None:
            new = binary_dilation(new, structure=grow)
        # A few points at a threshold crossing can flip every round; that changes
        # the fit by far less than the noise, so call it converged.
        if np.count_nonzero(new != mask) <= max(1, len(y) // 1000):
            return baseline, mask
        # Or they settle into a cycle of a few states (seen on real runs at the
        # trace edge and in crowded late-run clusters): exclude every state in
        # the cycle and stop.
        for i, old in enumerate(history):
            if np.array_equal(new, old):
                mask = np.logical_or.reduce(history[i:] + [mask])
                return _whittaker(y, (~mask).astype(float), lam), mask
        history.append(mask)
        mask = new
    logger.warning("masked_baseline: mask still changing after %d rounds; "
                   "returning the last fit", max_iter)
    return _whittaker(y, (~mask).astype(float), lam), mask
