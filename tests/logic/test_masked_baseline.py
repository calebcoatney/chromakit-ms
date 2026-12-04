"""Tests for logic.masked_baseline: a stiff smoother fitted only where no peak is.

Synthetic FID-like traces: a slowly drifting background, white noise, and
exponentially modified Gaussian peaks of known area. The key measure is how much
area the fitted baseline takes from a peak: fit with and without the peak on the
same noise, and integrate the difference under the peak.
"""
import numpy as np
import pytest

from logic.masked_baseline import masked_baseline

SIGMA = 20.0          # white noise, signal units


def axis(rate_hz=20.0, minutes=10.0):
    return np.arange(0.0, minutes, 1.0 / (rate_hz * 60.0))


def emg(x, t0, height, sigma=0.02, tau=0.015):
    dx = x[1] - x[0]
    k = np.exp(-np.arange(0.0, 10 * tau, dx) / tau)
    e = np.convolve(np.exp(-0.5 * ((x - t0) / sigma) ** 2), k / k.sum())[:len(x)]
    return height * e / e.max()


def background(x):
    """Column-bleed-like drift: an offset, a slope and a slow bend (8-min period)."""
    return 1000.0 + 50.0 * x + 200.0 * np.sin(2 * np.pi * x / 8.0)


def area(x, y, a, b):
    s = (x >= a) & (x <= b)
    return float(np.trapezoid(y[s], x[s]))


@pytest.mark.parametrize("height", [600.0, 2000.0])     # S/N 30 and 100
def test_baseline_takes_almost_no_area_from_a_small_peak(height):
    x = axis()
    noise = np.random.default_rng(1).normal(0, SIGMA, len(x))
    y0 = background(x) + noise
    peak = emg(x, 5.0, height)
    b0, _ = masked_baseline(x, y0)
    b1, mask = masked_baseline(x, y0 + peak)
    true = area(x, peak, 4.8, 5.3)
    taken = area(x, b1 - b0, 4.8, 5.3)
    assert abs(taken) / true < 0.01
    assert mask[np.argmin(np.abs(x - 5.0))]          # the apex is masked


def test_baseline_follows_drift_under_peaks():
    x = axis()
    rng = np.random.default_rng(2)
    bg = background(x)
    peaks = sum(emg(x, t, h) for t, h in [(2.0, 5000.0), (3.1, 800.0), (6.5, 20000.0), (8.2, 1500.0)])
    b, mask = masked_baseline(x, bg + peaks + rng.normal(0, SIGMA, len(x)))
    err = b - bg
    assert np.sqrt(np.mean(err[mask] ** 2)) < 0.5 * SIGMA    # under the peaks
    assert np.sqrt(np.mean(err[~mask] ** 2)) < 0.5 * SIGMA   # between them


def test_stiffness_is_in_minutes_not_points():
    """The same trace at 10 Hz and 20 Hz gives the same baseline."""
    curves = []
    for rate in (10.0, 20.0):
        x = axis(rate)
        b, _ = masked_baseline(x, background(x) + emg(x, 5.0, 3000.0), stiffness_min=1.0)
        curves.append((x, b))
    (x10, b10), (x20, b20) = curves
    assert np.max(np.abs(np.interp(x10, x20, b20) - b10)) < 1.0


def test_pure_noise_masks_almost_nothing():
    x = axis()
    y = 1000.0 + np.random.default_rng(3).normal(0, SIGMA, len(x))
    b, mask = masked_baseline(x, y)
    assert mask.mean() < 0.02
    assert abs(np.mean(b) - 1000.0) < 2.0


def test_wandering_noise_does_not_run_away():
    """Real FID noise wanders on a scale of seconds. Masking the upper half of that
    wander must not shrink the noise estimate until most of the trace is masked."""
    x = axis()
    rng = np.random.default_rng(5)
    walk = np.convolve(rng.normal(0, 1, len(x)), np.ones(240) / 240, mode='same')   # ~12 s correlation
    y = 1000.0 + rng.normal(0, SIGMA, len(x)) + SIGMA * walk / walk.std()
    _, mask = masked_baseline(x, y)
    assert mask.mean() < 0.05


def test_stiffer_setting_bends_less():
    x = axis()
    y = background(x) + np.random.default_rng(4).normal(0, SIGMA, len(x))
    soft, _ = masked_baseline(x, y, stiffness_min=0.2)
    stiff, _ = masked_baseline(x, y, stiffness_min=2.0)
    assert np.std(np.diff(stiff, 2)) < np.std(np.diff(soft, 2))


@pytest.mark.parametrize("kwargs, message", [
    (dict(stiffness_min=0.0), "stiffness_min"),
    (dict(mask_sigma=0.0), "mask_sigma"),
    (dict(margin_min=-0.1), "margin_min"),
])
def test_bad_settings_raise(kwargs, message):
    x = axis(minutes=1.0)
    with pytest.raises(ValueError, match=message):
        masked_baseline(x, np.ones_like(x), **kwargs)


def test_bad_axis_raises():
    x = axis(minutes=1.0)
    with pytest.raises(ValueError, match="same length"):
        masked_baseline(x, np.ones(len(x) - 1))
    with pytest.raises(ValueError, match="increasing"):
        masked_baseline(x[::-1], np.ones_like(x))


# ── Wiring: method schema and processor ─────────────────────────────────────

def test_method_schema_accepts_masked_and_checks_stiffness():
    from logic.method import BaselineParams, BaselineOverrides
    bp = BaselineParams(method="masked", stiffness_min=0.5)
    assert bp.stiffness_min == 0.5
    assert BaselineParams().stiffness_min == 0.5
    with pytest.raises(ValueError):
        BaselineParams(method="masked", stiffness_min=0.0)
    assert BaselineOverrides(stiffness_min=2.0).stiffness_min == 2.0


def test_processor_masked_matches_the_function():
    from logic.processor import ChromatogramProcessor
    x = axis()
    y = background(x) + emg(x, 5.0, 2000.0) + np.random.default_rng(6).normal(0, SIGMA, len(x))
    params = {'enabled': True, 'method': 'masked', 'lambda': 1e7, 'stiffness_min': 0.5,
              'baseline_offset': 0.0, 'break_points': []}
    b, corrected = ChromatogramProcessor()._apply_baseline_correction(
        x, y, method='masked', lam=1e7, break_points=[], baseline_params=params)
    expected, _ = masked_baseline(x, y, stiffness_min=0.5)
    np.testing.assert_allclose(b, expected)
    np.testing.assert_allclose(corrected, y - expected)


def test_processor_masked_section_override():
    """A break whose overrides switch a section to masked uses that section's stiffness."""
    from logic.processor import ChromatogramProcessor
    x = axis()
    y = background(x) + np.random.default_rng(7).normal(0, SIGMA, len(x))
    params = {'enabled': True, 'method': 'arpls', 'lambda': 1e7, 'stiffness_min': 1.0,
              'baseline_offset': 0.0}
    breaks = [{'time': 5.0, 'overrides': {'method': 'masked', 'stiffness_min': 0.25}}]
    b, _ = ChromatogramProcessor()._apply_baseline_correction(
        x, y, method='arpls', lam=1e7, break_points=breaks, baseline_params=params)
    late = x >= x[np.argmin(np.abs(x - 5.0))]
    expected, _ = masked_baseline(x[late], y[late], stiffness_min=0.25)
    np.testing.assert_allclose(b[late], expected)
