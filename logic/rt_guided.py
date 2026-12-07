"""Evidence-based RT-guided candidates for classical chromatograms."""

import logging
from dataclasses import asdict

import numpy as np
from scipy.signal import find_peaks, peak_widths
from scipy.stats import f as f_dist

from logic.shoulders import (
    EMG, ShoulderCall, _classify, _fit, _multi_emg, _outer_index, _split_index,
    detect_shoulders, noise_sd,
)
from logic.windows import apex_clamp, window_at

logger = logging.getLogger(__name__)


def _fit_expected_shoulder(x, y, finite, entry, parents, noise, windows, outside):
    """Test whether an RT-seeded component materially improves the parent fit."""
    if not parents:
        return None
    expected = entry["apex"]
    parent = min(parents, key=lambda i: abs(x[i] - expected))
    width = float(peak_widths(y, [parent])[0][0] * np.median(np.diff(x)))
    if width <= 0 or abs(x[parent] - expected) > 2.5 * width:
        return None
    parent_window = window_at(windows, x[parent]) if windows else None
    expected_window = window_at(windows, expected) if windows else None
    if parent_window is not expected_window:
        return None
    if windows and outside == "ignore" and parent_window is None:
        return None
    lo_rt = min(entry["start"] - 0.4 * width, x[parent] - 2.5 * width)
    hi_rt = max(entry["end"] + 0.4 * width, x[parent] + width)
    left, right = apex_clamp(windows, x[parent], outside) if windows else (None, None)
    if left is not None:
        lo_rt = max(lo_rt, left)
    if right is not None:
        hi_rt = min(hi_rt, right)
    for other in parents:
        if other < parent:
            lo_rt = max(lo_rt, x[other])
        elif other > parent:
            hi_rt = min(hi_rt, x[other])
    lo = int(np.searchsorted(x, lo_rt, side="left"))
    hi = int(np.searchsorted(x, hi_rt, side="right"))
    if hi - lo < 12 or not finite[lo:hi].all() or not lo <= parent < hi:
        return None
    t, signal = x[lo:hi], y[lo:hi]
    seeds = [(x[parent], y[parent], width, 0.3 * width, True)]
    base, base_rss = _fit(t, signal, seeds)
    if base is None or base_rss <= 0:
        return None
    _, fronting_rss = _fit(
        -t[::-1], signal[::-1], [(-x[parent], y[parent], width, 0.3 * width, True)])
    base_rss = min(base_rss, fronting_rss)
    point = int(np.argmin(np.abs(x - expected)))
    height = max(y[point] - float(_multi_emg(np.array([expected]), *base)[0]), noise)
    trial = seeds + [(expected, height, 0.8 * width, 0.3 * width, False)]
    fitted, rss = _fit(t, signal, trial)
    if fitted is None or rss >= 0.5 * base_rss:
        return None
    dof = max(len(t) - 4 * len(trial), 1)
    f_stat = ((base_rss - rss) / 4) / (rss / dof) if rss > 0 else np.inf
    if f_stat < f_dist.ppf(1 - 1e-4, 4, dof):
        return None
    parent_fit, child_fit = EMG(*fitted[:4]), EMG(*fitted[-4:])
    child_y = child_fit(t)
    if child_y.max() < max(5 * noise, 0.05 * y[parent]):
        return None
    apex = lo + int(np.argmax(child_y))
    if not entry["start"] <= x[apex] <= entry["end"] or abs(apex - parent) < 2:
        return None
    kind = _classify(parent_fit, child_fit, x[parent], x[apex], 1.0)
    split = _split_index(t, lo, parent_fit(t), child_y, parent, apex, kind)
    if not min(apex, parent) < split < max(apex, parent):
        return None
    outer = _outer_index(child_y, lo, apex, after=apex > parent)
    return ShoulderCall(parent, apex, split, outer, kind,
                        "after" if apex > parent else "before",
                        parent_fit, child_fit, float(f_stat))


def add_rt_candidates(x, corrected, detection_signal, metadata, entries, windows, outside, ms_range):
    """Return additional peak metadata; RT entries alone never create peaks."""
    x = np.asarray(x)
    if len(x) < 7 or np.any(np.diff(x) <= 0):
        return []
    finite = np.isfinite(corrected) & np.isfinite(detection_signal)
    if finite.sum() < 7:
        logger.warning("RT-guided detection requires at least seven finite samples")
        return []
    sd = noise_sd(np.asarray(corrected)[finite])
    if sd <= 0:
        logger.warning("RT-guided detection could not estimate positive signal noise")
        return []

    filled_corrected = np.interp(x, x[finite], np.asarray(corrected)[finite])
    filled_detection = np.interp(x, x[finite], np.asarray(detection_signal)[finite])
    peaks, _ = find_peaks(filled_detection, prominence=5 * sd, width=3)
    existing = [m for m in metadata if not m.get("is_negative")]
    parents = [int(m["index"]) for m in existing if m.get("type") == "peak"]
    shoulders = detect_shoulders(
        x, filled_corrected, parents, sensitivity=10, noise=sd,
        min_dip_frac=0.02, min_child_frac=0.05, min_rss_drop=0.2,
    ) if parents and finite.all() else []
    candidates = [(int(i), None) for i in peaks]
    candidates.extend((c.apex_index, c) for c in shoulders)
    added = []

    def valid_shoulder(call, window):
        if windows and window_at(windows, x[call.parent_index]) is not window:
            return False
        left, right = sorted((call.split_index, call.outer_index))
        if not finite[left:right + 1].all():
            return False
        if windows:
            lo, hi = apex_clamp(windows, x[call.apex_index], outside)
            if ((lo is not None and x[left] < lo)
                    or (hi is not None and x[right] > hi)):
                return False
        return True

    for entry in entries:
        start, apex, end = entry["start"], entry["apex"], entry["end"]
        if not (np.isfinite(start) and np.isfinite(apex) and np.isfinite(end)
                and start <= apex <= end and start < end):
            logger.warning("Skipping invalid RT-guided window for %s", entry.get("compound", ""))
            continue
        if any(start <= m["x"] <= end for m in existing + added):
            continue
        eligible = []
        for idx, call in candidates:
            rt = float(x[idx])
            if not finite[idx] or not start <= rt <= end:
                continue
            if ms_range is not None and not ms_range[0] <= rt <= ms_range[1]:
                continue
            w = window_at(windows, rt) if windows else None
            if windows and outside == "ignore" and w is None:
                continue
            if call is not None and not valid_shoulder(call, w):
                continue
            eligible.append((abs(rt - apex), idx, call, w))
        if not eligible:
            call = _fit_expected_shoulder(
                x, filled_corrected, finite, entry, parents, sd, windows, outside)
            if call is None:
                continue
            idx = call.apex_index
            rt = float(x[idx])
            if ms_range is not None and not ms_range[0] <= rt <= ms_range[1]:
                continue
            w = window_at(windows, rt) if windows else None
            if not valid_shoulder(call, w):
                continue
            eligible.append((abs(rt - apex), idx, call, w))
        _, idx, call, window = min(eligible, key=lambda item: item[0])
        m = {
            "index": idx, "x": float(x[idx]), "y": float(corrected[idx]),
            "is_shoulder": call is not None,
            "type": "shoulder" if call is not None else "peak",
            "rt_guided": True,
            "window_id": window["id"] if window else None,
        }
        if windows:
            m["clamp"] = list(apex_clamp(windows, m["x"], outside))
        if call is not None:
            left, right = ((call.split_index, call.outer_index) if call.side == "after"
                           else (call.outer_index, call.split_index))
            m.update(left_bound=left, right_bound=right, shoulder_kind=call.kind,
                     source="detector", parent_index=call.parent_index,
                     split_index=call.split_index, parent_fit=asdict(call.parent),
                     child_fit=asdict(call.child))
        added.append(m)
    return added
