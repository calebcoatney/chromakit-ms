import copy

import numpy as np
import pytest
from scipy.stats import exponnorm

from logic.processor import ChromatogramProcessor
from logic.method import ChromaMethod
from logic.rt_guided import add_rt_candidates


def _case():
    x = np.arange(0.0, 1.0, 0.001)
    y = (1000 * np.exp(-0.5 * ((x - 0.3) / 0.015) ** 2)
         + 80 * np.exp(-0.5 * ((x - 0.65) / 0.015) ** 2))
    y += np.random.default_rng(42).normal(0, 0.5, len(x))
    processor = ChromatogramProcessor()
    params = copy.deepcopy(processor.default_params)
    params["smoothing"]["enabled"] = False
    params["baseline"]["enabled"] = False
    params["peaks"].update(enabled=True, min_prominence=200, min_width=0)
    params["shoulders"] = {"enabled": False}
    params["rt_guided"] = {
        "enabled": True,
        "entries": [{"compound": "weak", "start": 0.61, "apex": 0.65, "end": 0.69}],
    }
    return processor, x, y, params


def test_rt_guided_weak_peak_is_integrated_and_flagged_for_review():
    processor, x, y, params = _case()
    processed = processor.process(x, y, params)
    guided = [m for m in processed["peak_metadata"] if m.get("rt_guided")]
    assert len(guided) == 1
    assert abs(guided[0]["x"] - 0.65) < 0.01
    results = processor.integrate_peaks(processed)
    peak = min(results["peaks"], key=lambda p: abs(p.retention_time - 0.65))
    assert peak.area > 0
    assert any("RT-guided" in issue for issue in peak.quality_issues)


def test_rt_guided_disabled_does_not_add_weak_peak():
    processor, x, y, params = _case()
    params["rt_guided"]["enabled"] = False
    processed = processor.process(x, y, params)
    assert not any(0.61 <= m["x"] <= 0.69 for m in processed["peak_metadata"])


def test_rt_guided_does_not_invent_peak_in_flat_window():
    processor, x, y, params = _case()
    params["rt_guided"]["entries"][0].update(start=0.8, apex=0.85, end=0.9)
    processed = processor.process(x, y, params)
    assert not any(m.get("rt_guided") for m in processed["peak_metadata"])


def test_rt_guided_finds_fitted_shoulder_without_a_valley():
    processor, x, _, params = _case()
    y = (100000 * np.exp(-0.5 * ((x - 0.3) / 0.01) ** 2)
         + 30000 * np.exp(-0.5 * ((x - 0.326) / 0.01) ** 2))
    y += np.random.default_rng(3).normal(0, 50, len(x))
    params["peaks"]["min_prominence"] = 10000
    params["rt_guided"]["entries"][0].update(start=0.319, apex=0.326, end=0.338)
    processed = processor.process(x, y, params)
    guided = [m for m in processed["peak_metadata"] if m.get("rt_guided")]
    assert len(guided) == 1
    assert guided[0]["is_shoulder"]
    assert abs(guided[0]["x"] - 0.326) < 0.01
    peak = min(processor.integrate_peaks(processed)["peaks"],
               key=lambda p: abs(p.retention_time - 0.326))
    assert peak.area > 0
    assert any("RT-guided" in issue for issue in peak.quality_issues)


def test_rt_guided_ignores_invalid_and_already_detected_windows():
    processor, x, y, params = _case()
    params["rt_guided"]["entries"] = [
        {"compound": "invalid", "start": 0.61, "apex": 0.7, "end": 0.69},
        {"compound": "present", "start": 0.27, "apex": 0.3, "end": 0.33},
    ]
    processed = processor.process(x, y, params)
    assert not any(m.get("rt_guided") for m in processed["peak_metadata"])


def test_method_roundtrip_preserves_opt_in_and_passes_rt_table_to_processor(tmp_path):
    method = ChromaMethod.model_validate({
        "name": "guided", "signal_type": "gc",
        "rt_matching": {"guided_detection": True},
        "rt_table": [{"compound": "weak", "start": 0.61, "apex": 0.65, "end": 0.69}],
    })
    path = tmp_path / "method.chromethod"
    method.to_file(str(path))
    restored = ChromaMethod.from_file(str(path))
    assert restored.rt_matching.guided_detection
    params = restored.to_processor_params()
    assert params["rt_guided"]["enabled"]
    assert params["rt_guided"]["entries"][0]["apex"] == 0.65


def test_method_parameters_find_and_export_rt_guided_candidate():
    processor, x, y, params = _case()
    method = ChromaMethod.model_validate({
        **params, "name": "guided", "signal_type": "gc",
        "rt_matching": {"guided_detection": True},
        "rt_table": params["rt_guided"]["entries"],
    })
    processed = processor.process(x, y, method.to_processor_params())
    peak = min(processor.integrate_peaks(processed)["peaks"],
               key=lambda p: abs(p.retention_time - 0.65))
    assert any("RT-guided" in issue for issue in peak.as_dict()["quality_issues"])


def test_rt_guided_overlapping_windows_do_not_duplicate_a_candidate():
    processor, x, y, params = _case()
    params["rt_guided"]["entries"].append(
        {"compound": "overlap", "start": 0.62, "apex": 0.65, "end": 0.68})
    processed = processor.process(x, y, params)
    assert len([m for m in processed["peak_metadata"] if m.get("rt_guided")]) == 1


def test_rt_guided_respects_allowed_peak_window():
    processor, x, y, params = _case()
    params["peaks"]["range_filters"] = [[0.1, 0.5]]
    processed = processor.process(x, y, params)
    assert not any(m.get("rt_guided") for m in processed["peak_metadata"])


def test_rt_guided_respects_ms_range():
    processor, x, y, params = _case()
    processed = processor.process(x, y, params, ms_range=(0.1, 0.5))
    assert not any(m.get("rt_guided") for m in processed["peak_metadata"])


def test_rt_guided_fit_finds_weak_front_shoulder_without_curvature_call():
    processor = ChromatogramProcessor()
    x = np.arange(20.5, 21.5, 0.0023)
    y = (27000 * np.exp(-0.5 * ((x - 21.08) / 0.055) ** 2)
         + 2160 * np.exp(-0.5 * ((x - 20.94) / 0.06) ** 2))
    y += np.random.default_rng(42).normal(0, 10, len(x))
    params = copy.deepcopy(processor.default_params)
    params["smoothing"]["enabled"] = False
    params["baseline"]["enabled"] = False
    params["peaks"].update(enabled=True, min_prominence=500, min_width=0)
    params["shoulders"] = {"enabled": False}
    params["rt_guided"] = {
        "enabled": True,
        "entries": [{"compound": "weak", "start": 20.88, "apex": 20.94, "end": 21.00}],
    }
    processed = processor.process(x, y, params)
    guided = [m for m in processed["peak_metadata"] if m.get("rt_guided")]
    assert len(guided) == 1
    assert guided[0]["is_shoulder"]
    assert abs(guided[0]["x"] - 20.94) < 0.02
    assert 20.94 < x[guided[0]["split_index"]] < 21.08


def test_rt_guided_fit_does_not_split_a_single_gaussian():
    processor = ChromatogramProcessor()
    x = np.arange(20.5, 21.5, 0.0023)
    y = 27000 * np.exp(-0.5 * ((x - 21.08) / 0.055) ** 2)
    y += np.random.default_rng(42).normal(0, 10, len(x))
    params = copy.deepcopy(processor.default_params)
    params["smoothing"]["enabled"] = False
    params["baseline"]["enabled"] = False
    params["peaks"].update(enabled=True, min_prominence=500, min_width=0)
    params["shoulders"] = {"enabled": False}
    params["rt_guided"] = {
        "enabled": True,
        "entries": [{"compound": "absent", "start": 20.90, "apex": 20.96, "end": 21.00}],
    }
    processed = processor.process(x, y, params)
    assert not any(m.get("rt_guided") for m in processed["peak_metadata"])


@pytest.mark.parametrize("tau", [0.02, 0.06])
def test_rt_guided_fit_does_not_split_a_single_tailing_peak(tau):
    processor = ChromatogramProcessor()
    x = np.arange(20.5, 21.5, 0.0023)
    y = exponnorm.pdf(x, tau / 0.03, loc=20.9, scale=0.03)
    y = 27000 * y / y.max() + np.random.default_rng(42).normal(0, 10, len(x))
    params = copy.deepcopy(processor.default_params)
    params["smoothing"]["enabled"] = False
    params["baseline"]["enabled"] = False
    params["peaks"].update(enabled=True, min_prominence=500, min_width=0)
    params["shoulders"] = {"enabled": False}
    params["rt_guided"] = {
        "enabled": True,
        "entries": [{"compound": "absent", "start": 21.08, "apex": 21.12, "end": 21.16}],
    }
    processed = processor.process(x, y, params)
    assert not any(m.get("rt_guided") for m in processed["peak_metadata"])


def test_rt_guided_fit_does_not_split_a_single_fronting_peak():
    x = np.arange(0, 2, 0.002)
    y = exponnorm.pdf(-x, 2, loc=-1, scale=0.08)
    y = 10000 * y / y.max() + np.random.default_rng(42).normal(0, 2, len(x))
    parent = int(np.argmax(y))
    meta = [{"index": parent, "x": x[parent], "type": "peak"}]
    entries = [{"compound": "absent", "start": 0.68, "apex": 0.72, "end": 0.76}]
    assert not add_rt_candidates(x, y, y, meta, entries, [], "ignore", None)


def test_rt_guided_shoulders_do_not_cross_integration_windows():
    x = np.arange(0, 1, 0.001)
    y = (100000 * np.exp(-0.5 * ((x - 0.3) / 0.01) ** 2)
         + 30000 * np.exp(-0.5 * ((x - 0.326) / 0.01) ** 2)
         + np.random.default_rng(3).normal(0, 50, len(x)))
    parent = int(np.argmax(y))
    meta = [{"index": parent, "x": x[parent], "type": "peak"}]
    entries = [{"compound": "x", "start": 0.319, "apex": 0.326, "end": 0.338}]
    windows = [{"id": "p", "start": 0.25, "end": 0.322},
               {"id": "c", "start": 0.322, "end": 0.36}]
    assert not add_rt_candidates(x, y, y, meta, entries, windows, "ignore", None)


def test_rt_guided_shoulders_do_not_integrate_across_missing_samples():
    x = np.arange(0, 1, 0.001)
    y = (100000 * np.exp(-0.5 * ((x - 0.3) / 0.01) ** 2)
         + 30000 * np.exp(-0.5 * ((x - 0.326) / 0.01) ** 2)
         + np.random.default_rng(3).normal(0, 50, len(x)))
    parent = int(np.argmax(y))
    meta = [{"index": parent, "x": x[parent], "type": "peak"}]
    y[(x >= 0.335) & (x <= 0.340)] = np.nan
    entries = [{"compound": "x", "start": 0.322, "apex": 0.326, "end": 0.333}]
    assert not add_rt_candidates(x, y, y, meta, entries, [], "ignore", None)
