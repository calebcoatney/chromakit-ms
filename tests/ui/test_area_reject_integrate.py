"""Area Reject (initial + timed) is applied by integrate_peaks_no_ui, which Integrate and batch share."""
import numpy as np
import pytest

pytest.importorskip('pytestqt')

from logic.method import ChromaMethod
from ui.app import ChromaKitApp


def _integrate(qtbot, area_reject, events):
    app = ChromaKitApp()
    qtbot.addWidget(app)
    app.current_method = ChromaMethod.model_validate({
        'name': 't', 'signal_type': 'gc',
        'peaks': {'enabled': True, 'min_prominence': 10.0,
                  'area_reject': area_reject, 'area_reject_events': events}})
    app._apply_method_to_frames()
    x = np.linspace(0.0, 10.0, 10000)
    y = (1000.0 * np.exp(-0.5 * ((x - 3.0) / 0.05) ** 2)
         + 100.0 * np.exp(-0.5 * ((x - 7.0) / 0.05) ** 2) + 5.0)
    app.current_x, app.current_y = x, y
    app.process_and_display(x, y)
    results = app.integrate_peaks_no_ui()
    return [] if results is None else results['peaks']


def test_no_area_reject_keeps_both_peaks(qtbot):
    peaks = _integrate(qtbot, 0.0, [])
    assert [round(p.retention_time) for p in peaks] == [3, 7]


def test_initial_area_reject_drops_the_small_peak(qtbot):
    small = _integrate(qtbot, 0.0, [])[1].area
    peaks = _integrate(qtbot, small * 2, [])
    assert [(round(p.retention_time), p.peak_number) for p in peaks] == [(3, 1)]


def test_timed_area_reject_only_applies_after_its_time(qtbot):
    big, small = (p.area for p in _integrate(qtbot, 0.0, []))
    # From 5 min the value rises above the small peak; the big peak before 5 min is judged by 0
    peaks = _integrate(qtbot, 0.0, [{'time': 5.0, 'value': small * 2}])
    assert [round(p.retention_time) for p in peaks] == [3]
    # Above both areas from the start, then back to 0 at 5 min: only the later peak survives
    peaks = _integrate(qtbot, big * 2, [{'time': 5.0, 'value': 0.0}])
    assert [(round(p.retention_time), p.peak_number) for p in peaks] == [(7, 1)]

def _app_with_two_peaks(qtbot, area_reject):
    app = ChromaKitApp()
    qtbot.addWidget(app)
    app.current_method = ChromaMethod.model_validate({
        'name': 't', 'signal_type': 'gc',
        'peaks': {'enabled': True, 'min_prominence': 10.0, 'area_reject': area_reject}})
    app._apply_method_to_frames()
    x = np.linspace(0.0, 10.0, 10000)
    y = (1000.0 * np.exp(-0.5 * ((x - 3.0) / 0.05) ** 2)
         + 100.0 * np.exp(-0.5 * ((x - 7.0) / 0.05) ** 2) + 5.0)
    app.current_x, app.current_y = x, y
    app.process_and_display(x, y)
    return app


def _marker_xs(app):
    return sorted(round(l.peak_x) for l in app.plot_frame.chromatogram_ax.lines
                  if getattr(l, 'is_peak_marker', False))


def test_rejected_peak_loses_its_marker_and_stays_hidden_on_redraw(qtbot):
    small = _integrate(qtbot, 0.0, [])[1].area
    app = _app_with_two_peaks(qtbot, small * 2)
    assert _marker_xs(app) == [3, 7]
    app.on_integrate()
    assert _marker_xs(app) == [3]
    # re-integrating with no Area Reject brings it back
    app.current_method.peaks.area_reject = 0.0
    app._apply_method_to_frames()
    app.process_and_display(app.current_x, app.current_y)
    app.on_integrate()
    assert _marker_xs(app) == [3, 7]


def test_every_peak_rejected_hides_every_marker(qtbot):
    app = _app_with_two_peaks(qtbot, 1e12)
    app.on_integrate()
    assert _marker_xs(app) == []


def test_group_sums_only_peaks_passing_area_reject(qtbot):
    big, small = _integrate(qtbot, 0.0, [])
    app = _app_with_two_peaks(qtbot, small.area * 2)
    app.current_method.integration.peak_groups = [[2.0, 8.0]]
    app.current_method.peaks.area_reject_before_grouping = True
    app._apply_method_to_frames()
    app.on_integrate()

    assert len(app.integrated_peaks) == 1
    assert app.integrated_peaks[0].area == pytest.approx(big.area)
    assert app.integrated_peaks[0].grouped_peak_count == 1
    assert _marker_xs(app) == [3]


def test_group_disappears_when_every_member_fails(qtbot):
    big, small = _integrate(qtbot, 0.0, [])
    app = _app_with_two_peaks(qtbot, 0.0)
    app.current_method.integration.peak_groups = [[2.0, 8.0]]
    app.current_method.peaks.area_reject_before_grouping = True
    app._apply_method_to_frames()
    app.on_integrate()
    assert len(app.integrated_peaks) == 1
    app.current_method.peaks.area_reject = big.area + small.area / 2
    app._apply_method_to_frames()
    app.process_and_display(app.current_x, app.current_y)
    app.on_integrate()

    assert _marker_xs(app) == []
    assert not app.integrated_peaks


def test_group_uses_each_peaks_timed_threshold_not_group_end(qtbot):
    big, small = _integrate(qtbot, 0.0, [])
    app = _app_with_two_peaks(qtbot, 0.0)
    app.current_method.peaks.area_reject_events = [
        {'time': 5.0, 'value': small.area * 2},
        {'time': 7.5, 'value': big.area * 2},
    ]
    app.current_method.integration.peak_groups = [[2.0, 8.0]]
    app.current_method.peaks.area_reject_before_grouping = True
    app._apply_method_to_frames()
    app.on_integrate()

    assert len(app.integrated_peaks) == 1
    assert app.integrated_peaks[0].area == pytest.approx(big.area)
    assert _marker_xs(app) == [3]


def test_hybrid_classical_group_rejects_members_before_summing(qtbot, monkeypatch):
    big, small = _integrate(qtbot, 0.0, [])
    app = _app_with_two_peaks(qtbot, small.area * 2)
    app.current_method.integration.peak_groups = [[2.0, 8.0]]
    app.current_method.peaks.area_reject_before_grouping = True
    app._apply_method_to_frames()
    app.process_and_display(app.current_x, app.current_y)
    params = app.parameters_frame.get_parameters()
    params['peaks']['mode'] = 'peak_splitting'
    params['peak_splitting'] = {'windows': [[9.0, 10.0]]}
    monkeypatch.setattr(app, '_integrate_peak_splitting', lambda *args: None)

    results = app._compute_integration(app._integration_inputs(params, None, None))
    assert results['peaks'][0].area == pytest.approx(big.area)
    assert [round(rt) for rt in results['area_rejected_rts']] == [7]


def test_group_is_judged_by_its_sum_by_default(qtbot):
    """Methods saved before the option keep their group totals: members below Area Reject still count."""
    big, small = _integrate(qtbot, 0.0, [])
    app = _app_with_two_peaks(qtbot, big.area + small.area / 2)
    app.current_method.integration.peak_groups = [[2.0, 8.0]]
    app._apply_method_to_frames()
    app.on_integrate()

    assert app.current_method.peaks.area_reject_before_grouping is False
    assert len(app.integrated_peaks) == 1
    assert app.integrated_peaks[0].area == pytest.approx(big.area + small.area)
    assert app.integrated_peaks[0].grouped_peak_count == 2


def test_group_below_reject_by_its_sum_is_dropped_by_default(qtbot):
    big, small = _integrate(qtbot, 0.0, [])
    app = _app_with_two_peaks(qtbot, (big.area + small.area) * 2)
    app.current_method.integration.peak_groups = [[2.0, 8.0]]
    app._apply_method_to_frames()
    app.on_integrate()
    assert not app.integrated_peaks


def test_integration_shading_is_drawn_before_export(qtbot, monkeypatch, tmp_path):
    app = _app_with_two_peaks(qtbot, 0.0)
    app.data_handler.current_directory_path = str(tmp_path)
    canvas = app.plot_frame.canvas
    drawn_with_shading = []
    export_saw_shading = []
    draw = canvas.draw

    def record_draw(*args, **kwargs):
        drawn_with_shading.append(any(
            hasattr(collection, 'peak_number')
            for collection in app.plot_frame.chromatogram_ax.collections
        ))
        return draw(*args, **kwargs)

    def export(*args):
        export_saw_shading.append(any(drawn_with_shading))
        return {'messages': []}

    monkeypatch.setattr(canvas, 'draw', record_draw)
    monkeypatch.setattr(app.export_manager, 'export_after_integration', export)
    app.on_integrate()
    assert export_saw_shading == [True]


@pytest.mark.parametrize('on', [True, False])
def test_parameter_change_integrates_automatically_only_when_enabled(qtbot, monkeypatch, on):
    app = _app_with_two_peaks(qtbot, 0.0)
    app.auto_integrate_action.blockSignals(True)     # don't persist the toggle to QSettings
    app.auto_integrate_action.setChecked(on)
    calls = []
    monkeypatch.setattr(app, 'on_integrate', lambda: calls.append(1))
    app.on_parameters_changed(app.parameters_frame.get_parameters())
    app.on_parameters_changed(app.parameters_frame.get_parameters())
    qtbot.wait(400)
    assert calls == ([1] if on else [])     # a burst of changes integrates once
