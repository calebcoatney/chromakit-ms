"""Processing and integration run off the UI thread; only the newest result reaches the UI."""
import threading

import numpy as np
import pytest

pytest.importorskip('pytestqt')

from logic.method import ChromaMethod
from ui.app import ChromaKitApp
from ui.background_compute import SerialComputeRunner


def test_runner_computes_off_the_ui_thread_and_delivers_on_it(qtbot):
    runner = SerialComputeRunner()
    seen = {}

    def compute():
        seen['compute'] = threading.get_ident()
        return 42

    def done(result):
        seen['done'] = threading.get_ident()
        seen['result'] = result

    runner.submit(compute, done)
    qtbot.waitUntil(lambda: 'result' in seen, timeout=5000)
    runner.shutdown()
    assert seen['result'] == 42
    assert seen['compute'] != threading.get_ident()
    assert seen['done'] == threading.get_ident()


def test_runner_skips_a_queued_job_that_is_no_longer_current(qtbot):
    runner = SerialComputeRunner()
    gate = threading.Event()
    ran, delivered = [], []
    current = {'job': 1}
    runner.submit(lambda: gate.wait(5) and ran.append(1), lambda r: delivered.append(1),
                  is_current=lambda: current['job'] == 1)
    runner.submit(lambda: ran.append(2), lambda r: delivered.append(2),
                  is_current=lambda: current['job'] == 2)
    runner.submit(lambda: ran.append(3), lambda r: delivered.append(3),
                  is_current=lambda: current['job'] == 3)
    current['job'] = 3
    gate.set()
    qtbot.waitUntil(lambda: 3 in delivered, timeout=5000)
    runner.shutdown()
    assert ran == [1, 3]           # job 2 was superseded before it started
    assert delivered == [3]        # job 1 finished stale, so its result is dropped


# --- the app -----------------------------------------------------------------

@pytest.fixture
def threaded_app(qtbot, monkeypatch, tmp_path):
    """An app with a real background runner, two peaks loaded and processed."""
    monkeypatch.setattr(ChromaKitApp, '_make_compute_runner',
                        lambda self: SerialComputeRunner(self))
    app = ChromaKitApp()
    qtbot.addWidget(app)
    app.auto_integrate_action.blockSignals(True)
    app.auto_integrate_action.setChecked(False)
    app.current_method = ChromaMethod.model_validate({
        'name': 't', 'signal_type': 'gc', 'peaks': {'enabled': True, 'min_prominence': 10.0}})
    app._apply_method_to_frames()
    x = np.linspace(0.0, 10.0, 10000)
    y = (1000.0 * np.exp(-0.5 * ((x - 3.0) / 0.05) ** 2)
         + 100.0 * np.exp(-0.5 * ((x - 7.0) / 0.05) ** 2) + 5.0)
    app.current_x, app.current_y = x, y
    app.process_and_display(x, y)
    app.data_handler.current_directory_path = str(tmp_path)
    exports = []
    monkeypatch.setattr(app.export_manager, 'export_after_integration',
                        lambda peaks, *a: exports.append(peaks) or {'messages': []})
    app.exports = exports
    yield app
    app._compute_runner.shutdown()


def _gate(monkeypatch, obj, name):
    """Make obj.name block until the returned event is set; record each call's thread."""
    gate, calls = threading.Event(), []
    real = getattr(obj, name)

    def gated(*args, **kwargs):
        calls.append((threading.get_ident(), kwargs.get('processed_data')))
        assert gate.wait(5), 'test never released the gate'
        result = real(*args, **kwargs)
        if isinstance(result, dict) and 'x' in result:
            result['tag'] = len(calls)
        return result

    monkeypatch.setattr(obj, name, gated)
    return gate, calls


def test_parameter_change_processes_in_the_background(qtbot, monkeypatch, threaded_app):
    app = threaded_app
    gate, calls = _gate(monkeypatch, app.processor, 'process')
    try:
        app.on_parameters_changed(app.parameters_frame.get_parameters())
        assert app.current_processed.get('tag') is None    # returned before processing finished
    finally:
        gate.set()
    qtbot.waitUntil(lambda: app.current_processed.get('tag') == 1, timeout=5000)
    assert calls[0][0] != threading.get_ident()


def test_only_the_newest_processing_result_is_drawn(qtbot, monkeypatch, threaded_app):
    app = threaded_app
    gate, calls = _gate(monkeypatch, app.processor, 'process')
    drawn = []
    plot = app.plot_frame.plot_chromatogram
    monkeypatch.setattr(app.plot_frame, 'plot_chromatogram',
                        lambda processed, **kw: drawn.append(processed.get('tag')) or plot(processed, **kw))
    try:
        app.on_parameters_changed(app.parameters_frame.get_parameters())
        qtbot.waitUntil(lambda: len(calls) == 1, timeout=5000)     # first job is running
        app.on_parameters_changed(app.parameters_frame.get_parameters())
    finally:
        gate.set()
    qtbot.waitUntil(lambda: app.current_processed.get('tag') == 2, timeout=5000)
    qtbot.wait(100)
    assert drawn == [2]


def test_integrate_runs_in_the_background_then_shades_and_exports_once(qtbot, monkeypatch, threaded_app):
    app = threaded_app
    gate, calls = _gate(monkeypatch, app.processor, 'integrate_peaks')
    try:
        app.on_integrate()
        assert app.exports == []           # returned before integration finished
    finally:
        gate.set()
    qtbot.waitUntil(lambda: len(app.exports) == 1, timeout=5000)
    qtbot.wait(100)
    assert len(app.exports) == 1
    assert [round(p.retention_time) for p in app.exports[0]] == [3, 7]
    assert calls[0][0] != threading.get_ident()
    assert any(hasattr(c, 'peak_number') for c in app.plot_frame.chromatogram_ax.collections)


def test_integration_of_replaced_data_is_never_exported(qtbot, monkeypatch, threaded_app):
    app = threaded_app
    gate, calls = _gate(monkeypatch, app.processor, 'integrate_peaks')
    try:
        app.on_integrate()
        qtbot.waitUntil(lambda: len(calls) == 1, timeout=5000)
        app.on_parameters_changed(app.parameters_frame.get_parameters())   # replaces the data
    finally:
        gate.set()
    qtbot.waitUntil(lambda: app.current_processed.get('tag') is None
                    and app.current_processed is not calls[0][1], timeout=5000)
    qtbot.wait(300)
    assert app.exports == []
    assert not any(hasattr(c, 'peak_number') for c in app.plot_frame.chromatogram_ax.collections)


def test_integrate_waits_for_pending_processing(qtbot, monkeypatch, threaded_app):
    app = threaded_app
    gate, _ = _gate(monkeypatch, app.processor, 'process')
    integrated = []
    integrate = app.processor.integrate_peaks
    monkeypatch.setattr(app.processor, 'integrate_peaks',
                        lambda **kw: integrated.append(kw['processed_data']) or integrate(**kw))
    try:
        app.on_parameters_changed(app.parameters_frame.get_parameters())
        app.on_integrate()
        assert integrated == []
    finally:
        gate.set()
    qtbot.waitUntil(lambda: len(app.exports) == 1, timeout=5000)
    assert integrated[0] is app.current_processed
    assert integrated[0].get('tag') == 1
