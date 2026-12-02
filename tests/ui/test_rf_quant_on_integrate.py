"""RF-table quantitation on Integrate and in batch (found 2026-12-01 on the GC3 methods).

Integrate used to send every method down the internal-standard path, so an RF-table
method raised "Internal standard compound name is required" and was never
quantitated; the JSON was written before any amounts existed, and batch processing
(which shares integrate_peaks_no_ui) never quantitated at all.
"""
import numpy as np
import pytest

pytest.importorskip('pytestqt')

from logic.method import ChromaMethod
from ui.app import ChromaKitApp

RF = 2000.0


def _method():
    return ChromaMethod.model_validate({
        'name': 't', 'signal_type': 'gc',
        'peaks': {'enabled': True, 'min_prominence': 10.0},
        'rt_table': [{'compound': 'Isobutane', 'start': 4.5, 'apex': 5.0, 'end': 5.5}],
        'rf_table': [{'compound': 'Isobutane', 'response_factor': RF}],
        'quant_strategy': 'rf_table', 'rf_unit': 'area_per_mol_pct', 'rf_normalize': False,
    })


def _app(qtbot, monkeypatch, tmp_path, quantitation=True):
    monkeypatch.setattr('ui.app.QMessageBox.warning',
                        lambda *a, **k: pytest.fail(f"unexpected dialog: {a[1:3]}"))
    app = ChromaKitApp()
    qtbot.addWidget(app)
    app.current_method = _method()
    app._apply_method_to_frames()
    app.quantitation_frame.enable_checkbox.setChecked(quantitation)
    monkeypatch.setattr(app.rt_table_frame, 'is_enabled', lambda: True)
    x = np.linspace(0.0, 10.0, 10000)
    y = 1000.0 * np.exp(-0.5 * ((x - 5.0) / 0.05) ** 2) + 5.0
    app.current_x, app.current_y = x, y
    app.data_handler.current_directory_path = str(tmp_path)
    app.process_and_display(x, y)
    return app


def test_integrate_quantitates_an_rf_table_method_before_it_exports(qtbot, monkeypatch, tmp_path):
    app = _app(qtbot, monkeypatch, tmp_path)
    exported = []
    monkeypatch.setattr(app.export_manager, 'export_after_integration',
                        lambda peaks, *a, **k: exported.extend(
                            (p.compound_id, p.area, p.raw_amount) for p in peaks) or {'messages': []})
    app.on_integrate()                      # used to pop the internal-standard dialog
    name, area, amount = exported[0]
    assert name == 'Isobutane'
    assert amount == pytest.approx(area / RF)
    assert app.quantitation_frame.rf_quantitated_label.text() == '1 / 1'


def test_batch_integration_quantitates_an_rf_table_method(qtbot, monkeypatch, tmp_path):
    app = _app(qtbot, monkeypatch, tmp_path)
    peaks = app.integrate_peaks_no_ui()['peaks']        # what the batch worker exports
    assert peaks[0].raw_amount == pytest.approx(peaks[0].area / RF)


def test_quantitation_switched_off_leaves_peaks_without_amounts(qtbot, monkeypatch, tmp_path):
    app = _app(qtbot, monkeypatch, tmp_path, quantitation=False)
    peaks = app.integrate_peaks_no_ui()['peaks']
    assert peaks[0].compound_id == 'Isobutane' and peaks[0].raw_amount is None


def test_integrate_does_not_ask_for_ms_data_on_a_gc_only_run(qtbot, monkeypatch, tmp_path):
    app = _app(qtbot, monkeypatch, tmp_path)
    app._has_ms_data = False
    monkeypatch.setattr(app.export_manager, 'export_after_integration', lambda *a, **k: {'messages': []})
    monkeypatch.setattr(app.data_handler, 'get_ms_data',
                        lambda *a, **k: pytest.fail("asked for MS data on a GC-only run"))
    app.on_integrate()
