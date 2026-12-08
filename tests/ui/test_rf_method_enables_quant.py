"""Loading a method with an RT table and an RF table ticks Enable Quantitation
(asked for 2026-12-08: Stefano and Jim loaded the GC3 methods, batch-processed
with the box unticked and got no amounts)."""
import pytest

pytest.importorskip('pytestqt')

from logic.method import ChromaMethod
from ui.app import ChromaKitApp


def _method(**over):
    payload = {
        'name': 't', 'signal_type': 'gc',
        'rt_table': [{'compound': 'Isobutane', 'start': 4.5, 'apex': 5.0, 'end': 5.5}],
        'rf_table': [{'compound': 'Isobutane', 'response_factor': 2000.0}],
        'quant_strategy': 'rf_table', 'rf_unit': 'area_per_mol_pct',
    }
    payload.update(over)
    return ChromaMethod.model_validate(payload)


def _apply(qtbot, method):
    app = ChromaKitApp()
    qtbot.addWidget(app)
    assert not app.quantitation_frame.is_enabled()
    app.current_method = method
    app._apply_method_to_frames()
    return app


def test_an_rt_and_rf_table_method_enables_quantitation(qtbot):
    app = _apply(qtbot, _method())
    assert app.quantitation_frame.is_enabled()
    assert not app._method_dirty            # ticking it is part of the load, not an edit


def test_batch_method_enables_quantitation(qtbot):
    app = ChromaKitApp()
    qtbot.addWidget(app)
    app.apply_batch_method(_method())
    assert app.quantitation_frame.is_enabled()


@pytest.mark.parametrize('over', [{'rf_table': []}, {'rt_table': []},
                                  {'quant_strategy': 'internal_standard'}])
def test_other_methods_leave_quantitation_off(qtbot, over):
    app = _apply(qtbot, _method(**over))
    assert not app.quantitation_frame.is_enabled()
