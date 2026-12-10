"""The masked baseline's Stiffness control: shown only for 'masked', and written back to the params."""
import pytest

pytest.importorskip('pytestqt')

from ui.frames.parameters import ParametersFrame


@pytest.fixture
def frame(qapp):
    f = ParametersFrame()
    yield f
    f.close()
    f.deleteLater()


def test_stiffness_shows_only_for_masked(frame):
    algo = frame.baseline_algorithm
    algo.setCurrentIndex(algo.findData('arpls'))
    assert frame.masked_container.isHidden()
    algo.setCurrentIndex(algo.findData('masked'))
    assert not frame.masked_container.isHidden()
    assert frame.lam_container.isHidden()          # masked does not use lambda
    assert frame.current_params['baseline']['method'] == 'masked'


def test_stiffness_change_reaches_params(frame, qtbot):
    with qtbot.waitSignal(frame.parameters_changed):
        frame.masked_stiffness.setValue(1.5)
    assert frame.current_params['baseline']['stiffness_min'] == 1.5
