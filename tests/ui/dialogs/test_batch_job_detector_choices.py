"""BatchJobDialog: each detector row offers the channels of its own instrument's folders."""
import json
import os

import pytest

pytest.importorskip('pytestqt')

from PySide6.QtWidgets import QFileDialog

from logic.c_folder import CFolder
from ui.dialogs import batch_job_dialog
from ui.dialogs.batch_job_dialog import BatchJobDialog

CHANNELS = {"GC1": ["FID1A", "TCD3C"], "GC2": ["FID1A", "FID2B"]}


@pytest.fixture
def reads(monkeypatch):
    """Fake the sample reader (no Agilent data in the repo); returns the paths it was asked for."""
    calls = []

    def channels(self):
        calls.append(self.path)
        parent = os.path.basename(os.path.dirname(str(self.path)))
        return next((list(v) for k, v in CHANNELS.items() if k in parent), [])

    monkeypatch.setattr(CFolder, "get_available_detectors", channels)
    return calls


@pytest.fixture
def dialog(qtbot, monkeypatch, reads):
    class NoSettings:
        def value(self, *a, **k):
            return None

        def setValue(self, *a):
            pass

    monkeypatch.setattr(batch_job_dialog, "_settings", NoSettings)
    d = BatchJobDialog()
    qtbot.addWidget(d)
    return d


def _folder(tmp_path, name):
    c = tmp_path / name / "S001.C"
    c.mkdir(parents=True)
    (c / "manifest.json").write_text(json.dumps({"signal_type": "gc", "source_format": "agilent_d"}))
    return str(tmp_path / name)


def _add(dialog, monkeypatch, path):
    """Add a folder through the dialog's own handler.

    Folders are auto-tagged by path, and tmp_path holds the test name: keep "gc1"/"gc2" out of it.
    """
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", lambda *a, **k: path)
    dialog.add_directory()


def _tag(dialog, row, instrument):
    combo = dialog.instrument_combos[row]
    combo.setCurrentIndex(combo.findData(instrument))


def _offered(dialog, row):
    combo = dialog.detector_rows[row][0]
    return [combo.itemText(i) for i in range(combo.count())]


def _text(dialog, row):
    return dialog.detector_rows[row][0].currentText()


def test_each_row_offers_its_own_instruments_channels(dialog, tmp_path, monkeypatch):
    _add(dialog, monkeypatch, _folder(tmp_path, "GC1"))
    _add(dialog, monkeypatch, _folder(tmp_path, "GC2"))
    _tag(dialog, 0, "GC1")
    _tag(dialog, 2, "GC2")
    assert _offered(dialog, 0) == ["FID1A", "TCD3C"]
    assert _offered(dialog, 2) == ["FID1A", "FID2B"]


def test_rows_tagged_before_folders_are_added_get_their_channels(dialog, tmp_path, monkeypatch):
    _tag(dialog, 2, "GC2")
    _add(dialog, monkeypatch, _folder(tmp_path, "GC1"))
    assert _offered(dialog, 2) == []
    _add(dialog, monkeypatch, _folder(tmp_path, "GC2"))
    assert _offered(dialog, 2) == ["FID1A", "FID2B"]


def test_retagging_a_folder_updates_the_rows(dialog, tmp_path, monkeypatch):
    plain = _folder(tmp_path, "GC1 GC2 mixed name")  # names both, so it is not auto-tagged
    _add(dialog, monkeypatch, plain)
    _tag(dialog, 2, "GC1")
    assert _offered(dialog, 2) == []
    dialog.set_directory_instrument(plain, "GC1")
    assert _offered(dialog, 2) == ["FID1A", "TCD3C"]


def test_channel_the_instrument_lacks_is_cleared_when_the_row_is_tagged(dialog, tmp_path, monkeypatch):
    # Adding the GC1 folder fills row 2 with TCD3C; tagging that row GC2 must not keep it.
    _add(dialog, monkeypatch, _folder(tmp_path, "GC1"))
    _add(dialog, monkeypatch, _folder(tmp_path, "GC2"))
    assert _text(dialog, 1) == "TCD3C"
    _tag(dialog, 1, "GC2")
    assert _text(dialog, 1) == ""


def test_channel_the_instrument_has_is_kept_when_the_row_is_tagged(dialog, tmp_path, monkeypatch):
    _add(dialog, monkeypatch, _folder(tmp_path, "GC1"))
    _add(dialog, monkeypatch, _folder(tmp_path, "GC2"))
    assert _text(dialog, 0) == "FID1A"
    _tag(dialog, 0, "GC2")
    assert _text(dialog, 0) == "FID1A"


def test_typed_channel_is_kept_when_the_row_is_tagged(dialog, tmp_path, monkeypatch):
    _add(dialog, monkeypatch, _folder(tmp_path, "GC2"))
    dialog.detector_rows[1][0].setCurrentText("AUX9Z")
    _tag(dialog, 1, "GC2")
    assert _text(dialog, 1) == "AUX9Z"


def test_loaded_setup_is_not_changed_by_adding_folders(dialog, tmp_path, monkeypatch):
    rows = [{"instrument": "GC1", "detector": "FID1A", "method_path": None},
            {"instrument": "GC1", "detector": "TCD3C", "method_path": None},
            {"instrument": "GC2", "detector": "FID1A", "method_path": None},
            {"instrument": "GC2", "detector": "FID2B", "method_path": None}]
    setup = tmp_path / "setup.json"
    setup.write_text(json.dumps({"version": 1, "rows": rows}))
    dialog.load_setup(str(setup))
    for name in ("GC1", "GC2"):
        _add(dialog, monkeypatch, _folder(tmp_path, name))
    assert dialog.get_setup_rows() == rows


def test_empty_tagged_row_is_not_filled_in(dialog, tmp_path, monkeypatch):
    # A blank detector means "use the method's own detector"; a guess would override it.
    _tag(dialog, 0, "GC2")
    _add(dialog, monkeypatch, _folder(tmp_path, "GC2"))
    assert _text(dialog, 0) == ""


def test_untagged_rows_still_use_the_first_folder(dialog, tmp_path, monkeypatch):
    _add(dialog, monkeypatch, _folder(tmp_path, "GC1"))
    _add(dialog, monkeypatch, _folder(tmp_path, "GC2"))
    assert _offered(dialog, 3) == ["FID1A", "TCD3C"]
    assert [_text(dialog, i) for i in range(4)] == ["FID1A", "TCD3C", "", ""]


def test_each_folder_is_read_once(dialog, tmp_path, monkeypatch, reads):
    _add(dialog, monkeypatch, _folder(tmp_path, "GC1"))
    _add(dialog, monkeypatch, _folder(tmp_path, "GC2"))
    for i, tag in enumerate(("GC1", "GC1", "GC2", "GC2")):
        _tag(dialog, i, tag)
    assert len(reads) == len(set(reads)) == 2


def test_removed_folder_is_read_again_when_re_added(dialog, tmp_path, monkeypatch):
    _tag(dialog, 0, "GC1")
    path = _folder(tmp_path, "GC1")
    _add(dialog, monkeypatch, path)
    assert _offered(dialog, 0) == ["FID1A", "TCD3C"]
    dialog.directory_list.item(0).setSelected(True)
    dialog.remove_selected_directories()
    assert _offered(dialog, 0) == []
    monkeypatch.setitem(CHANNELS, "GC1", ["FID1A"])
    _add(dialog, monkeypatch, path)
    assert _offered(dialog, 0) == ["FID1A"]


# ---- position names ("front"/"back") become the folders' channels when a folder is added ----

def _rows(dialog, rows):
    for i, (instrument, detector, method_path) in enumerate(rows):
        _tag(dialog, i, instrument)
        dialog.detector_rows[i][0].setCurrentText(detector)
        dialog.detector_rows[i][1].setText(method_path)


def test_front_and_back_become_each_instruments_channels(dialog, tmp_path, monkeypatch):
    _rows(dialog, [("GC1", "front", ""), ("GC1", "back", ""),
                   ("GC2", "front", ""), ("GC2", "back", "")])
    _add(dialog, monkeypatch, _folder(tmp_path, "GC1"))
    _add(dialog, monkeypatch, _folder(tmp_path, "GC2"))
    assert [_text(dialog, i) for i in range(4)] == ["FID1A", "TCD3C", "FID1A", "FID2B"]


def test_unknown_channel_takes_the_rows_method_detector(dialog, tmp_path, monkeypatch):
    from logic.method import ChromaMethod
    tcd = tmp_path / "tcd.chromethod"
    ChromaMethod(name="tcd", signal_type="gc", detector="TCD3C").to_file(tcd)
    _rows(dialog, [("GC1", "front", str(tcd)), ("GC1", "back", "")])
    _add(dialog, monkeypatch, _folder(tmp_path, "GC1"))
    assert [_text(dialog, i) for i in range(2)] == ["TCD3C", "FID1A"]


def test_valid_channels_are_kept_when_a_folder_is_added(dialog, tmp_path, monkeypatch):
    _rows(dialog, [("GC1", "TCD3C", ""), ("GC1", "back", "")])
    _add(dialog, monkeypatch, _folder(tmp_path, "GC1"))
    assert [_text(dialog, i) for i in range(2)] == ["TCD3C", "FID1A"]


def test_unreadable_first_sample_falls_through_to_the_next(dialog, tmp_path, monkeypatch):
    path = _folder(tmp_path, "GC2")
    (tmp_path / "GC2" / "S000.C").mkdir()   # sorts first; its signal can't be read
    original = CFolder.get_available_detectors

    def channels(self):
        if str(self.path).endswith("S000.C"):
            raise ZeroDivisionError("float division by zero")
        return original(self)

    monkeypatch.setattr(CFolder, "get_available_detectors", channels)
    monkeypatch.setattr(CFolder, "open", classmethod(lambda cls, p: type("F", (), {"path": p,
                        "get_available_detectors": channels})()))
    _rows(dialog, [("GC2", "front", ""), ("GC2", "back", "")])
    _add(dialog, monkeypatch, path)
    assert _offered(dialog, 0) == ["FID1A", "FID2B"]
    assert [_text(dialog, i) for i in range(2)] == ["FID1A", "FID2B"]
