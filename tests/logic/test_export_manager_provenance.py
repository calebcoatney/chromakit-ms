"""The GUI and batch exports record which method and which MS search produced a result."""
import json
from types import SimpleNamespace

from logic.export_manager import ExportManager, ms_search_provenance
from logic.method import ChromaMethod


def _saved(tmp_path, name):
    path = tmp_path / f"{name}.chromethod"
    ChromaMethod(name=name, signal_type="gcms").to_file(path)
    return path


def test_method_record_in_a_batch_names_the_rows_method_file(tmp_path):
    mine, row = _saved(tmp_path, "mine"), _saved(tmp_path, "row")
    app = SimpleNamespace(current_method=ChromaMethod.from_file(row), current_method_path=mine,
                          _batch_method_path=str(row))
    rec = ExportManager(app).current_method_record()
    assert (rec["name"], rec["file"], rec["file_matches"]) == ("row", str(row), True)


def test_method_record_outside_a_batch_names_the_loaded_file(tmp_path):
    mine = _saved(tmp_path, "mine")
    app = SimpleNamespace(current_method=ChromaMethod.from_file(mine), current_method_path=mine,
                          _batch_method_path=None)
    rec = ExportManager(app).current_method_record()
    assert (rec["file"], rec["file_matches"]) == (str(mine), True)


def test_ms_search_provenance_records_library_options_and_shift():
    frame = SimpleNamespace(search_options={"weighting": "NIST11"},
                            loaded_library={"library": "/l/NIST14.json", "preselector": "/l/p.pkl", "w2v": None},
                            ms_toolkit=SimpleNamespace(mz_shift=0))
    assert ms_search_provenance(frame) == {
        "library": "/l/NIST14.json", "preselector": "/l/p.pkl", "w2v": None,
        "options": {"weighting": "NIST11"}, "mz_shift": 0}


def test_ms_search_provenance_is_none_with_no_library_loaded():
    frame = SimpleNamespace(search_options={}, loaded_library=None, ms_toolkit=None)
    assert ms_search_provenance(frame) is None


def test_ms_search_export_records_the_search_and_keeps_the_integration_method(tmp_path):
    c = tmp_path / "S-01.C"
    (c / "results").mkdir(parents=True)
    (c / "manifest.json").write_text(json.dumps({"signal_type": "gcms", "sample_id": "S-01"}))
    mine = _saved(tmp_path, "mine")
    frame = SimpleNamespace(search_options={"weighting": "NIST11"},
                            loaded_library={"library": "/l/NIST14.json", "preselector": None, "w2v": None},
                            ms_toolkit=SimpleNamespace(mz_shift=0))
    app = SimpleNamespace(current_method=ChromaMethod.from_file(mine), current_method_path=mine,
                          _batch_method_path=None, ms_frame=frame)
    em = ExportManager(app)
    em.should_export_json = lambda trigger: True
    em.should_export_csv = lambda trigger: False
    assert em.export_after_integration([], str(c), "FID1A")["json"] is True
    app.current_method, app.current_method_path = ChromaMethod(name="other", signal_type="gcms"), None
    assert em.export_after_ms_search([], str(c), "FID1A")["json"] is True
    doc = json.loads((c / "results" / "S-01 - FID1A.json").read_text())
    assert (doc["chromakit_method"]["name"], doc["chromakit_method"]["file"]) == ("mine", str(mine))
    assert doc["ms_search"]["library"] == "/l/NIST14.json"
