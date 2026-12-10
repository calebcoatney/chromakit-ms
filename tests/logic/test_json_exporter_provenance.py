"""Results JSON records which ChromaKit, which method and which MS search produced it."""
import json

import pytest

from chromakit_version import __version__
from logic.json_exporter import (
    export_integration_results_to_json,
    method_provenance,
    update_json_with_ms_search_results,
)
from logic.method import ChromaMethod


def _method(**peaks):
    return ChromaMethod(name="F150 FID", signal_type="gcms", detector="FID1A",
                        peaks={"enabled": True, "min_prominence": 250.0, **peaks})


@pytest.fixture
def c_folder(tmp_path):
    c = tmp_path / "S-01.C"
    (c / "results").mkdir(parents=True)
    (c / "data").mkdir()
    (c / "manifest.json").write_text(json.dumps({"signal_type": "gcms", "sample_id": "S-01"}))
    return c


def _result(c_folder):
    return json.loads((c_folder / "results" / "S-01 - FID1A.json").read_text())


def test_method_provenance_names_the_file_it_was_loaded_from(tmp_path):
    path = tmp_path / "f150.chromethod"
    _method().to_file(path)
    prov = method_provenance(ChromaMethod.from_file(path), path)
    assert prov["name"] == "F150 FID"
    assert prov["file"] == path.name
    assert prov["file_matches"] is True
    assert len(prov["sha256"]) == 64


def test_method_provenance_flags_a_method_edited_since_it_was_loaded(tmp_path):
    path = tmp_path / "f150.chromethod"
    _method().to_file(path)
    edited = _method(min_prominence=100.0)
    prov = method_provenance(edited, path)
    assert prov["file"] == path.name
    assert prov["file_matches"] is False
    assert prov["sha256"] != method_provenance(ChromaMethod.from_file(path), path)["sha256"]


def test_method_provenance_hash_ignores_the_save_time():
    a = _method()
    b = a.model_copy(update={"created_at": a.created_at.replace(year=2020)})
    assert method_provenance(a)["sha256"] == method_provenance(b)["sha256"]


def test_method_provenance_of_an_unsaved_method_has_no_file():
    prov = method_provenance(_method())
    assert prov["file"] is None
    assert prov["file_matches"] is None


def test_export_records_version_and_method(c_folder, tmp_path):
    prov = method_provenance(_method())
    assert export_integration_results_to_json([], str(c_folder), "FID1A", chromakit_method=prov)
    doc = _result(c_folder)
    assert doc["chromakit_version"] == __version__
    assert doc["chromakit_method"] == prov


def test_ms_search_update_records_search_and_keeps_method(c_folder):
    prov = method_provenance(_method())
    export_integration_results_to_json([], str(c_folder), "FID1A", chromakit_method=prov)
    search = {"library": "/lib/NIST14.json", "options": {"weighting": "NIST11"}, "mz_shift": 0}
    assert update_json_with_ms_search_results([], str(c_folder), "FID1A", ms_search=search)
    doc = _result(c_folder)
    assert doc["ms_search"] == search
    assert doc["chromakit_method"] == prov
    assert doc["chromakit_version"] == __version__


def test_a_later_update_without_search_info_keeps_the_recorded_search(c_folder):
    """A manual assignment rewrites the JSON with no search info; the search record stays."""
    search = {"library": "/lib/NIST14.json", "options": {}, "mz_shift": 0}
    update_json_with_ms_search_results([], str(c_folder), "FID1A", ms_search=search)
    update_json_with_ms_search_results([], str(c_folder), "FID1A")
    assert _result(c_folder)["ms_search"] == search


def test_method_provenance_hash_survives_a_new_field_at_its_default():
    """A release that adds a defaulted schema field must not change an old method's hash."""
    class NextRelease(ChromaMethod):
        new_option: int = 0

    old = _method()
    new = NextRelease(**old.model_dump(by_alias=True))
    assert method_provenance(new)["sha256"] == method_provenance(old)["sha256"]
    assert method_provenance(NextRelease(**{**old.model_dump(by_alias=True), "new_option": 3}))["sha256"] \
        != method_provenance(old)["sha256"]


def test_method_provenance_hash_ignores_the_name():
    a = _method()
    b = a.model_copy(update={"name": "F150 FID (copy)"})
    assert method_provenance(a)["sha256"] == method_provenance(b)["sha256"]
    assert method_provenance(b)["name"] == "F150 FID (copy)"


def test_method_provenance_hash_changes_with_a_nested_setting():
    assert method_provenance(_method())["sha256"] != method_provenance(_method(min_prominence=100.0))["sha256"]
