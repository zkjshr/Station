from __future__ import annotations

import copy
import importlib.util
from pathlib import Path

import pytest

_REPO = Path(__file__).resolve().parents[2]
_PATH = _REPO / "tools" / "ifc" / "validate_bim_graph.py"
_SPEC = importlib.util.spec_from_file_location("validate_bim_graph", _PATH)
assert _SPEC and _SPEC.loader
_VAL = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_VAL)


@pytest.fixture
def doc():
    import json
    return json.loads((_REPO / "tools/ifc/examples/sample_bim_evac_graph.json").read_text(encoding="utf-8"))


def test_sample_document_is_valid(doc):
    assert _VAL.validate(doc) == []


def test_rejects_missing_schema_version(doc):
    doc.pop("schema_version")
    assert any("schema_version" in e for e in _VAL.validate(doc))


def test_rejects_non_metre_units(doc):
    doc["coordinate_units"]["length_unit"] = "millimetre"
    assert any("length_unit" in e for e in _VAL.validate(doc))


def test_rejects_invalid_exit_width(doc):
    doc["exits"][0]["effective_width_m"] = 0.0
    assert any("effective_width_m" in e for e in _VAL.validate(doc))


def test_rejects_sign_candidate_missing_exit(doc):
    doc["signs"][0]["candidate_exit_ids"] = ["does_not_exist"]
    assert any("candidate_exit_ids" in e for e in _VAL.validate(doc))


def test_rejects_duplicate_ids(doc):
    duplicate = copy.deepcopy(doc["exits"][0])
    duplicate["pos"] = [5.0, 5.0]
    doc["exits"].append(duplicate)
    assert any("duplicate id" in e for e in _VAL.validate(doc))
