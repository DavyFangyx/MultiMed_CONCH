from __future__ import annotations

import copy
import sys
from pathlib import Path

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from field_graph.data import is_observed_state  # noqa: E402
from field_graph.prediction import (  # noqa: E402
    assert_field_identity,
    fit_onehot_encoder,
    transform_onehot,
    validate_field_use,
)


def _snapshot() -> dict:
    return {
        "dataset": "SYNTHETIC",
        "patients": ["p1", "p2", "p3", "p4", "p5"],
        "fields": {
            "f_cat": {"category": "D"},
            "f_num": {"category": "D"},
            "f_m": {"category": "M"},
            "f_o": {"category": "O"},
        },
        "nodes": {
            "f_cat": {
                "R": {"p1": "observed", "p2": "Not Reported", "p3": "missing", "p4": "observed", "p5": "Unknown"},
                "V": {"p1": "A", "p4": "C"},
            },
            "f_num": {
                "R": {"p1": "observed", "p2": "observed", "p3": "missing", "p4": "observed", "p5": "missing"},
                "V": {"p1": 1.0, "p2": 3.0, "p4": 100.0},
            },
            "f_m": {
                "R": {"p1": "observed", "p2": "missing", "p3": "missing", "p4": "observed", "p5": "missing"},
                "V": {"p1": "x", "p4": "y"},
            },
            "f_o": {
                "R": {"p1": "observed", "p2": "missing", "p3": "missing", "p4": "missing", "p5": "missing"},
                "V": {"p1": "o"},
            },
        },
        "folds": [{"fold": 0, "train": ["p1", "p2", "p3"], "test": ["p4", "p5"]}],
    }


def test_onehot_fits_on_train_only_and_keeps_placeholder_distinct() -> None:
    snapshot = _snapshot()
    encoder = fit_onehot_encoder(snapshot, ["p1", "p2", "p3"], fields=["f_cat", "f_num"],
                                 rare_threshold=1)
    cat = next(block for block in encoder["fields"] if block["field"] == "f_cat")
    assert cat["r_categories"] == ["Not Reported", "missing", "observed", "__OTHER__"]
    assert cat["v_categories"] == ["A", "__OTHER__"]
    num = next(block for block in encoder["fields"] if block["field"] == "f_num")
    assert num["v_stats"] == {"min": 1.0, "max": 3.0, "median": 2.0}

    before = copy.deepcopy(encoder)
    matrix = transform_onehot(encoder, snapshot, ["p4", "p5"])
    assert encoder == before
    assert np.isfinite(matrix).all()
    # train-only scaling: p4=100 -> (100-1)/(3-1)=49.5; p5 missing -> 0.
    assert matrix[0, int(num["v_column"])] == pytest.approx(49.5)
    assert matrix[1, int(num["v_column"])] == 0.0
    # p5 Unknown is train-unknown R -> OTHER; p4 A stays in the train vocab.
    assert matrix.shape[0] == 2


def test_field_identity_follows_snapshot_order() -> None:
    snapshot = _snapshot()
    encoder = fit_onehot_encoder(snapshot, ["p1", "p2", "p3"], fields=["f_num", "f_cat"])
    assert [block["field"] for block in encoder["fields"]] == ["f_cat", "f_num"]
    assert_field_identity(snapshot, encoder, fields=["f_cat", "f_num"])
    # Requested order does not override snapshot order; a subset mismatch does.
    assert_field_identity(snapshot, encoder, fields=["f_num", "f_cat"])
    with pytest.raises(ValueError):
        assert_field_identity(snapshot, encoder, fields=["f_cat"])


def test_field_use_guard_checks_actual_fields() -> None:
    snapshot = _snapshot()
    classification = {
        f"case.{name}": {
            "entity": "case", "field": name, "category": category,
            "subcategory": "", "definition": "", "note": "",
        }
        for name, category in (("f_cat", "D"), ("f_num", "D"), ("f_m", "M"), ("f_o", "O"))
    }
    validate_field_use(snapshot, ["f_cat", "f_num"], mode="formal", classification=classification)
    with pytest.raises(ValueError):
        validate_field_use(snapshot, ["f_cat", "f_m"], mode="formal", classification=classification)
    with pytest.raises(ValueError):
        validate_field_use(snapshot, ["f_cat", "f_o"], mode="research_diagnostic", classification=classification)
    with pytest.raises(ValueError):
        validate_field_use(snapshot, ["f_cat", "f_m"], mode="research_diagnostic", classification=classification)
    validate_field_use(
        snapshot, ["f_cat", "f_m"], mode="research_diagnostic",
        allow_management=True, classification=classification,
    )


def test_formal_entry_field_policy() -> None:
    clinic_root = PROJECT_ROOT / "Clinic_Analyzer"
    if str(clinic_root) not in sys.path:
        sys.path.insert(0, str(clinic_root))
    from evaluate import enforce_field_policy

    categories = enforce_field_policy(["primary_site", "diagnoses[].ajcc_pathologic_stage"])
    assert categories == {"primary_site": "D", "diagnoses[].ajcc_pathologic_stage": "D"}
    with pytest.raises(ValueError):
        enforce_field_policy(["demographic.age_is_obfuscated"])
    assert enforce_field_policy(["demographic.age_is_obfuscated"], allow_management=True) == {
        "demographic.age_is_obfuscated": "M"
    }
    with pytest.raises(ValueError):
        enforce_field_policy(["demographic.cause_of_death_source"], allow_management=True)


def test_observed_non_numeric_value_fails_instead_of_zero() -> None:
    snapshot = _snapshot()
    snapshot["patients"].append("p6")
    snapshot["nodes"]["f_num"]["R"]["p6"] = "observed"
    snapshot["nodes"]["f_num"]["V"]["p6"] = "not-a-number"
    encoder = fit_onehot_encoder(snapshot, ["p1", "p2", "p3"], fields=["f_num"])
    with pytest.raises(ValueError, match="field=f_num patient=p6 raw='not-a-number'"):
        transform_onehot(encoder, snapshot, ["p6"])


def test_joined_placeholder_is_not_observed() -> None:
    assert is_observed_state("Not Reported|Unknown") is False
    assert is_observed_state("unknown|unknown") is False
    assert is_observed_state("missing") is False
    assert is_observed_state("observed") is True
    assert is_observed_state("Liver|Unknown") is True
