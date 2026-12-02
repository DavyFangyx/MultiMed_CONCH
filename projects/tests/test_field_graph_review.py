"""Independent acceptance checks for paired scoring and data integrity."""

import copy
import math
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from field_graph.summary import _concordance, summarize_shared_bootstrap
from field_graph.cli import synthetic_snapshot
from field_graph.structure import _boundaries, build_structure
from field_graph.prediction import _time_grid, _normalise_snapshot


def _predictions():
    base = [0.8, 1.6, 0.9, 3.2]
    true = [0.5, 0.4, 0.3, 0.2]
    patients = [{
        "patient_id": f"p{i}", "time": float(i + 1), "event": i % 2,
        "fold": "0", "nll_null": float(i + 1),
        "nll_baseline": base[i], "nll_true": true[i],
        "nll_surrogates": [base[i], (base[i] + true[i]) / 2],
    } for i in range(4)]
    return {"row_id": "review-v", "dataset": "SYNTHETIC-REVIEW", "field": "A",
            "node_kind": "V", "condition_set": "M", "score": "v",
            "estimand": "delta_v", "patients": patients}


def test_cindex_counts_event_and_censor_at_same_time():
    assert _concordance([1, 1, 2], [1, 0, 1], [1, 2, 0]) == 0.5


def test_cindex_risk_ties_use_existing_tolerance():
    assert _concordance([1, 1, 2], [1, 0, 1], [1, 1 + 5e-9, 0]) == 0.75


def test_point_estimate_is_from_original_predictions():
    row = _predictions()
    result = summarize_shared_bootstrap([row], n_bootstrap=50, seed=0)
    assert result["status"] == "complete"
    # Δv=(sum(L_baseline)-sum(L_true))/sum(L_null), before resampling.
    assert result["rows"][0]["estimate"] == pytest.approx(0.51)


def test_time_mismatch_cannot_produce_accepted_covariance():
    first = _predictions()
    second = copy.deepcopy(first)
    second["row_id"] = "review-changed-time"
    second["patients"][0]["time"] = 50
    result = summarize_shared_bootstrap([first, second], n_bootstrap=10, seed=0)
    assert result["status"] != "complete"
    assert result["support_diagnostics"]
    assert math.isnan(result["covariance"][0][1]) or result["covariance"][0][1] is None


def test_duplicate_estimands_are_rejected():
    row = _predictions()
    with pytest.raises(ValueError, match="unique"):
        summarize_shared_bootstrap([row, copy.deepcopy(row)], n_bootstrap=10)


def test_quintiles_weight_patients_not_unique_values():
    values = [0] * 90 + list(range(1, 11))
    assert _boundaries(values, 5) == [0.0]


def test_source_absence_does_not_change_target_support():
    snapshot = synthetic_snapshot()
    snapshot.pop("features")
    missing = snapshot["patients"][0]
    source = "demographic.sex_at_birth"
    snapshot["nodes"][source]["R"][missing] = "unknown"
    del snapshot["nodes"][source]["V"][missing]
    result = build_structure(snapshot, {"max_set_size": 1, "permutation_repeats": 2})
    target = snapshot["smoke_target"]
    candidates = [edge for edge in result["edges"]
                  if edge["target"] == target and str(edge["fold"]) == "all"]
    assert candidates
    assert all(set(edge["support_ids"]) == set(snapshot["patients"]) for edge in candidates)


def test_requested_survival_bin_count_includes_terminal_interval():
    grid = _time_grid(__import__("numpy").arange(1, 21), 4)
    assert len(grid) == 4 and math.isinf(grid[-1])


def test_prediction_rejects_overlapping_outer_test_folds():
    snapshot = synthetic_snapshot()
    snapshot["folds"][1] = copy.deepcopy(snapshot["folds"][0])
    with pytest.raises(ValueError, match="multiple outer test"):
        _normalise_snapshot(snapshot)
