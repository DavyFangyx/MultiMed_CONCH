import math
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from field_graph.summary import _concordance, rma_mv, summarize_predictions, summarize_shared_bootstrap


def _row(row_id, field, *, cancer="C1", score="v", estimand="delta_v"):
    patients = []
    for i, (time, event) in enumerate(((1.0, 1), (2.0, 0), (3.0, 1), (4.0, 0))):
        patients.append({
            "patient_id": f"p{i}", "fold": str(i % 2), "time": time, "event": event,
            "risk_baseline": 0.1 + i * 0.01, "risk_true": 0.8 + i * 0.01,
            "risk_surrogates": [0.4 + i * 0.01, 0.6 + i * 0.01],
            "nll_null": 1.0, "nll_baseline": 0.8, "nll_true": 0.5,
            "nll_surrogates": [0.7, 0.6],
        })
    return {"row_id": row_id, "cancer": cancer, "field": field,
            "node_kind": "R", "condition_set": "M", "score": score,
            "estimand": estimand, "patients": patients}


def test_shared_bootstrap_decomposition_and_covariance_row_order():
    result = summarize_shared_bootstrap([_row("r1", "f1"), _row("r2", "f2")], n_bootstrap=32, seed=0)
    assert result["status"] == "complete"
    assert result["row_order"][0]["row_id"] == "r1"
    assert result["verification"]["delta_v_equals_g_plus_u"]
    assert math.isclose(result["rows"][0]["estimate"], 0.3)
    assert len(result["bootstrap_values"][0]) == 32
    # Both rows use the same cancer-level resampling stream, so a deterministic
    # pair has a finite paired covariance (zero is allowed, but not NaN).
    assert math.isfinite(result["covariance"][0][1])


def test_degenerate_bootstrap_is_retained_and_not_given_a_ci():
    row = _row("r1", "f1", score="cindex", estimand="delta_v")
    for patient in row["patients"]:
        patient["event"] = 0
    result = summarize_shared_bootstrap([row], n_bootstrap=8, seed=3)
    assert result["status"] == "partial"
    assert result["rows"][0]["n_degenerate_bootstrap"] == 8
    assert math.isnan(result["rows"][0]["ci"][0])
    assert math.isnan(result["covariance"][0][0])
    assert result["verification"]["degenerate_resamples_retained"]


def test_prediction_adapter_and_r_environment_blocked_without_fallback_model():
    row = _row("r1", "f1")
    result = summarize_predictions({"rows": [row]}, n_bootstrap=4)
    assert result["input_row_count"] == 1
    meta = rma_mv(result["rows"], result["covariance"])
    assert meta["status"] in {"blocked", "partial"}
    assert "reason" in meta or "zero_variance_rows" in meta


def test_concordance_same_time_event_censor_and_risk_tolerance():
    assert math.isclose(_concordance([1, 1, 2], [1, 0, 1], [1, 2, 0]), 0.5)
    assert math.isclose(_concordance([1, 1, 2], [1, 0, 1], [1, 1 + 5e-9, 0]), 0.75)
    assert math.isnan(_concordance([1, 2], [1, 0], [1, float("nan")]))


def test_migration_v_uses_separate_fold_maps_and_null_denominators():
    patients = []
    for i, (time, event) in enumerate(((1.0, 1), (2.0, 0), (3.0, 1), (4.0, 0))):
        patients.append({
            "patient_id": f"p{i}", "fold_regular": str(i // 2), "fold_grouped": str(i // 2),
            "time": time, "event": event, "risk_regular": float(i), "risk_grouped": float(i + 1),
            "nll_regular": 0.5, "nll_grouped": 0.8,
            "nll_null_regular": 1.0, "nll_null_grouped": 2.0,
        })
    row = {"row_id": "migration-v", "cancer": "C1", "field": "f1", "node_kind": "R",
           "condition_set": "M", "score": "v", "estimand": "migration", "migration_score": "v",
           "patients": patients}
    result = summarize_shared_bootstrap([row], n_bootstrap=8)
    assert result["status"] == "complete"
    assert math.isclose(result["rows"][0]["estimate"], -0.1)


def test_rma_validates_covariance_before_r_environment_probe():
    rows = [{"row_id": "a", "dataset": "C1", "field": "f", "estimate": 0.1,
             "score": "C", "estimand": "G"},
            {"row_id": "b", "dataset": "C1", "field": "g", "estimate": 0.2,
             "score": "C", "estimand": "G"}]
    result = rma_mv(rows, [[1.0, 2.0], [0.0, 1.0]])
    assert result["status"] == "blocked"
    assert "symmetric" in result["reason"]
