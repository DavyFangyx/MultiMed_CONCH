from __future__ import annotations

import json
import pickle
from pathlib import Path

from discovery.r3r4_scoring import compute_scoring_artifact


def _discrete_inputs(tmp_path: Path) -> tuple[Path, Path]:
    predictions = {
        "p1": {"time": 1.5, "censorship": 0.0, "risk": 0.1, "logits": [0.1, 0.2, 0.3]},
        "p2": {"time": 2.5, "censorship": 1.0, "risk": -0.1, "logits": [-0.1, 0.0, 0.1]},
    }
    prediction_path = tmp_path / "split_0_results.pkl"
    prediction_path.write_bytes(pickle.dumps(predictions))
    metrics = {
        "edges": [1.0, 2.0, 3.0],
        "survival_train_time": [1.0, 2.0, 3.0, 4.0],
        "survival_train_event": [1, 0, 1, 0],
        "censoring_reference_scope": "train_only",
        "censoring_reference_n": 4,
    }
    metrics_path = tmp_path / "fold0_metrics_input.pkl"
    metrics_path.write_bytes(pickle.dumps(metrics))
    return prediction_path, metrics_path


def test_scoring_artifact_uses_actual_inputs_without_identity(tmp_path: Path) -> None:
    prediction_path, _ = _discrete_inputs(tmp_path)
    task = {"dataset": "S", "field": "f", "model": "mlp", "view": "r_only"}
    artifact = compute_scoring_artifact(task, tmp_path, 0, prediction_path=prediction_path)
    assert artifact["status"] == "complete"
    assert sorted(artifact["scores"]) == ["p1", "p2"]
    assert all(row["nll"] is not None and row["baseline_nll"] is not None
               for row in artifact["scores"].values())
    assert not any("sha" in key.lower() or key == "task_id" for key in artifact)


def test_scoring_artifact_rejects_invalid_event(tmp_path: Path) -> None:
    predictions = {"p1": {"time": 1.5, "censorship": 2.0, "risk": 0.1, "logits": [0.0, 0.0, 0.0]}}
    prediction_path = tmp_path / "split_0_results.pkl"
    prediction_path.write_bytes(pickle.dumps(predictions))
    metrics = {
        "edges": [1.0, 2.0, 3.0],
        "survival_train_time": [1.0, 2.0],
        "survival_train_event": [1, 0],
        "censoring_reference_scope": "train_only",
    }
    (tmp_path / "fold0_metrics_input.pkl").write_bytes(pickle.dumps(metrics))
    task = {"dataset": "S", "field": "f", "model": "mlp", "view": "r_only"}
    try:
        compute_scoring_artifact(task, tmp_path, 0, prediction_path=prediction_path)
    except ValueError as exc:
        assert "0/1" in str(exc)
    else:
        raise AssertionError("non-binary censorship must fail")


def test_cox_scoring_reports_not_estimable_on_support_mismatch(tmp_path: Path) -> None:
    predictions = {
        "p1": {"time": 1.5, "censorship": 0.0, "risk": 0.1, "logits": [0.0, 0.0, 0.0]},
        "p2": {"time": 2.5, "censorship": 1.0, "risk": -0.1, "logits": [0.0, 0.0, 0.0]},
    }
    prediction_path = tmp_path / "split_0_results.pkl"
    prediction_path.write_bytes(pickle.dumps(predictions))
    metrics = {
        "edges": [1.0, 2.0, 3.0],
        "survival_train_time": [1.0, 2.0, 3.0, 4.0],
        "survival_train_event": [1, 0, 1, 0],
        "censoring_reference_scope": "train_only",
        "censoring_reference_n": 4,
        "train_survival_risks": ([1.0], [1], [0.1]),
    }
    (tmp_path / "fold0_metrics_input.pkl").write_bytes(pickle.dumps(metrics))
    task = {"dataset": "S", "field": "f", "model": "clinic_cox", "view": "r_only"}
    artifact = compute_scoring_artifact(task, tmp_path, 0, prediction_path=prediction_path)
    assert artifact["status"] == "not_estimable"
    assert "support differs" in artifact["reason"]
    assert artifact["scores"] == {}
