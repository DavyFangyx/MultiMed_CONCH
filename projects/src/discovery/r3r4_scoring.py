"""Compute patient NLL/baseline artifacts from actual run inputs."""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np


def _valid_event(value: Any, pid: str) -> int:
    if value not in (0, 1, False, True):
        raise ValueError(f"event must be exactly 0/1 for {pid}")
    return int(value)


def compute_scoring_artifact(
    task: Mapping[str, Any],
    run_dir: str | Path,
    fold: int,
    *,
    n_bins: int = 4,
    prediction_path: str | Path | None = None,
    metrics_path: str | Path | None = None,
) -> dict[str, Any]:
    """Recompute scores from the actual pkl/metrics inputs."""
    from discovery.r3r4_summary import cox_breslow_nll
    from field_graph.prediction import _baseline_logits, discrete_survival_nll

    root = Path(run_dir)
    pred_path = Path(prediction_path) if prediction_path is not None else root / f"split_{int(fold)}_results.pkl"
    metrics_path = Path(metrics_path) if metrics_path is not None else root / f"fold{int(fold)}_metrics_input.pkl"
    if not pred_path.is_file() or not metrics_path.is_file():
        raise FileNotFoundError(f"scoring inputs missing for fold {fold}")
    with pred_path.open("rb") as handle:
        predictions = pickle.load(handle)
    with metrics_path.open("rb") as handle:
        metrics = pickle.load(handle)
    if not isinstance(predictions, dict) or not predictions:
        raise ValueError("prediction pkl is empty")
    patients = sorted(str(pid) for pid in predictions)
    edges = np.asarray(metrics.get("edges"), dtype=float)
    train_times = np.asarray(metrics.get("survival_train_time"), dtype=float)
    train_events_raw = list(metrics.get("survival_train_event"))
    if edges.ndim != 1 or edges.size < 2 or not np.all(np.isfinite(edges)):
        raise ValueError("training scoring grid is not a finite 1-D grid")
    if np.any(np.diff(edges) < 0):
        raise ValueError("training scoring grid is not nondecreasing")
    train_events = np.asarray([_valid_event(value, "train") for value in train_events_raw], dtype=bool)
    if not np.all(np.isfinite(train_times)) or train_times.size == 0:
        raise ValueError("training times are empty/non-finite")
    scope = metrics.get("censoring_reference_scope")
    if scope is not None and str(scope) != "train_only":
        raise ValueError(f"metrics baseline scope is not train_only: {scope}")
    fold_spec = next((item for item in task.get("identity", {}).get("folds", [])
                      if int(item.get("fold", -1)) == int(fold)), None)
    expected_train_n = len(fold_spec.get("train_ids") or []) if fold_spec else 0
    if expected_train_n and len(train_times) != expected_train_n:
        raise ValueError(f"training-side fold support {len(train_times)} != plan {expected_train_n}")
    reference_n = metrics.get("censoring_reference_n")
    if reference_n is not None and int(reference_n) != len(train_times):
        raise ValueError(f"censoring reference n {reference_n} != training support {len(train_times)}")
    test_times = np.asarray([float(predictions[pid]["time"]) for pid in patients], dtype=float)
    if not np.all(np.isfinite(test_times)) or np.any(test_times <= 0):
        raise ValueError("test times are empty/non-finite")
    # Do not silently clamp a test time beyond a finite training grid.
    if np.any(test_times > float(edges[-1])):
        return _artifact(task, fold, pred_path, metrics_path, patients, status="not_estimable",
                         reason="test time exceeds finite training scoring grid", edges=edges,
                         train_times=train_times, train_events=train_events, scores={})
    test_events = np.asarray([
        _valid_event(1 - float(predictions[pid]["censorship"]), pid) for pid in patients
    ], dtype=bool)
    kind = "cox" if task["model"] == "clinic_cox" else "discrete"
    scores: dict[str, dict[str, float | None]] = {}
    if kind == "discrete":
        logits = []
        for pid in patients:
            if predictions[pid].get("logits") is None:
                return _artifact(task, fold, pred_path, metrics_path, patients, status="not_estimable",
                                 reason="prediction logits missing", edges=edges,
                                 train_times=train_times, train_events=train_events, scores={})
            logits.append(np.asarray(predictions[pid]["logits"], dtype=float))
        logits = np.asarray(logits)
        baseline = np.tile(_baseline_logits(train_times, train_events, edges), (len(patients), 1))
        model_nll = discrete_survival_nll(logits, test_times, test_events, edges)
        base_nll = discrete_survival_nll(baseline, test_times, test_events, edges)
        for pid, value, base in zip(patients, model_nll, base_nll):
            if not np.isfinite(value) or not np.isfinite(base):
                return _artifact(task, fold, pred_path, metrics_path, patients, status="not_estimable",
                                 reason=f"non-finite NLL for {pid}", edges=edges,
                                 train_times=train_times, train_events=train_events, scores={})
            scores[pid] = {"nll": float(value), "baseline_nll": float(base)}
    else:
        raw = metrics.get("train_survival_risks")
        if not isinstance(raw, (tuple, list)) or len(raw) != 3:
            return _artifact(task, fold, pred_path, metrics_path, patients, status="not_estimable",
                             reason="training-side Cox risks are not the expected (times,events,risks) tuple",
                             edges=edges, train_times=train_times, train_events=train_events, scores={})
        train_r_times, train_r_events_raw, train_r_risks = raw
        train_r_times = np.asarray(train_r_times, dtype=float)
        train_r_events = np.asarray([_valid_event(value, "train_risk") for value in train_r_events_raw], dtype=bool)
        train_r_risks = np.asarray(train_r_risks, dtype=float)
        if not (len(train_r_times) == len(train_r_events) == len(train_r_risks) == len(train_times)):
            return _artifact(task, fold, pred_path, metrics_path, patients, status="not_estimable",
                             reason="training-side Cox risk tuple support differs from training fold",
                             edges=edges, train_times=train_times, train_events=train_events, scores={})
        if not np.any(train_r_events):
            return _artifact(task, fold, pred_path, metrics_path, patients, status="not_estimable",
                             reason="no training events for Cox baseline", edges=edges,
                             train_times=train_times, train_events=train_events, scores={})
        test_risk = np.asarray([float(predictions[pid]["risk"]) for pid in patients], dtype=float)
        model_nll = cox_breslow_nll(train_r_times, train_r_events, train_r_risks,
                                    test_times, test_events, test_risk, edges=edges)
        baseline_nll = cox_breslow_nll(train_r_times, train_r_events, np.zeros_like(train_r_risks),
                                       test_times, test_events, np.zeros_like(test_risk), edges=edges)
        for pid, value, base in zip(patients, model_nll, baseline_nll):
            if not np.isfinite(value) or not np.isfinite(base):
                return _artifact(task, fold, pred_path, metrics_path, patients, status="not_estimable",
                                 reason=f"non-finite Cox NLL for {pid}", edges=edges,
                                 train_times=train_times, train_events=train_events, scores={})
            scores[pid] = {"nll": float(value), "baseline_nll": float(base)}
    return _artifact(task, fold, pred_path, metrics_path, patients, status="complete", reason="",
                     edges=edges, train_times=train_times, train_events=train_events, scores=scores)


def _artifact(task: Mapping[str, Any], fold: int, pred_path: Path, metrics_path: Path,
              patients: Sequence[str], *, status: str, reason: str, edges: np.ndarray,
              train_times: np.ndarray, train_events: np.ndarray,
              scores: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "schema": "r3r4.scoring.v1",
        "fold": int(fold),
        "dataset": task["dataset"], "field": task["field"],
        "model": task["model"], "view": task["view"],
        "status": status, "reason": reason,
        "scoring_rule": "training-side frozen grid; NLL model/baseline; no partial loss",
        "edges": [float(value) for value in edges],
        "source_predictions_path": str(pred_path.resolve()),
        "metrics_input_path": str(metrics_path.resolve()),
        "patients": list(patients),
        "scores": dict(scores),
    }


def validate_scoring_artifact(task: Mapping[str, Any], receipt: Mapping[str, Any],
                              artifact: Mapping[str, Any], *, run_dir: str | Path | None = None) -> None:
    """Legacy audit helper; not used by the normal R3/R4 commands."""
    actual = compute_scoring_artifact(
        task, run_dir or receipt.get("run_dir"), int(receipt["fold"]),
        prediction_path=receipt.get("predictions_path"),
    )
    for key in ("schema", "fold", "dataset", "field", "model", "view",
                "scoring_rule", "status", "reason", "edges", "patients", "scores"):
        if artifact.get(key) != actual.get(key):
            raise ValueError(f"scoring artifact {key} differs from recomputed actual inputs")
    if artifact.get("source_predictions_path") and \
            Path(artifact["source_predictions_path"]).resolve() != Path(actual["source_predictions_path"]):
        raise ValueError("scoring artifact source predictions path differs from actual run")
    if artifact.get("metrics_input_path") and \
            Path(artifact["metrics_input_path"]).resolve() != Path(actual["metrics_input_path"]):
        raise ValueError("scoring artifact metrics path differs from actual run")


__all__ = ["compute_scoring_artifact", "validate_scoring_artifact"]
