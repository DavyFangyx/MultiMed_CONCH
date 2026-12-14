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


def _unique_ids(values: Sequence[Any], label: str) -> list[str]:
    ids = [str(value) for value in values]
    if len(set(ids)) != len(ids):
        raise ValueError(f"{label} patient IDs contain duplicates")
    return ids


def _finite_positive(values: Sequence[Any], label: str) -> np.ndarray:
    array = np.asarray(values, dtype=float)
    if not np.all(np.isfinite(array)) or np.any(array <= 0.0):
        raise ValueError(f"{label} must be finite and >0")
    return array


def compute_scoring_artifact(
    task: Mapping[str, Any],
    run_dir: str | Path,
    fold: int,
    *,
    n_bins: int = 4,
    prediction_path: str | Path | None = None,
    metrics_path: str | Path | None = None,
) -> dict[str, Any]:
    """Recompute scores from the actual pkl/metrics inputs.

    Legacy *censoring* reference (train+val+test) stays untouched for IPCW/
    IBS/AUC.  NLL uses a separate, explicit training-fold baseline: source
    float64 times/events and training-fold Cox risks when present.  The
    legacy reference is never used as the NLL baseline.
    """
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
    if edges.ndim != 1 or edges.size < 2 or not np.all(np.isfinite(edges)):
        raise ValueError("training scoring grid is not a finite 1-D grid")
    if np.any(np.diff(edges) < 0):
        raise ValueError("training scoring grid is not nondecreasing")

    protocol = str(metrics.get("metric_protocol") or "")
    scope = metrics.get("censoring_reference_scope")
    legacy_reference = protocol == "legacy_v0" or str(scope) == "legacy_train_val_test"

    reference_times = metrics.get("survival_train_time")
    reference_events_raw = metrics.get("survival_train_event")
    if reference_times is not None:
        reference_times = np.asarray(reference_times, dtype=float)
    if reference_events_raw is not None:
        reference_events = np.asarray(
            [_valid_event(value, "reference") for value in reference_events_raw], dtype=bool
        )
    else:
        reference_events = None
    if (reference_times is None) != (reference_events is None):
        raise ValueError("censoring reference time/event arrays are incomplete")
    if reference_times is not None and len(reference_times) != len(reference_events):
        raise ValueError("censoring reference time/event lengths differ")

    nll_ids_raw = metrics.get("nll_train_patient_ids")
    nll_times_raw = metrics.get("nll_train_time")
    nll_events_raw = metrics.get("nll_train_event")
    nll_risks_raw = metrics.get("nll_train_risk")
    use_explicit_nll_train = any(
        value is not None for value in (nll_ids_raw, nll_times_raw, nll_events_raw)
    )
    nll_train_ids: list[str] | None = None
    nll_train_risks: np.ndarray | None = None
    if use_explicit_nll_train:
        if nll_ids_raw is None or nll_times_raw is None or nll_events_raw is None:
            raise ValueError("NLL training baseline metadata is incomplete")
        nll_train_ids = _unique_ids(nll_ids_raw, "NLL training")
        train_times = _finite_positive(nll_times_raw, "NLL training times")
        train_events = np.asarray(
            [_valid_event(value, "NLL training") for value in nll_events_raw], dtype=bool
        )
        if not (len(nll_train_ids) == len(train_times) == len(train_events)):
            raise ValueError(
                "NLL training baseline metadata has unequal lengths: "
                f"ids={len(nll_train_ids)} time={len(train_times)} event={len(train_events)}"
            )
        if nll_risks_raw is not None:
            nll_train_risks = np.asarray(nll_risks_raw, dtype=float)
            if not np.all(np.isfinite(nll_train_risks)):
                raise ValueError("NLL training risks contain non-finite values")
            if len(nll_train_risks) != len(nll_train_ids):
                raise ValueError(
                    f"NLL training risks length {len(nll_train_risks)} != patients {len(nll_train_ids)}"
                )
    else:
        if legacy_reference:
            raise ValueError(
                "legacy metrics input lacks NLL training baseline metadata "
                "(nll_train_patient_ids/time/event)"
            )
        if scope is not None and str(scope) != "train_only":
            raise ValueError(f"metrics baseline scope is not train_only: {scope}")
        if reference_times is None or reference_events is None:
            raise ValueError("training-side NLL baseline metadata missing")
        train_times = _finite_positive(reference_times, "training-side reference times")
        train_events = reference_events

    reference_n = metrics.get("censoring_reference_n")
    if reference_n is not None:
        if reference_times is None:
            raise ValueError("censoring_reference_n present without reference times")
        if int(reference_n) != len(reference_times):
            raise ValueError(
                f"censoring reference n {reference_n} != reference support {len(reference_times)}"
            )
    fold_spec = next((item for item in task.get("identity", {}).get("folds", [])
                      if int(item.get("fold", -1)) == int(fold)), None)
    expected_train_n = len(fold_spec.get("train_ids") or []) if fold_spec else 0
    if expected_train_n and len(train_times) != expected_train_n:
        raise ValueError(f"NLL training support {len(train_times)} != plan {expected_train_n}")
    if fold_spec is not None and nll_train_ids is not None:
        # Split files may carry slide IDs while metrics inputs carry case IDs;
        # compare the first 12 characters (the TCGA case identifier).
        expected_ids = [str(pid)[:12] for pid in fold_spec.get("train_ids") or []]
        actual_ids = [pid[:12] for pid in nll_train_ids]
        if expected_ids and set(expected_ids) != set(actual_ids):
            raise ValueError("NLL training patients differ from plan train_ids")

    source_ids_raw = metrics.get("source_patient_ids")
    source_times_raw = metrics.get("source_event_times")
    source_censors_raw = metrics.get("source_censorships")
    source_fields = (source_ids_raw, source_times_raw, source_censors_raw)
    if any(value is not None for value in source_fields) and not all(
            value is not None for value in source_fields):
        raise ValueError("source test-label metadata is incomplete")
    if all(value is not None for value in source_fields):
        source_ids = _unique_ids(source_ids_raw, "source test")
        source_times = _finite_positive(source_times_raw, "source test times")
        source_censorships = np.asarray(source_censors_raw, dtype=float)
        if not (len(source_ids) == len(source_times) == len(source_censorships)):
            raise ValueError("source test-label metadata has unequal lengths")
        if not np.all(np.isfinite(source_censorships)) or not np.isin(
                source_censorships, (0.0, 1.0)).all():
            raise ValueError("source test censorship must be exactly 0/1")
        source_events = (1.0 - source_censorships).astype(bool)
        if set(source_ids) != set(patients):
            missing = sorted(set(patients) - set(source_ids))
            extra = sorted(set(source_ids) - set(patients))
            raise ValueError(
                f"source test patients differ from predictions: missing={missing[:10]} extra={extra[:10]}"
            )
        source_index = {pid: index for index, pid in enumerate(source_ids)}
        order = [source_index[pid] for pid in patients]
        test_times = np.asarray(source_times, dtype=float)[order]
        test_events = source_events[order]
        prediction_events = np.asarray([
            _valid_event(1.0 - float(predictions[pid]["censorship"]), pid)
            for pid in patients
        ], dtype=bool)
        if not np.array_equal(test_events, prediction_events):
            raise ValueError("source test event labels differ from prediction pkl")
        prediction_times = np.asarray(
            [float(predictions[pid]["time"]) for pid in patients], dtype=float
        )
        source_projection = np.asarray(test_times, dtype=np.float32).astype(float)
        if not np.array_equal(prediction_times, source_projection):
            raise ValueError(
                "source float64 times are not the exact float32 projection of prediction pkl times"
            )
        test_time_source = "source_float64"
    else:
        if legacy_reference:
            raise ValueError(
                "legacy metrics input lacks source_event_times/source_censorships; "
                "refusing to use float32 prediction time"
            )
        test_times = np.asarray([float(predictions[pid]["time"]) for pid in patients], dtype=float)
        test_events = np.asarray([
            _valid_event(1.0 - float(predictions[pid]["censorship"]), pid)
            for pid in patients
        ], dtype=bool)
        test_time_source = "prediction_pkl"
    if not np.all(np.isfinite(test_times)) or np.any(test_times <= 0.0):
        raise ValueError("test times are empty/non-finite")
    # Do not silently clamp a test time beyond a finite training grid.  With
    # source float64 times, the old float32 boundary (3e-6) no longer trips.
    if np.any(test_times > float(edges[-1])):
        return _artifact(task, fold, pred_path, metrics_path, patients, status="not_estimable",
                         reason="test time exceeds finite training scoring grid", edges=edges,
                         train_times=train_times, train_events=train_events, scores={})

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
        if use_explicit_nll_train:
            if nll_risks_raw is None:
                return _artifact(task, fold, pred_path, metrics_path, patients,
                                 status="not_estimable",
                                 reason="NLL training Cox risks metadata missing",
                                 edges=edges, train_times=train_times,
                                 train_events=train_events, scores={})
            raw = (train_times, train_events, nll_risks_raw)
        else:
            raw = metrics.get("train_survival_risks")
        if not isinstance(raw, (tuple, list)) or len(raw) != 3:
            return _artifact(task, fold, pred_path, metrics_path, patients, status="not_estimable",
                             reason="training-side Cox risks are not the expected (times,events,risks) tuple",
                             edges=edges, train_times=train_times, train_events=train_events, scores={})
        raw_times, raw_events_raw, raw_risks = raw
        train_r_times = np.asarray(raw_times, dtype=float)
        train_r_events = np.asarray(
            [_valid_event(value, "train_risk") for value in raw_events_raw], dtype=bool
        )
        train_r_risks = np.asarray(raw_risks, dtype=float)
        if len(train_r_times) != len(train_r_events) or len(train_r_risks) != len(train_r_times):
            return _artifact(task, fold, pred_path, metrics_path, patients, status="not_estimable",
                             reason="training-side Cox risk tuple has unequal lengths",
                             edges=edges, train_times=train_times, train_events=train_events, scores={})
        if use_explicit_nll_train:
            if not (np.array_equal(train_r_times, train_times)
                    and np.array_equal(train_r_events, train_events)):
                raise ValueError("NLL training Cox risks do not align with NLL training labels")
        elif len(train_r_times) != len(train_times):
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
    artifact = _artifact(task, fold, pred_path, metrics_path, patients, status="complete", reason="",
                         edges=edges, train_times=train_times, train_events=train_events,
                         scores=scores)
    artifact["nll_train_source"] = (
        "nll_train_metadata" if use_explicit_nll_train else "reference_train_only"
    )
    artifact["nll_train_n"] = int(len(train_times))
    artifact["test_time_source"] = test_time_source
    artifact["censoring_reference_scope"] = None if scope is None else str(scope)
    artifact["censoring_reference_n"] = None if reference_n is None else int(reference_n)
    return artifact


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
        "scoring_rule": "frozen evaluation grid; NLL model/baseline; no partial loss",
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
