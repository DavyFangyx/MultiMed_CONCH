from __future__ import annotations

import json
import pickle
from pathlib import Path

import numpy as np
import pytest

from discovery.r3r4_scoring import compute_scoring_artifact
from discovery.r3r4_summary import cox_breslow_nll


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


def _legacy_inputs(tmp_path: Path, *, source: bool = True) -> tuple[Path, Path]:
    source_p1 = 210.80814717477003
    edge_last = 210.80814817477003
    predictions = {
        # The pkl carries the exact float32 projection of the source float64
        # time; that projection is above the float64 last edge, while the
        # source time itself is inside.  NLL must use the source value.
        "p1": {"time": float(np.float32(source_p1)), "censorship": 0.0,
               "risk": 0.1, "logits": [0.1, 0.2, 0.3]},
        "p2": {"time": 2.5, "censorship": 1.0, "risk": -0.1,
               "logits": [-0.1, 0.0, 0.1]},
    }
    prediction_path = tmp_path / "split_0_results.pkl"
    prediction_path.write_bytes(pickle.dumps(predictions))
    metrics = {
        "edges": [1.0, 2.0, edge_last],
        "survival_train_time": [1.0, 2.0, 3.0, 4.0],
        "survival_train_event": [1, 0, 1, 0],
        "censoring_reference_scope": "legacy_train_val_test",
        "censoring_reference_n": 4,
        "metric_protocol": "legacy_v0",
        "nll_train_patient_ids": ["t1", "t2", "t3"],
        "nll_train_time": [1.0, 2.0, 3.0],
        "nll_train_event": [1, 0, 1],
        "nll_train_risk": [0.1, -0.2, 0.3],
    }
    if source:
        metrics.update({
            "source_patient_ids": ["p1", "p2"],
            "source_event_times": [source_p1, 2.5],
            "source_censorships": [0.0, 1.0],
        })
    metrics_path = tmp_path / "fold0_metrics_input.pkl"
    metrics_path.write_bytes(pickle.dumps(metrics))
    return prediction_path, metrics_path


def test_legacy_scoring_uses_separate_train_baseline_and_source_time(tmp_path: Path) -> None:
    from field_graph.prediction import _baseline_logits, discrete_survival_nll

    prediction_path, _ = _legacy_inputs(tmp_path)
    task = {"dataset": "S", "field": "f", "model": "mlp", "view": "r_only"}
    artifact = compute_scoring_artifact(task, tmp_path, 0, prediction_path=prediction_path)
    assert artifact["status"] == "complete"
    assert artifact["nll_train_source"] == "nll_train_metadata"
    assert artifact["nll_train_n"] == 3
    assert artifact["test_time_source"] == "source_float64"
    assert sorted(artifact["scores"]) == ["p1", "p2"]
    # The pkl float32 time is beyond the finite edge, but the source float64
    # time is inside it; scoring must use the source time.
    assert max(1.5, 2.5) <= artifact["edges"][-1]
    edges = np.asarray(artifact["edges"], dtype=float)
    source_times = np.asarray([210.80814717477003, 2.5])
    baseline_logits = _baseline_logits(
        np.asarray([1.0, 2.0, 3.0]), np.asarray([1, 0, 1], dtype=bool), edges
    )
    expected_baseline = discrete_survival_nll(
        np.tile(baseline_logits, (2, 1)),
        source_times, np.asarray([True, False]), edges,
    )
    actual_baseline = [artifact["scores"][pid]["baseline_nll"] for pid in ("p1", "p2")]
    assert np.allclose(actual_baseline, expected_baseline, rtol=1e-15, atol=1e-15)
    # The legacy reference cohort (4 rows) would give a different baseline.
    reference_logits = _baseline_logits(
        np.asarray([1.0, 2.0, 3.0, 4.0]), np.asarray([1, 0, 1, 0], dtype=bool), edges
    )
    reference_baseline = discrete_survival_nll(
        np.tile(reference_logits, (2, 1)),
        source_times, np.asarray([True, False]), edges,
    )
    assert not np.allclose(actual_baseline, reference_baseline, rtol=0, atol=1e-15)


def test_legacy_scoring_true_source_beyond_edge_is_not_estimable(tmp_path: Path) -> None:
    prediction_path, metrics_path = _legacy_inputs(tmp_path)
    metrics = pickle.loads(metrics_path.read_bytes())
    metrics["source_event_times"] = [4.0, 2.5]
    metrics["edges"] = [1.0, 2.0, 3.0]
    metrics_path.write_bytes(pickle.dumps(metrics))
    predictions = pickle.loads(prediction_path.read_bytes())
    predictions["p1"]["time"] = float(np.float32(4.0))
    prediction_path.write_bytes(pickle.dumps(predictions))
    task = {"dataset": "S", "field": "f", "model": "mlp", "view": "r_only"}
    artifact = compute_scoring_artifact(task, tmp_path, 0, prediction_path=prediction_path)
    assert artifact["status"] == "not_estimable"
    assert "exceeds finite training scoring grid" in artifact["reason"]


def test_legacy_scoring_requires_source_time_arrays(tmp_path: Path) -> None:
    prediction_path, _ = _legacy_inputs(tmp_path, source=False)
    task = {"dataset": "S", "field": "f", "model": "mlp", "view": "r_only"}
    with pytest.raises(ValueError, match="lacks source_event_times"):
        compute_scoring_artifact(task, tmp_path, 0, prediction_path=prediction_path)


def test_legacy_scoring_rejects_source_event_mismatch(tmp_path: Path) -> None:
    prediction_path, metrics_path = _legacy_inputs(tmp_path)
    metrics = pickle.loads(metrics_path.read_bytes())
    metrics["source_censorships"] = [1.0, 1.0]
    metrics_path.write_bytes(pickle.dumps(metrics))
    task = {"dataset": "S", "field": "f", "model": "mlp", "view": "r_only"}
    with pytest.raises(ValueError, match="event labels differ"):
        compute_scoring_artifact(task, tmp_path, 0, prediction_path=prediction_path)


def test_legacy_scoring_rejects_missing_source_patient(tmp_path: Path) -> None:
    prediction_path, metrics_path = _legacy_inputs(tmp_path)
    metrics = pickle.loads(metrics_path.read_bytes())
    metrics["source_patient_ids"] = ["p1"]
    metrics["source_event_times"] = [1.5]
    metrics["source_censorships"] = [0.0]
    metrics_path.write_bytes(pickle.dumps(metrics))
    task = {"dataset": "S", "field": "f", "model": "mlp", "view": "r_only"}
    with pytest.raises(ValueError, match="source test patients differ"):
        compute_scoring_artifact(task, tmp_path, 0, prediction_path=prediction_path)


def test_legacy_scoring_rejects_missing_nll_train_metadata(tmp_path: Path) -> None:
    prediction_path, metrics_path = _legacy_inputs(tmp_path)
    metrics = pickle.loads(metrics_path.read_bytes())
    for key in ("nll_train_patient_ids", "nll_train_time", "nll_train_event", "nll_train_risk"):
        metrics.pop(key, None)
    metrics_path.write_bytes(pickle.dumps(metrics))
    task = {"dataset": "S", "field": "f", "model": "mlp", "view": "r_only"}
    with pytest.raises(ValueError, match="lacks NLL training baseline"):
        compute_scoring_artifact(task, tmp_path, 0, prediction_path=prediction_path)


def test_legacy_scoring_rejects_duplicate_source_ids(tmp_path: Path) -> None:
    prediction_path, metrics_path = _legacy_inputs(tmp_path)
    metrics = pickle.loads(metrics_path.read_bytes())
    metrics["source_patient_ids"] = ["p1", "p1"]
    metrics_path.write_bytes(pickle.dumps(metrics))
    task = {"dataset": "S", "field": "f", "model": "mlp", "view": "r_only"}
    with pytest.raises(ValueError, match="duplicates"):
        compute_scoring_artifact(task, tmp_path, 0, prediction_path=prediction_path)


def test_legacy_cox_scoring_uses_nll_train_risks(tmp_path: Path) -> None:
    prediction_path, metrics_path = _legacy_inputs(tmp_path)
    metrics = pickle.loads(metrics_path.read_bytes())
    metrics["nll_train_patient_ids"] = ["t1", "t2", "t3"]
    metrics["nll_train_time"] = [1.0, 2.0, 3.0]
    metrics["nll_train_event"] = [1, 0, 1]
    metrics["nll_train_risk"] = [0.1, -0.2, 0.3]
    metrics_path.write_bytes(pickle.dumps(metrics))
    task = {"dataset": "S", "field": "f", "model": "clinic_cox", "view": "r_only"}
    artifact = compute_scoring_artifact(task, tmp_path, 0, prediction_path=prediction_path)
    assert artifact["status"] == "complete"
    assert artifact["nll_train_n"] == 3
    assert all(row["nll"] is not None and row["baseline_nll"] is not None
               for row in artifact["scores"].values())


def _naive_cox_nll(train_times, train_events, train_risk,
                   test_times, test_events, test_risk, edges):
    t_train = np.asarray(train_times, float)
    e_train = np.asarray(train_events, bool)
    r_train = np.asarray(train_risk, float)
    t_test = np.asarray(test_times, float)
    e_test = np.asarray(test_events, bool)
    r_test = np.asarray(test_risk, float)
    edge_array = np.asarray(edges, float)
    event_times = np.unique(t_train[e_train])
    steps = []
    for time in event_times:
        at_risk = t_train >= time
        steps.append(float(np.sum((t_train == time) & e_train))
                     / float(np.sum(np.exp(r_train[at_risk]))))
    cumulative = np.cumsum(steps)
    h0 = []
    for edge in edge_array[:-1]:
        eligible = event_times < edge
        h0.append(float(cumulative[np.where(eligible)[0][-1]]) if np.any(eligible) else 0.0)
    h0 = np.asarray(h0 + [float(cumulative[-1])], float)
    bins = np.minimum(np.searchsorted(edge_array, t_test, side="right"), len(edge_array) - 1)
    out = []
    for event, risk, bin_index in zip(e_test, r_test, bins):
        prev_h0 = h0[bin_index - 1] if bin_index > 0 else 0.0
        cur_h0 = h0[bin_index]
        s_prev = float(np.exp(-prev_h0 * np.exp(risk)))
        s_cur = float(np.exp(-cur_h0 * np.exp(risk)))
        mass = s_prev - s_cur
        out.append(-np.log(mass) if event and mass > 0 else
                   -np.log(s_cur) if not event and s_cur > 0 else np.nan)
    return out


def test_cox_log_space_matches_normal_domain_in_normal_range() -> None:
    train_t = [1.0, 2.0, 3.0, 4.0]
    train_e = [1, 0, 1, 1]
    train_r = [0.1, 0.2, 0.3, 0.4]
    test_t = [2.0, 3.0, 4.0]
    test_e = [0, 1, 1]
    test_r = [0.2, 0.3, 0.4]
    edges = [1.0, 2.0, 3.0, np.inf]
    stable = cox_breslow_nll(train_t, train_e, train_r, test_t, test_e, test_r, edges=edges)
    naive = _naive_cox_nll(train_t, train_e, train_r, test_t, test_e, test_r, edges)
    assert np.allclose(stable, naive, rtol=1e-12, atol=1e-12)


def test_cox_log_space_keeps_true_zero_mass_unestimable() -> None:
    # No event step in the last bin => an event there has exactly zero mass.
    train_t = [1.0, 2.0, 3.0, 4.0]
    train_e = [1, 0, 1, 0]
    train_r = [0.1, 0.2, 0.3, 0.4]
    test_t = [4.0]
    test_e = [1]
    test_risk = [0.2]
    edges = [1.0, 2.0, 3.0, 4.0, np.inf]
    out = cox_breslow_nll(train_t, train_e, train_r, test_t, test_e, test_risk, edges=edges)
    assert np.isnan(out[0])


def test_cox_log_space_tiny_event_mass_at_risk_minus_40() -> None:
    out = cox_breslow_nll(
        [1.0, 3.0], [1, 1], [0.0, 0.0],
        [2.0], [1], [-40.0], edges=[2.0, 4.0],
    )
    assert np.isclose(out[0], 40.0, rtol=0.0, atol=1e-12)


def test_cox_log_space_tiny_event_mass_at_risk_minus_1000() -> None:
    out = cox_breslow_nll(
        [1.0, 3.0], [1, 1], [0.0, 0.0],
        [2.0], [1], [-1000.0], edges=[2.0, 4.0],
    )
    assert np.isclose(out[0], 1000.0, rtol=0.0, atol=1e-12)


def test_cox_log_space_common_risk_shift_invariance() -> None:
    base = cox_breslow_nll(
        [1.0, 3.0], [1, 1], [0.0, 0.0],
        [2.0], [1], [0.0], edges=[2.0, 4.0],
    )[0]
    plus = cox_breslow_nll(
        [1.0, 3.0], [1, 1], [1000.0, 1000.0],
        [2.0], [1], [1000.0], edges=[2.0, 4.0],
    )[0]
    minus = cox_breslow_nll(
        [1.0, 3.0], [1, 1], [-1000.0, -1000.0],
        [2.0], [1], [-1000.0], edges=[2.0, 4.0],
    )[0]
    assert np.isclose(base, 0.9586751453870819, rtol=0.0, atol=1e-14)
    assert np.isclose(plus, base, rtol=0.0, atol=1e-12)
    assert np.isclose(minus, base, rtol=0.0, atol=1e-12)


def test_cox_log_space_shifted_censored_survival() -> None:
    out = cox_breslow_nll(
        [1.0, 3.0], [1, 1], [0.0, 0.0],
        [2.0], [0], [-40.0], edges=[2.0, 4.0],
    )
    assert np.isfinite(out[0])
    assert np.isclose(out[0], 1.5 * np.exp(-40.0), rtol=1e-12, atol=0.0)


def test_cox_log_space_large_risk_is_not_clipped() -> None:
    train_t = [1.0, 2.0, 3.0]
    train_e = [1, 0, 1]
    train_r = [0.1, -0.2, 0.3]
    test_t = [1.0, 3.0]
    test_e = [1, 1]
    test_risk = [1000.0, -1000.0]
    edges = [1.0, 2.0, 3.0, np.inf]
    out = cox_breslow_nll(train_t, train_e, train_r, test_t, test_e, test_risk, edges=edges)
    # The first event is in the first bin (no prior hazard), so +1000 gives
    # ~zero NLL; -1000 has a representable log mass and must not be clipped.
    assert np.isclose(out[0], 0.0, rtol=0.0, atol=1e-15)
    assert np.isfinite(out[1])
    assert np.isclose(out[1], 1000.3, rtol=0.0, atol=1e-9)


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
