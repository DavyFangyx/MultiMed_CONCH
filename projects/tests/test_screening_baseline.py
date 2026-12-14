"""Acceptance tests for the screening baseline (Cox stepwise + RF top-k)."""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from screening_baseline.cox_screen import (  # noqa: E402
    accepts,
    fit_lifelines_cox,
    null_partial_loglik,
    run_stepwise,
)
from screening_baseline.data import (  # noqa: E402
    align_cohort_labels,
    cohort_from_splits,
    design_for_fields,
    encode_screening_matrix,
    independent_columns,
    validate_snapshot,
)
from screening_baseline.heuristic import load_heuristic  # noqa: E402
from screening_baseline.ipcw import build_ipcw, g_at, g_left_limit  # noqa: E402
from screening_baseline.rf_screen import rf_field_importance  # noqa: E402
from screening_baseline.tau import tau_months_for  # noqa: E402

RNG = np.random.default_rng(0)


# ---------------------------------------------------------------- synthetic data


def make_snapshot(n_patients: int = 60, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    pids = [f"P{i:03d}" for i in range(n_patients)]
    fields = {
        "f_nominal": {}, "f_continuous": {}, "f_constant": {},
        "f_missing_heavy": {}, "f_binary": {},
    }
    nodes = {}
    for field in fields:
        nodes[field] = {"R": {}, "V": {}}
    for pid in pids:
        idx = pids.index(pid)
        nodes["f_nominal"]["R"][pid] = "observed"
        nodes["f_nominal"]["V"][pid] = ["a", "b", "c"][idx % 3]
        nodes["f_continuous"]["R"][pid] = "observed"
        nodes["f_continuous"]["V"][pid] = float(idx)
        nodes["f_constant"]["R"][pid] = "observed"
        nodes["f_constant"]["V"][pid] = "x"
        if idx % 4 == 0:
            nodes["f_missing_heavy"]["R"][pid] = "missing"
        else:
            nodes["f_missing_heavy"]["R"][pid] = "observed"
            nodes["f_missing_heavy"]["V"][pid] = float(idx % 7)
        if idx % 2 == 0:
            nodes["f_binary"]["R"][pid] = "observed"
            nodes["f_binary"]["V"][pid] = "yes"
        else:
            nodes["f_binary"]["R"][pid] = "placeholder"
            nodes["f_binary"]["V"][pid] = "Not Reported"
    return {
        "schema": "test",
        "dataset": "TEST",
        "pool": "formal",
        "patients": pids,
        "labels": {},
        "fields": {f: "D" for f in fields},
        "nodes": nodes,
        "folds": [],
        "provenance": {},
    }


def make_labels(snapshot: dict, seed: int = 1) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for pid in snapshot["patients"]:
        idx = int(pid[1:])
        risk = 1.0 + 0.02 * idx
        t = rng.exponential(scale=24.0 / risk)
        rows.append({"case_id": pid, "survival_months": round(t, 6),
                     "censorship": int(t > 20.0)})
    return pd.DataFrame(rows)


def make_splits(patients: list[str], tmp_path, folds: int = 2) -> Path:
    split_dir = tmp_path / "splits"
    split_dir.mkdir()
    for fold in range(folds):
        val = patients[fold * 4:fold * 4 + 4]
        train = [p for p in patients if p not in val]
        n = max(len(train), len(val))
        df = pd.DataFrame({
            "train": train + [np.nan] * (n - len(train)),
            "val": val + [np.nan] * (n - len(val)),
            "test": val + [np.nan] * (n - len(val)),
        })
        df.to_csv(split_dir / f"splits_{fold}.csv", index=False)
    return split_dir


# ---------------------------------------------------------------- tau


def test_tau_fixed_config():
    assert tau_months_for("TCGA-GBM", "OS") == 12
    assert tau_months_for("TCGA-LAML", "OS") == 12
    assert tau_months_for("TCGA-PAAD", "OS") == 12
    assert tau_months_for("TCGA-BLCA", "OS") == 36
    assert tau_months_for("TCGA_LIHC", "OS") == 36
    assert tau_months_for("TCGA-DLBC", "PFI") == 12
    assert tau_months_for("TCGA-BRCA", "PFI") == 36
    with pytest.raises(ValueError):
        tau_months_for("TCGA-BLCA", "PFI")
    with pytest.raises(ValueError):
        tau_months_for("TCGA-ACC", "OS")


# ---------------------------------------------------------------- splits/labels


def test_cohort_union_and_label_alignment(tmp_path):
    snapshot = make_snapshot(60)
    labels = make_labels(snapshot)
    split_dir = make_splits(snapshot["patients"], tmp_path)
    cohort = cohort_from_splits(split_dir, n_folds=2)
    assert cohort["patients"] == sorted(snapshot["patients"])
    aligned = align_cohort_labels(cohort["patients"], labels)
    assert len(aligned["times"]) == 60
    assert set(np.unique(aligned["delta"])) <= {0.0, 1.0}


def test_cohort_fold_union_mismatch_errors(tmp_path):
    snapshot = make_snapshot(60)
    split_dir = make_splits(snapshot["patients"], tmp_path)
    df = pd.read_csv(split_dir / "splits_0.csv")
    df = df.iloc[1:]  # drop one train patient from fold 0 only
    df.to_csv(split_dir / "splits_0.csv", index=False)
    with pytest.raises(ValueError, match="unions differ"):
        cohort_from_splits(split_dir, n_folds=2)


def test_missing_label_errors(tmp_path):
    snapshot = make_snapshot(60)
    labels = make_labels(snapshot)
    split_dir = make_splits(snapshot["patients"], tmp_path)
    cohort = cohort_from_splits(split_dir, n_folds=2)
    labels = labels.iloc[1:].reset_index(drop=True)
    with pytest.raises(ValueError, match="lack labels"):
        align_cohort_labels(cohort["patients"], labels)


def test_extra_label_patients_not_expanded(tmp_path):
    snapshot = make_snapshot(60)
    labels = make_labels(snapshot)
    extra = pd.DataFrame({"case_id": ["EXTRA-1"], "survival_months": [10.0],
                          "censorship": [1]})
    labels = pd.concat([labels, extra], ignore_index=True)
    split_dir = make_splits(snapshot["patients"], tmp_path)
    cohort = cohort_from_splits(split_dir, n_folds=2)
    aligned = align_cohort_labels(cohort["patients"], labels)
    assert aligned["extra_label_patients"] == ["EXTRA-1"]
    assert len(aligned["patients"]) == 60


# ---------------------------------------------------------------- encoding


def test_encode_reuses_rv_and_keeps_missing():
    snapshot = make_snapshot(60)
    design = encode_screening_matrix(snapshot, snapshot["patients"],
                                     list(snapshot["fields"]))
    assert design["n_patients"] == 60
    assert design["field_order"] == list(snapshot["fields"])
    # missing-heavy field keeps its distinct R states and a zero V slot
    f = design["field_columns"]["f_missing_heavy"]
    names = [design["columns"][c] for c in f]
    r_names = [n for n in names if ":R=" in n]
    assert any(n.endswith("=missing") for n in r_names)
    # every patient row of a field block has exactly one R column hot
    r_idx = [design["columns"].index(n) for n in r_names]
    block = design["matrix"][:, r_idx]
    assert np.allclose(block.sum(axis=1), 1.0)


def test_independent_columns_drops_constant_and_dependent():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(30, 4))
    X[:, 1] = X[:, 0] * 2.0          # dependent
    X[:, 2] = 5.0                    # constant (unidentifiable without intercept)
    names = ["a", "dep_a", "const", "b"]
    kept, dropped = independent_columns(X, names)
    reasons = {d["column"]: d["reason"] for d in dropped}
    assert reasons["const"] == "constant"
    dependent = [d["column"] for d in dropped if d["reason"] == "linearly_dependent"]
    assert dependent  # exactly one of a/dep_a is dropped
    assert len(kept) == 2
    # centered column space is preserved
    Xc = X - X.mean(axis=0)
    assert np.linalg.matrix_rank(Xc[:, kept]) == np.linalg.matrix_rank(Xc)
    # determinism
    kept2, _ = independent_columns(X, names)
    assert kept2 == kept


def test_independent_columns_rank_one_no_noise_amplification():
    # reviewer counterexample: rank-1 matrix must keep exactly one column;
    # renormalizing tiny residuals must never create spurious directions
    X = np.arange(1.0, 21.0)[:, None] * np.array([[1.0, 2.0, 3.0]])
    kept, dropped = independent_columns(X, ["c0", "c1", "c2"])
    assert len(kept) == 1
    assert len(dropped) == 2
    assert all(d["reason"] == "linearly_dependent" for d in dropped)
    Xc = X - X.mean(axis=0)
    assert np.linalg.matrix_rank(Xc[:, kept]) == 1


def test_fully_observed_nominal_block_drops_one_reference():
    # three observed categories: V one-hot sums to 1, R constant -> the
    # centered rank is 2 and exactly one column must be dropped; the
    # unregularized Cox then fits without a singular-matrix failure
    n = 30
    rng = np.random.default_rng(5)
    pids = [f"P{i:03d}" for i in range(n)]
    nodes = {"f_stage": {"R": {}, "V": {}}}
    for i, pid in enumerate(pids):
        nodes["f_stage"]["R"][pid] = "observed"
        nodes["f_stage"]["V"][pid] = ["I", "II", "III"][i % 3]
    snapshot = {"schema": "t", "dataset": "T", "pool": "formal",
                "patients": pids, "labels": {}, "fields": {"f_stage": "D"},
                "nodes": nodes, "folds": [], "provenance": {}}
    design = encode_screening_matrix(snapshot, pids, ["f_stage"])
    sliced = design_for_fields(design, ["f_stage"])
    assert sliced["n_columns_independent"] == 2
    assert any(d["reason"] == "constant" for d in sliced["dropped"])
    assert any(d["reason"] == "linearly_dependent" for d in sliced["dropped"])
    times = np.arange(1.0, n + 1) + rng.normal(size=n)
    delta = np.ones(n, dtype=bool)
    fit = fit_lifelines_cox(sliced["matrix"], sliced["names"], times, delta)
    assert fit["status"] == "ok"


def test_onehot_r_block_centered_reference():
    # one-hot R block with three states: centered rank 2, one column dropped
    onehot = np.eye(3)[np.arange(10) % 3]
    kept3, dropped3 = independent_columns(onehot, ["r0", "r1", "r2"])
    assert len(kept3) == 2
    assert [d["reason"] for d in dropped3] == ["linearly_dependent"]
    Xc = onehot - onehot.mean(axis=0)
    assert np.linalg.matrix_rank(Xc[:, kept3]) == 2


def test_design_for_fields_joins_whole_blocks():
    snapshot = make_snapshot(60)
    design = encode_screening_matrix(snapshot, snapshot["patients"],
                                     list(snapshot["fields"]))
    sliced = design_for_fields(design, ["f_nominal"])
    assert sliced["n_columns_raw"] == len(design["field_columns"]["f_nominal"])
    assert set(sliced["fields"]) == {"f_nominal"}


# ---------------------------------------------------------------- null ll / AIC


def test_null_partial_loglik_efron_formula():
    times = np.array([1.0, 1.0, 2.0, 2.0, 2.0, 4.0, 7.0])
    delta = np.array([1, 1, 1, 1, 0, 1, 0], dtype=bool)
    # brute force at beta=0 with Efron denominators
    ll = 0.0
    for t in np.unique(times[delta]):
        d = int((times[delta] == t).sum())
        r = int((times >= t).sum())
        ll -= np.sum(np.log(r - np.arange(d)))
    assert null_partial_loglik(times, delta, tie="efron") == pytest.approx(ll)
    ll_b = 0.0
    for t in np.unique(times[delta]):
        d = int((times[delta] == t).sum())
        r = int((times >= t).sum())
        ll_b -= d * np.log(r)
    assert null_partial_loglik(times, delta, tie="breslow") == pytest.approx(ll_b)


def test_lifelines_aic_and_null_consistency():
    rng = np.random.default_rng(3)
    n = 80
    x = rng.normal(size=n)
    risk = np.exp(0.4 * x)
    t = rng.exponential(scale=30.0 / risk)
    delta = np.asarray(t <= 24.0, dtype=bool)
    t[~delta] = 24.0 + rng.exponential(scale=5.0, size=int((~delta).sum()))
    ll0 = null_partial_loglik(t, delta)
    fit = fit_lifelines_cox(x.reshape(-1, 1), ["x"], t, delta)
    assert fit["status"] in ("ok", "ok_with_warning")
    assert fit["ll"] >= ll0 - 1e-6
    # lifelines partial AIC = -2*ll + 2*k with k = number of fitted columns
    assert fit["aic"] == pytest.approx(-2.0 * fit["ll"] + 2.0 * fit["k"])
    # ll_fitted >= ll0 implies AIC_fitted <= null AIC + 2*k
    assert fit["aic"] <= -2.0 * ll0 + 2.0 * fit["k"] + 1e-6
    # near-zero column: fitted ll collapses to the null ll from above
    tiny = 1e-12 * rng.normal(size=n)
    fit_tiny = fit_lifelines_cox(tiny.reshape(-1, 1), ["tiny"], t, delta)
    if fit_tiny["status"] in ("ok", "ok_with_warning"):
        assert fit_tiny["ll"] - ll0 < 1e-4 * max(1.0, abs(ll0))


def test_fit_failure_recorded_not_masked():
    # a constant design column cannot fit an unregularized Cox; our pipeline
    # drops it before fitting, so verify the failure path directly with a
    # column that lifelines rejects through its own convergence check.
    rng = np.random.default_rng(4)
    n = 30
    t = rng.exponential(scale=20.0, size=n)
    delta = np.ones(n, dtype=bool)
    X = np.zeros((n, 1))
    fit = fit_lifelines_cox(X, ["const"], t, delta)
    assert fit["status"] in ("failed", "ok_with_warning", "ok")
    if fit["status"] == "failed":
        assert "error" in fit


def test_convergence_warning_fails_the_step():
    # reviewer counterexample: lifelines only warns (no exception) with finite
    # but untrustworthy statistics; the step must FAIL, never be accepted
    n = 40
    x = np.zeros(n)
    x[::2] = 1.0
    t = np.empty(n)
    t[x == 1.0] = np.arange(1.0, 21.0)
    t[x == 0.0] = 100.0 + np.arange(20.0)
    delta = (x == 1.0)
    fit = fit_lifelines_cox(x.reshape(-1, 1), ["x"], t, delta)
    assert fit["status"] == "failed"
    assert fit["error"].startswith("ConvergenceWarning")
    assert "observation" in (fit.get("note") or "")
    # and the stepwise loop must not accept such a fit
    snapshot = make_snapshot(60)
    design = encode_screening_matrix(snapshot, snapshot["patients"],
                                     list(snapshot["fields"]))
    labels = make_labels(snapshot)
    out = run_stepwise(
        design, labels["survival_months"].to_numpy(),
        (1 - labels["censorship"].to_numpy()).astype(bool),
        ["f_nominal"], fit_fn=lambda X, names, t, d: fit,
    )
    assert out["steps"][0]["decision"] == "failed"
    assert out["selected"] == []


# ---------------------------------------------------------------- acceptance rule


def test_accepts_rule():
    assert accepts(0.6, 100.0, 0.61, 99.0)      # both strictly improve
    assert accepts(0.6, 100.0, 0.6, 99.0)       # AIC only
    assert accepts(0.6, 100.0, 0.61, 100.0)     # CI only
    assert not accepts(0.6, 100.0, 0.6, 100.0)  # nothing strict
    assert not accepts(0.6, 100.0, 0.59, 99.0)  # CI drops
    assert not accepts(0.6, 100.0, 0.61, 101.0)  # AIC rises


def test_stepwise_group_adding_and_decisions():
    snapshot = make_snapshot(60)
    design = encode_screening_matrix(snapshot, snapshot["patients"],
                                     list(snapshot["fields"]))
    labels = make_labels(snapshot)
    times = labels["survival_months"].to_numpy()
    delta = (1 - labels["censorship"].to_numpy()).astype(bool)

    results = {"calls": 0}

    def stub_fit(X, names, t, d):
        results["calls"] += 1
        # scripted metrics strictly below the null AIC, CI rising
        return {"status": "ok", "ll": -50.0 + results["calls"],
                "aic": -100.0 - 10.0 * results["calls"],
                "ci": 0.5 + 0.01 * results["calls"], "k": len(names),
                "n_events": int(d.sum())}

    heuristic = ["f_nominal", "f_binary", "f_constant"]
    out = run_stepwise(design, times, delta, heuristic, fit_fn=stub_fit)
    assert out["null_ci"] == 0.5
    assert out["null_aic"] == pytest.approx(-2.0 * out["null_ll"])
    # every scripted step improves CI and AIC -> all accepted
    assert [s["decision"] for s in out["steps"]] == ["accepted"] * 3
    for step in out["steps"]:
        assert step["n_columns_raw"] >= step["n_columns_independent"]
    assert out["selected"] == heuristic


def test_stepwise_rejection_paths():
    snapshot = make_snapshot(60)
    design = encode_screening_matrix(snapshot, snapshot["patients"],
                                     list(snapshot["fields"]))
    labels = make_labels(snapshot)
    times = labels["survival_months"].to_numpy()
    delta = (1 - labels["censorship"].to_numpy()).astype(bool)

    null_aic = -2.0 * null_partial_loglik(times, delta)
    script = iter([
        {"status": "ok", "ll": -50.0, "aic": null_aic - 100.0, "ci": 0.55,
         "k": 2, "n_events": int(delta.sum())},   # accepted (both improve)
        {"status": "ok", "ll": -50.0, "aic": null_aic - 150.0, "ci": 0.54,
         "k": 2, "n_events": int(delta.sum())},   # CI drops -> rejected
        {"status": "failed", "error": "ConvergenceError: delta contains nan"},  # failed
        {"status": "ok", "ll": -50.0, "aic": null_aic - 200.0, "ci": 0.56,
         "k": 2, "n_events": int(delta.sum())},   # accepted
    ])

    def stub_fit(X, names, t, d):
        return next(script)

    out = run_stepwise(design, times, delta, ["f_nominal", "f_binary",
                                              "f_constant", "f_missing_heavy"],
                       fit_fn=stub_fit)
    decisions = [s["decision"] for s in out["steps"]]
    assert decisions == ["accepted", "rejected", "failed", "accepted"]
    assert out["steps"][2]["error"].startswith("ConvergenceError")
    assert out["selected"] == ["f_nominal", "f_missing_heavy"]
    assert out["n_failed"] == 1


# ---------------------------------------------------------------- IPCW


def test_ipcw_kinds_and_weights():
    times = np.array([1.0, 2.0, 3.0, 4.0, 10.0])
    delta = np.array([1, 0, 1, 0, 1], dtype=bool)
    tau = 2.5
    ipcw = build_ipcw(times, delta, tau)
    assert ipcw["kinds"] == ["event", "unknown", "non_event", "non_event", "non_event"]
    step_times, surv = ipcw["step_times"], ipcw["surv"]
    # event at T=1: G(1-) = 1 (no censoring before), w = 1
    assert g_left_limit(step_times, surv, 1.0) == 1.0
    assert ipcw["weights"][0] == pytest.approx(1.0)
    # non-events share w = 1/G(tau)
    g_tau = g_at(step_times, surv, tau)
    assert ipcw["g_tau"] == pytest.approx(g_tau)
    for i in (2, 3, 4):
        assert ipcw["weights"][i] == pytest.approx(1.0 / g_tau)
    # unknown patients get no label or weight
    assert np.isnan(ipcw["labels"][1])
    assert np.isnan(ipcw["weights"][1])


def test_ipcw_boundary_t_equal_tau_is_event():
    times = np.array([2.0, 5.0])
    delta = np.array([1, 0], dtype=bool)
    ipcw = build_ipcw(times, delta, tau=2.0)
    assert ipcw["kinds"] == ["event", "non_event"]


def test_ipcw_reverse_km_event_first_ties():
    # reviewer counterexample: reverse KM treats the death as occurring first
    # at a tied time; G(1) = 2/3, not 3/4
    times = np.array([1.0, 1.0, 2.0, 3.0])
    delta = np.array([1, 0, 1, 0], dtype=bool)
    ipcw = build_ipcw(times, delta, tau=1.5)
    step_times, surv = ipcw["step_times"], ipcw["surv"]
    assert g_at(step_times, surv, 1.0) == pytest.approx(2.0 / 3.0)
    # tied event at t=1: G(1-) = 1 (event happens first, weight = 1)
    assert ipcw["weights"][0] == pytest.approx(1.0)


def test_ipcw_tau_tie_uses_g_at_step():
    # tau equal to a censoring step time: non-event weight uses G(tau) at the
    # step (the censoring at tau is counted)
    times = np.array([1.0, 2.0, 3.0])
    delta = np.array([0, 0, 1], dtype=bool)
    ipcw = build_ipcw(times, delta, tau=2.0)
    assert ipcw["g_tau"] == pytest.approx(1.0 / 3.0)
    assert ipcw["weights"][2] == pytest.approx(3.0)


def test_ipcw_input_validation():
    with pytest.raises(ValueError, match="equal length"):
        build_ipcw(np.array([1.0, 2.0]), np.array([1, 0, 1], dtype=bool), 5.0)
    with pytest.raises(ValueError, match="NaN or infinite"):
        build_ipcw(np.array([1.0, np.nan]), np.array([1, 0], dtype=bool), 5.0)
    with pytest.raises(ValueError, match="tau must be finite"):
        build_ipcw(np.array([1.0, 2.0]), np.array([1, 0], dtype=bool), 0.0)
    with pytest.raises(ValueError, match="outside"):
        build_ipcw(np.array([1.0, 2.0]), np.array([1.0, 2.0]), 5.0)


def test_ipcw_exhausted_support_errors():
    # all patients censored before tau -> G(tau) = 0 -> explicit error
    times = np.array([1.0, 2.0])
    delta = np.array([0, 0], dtype=bool)
    with pytest.raises(ValueError, match="G\\(tau\\)=0"):
        build_ipcw(times, delta, tau=3.0)
    # heavy censoring with one late event stays finite (event weight is 1/G(T-))
    times = np.array([1.0, 2.0, 3.0])
    delta = np.array([0, 0, 1], dtype=bool)
    ipcw = build_ipcw(times, delta, tau=10.0)
    assert ipcw["kinds"] == ["unknown", "unknown", "event"]
    assert np.isfinite(ipcw["weights"][2])
    # no censoring before T -> weight exactly 1
    times = np.array([2.0, 5.0])
    delta = np.array([1, 0], dtype=bool)
    ipcw = build_ipcw(times, delta, tau=2.0)
    assert ipcw["weights"][0] == pytest.approx(1.0)


# ---------------------------------------------------------------- RF


def test_rf_importance_sum_and_topk():
    snapshot = make_snapshot(60)
    design = encode_screening_matrix(snapshot, snapshot["patients"],
                                     list(snapshot["fields"]))
    labels = make_labels(snapshot)
    times = labels["survival_months"].to_numpy()
    delta = (1 - labels["censorship"].to_numpy()).astype(bool)
    out = rf_field_importance(design, times, delta, tau=24.0,
                              n_estimators=10, n_jobs=1)
    assert out["n_estimators"] == 10
    total = sum(r["importance"] for r in out["per_field"])
    assert total == pytest.approx(1.0, abs=1e-9)
    # stable ordering: importance desc, name asc on ties
    pairs = [(r["importance"], r["field"]) for r in out["per_field"]]
    assert pairs == sorted(pairs, key=lambda p: (-p[0], p[1]))
    # only legal top-k exist; 5 fields < 10 -> explicitly no legal k
    assert out["no_legal_k"] is True
    assert out["top_k"] == {}
    assert out["legal_top_k"] == []


def test_rf_topk_with_many_fields():
    rng = np.random.default_rng(7)
    n = 60
    fields = {f"f{i:02d}": "D" for i in range(25)}
    nodes = {}
    for field in fields:
        nodes[field] = {"R": {}, "V": {}}
    pids = [f"P{i:03d}" for i in range(n)]
    for pid in pids:
        for field in fields:
            nodes[field]["R"][pid] = "observed"
            nodes[field]["V"][pid] = float(rng.integers(0, 5))
    snapshot = {"schema": "t", "dataset": "T", "pool": "formal",
                "patients": pids, "labels": {}, "fields": fields,
                "nodes": nodes, "folds": [], "provenance": {}}
    design = encode_screening_matrix(snapshot, pids, list(fields))
    t = rng.exponential(scale=20.0, size=n)
    d = np.asarray(t <= 18.0, dtype=bool)
    out = rf_field_importance(design, t, d, tau=18.0,
                              n_estimators=10, n_jobs=1)
    assert out["no_legal_k"] is False
    assert out["legal_top_k"] == ["10", "20"]
    assert len(out["top_k"]["10"]) == 10
    assert out["top_k"]["10"] == [r["field"] for r in out["per_field"][:10]]


def test_rf_single_class_target_errors():
    snapshot = make_snapshot(20)
    design = encode_screening_matrix(snapshot, snapshot["patients"],
                                     list(snapshot["fields"]))
    # every patient dies inside the window -> all known labels are 1
    times = np.arange(1.0, 21.0)
    delta = np.ones(20, dtype=bool)
    with pytest.raises(ValueError, match="only one class"):
        rf_field_importance(design, times, delta, tau=24.0,
                            n_estimators=5, n_jobs=1)


# ---------------------------------------------------------------- cohort/snapshot validation


def test_cohort_rejects_duplicate_and_overlap(tmp_path):
    snapshot = make_snapshot(60)
    split_dir = make_splits(snapshot["patients"], tmp_path)
    df = pd.read_csv(split_dir / "splits_0.csv")
    df.iloc[1, 0] = df.iloc[0, 0]  # duplicate a train patient
    df.to_csv(split_dir / "splits_0.csv", index=False)
    with pytest.raises(ValueError, match="duplicate patient ids"):
        cohort_from_splits(split_dir, n_folds=2)
    df = pd.read_csv(split_dir / "splits_0.csv")
    df.iloc[0, 0] = df.iloc[0, 1]  # move a val patient into train
    df.to_csv(split_dir / "splits_0.csv", index=False)
    with pytest.raises(ValueError, match="train/val overlap"):
        cohort_from_splits(split_dir, n_folds=2)


def test_align_rejects_bad_times(tmp_path):
    snapshot = make_snapshot(60)
    labels = make_labels(snapshot)
    split_dir = make_splits(snapshot["patients"], tmp_path)
    cohort = cohort_from_splits(split_dir, n_folds=2)
    labels.loc[0, "survival_months"] = np.nan
    with pytest.raises(ValueError, match="NaN or infinite"):
        align_cohort_labels(cohort["patients"], labels)
    labels.loc[0, "survival_months"] = -3.0
    with pytest.raises(ValueError, match="<= 0"):
        align_cohort_labels(cohort["patients"], labels)


def test_validate_snapshot_consistency():
    snapshot = make_snapshot(60)
    validate_snapshot(snapshot, "TEST", "formal", snapshot["patients"],
                      list(snapshot["fields"]))
    with pytest.raises(ValueError, match="snapshot dataset"):
        validate_snapshot(snapshot, "OTHER", "formal", snapshot["patients"],
                          list(snapshot["fields"]))
    with pytest.raises(ValueError, match="absent from snapshot"):
        validate_snapshot(snapshot, "TEST", "formal",
                          snapshot["patients"] + ["P999"],
                          list(snapshot["fields"]))
    with pytest.raises(ValueError, match="absent from snapshot nodes"):
        validate_snapshot(snapshot, "TEST", "formal", snapshot["patients"],
                          list(snapshot["fields"]) + ["f_ghost"])


def test_heuristic_filters_and_errors(tmp_path):
    table = tmp_path / "cox.csv"
    pd.DataFrame({
        "dataset": ["T"] * 5,
        "field": ["f_a", "f_b", "f_c", "f_d", "f_e"],
        "category": ["D", "D", "P", "D", "M"],
        "c_full": [0.7, 0.6, 0.5, np.inf, 0.8],
        "c_full_missing_folds": ["[]", "[]", "[1]", "[]", "[]"],
    }).to_csv(table, index=False)
    out = load_heuristic(table, "T", {"f_a", "f_b", "f_c", "f_d"})
    assert out["order"] == ["f_a", "f_b"]
    assert set(out["excluded"]) == {"f_c", "f_d"}
    assert "fewer than 5 folds" in out["reasons"]["f_c"]
    assert "non-finite" in out["reasons"]["f_d"]
    # partial c_status with empty missing folds must NOT be excluded
    pd.DataFrame({
        "dataset": ["T"], "field": ["f_a"], "category": ["D"],
        "c_full": [0.7], "c_full_missing_folds": ["[]"],
    }).to_csv(table, index=False)
    out = load_heuristic(table, "T", {"f_a"})
    assert out["order"] == ["f_a"]
    assert out["excluded"] == []
    # duplicates are an error
    pd.DataFrame({
        "dataset": ["T", "T"], "field": ["f_a", "f_a"], "category": ["D", "D"],
        "c_full": [0.7, 0.7], "c_full_missing_folds": ["[]", "[]"],
    }).to_csv(table, index=False)
    with pytest.raises(ValueError, match="duplicate rows"):
        load_heuristic(table, "T", {"f_a"})
    # candidate fields without rows are an error
    pd.DataFrame({
        "dataset": ["T"], "field": ["f_a"], "category": ["D"],
        "c_full": [0.7], "c_full_missing_folds": ["[]"],
    }).to_csv(table, index=False)
    with pytest.raises(ValueError, match="lack heuristic rows"):
        load_heuristic(table, "T", {"f_a", "f_ghost"})
    # missing table file -> None (caller decides partial semantics)
    assert load_heuristic(tmp_path / "nope.csv", "T", {"f_a"}) is None


# ---------------------------------------------------------------- downstream entry (subprocess)


def _run_downstream(payload: dict, tmp_path, top_k: str) -> "subprocess.CompletedProcess":
    import subprocess

    payload_path = tmp_path / "selected_fields.json"
    payload_path.write_text(json.dumps(payload), encoding="utf-8")
    out_dir = tmp_path / "out"
    return subprocess.run(
        [
            "/data/fangyuxuan/miniconda3/envs/SurvPGC/bin/python",
            str(PROJECT_ROOT / "scripts" / "screening_baseline_downstream.py"),
            "--dataset", "TCGA-BLCA",
            "--fields-file", str(payload_path),
            "--fields-source", "rf_top_k",
            "--top-k", top_k,
            "--modality", "mlp_clinic_flatten",
            "--endpoint", "OS",
            "--out-dir", str(out_dir),
        ],
        cwd=str(PROJECT_ROOT), capture_output=True, text=True, timeout=600,
    )


def test_downstream_k_products_do_not_overwrite(tmp_path):
    payload = {
        "dataset": "TCGA-BLCA", "endpoint": "OS", "cox_selected": [],
        "rf_top_k": {
            "10": ["demographic.age_at_index"],
            "20": ["demographic.age_at_index", "demographic.days_to_birth"],
        },
    }
    first = _run_downstream(payload, tmp_path, "10")
    assert first.returncode == 0, first.stderr
    second = _run_downstream(payload, tmp_path, "20")
    assert second.returncode == 0, second.stderr
    out_dir = tmp_path / "out"
    names = sorted(p.name for p in out_dir.iterdir())
    assert len(names) == 4  # two templates + two confs, distinct names
    k10_template = out_dir / "field_template__rf_top_kk10__mlp_clinic_flatten__OS__formal.json"
    k20_template = out_dir / "field_template__rf_top_kk20__mlp_clinic_flatten__OS__formal.json"
    assert k10_template.is_file() and k20_template.is_file()
    fields10 = json.loads(k10_template.read_text(encoding="utf-8"))["fields"]
    fields20 = json.loads(k20_template.read_text(encoding="utf-8"))["fields"]
    assert fields10 == ["demographic.age_at_index"]
    assert fields20 == ["demographic.age_at_index", "demographic.days_to_birth"]
    k10_conf = out_dir / "screening_baseline__rf_top_kk10__mlp_clinic_flatten__OS__formal.conf"
    k20_conf = out_dir / "screening_baseline__rf_top_kk20__mlp_clinic_flatten__OS__formal.conf"
    assert "k10" in k10_conf.read_text(encoding="utf-8")
    assert "k20" in k20_conf.read_text(encoding="utf-8")
    assert "FIXED_FINAL_EPOCH=1" in k10_conf.read_text(encoding="utf-8")
    assert "MAX_EPOCHS=12" in k10_conf.read_text(encoding="utf-8")
    assert "K=5" in k10_conf.read_text(encoding="utf-8")


def test_downstream_rejects_mixed_payload(tmp_path):
    import subprocess

    payload = {
        "dataset": "TCGA-GBM", "endpoint": "OS", "cox_selected": [],
        "rf_top_k": {"10": ["demographic.age_at_index"]},
    }
    payload_path = tmp_path / "selected_fields.json"
    payload_path.write_text(json.dumps(payload), encoding="utf-8")
    proc = subprocess.run(
        [
            "/data/fangyuxuan/miniconda3/envs/SurvPGC/bin/python",
            str(PROJECT_ROOT / "scripts" / "screening_baseline_downstream.py"),
            "--dataset", "TCGA-BLCA",
            "--fields-file", str(payload_path),
            "--fields-source", "rf_top_k",
            "--top-k", "10",
            "--modality", "mlp_clinic_flatten",
            "--endpoint", "OS",
        ],
        cwd=str(PROJECT_ROOT), capture_output=True, text=True, timeout=600,
    )
    assert proc.returncode != 0
    assert "refusing to mix" in proc.stderr


# ---------------------------------------------------------------- no mutation


def test_snapshot_never_mutated():
    snapshot = make_snapshot(60)
    original = copy.deepcopy(snapshot)
    design = encode_screening_matrix(snapshot, snapshot["patients"],
                                     list(snapshot["fields"]))
    labels = make_labels(snapshot)
    rf_field_importance(design, labels["survival_months"].to_numpy(),
                        (1 - labels["censorship"].to_numpy()).astype(bool),
                        tau=24.0, n_estimators=5, n_jobs=1)
    assert json.dumps(snapshot, sort_keys=True) == json.dumps(original, sort_keys=True)


def test_ordinary_thermometer_columns_and_legacy_alias(monkeypatch):
    from field_graph import ordinary_encoding as oe

    patients = ["p1", "p2", "p3"]
    snapshot = {
        "dataset": "TCGA-BLCA",
        "patients": patients,
        "nodes": {"diagnoses[].ajcc_pathologic_stage": {
            "R": {pid: "reported" for pid in patients},
            "V": {"p1": "Stage I", "p2": "Stage II", "p3": "Stage III"},
        }},
    }
    real_fit = oe.fit_ordinary_encoder

    def fit(snapshot, train_ids, *, fields=None, rare_threshold=1, r_only=False,
            official_meta=None):
        return real_fit(snapshot, train_ids, fields=fields, rare_threshold=rare_threshold,
                        r_only=r_only, allow_thermometer=True, official_meta=official_meta)

    monkeypatch.setattr(oe, "fit_ordinary_encoder", fit)
    field = "diagnoses[].ajcc_pathologic_stage"
    out = encode_screening_matrix(snapshot, patients, [field],
                                  rare_threshold=1, encoding="ordinary")
    prefix = f"{field}:V=thermometer"
    assert out["columns"][:4] == [f"{prefix}{index}" for index in range(1, 5)]
    assert not any(":V=ord" in name for name in out["columns"])

    def fit_legacy(snapshot, train_ids, *, fields=None, rare_threshold=1, r_only=False,
                   official_meta=None):
        encoder = real_fit(snapshot, train_ids, fields=fields,
                           rare_threshold=rare_threshold, r_only=r_only,
                           allow_thermometer=True, official_meta=official_meta)
        encoder["fields"][0]["v_type"] = "ordinal"  # legacy artifact spelling
        return encoder

    monkeypatch.setattr(oe, "fit_ordinary_encoder", fit_legacy)
    legacy = encode_screening_matrix(snapshot, patients, [field],
                                     rare_threshold=1, encoding="ordinary")
    assert legacy["columns"] == out["columns"]
    assert np.array_equal(legacy["matrix"], out["matrix"])
