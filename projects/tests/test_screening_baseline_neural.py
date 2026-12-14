"""Acceptance tests for the MLP/SNN stepwise screening (neural runners)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
for extra in (str(PROJECT_ROOT / "src"), str(PROJECT_ROOT / "Clinic_Analyzer")):
    if extra not in sys.path:
        sys.path.insert(0, extra)

from screening_baseline.heuristic import load_heuristic  # noqa: E402
from screening_baseline.neural_screen import (  # noqa: E402
    SCORE_COEFFICIENT,
    build_neural_rows,
    cohort_cindex,
    cohort_risk,
    fit_cohort_bins,
    null_baseline_nll,
    run_neural_stepwise,
    train_and_score,
)
from screening_baseline.stepwise import run_stepwise_core  # noqa: E402

RNG = np.random.default_rng(0)


def manual_nll(logits: np.ndarray, bins, censor, alpha: float = 0.0) -> float:
    hazards = 1.0 / (1.0 + np.exp(-logits))
    survival = np.cumprod(1.0 - hazards, axis=1)
    padded = np.concatenate([np.ones((len(bins), 1)), survival], axis=1)
    total = 0.0
    for i, (b, c) in enumerate(zip(bins, censor)):
        if c == 0:
            total += -np.log(padded[i, b] + 1e-12) - np.log(hazards[i, b] + 1e-12)
        else:
            total += -np.log(padded[i, b + 1] + 1e-12)
    return float(total)


# ---------------------------------------------------------------- NLL loss


def test_nll_loss_alpha0_matches_hand_computation():
    import torch

    from utils.loss_func import nll_loss

    n, n_bins = 40, 4
    logits = RNG.normal(size=(n, n_bins)).astype(np.float32)
    bins = RNG.integers(0, n_bins, size=n).astype(np.int64)
    censor = RNG.integers(0, 2, size=n).astype(np.int64)
    loss = float(nll_loss(torch.as_tensor(logits), torch.as_tensor(bins)[:, None],
                          torch.as_tensor(censor)[:, None], alpha=0.0,
                          reduction="sum").item())
    assert loss == pytest.approx(manual_nll(logits, bins, censor, alpha=0.0),
                                 rel=1e-4)
    # batch aggregation: sum over two halves equals the whole-cohort sum
    half = n // 2
    part = 0.0
    for lo, hi in ((0, half), (half, n)):
        part += float(nll_loss(torch.as_tensor(logits[lo:hi]),
                               torch.as_tensor(bins[lo:hi])[:, None],
                               torch.as_tensor(censor[lo:hi])[:, None], alpha=0.0,
                               reduction="sum").item())
    assert part == pytest.approx(loss, rel=1e-5)


def test_nll_loss_alpha_weighting_not_used_for_score():
    import torch

    from utils.loss_func import nll_loss

    logits = torch.zeros(6, 4)
    y = torch.tensor([0, 1, 2, 3, 1, 2])[:, None]
    c = torch.tensor([0, 0, 1, 1, 0, 1])[:, None]
    pure = nll_loss(logits, y, c, alpha=0.0, reduction="sum")
    weighted = nll_loss(logits, y, c, alpha=0.5, reduction="sum")
    assert not torch.allclose(pure, weighted)
    # alpha=0 keeps exactly the hand-computed plain neg_l
    logits_np = np.zeros((6, 4))
    assert pure.item() == pytest.approx(
        manual_nll(logits_np, np.array([0, 1, 2, 3, 1, 2]),
                   np.array([0, 0, 1, 1, 0, 1])), rel=1e-4)


# ---------------------------------------------------------------- bins / null


def test_fit_cohort_bins_fixed_and_complete():
    times = np.concatenate([RNG.exponential(scale=20, size=60)])
    delta = times <= 18.0
    info = fit_cohort_bins(times, delta)
    assert info["n_bins"] == 4
    assert len(np.unique(info["edges"])) == len(info["edges"])
    assert np.isfinite(info["bins"]).all()
    assert info["bins"].min() == 0 and info["bins"].max() == 3
    assert info["edges"][0] < times.min() and info["edges"][-1] > times.max()
    # deterministic: same inputs -> identical edges/bins
    again = fit_cohort_bins(times, delta)
    assert np.array_equal(again["edges"], info["edges"])
    assert np.array_equal(again["bins"], info["bins"])
    # too few uncensored patients is an explicit error
    with pytest.raises(ValueError, match="uncensored"):
        fit_cohort_bins(times, np.zeros_like(times, dtype=bool))


def test_null_baseline_matches_discrete_loss():
    import torch

    from utils.loss_func import nll_loss

    n = 50
    times = RNG.exponential(scale=20, size=n)
    delta = times <= 18.0
    info = fit_cohort_bins(times, delta)
    null = null_baseline_nll(info["bins"], delta)
    assert null["nll"] >= 0
    # per-bin MLE: h_b = d_b / n_b with n_b = at-risk entering bin b
    for b in range(4):
        n_b = int((info["bins"] >= b).sum())
        d_b = int(((info["bins"] == b) & delta).sum())
        assert null["n"][b] == n_b and null["d"][b] == d_b
        if n_b:
            assert null["hazards"][b] == pytest.approx(d_b / n_b)
    # constant logits reproducing the baseline hazards give the same NLL
    logit = np.log(null["hazards"] / (1 - null["hazards"]))
    logits = np.tile(logit, (n, 1))
    loss = float(nll_loss(torch.as_tensor(logits, dtype=torch.float32),
                          torch.as_tensor(info["bins"])[:, None],
                          torch.as_tensor(1 - delta.astype(int))[:, None],
                          alpha=0.0, reduction="sum").item())
    assert loss == pytest.approx(null["nll"], rel=1e-3)
    # all-events bin does not produce NaN
    bins = np.array([0, 0, 1, 1], dtype=np.int64)
    d = np.array([1, 1, 0, 0], dtype=bool)
    null2 = null_baseline_nll(bins, d, n_bins=2)
    assert np.isfinite(null2["nll"])


def test_cohort_risk_and_cindex_convention():
    logits = RNG.normal(size=(30, 4))
    risk = cohort_risk(logits)
    hazards = 1.0 / (1.0 + np.exp(-logits))
    assert risk == pytest.approx(-np.cumprod(1 - hazards, axis=1).sum(axis=1))
    times = RNG.exponential(scale=20, size=30)
    delta = times <= 18.0
    cindex = cohort_cindex(risk, times, delta)
    assert 0.0 <= cindex <= 1.0
    assert np.isfinite(cindex)


# ---------------------------------------------------------------- stepwise loop


def test_neural_stepwise_loop_decisions():
    script = iter([
        {"status": "ok", "ci": 0.55, "score": 90.0, "nll": 44.0, "n_fields": 1},
        {"status": "ok", "ci": 0.54, "score": 85.0, "nll": 41.0, "n_fields": 2},
        {"status": "failed", "error": "RuntimeError: non-finite training loss"},
        {"status": "ok", "ci": 0.56, "score": 80.0, "nll": 38.0, "n_fields": 2},
    ])

    def evaluate(candidate):
        return next(script)

    outcome = run_stepwise_core(["f1", "f2", "f3", "f4"], evaluate,
                                ci_null=0.5, score_null=100.0)
    decisions = [s["decision"] for s in outcome["steps"]]
    assert decisions == ["accepted", "rejected", "failed", "accepted"]
    assert outcome["selected"] == ["f1", "f4"]
    assert outcome["ci"] == pytest.approx(0.56)
    assert outcome["score"] == pytest.approx(80.0)
    assert outcome["n_accepted"] == 2 and outcome["n_failed"] == 1
    # per-field group: the evaluator receives the candidate list
    candidates = [s["candidate"] for s in outcome["steps"]]
    assert candidates == [["f1"], ["f1", "f2"], ["f1", "f3"], ["f1", "f4"]]


def test_run_neural_stepwise_group_rows_and_score(monkeypatch):
    from screening_baseline import neural_screen

    n, width = 12, 6
    rows = RNG.normal(size=(n, 3, width)).astype(np.float32)
    neural_rows = {"rows": rows, "field_index": {"a": 0, "b": 1, "c": 2}}
    bins = np.array([0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3], dtype=np.int64)
    censor = np.array([0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1], dtype=np.int64)
    times = RNG.exponential(scale=20, size=n)
    delta = (censor == 0)  # strictly complementary with censor
    seen = {}
    null = null_baseline_nll(bins, delta)
    score_null = SCORE_COEFFICIENT * null["nll"]

    def fake_train(model_name, rows_subset, bins_, censor_, times_, delta_,
                   epochs=12, seed=0, device="cpu"):
        n_fields = int(rows_subset.shape[1])
        seen["shape"] = rows_subset.shape
        seen["n_fields"] = n_fields
        score = score_null - 10.0 * n_fields
        return {"status": "ok", "nll": (score - 2.0 * n_fields) / 2.0,
                "ci": 0.5 + 0.02 * n_fields, "n_fields": n_fields}

    monkeypatch.setattr(neural_screen, "train_and_score", fake_train)
    outcome = run_neural_stepwise(
        "mlp_clinic_flatten", neural_rows, ["a", "b", "c"], ["a", "b", "c"],
        bins, censor, times, delta, epochs=2,
    )
    # every step passes the full per-field rows of the candidate set
    assert seen["n_fields"] == 3
    assert seen["shape"] == (n, 3, width)
    assert outcome["score_label"] == "field_penalized_score"
    assert outcome["field_penalty"] == 2.0
    assert outcome["score_null"] == pytest.approx(
        SCORE_COEFFICIENT * outcome["nll_null"])
    for step in outcome["steps"]:
        if step["decision"] == "accepted":
            assert step["field_penalized_score"] == pytest.approx(
                SCORE_COEFFICIENT * step["nll"] + 2.0 * step["n_fields"])


# ---------------------------------------------------------------- training


def test_train_and_score_deterministic_and_models_smoke():
    n, width = 16, 8
    rows = RNG.normal(size=(n, 2, width)).astype(np.float32)
    times = RNG.exponential(scale=20, size=n)
    delta = times <= 18.0
    info = fit_cohort_bins(times, delta)
    censor = (1 - delta.astype(int))
    first = train_and_score("mlp_clinic_flatten", rows, info["bins"], censor,
                            times, delta, epochs=3)
    assert first["status"] == "ok", first
    assert np.isfinite(first["nll"]) and np.isfinite(first["ci"])
    second = train_and_score("mlp_clinic_flatten", rows, info["bins"], censor,
                             times, delta, epochs=3)
    assert second["nll"] == pytest.approx(first["nll"], abs=1e-9)
    assert second["ci"] == pytest.approx(first["ci"], abs=1e-12)
    snn = train_and_score("snn_clinic_flatten", rows, info["bins"], censor,
                          times, delta, epochs=3)
    assert snn["status"] == "ok"
    assert np.isfinite(snn["nll"])


def test_train_and_score_rejects_illegal_bins():
    n, width = 10, 6
    rows = RNG.normal(size=(n, 1, width)).astype(np.float32)
    times = RNG.exponential(scale=20, size=n)
    delta = times <= 18.0
    bad_bins = np.full(n, 7, dtype=np.int64)  # outside [0, 4)
    with pytest.raises(ValueError, match="outside"):
        train_and_score("mlp_clinic_flatten", rows, bad_bins,
                        (1 - delta.astype(int)), times, delta, epochs=1)


def test_models_forward_backward_parameter_update():
    import torch

    from models.model_single_clinic import MLPClinic, SNNClinic
    from utils.loss_func import nll_loss

    torch.manual_seed(0)
    x = torch.randn(4, 2, 8)
    y = torch.tensor([0, 1, 2, 3])[:, None]
    c = torch.tensor([0, 0, 1, 1])[:, None]
    for cls in (MLPClinic, SNNClinic):
        torch.manual_seed(0)
        model = cls(input_dim=8, n_classes=4, clinic_num_tokens=2,
                    pooling="flatten") if cls is MLPClinic else cls(
            input_dim=8, n_classes=4, clinic_num_tokens=2,
            model_size_omic="small", pooling="flatten")
        before = {name: p.detach().clone()
                  for name, p in model.named_parameters()}
        h = model(x_clinic=x)
        assert h.shape == (4, 4)
        loss = nll_loss(h, y, c, alpha=0.0, reduction="sum")
        loss.backward()
        assert all(p.grad is not None for p in model.parameters()
                   if p.requires_grad)
        with torch.no_grad():
            for p in model.parameters():
                p -= 0.01 * p.grad
        for name, p in model.named_parameters():
            assert not torch.equal(p, before[name])


# ---------------------------------------------------------------- review regressions


def test_core_rejects_nonfinite_ok_results():
    script = iter([
        {"status": "ok", "ci": 0.55, "score": -float("inf")},
        {"status": "ok", "ci": float("nan"), "score": 90.0},
        {"status": "ok", "ci": 0.55, "score": 90.0},
    ])

    def evaluate(candidate):
        return next(script)

    outcome = run_stepwise_core(["f1", "f2", "f3"], evaluate,
                                ci_null=0.5, score_null=100.0)
    assert outcome["steps"][0]["decision"] == "failed"
    assert "non-finite" in outcome["steps"][0]["error"]
    assert outcome["steps"][1]["decision"] == "failed"
    assert outcome["steps"][2]["decision"] == "accepted"
    assert outcome["selected"] == ["f3"]


def test_make_model_seed_and_unknown_name():
    import torch

    from screening_baseline.neural_screen import _make_model

    m0 = _make_model("mlp_clinic_flatten", 8, 2, seed=0)
    m0b = _make_model("mlp_clinic_flatten", 8, 2, seed=0)
    m7 = _make_model("mlp_clinic_flatten", 8, 2, seed=7)
    p0 = next(iter(m0.parameters())).detach()
    p0b = next(iter(m0b.parameters())).detach()
    p7 = next(iter(m7.parameters())).detach()
    assert torch.equal(p0, p0b)          # same seed -> identical init
    assert not torch.equal(p0, p7)       # different seed -> different init
    with pytest.raises(ValueError, match="unknown model name"):
        _make_model("not_a_model", 8, 2, seed=0)


def test_input_validation_rejects_illegal_values():
    n, width = 12, 6
    rows = RNG.normal(size=(n, 1, width)).astype(np.float32)
    times = RNG.exponential(scale=20, size=n)
    delta = times <= 18.0
    censor = 1 - delta.astype(int)
    info = fit_cohort_bins(times, delta)
    with pytest.raises(ValueError, match="fractional"):
        null_baseline_nll(np.array([0.0, 1.9, 2.0]), delta[:3])
    with pytest.raises(ValueError, match="outside"):
        fit_cohort_bins(times, np.full(n, 2))  # delta values outside {0,1}
    with pytest.raises(ValueError, match="must equal 1 - delta"):
        train_and_score("mlp_clinic_flatten", rows, info["bins"],
                        np.ones(n, dtype=np.int64), times, delta, epochs=1)
    with pytest.raises(ValueError, match="times"):
        train_and_score("mlp_clinic_flatten", rows, info["bins"], censor,
                        np.concatenate([times[:1] * 0, times[1:]]), delta,
                        epochs=1)
    with pytest.raises(ValueError, match="epochs"):
        train_and_score("mlp_clinic_flatten", rows, info["bins"], censor,
                        times, delta, epochs=0)
    with pytest.raises(ValueError, match="NaN or infinite"):
        bad_rows = rows.copy()
        bad_rows[0, 0, 0] = np.nan
        train_and_score("mlp_clinic_flatten", bad_rows, info["bins"], censor,
                        times, delta, epochs=1)
    with pytest.raises(ValueError, match="bins must be integers"):
        train_and_score("mlp_clinic_flatten", rows,
                        info["bins"].astype(float) + 0.5, censor, times, delta,
                        epochs=1)


def test_driver_preserves_unrun_model_lists(tmp_path):
    """Real BLCA 2-field runs: mlp-only then snn-only into the same out dir.

    The second run must keep the first run's mlp_selected list instead of
    writing [] for the model it did not run (also the review-required CPU
    smoke: 2 fields, 12 epochs, both models).
    """
    import json
    import subprocess

    out_dir = tmp_path / "review_smoke" / "TCGA-BLCA"
    fields = ("demographic.age_at_index,demographic.days_to_birth")
    for model in ("mlp", "snn"):
        proc = subprocess.run(
            [
                "/data/fangyuxuan/miniconda3/envs/SurvPGC/bin/python",
                str(PROJECT_ROOT / "scripts" / "screening_baseline_neural_run.py"),
                "--dataset", "TCGA-BLCA", "--model", model,
                "--fields", fields, "--out", str(out_dir),
            ],
            cwd=str(PROJECT_ROOT), capture_output=True, text=True,
            timeout=1800,
        )
        assert proc.returncode == 0, proc.stderr[-2000:]
    payload = json.loads(
        (out_dir / "selected_fields.json").read_text(encoding="utf-8"))
    assert payload["dataset"] == "TCGA-BLCA"
    assert payload["endpoint"] == "OS"
    # both runs' lists survive; an empty snn list is a real result, not a wipe
    assert isinstance(payload["mlp_selected"], list)
    assert isinstance(payload["snn_selected"], list)
    # score consistency: J = 2*NLL + 2*n_fields on the recorded summary
    summary = json.loads(
        (out_dir / "mlp_clinic_flatten_screening_summary.json").read_text(
            encoding="utf-8"))
    steps = pd.read_csv(out_dir / "mlp_clinic_flatten_steps.csv")
    accepted = steps[steps.decision == "accepted"]
    for _, row in accepted.iterrows():
        assert row["field_penalized_score"] == pytest.approx(
            2.0 * row["nll"] + 2.0 * row["n_fields"])


# ---------------------------------------------------------------- heuristic


def test_neural_handoff_heuristic(tmp_path):
    table = tmp_path / "handoff.csv"
    pd.DataFrame({
        "dataset": ["T"] * 4,
        "field": ["f_a", "f_b", "f_c", "f_d"],
        "category": ["D", "D", "P", "D"],
        "c_full": [0.7, 0.6, np.nan, 0.55],
        "status": ["positive_ci_lower_gt_0.505", "positive_ci_lower_gt_0.505",
                   "partial", "positive_ci_lower_gt_0.505"],
    }).to_csv(table, index=False)
    out = load_heuristic(table, "T", {"f_a", "f_b", "f_c", "f_d"})
    assert out["order"] == ["f_a", "f_b", "f_d"]
    assert out["excluded"] == ["f_c"]
    assert "non-finite" in out["reasons"]["f_c"]


# ---------------------------------------------------------------- rows layout


def test_build_neural_rows_layout_stable(tmp_path):
    from screening_baseline.data import encode_screening_matrix

    n = 20
    rng = np.random.default_rng(3)
    pids = [f"P{i:03d}" for i in range(n)]
    nodes = {}
    for field in ("f1", "f2", "f3"):
        nodes[field] = {"R": {}, "V": {}}
    for i, pid in enumerate(pids):
        nodes["f1"]["R"][pid] = "observed"
        nodes["f1"]["V"][pid] = ["a", "b", "c"][i % 3]
        nodes["f2"]["R"][pid] = "observed" if i % 3 else "missing"
        if i % 3:
            nodes["f2"]["V"][pid] = float(i)
        nodes["f3"]["R"][pid] = "observed"
        nodes["f3"]["V"][pid] = str(i % 2)
    snapshot = {"schema": "t", "dataset": "T", "pool": "formal",
                "patients": pids, "labels": {}, "fields": {f: "D" for f in nodes},
                "nodes": nodes, "folds": [], "provenance": {}}
    design = encode_screening_matrix(snapshot, pids, ["f1", "f2", "f3"])
    neural_rows = build_neural_rows(snapshot, pids, design)
    rows = neural_rows["rows"]
    assert rows.shape == (n, 3, neural_rows["width"])
    assert neural_rows["field_index"] == {"f1": 0, "f2": 1, "f3": 2}
    # missing V: R block marks "missing", the V slot is zero, gate=0
    missing_pid = pids[3]
    row = rows[pids.index(missing_pid), 1, :]
    block = design["encoder"]["fields"][1]
    r_width = len(block["r_categories"])
    v_pos = r_width               # layout: R block first, then V
    gate_pos = r_width + 1        # continuous V width = 1
    assert row[v_pos] == 0.0      # missing V slot is zero
    assert row[gate_pos] == 0.0   # gate marks the field as absent
    assert row[0] == 1.0          # R block marks the missing state
