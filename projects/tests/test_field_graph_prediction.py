"""CPU smoke tests for the three-arm field-graph prediction stage."""

import numpy as np
import pytest

from field_graph.prediction import ThreeArmConfig, discrete_survival_nll, fit_three_arm


def test_standard_discrete_nll_hand_check():
    # Two bins, hazard=.5 in both.  An event in bin 0 costs -log(.5); a
    # censoring in bin 1 costs -log(.25).
    got = discrete_survival_nll(
        np.zeros((2, 2)), np.array([1.0, 3.0]), np.array([True, False]), np.array([2.0, 4.0])
    )
    np.testing.assert_allclose(got, [-np.log(0.5), -np.log(0.25)])


def test_three_arm_cpu_mlp_smoke_and_decomposition():
    pytest.importorskip("torch")
    n = 8
    ids = [f"P{i}" for i in range(n)]
    snapshot = {
        "dataset": "synthetic",
        "feature_provenance": {"encoder": "synthetic_one_hot_fixture", "real_conch": False},
        "patients": ids,
        "features": {
            # Pre-encoded CONCH-like tokens (node -> patient -> token).
            "M_center": {pid: [[float(i % 2), 1.0], [float(i % 2), 0.5]] for i, pid in enumerate(ids)},
            "X:R": {pid: [float(i % 2)] for i, pid in enumerate(ids)},
            "X:V": {pid: [[float(i), 0.1], [float(i) / 2, 0.2]] for i, pid in enumerate(ids)},
        },
        "labels": {pid: {"time": float(i + 1), "event": int(i % 2 == 0)} for i, pid in enumerate(ids)},
        "folds": [
            {"fold": 0, "train": ids[4:], "test": ids[:4]},
            {"fold": 1, "train": ids[:4], "test": ids[4:]},
        ],
    }
    result = fit_three_arm(
        snapshot,
        {"target": "X:V", "condition_sets": {"M": ["M_center"]}},
        ThreeArmConfig(surrogate_repeats=2, max_epochs=1, hidden_dim=8, n_bins=2, min_group_support=2),
    )
    assert result["metadata"]["encoder"] == "synthetic_one_hot_fixture"
    assert result["metadata"]["support"]["all_folds_supported"]
    assert len(result["folds"]) == 2
    for fold in result["folds"]:
        assert len(fold["nll_surrogates"]) == 2
        assert np.isclose(fold["metrics"]["delta_v"], fold["metrics"]["G_v"] + fold["metrics"]["U_v"])
        assert fold["support_sufficient"]



def test_disabled_diagnostics_still_blocks_inference():
    pytest.importorskip("torch")
    n = 8
    ids = [f"P{i}" for i in range(n)]
    snapshot = {
        "dataset": "synthetic",
        "patients": ids,
        "features": {
            "M_center": {pid: [[float(i % 2), 1.0], [float(i % 2), 0.5]] for i, pid in enumerate(ids)},
            "X:V": {pid: [[float(i), 0.1], [float(i) / 2, 0.2]] for i, pid in enumerate(ids)},
        },
        "labels": {pid: {"time": float(i + 1), "event": int(i % 2 == 0)} for i, pid in enumerate(ids)},
        "folds": [
            {"fold": 0, "train": ids[4:], "test": ids[:4]},
            {"fold": 1, "train": ids[:4], "test": ids[4:]},
        ],
    }
    result = fit_three_arm(
        snapshot,
        {"target": "X:V", "condition_sets": {"M": ["M_center"]}},
        ThreeArmConfig(surrogate_repeats=1, max_epochs=1, hidden_dim=8, n_bins=2,
                       min_group_support=2, conditional_diagnostics=False),
    )
    assert result["status"] == "partial"
    assert result["metadata"]["support"]["diagnostics_executed"] is False
    assert result["metadata"]["support"]["diagnostics_reliability_passed"] is False
    assert all(item["execution_status"] == "disabled" for item in result["metadata"]["support"]["diagnostic_failures"])
