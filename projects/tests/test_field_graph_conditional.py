from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from field_graph.prediction import (  # noqa: E402
    _ConditionalSampler,
    _numeric_encoder,
    conditional_model_diagnostics,
    evaluate_diagnostic_reliability,
)


def test_high_cardinality_conditions_use_knn_fallback() -> None:
    rng = np.random.default_rng(0)
    condition = rng.normal(size=(120, 3)).astype(np.float32)
    target = np.zeros((120, 3), dtype=np.float32)
    target[np.arange(120), np.arange(120) % 3] = 1.0
    sampler = _ConditionalSampler(condition, target, min_support=2, seed=0, knn_neighbors=10)
    draws, metadata = sampler.draw(condition[:12], repeats=2)
    assert len(draws) == 2
    assert metadata["support_fraction"] == 1.0
    assert metadata["exact_support_fraction"] == 0.0
    assert metadata["knn_fallback_patients"] == 12
    assert metadata["high_cardinality"] is True
    assert metadata["mean_knn_distance"] is not None


def test_preencoded_gated_values_keep_explicit_gate_column() -> None:
    values = np.empty(3, dtype=object)
    values[0] = ([1.0, 0.0], 1.0)
    values[1] = ([0.0, 1.0], 1.0)
    values[2] = (None, 0.0)
    matrix, info = _numeric_encoder(values, np.array([0, 1, 2]))
    assert info["kind"] == "preencoded_gated"
    assert info["gate_column"] == 2
    assert matrix.shape == (3, 3)
    assert matrix[:, -1].tolist() == [1.0, 1.0, 0.0]


def test_unseen_hard_category_is_unsupported_not_knn_neighbor() -> None:
    condition = np.arange(20, dtype=np.float32).reshape(-1, 1)
    target = np.zeros((20, 2), dtype=np.float32)
    target[:10, 0] = 1.0
    target[10:, 1] = 1.0
    train_centers = ["AA"] * 10 + ["BB"] * 10
    sampler = _ConditionalSampler(condition, target, min_support=2, seed=0, knn_neighbors=5,
                                  hard_categories={"tss": train_centers})
    _, metadata = sampler.draw(
        condition[:3], repeats=2,
        query_hard_categories={"tss": ["AA", "ZZ", "AA"]},
    )
    assert metadata["unsupported_categorical_patients"] == 1
    assert metadata["support_fraction"] == pytest.approx(2 / 3)
    assert metadata["missing_deterministic_patients"] == 0


def test_exact_groups_remain_primary_when_repeated() -> None:
    condition = np.zeros((20, 1), dtype=np.float32)
    target = np.zeros((20, 2), dtype=np.float32)
    target[:10, 0] = 1.0
    target[10:, 1] = 1.0
    sampler = _ConditionalSampler(condition, target, min_support=2, seed=0, knn_neighbors=5)
    _, metadata = sampler.draw(condition[:4], repeats=2)
    assert metadata["exact_supported_patients"] == 4
    assert metadata["knn_fallback_patients"] == 0


def test_missing_v_queries_stay_missing_and_exact_support() -> None:
    rng = np.random.default_rng(2)
    condition = rng.normal(size=(40, 2)).astype(np.float32)
    target = np.zeros((40, 2), dtype=np.float32)
    target[:20, 0] = 1.0
    target[20:, 1] = 1.0
    observed = np.ones(40, dtype=bool)
    observed[::4] = False
    sampler = _ConditionalSampler(condition, target, min_support=2, seed=0, knn_neighbors=5,
                                  observed_mask=observed)
    query_observed = np.array([True, False, True, False])
    draws, metadata = sampler.draw(condition[:4], repeats=3, query_observed=query_observed)
    for draw in draws:
        assert np.all(draw[1] == 0) and np.all(draw[3] == 0)
    assert metadata["missing_deterministic_patients"] == 2
    assert metadata["missing_violations"] == 0


def test_categorical_diagnostics_use_empirical_probabilities_and_exact_ece() -> None:
    condition = np.zeros((30, 1), dtype=np.float32)
    target = np.zeros((30, 2), dtype=np.float32)
    target[:, 0] = 1.0
    result = conditional_model_diagnostics(condition, target, min_support=2, knn_neighbors=5, seed=0)
    assert result["status"] == "complete"
    assert result["nll"] == pytest.approx(0.0)
    assert result["ece"] == pytest.approx(0.0)


def test_continuous_vector_diagnostics_cover_conch_style_target() -> None:
    rng = np.random.default_rng(3)
    condition = rng.normal(size=(90, 2)).astype(np.float32)
    target = rng.normal(size=(90, 16)).astype(np.float32)
    result = conditional_model_diagnostics(condition, target, min_support=2, knn_neighbors=8, seed=0)
    assert result["status"] == "complete"
    assert result["target_kind"] == "continuous_vector"
    assert result["nll"] is None
    assert result["nll_kind"] == "not_defined_for_neighbor_resampling"
    assert 0.0 <= result["coverage_95"] <= 1.0


def test_conditional_diagnostics_categorical_and_continuous() -> None:
    rng = np.random.default_rng(1)
    condition = rng.normal(size=(90, 2)).astype(np.float32)
    categorical = np.zeros((90, 3), dtype=np.float32)
    categorical[np.arange(90), np.arange(90) % 3] = 1.0
    cat = conditional_model_diagnostics(condition, categorical, min_support=2, knn_neighbors=8, seed=0)
    assert cat["status"] == "complete"
    assert cat["target_kind"] == "categorical"
    assert np.isfinite(cat["nll"])
    assert cat["ece"] is not None
    assert cat["rare_categories"]["n_categories"] == 3

    continuous = (condition[:, :1] * 2.0 + rng.normal(scale=0.1, size=(90, 1))).astype(np.float32)
    num = conditional_model_diagnostics(condition, continuous, min_support=2, knn_neighbors=8, seed=0)
    assert num["status"] == "complete"
    assert num["target_kind"] == "continuous"
    assert num["nll"] is None
    assert 0.0 <= num["coverage_95"] <= 1.0


def test_reliability_requires_a_frozen_policy_and_quality() -> None:
    diagnostics = {"status": "complete", "target_kind": "continuous_vector", "coverage_95": 0.0}
    assert evaluate_diagnostic_reliability(diagnostics, None)["status"] == "pending_policy"
    assert evaluate_diagnostic_reliability(diagnostics, {"min_coverage_95": 0.8})["status"] == "failed"
    assert evaluate_diagnostic_reliability(
        {**diagnostics, "coverage_95": 0.9}, {"min_coverage_95": 0.8}
    )["status"] == "passed"
    categorical = {"status": "complete", "target_kind": "categorical", "ece": 0.0,
                   "nll": 0.0, "zero_probability_events": 0}
    assert evaluate_diagnostic_reliability(categorical, {"max_ece": 0.05})["status"] == "passed"
    assert evaluate_diagnostic_reliability(
        {**categorical, "zero_probability_events": 1}, {"max_ece": 0.05}
    )["status"] == "failed"
