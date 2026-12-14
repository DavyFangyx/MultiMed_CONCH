from __future__ import annotations

import json
import types

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")

from models.model_single_clinic import CoxClinic  # noqa: E402
from utils.core_utils import _cox_fit_converged, _fit_clinic_cox_converged  # noqa: E402
from utils.loss_func import CoxSurvLoss  # noqa: E402


class _Dataset:
    def __init__(self):
        self.metadata = pd.DataFrame({
            "case_id": [f"c{i}" for i in range(12)],
            "slide_id": [f"s{i}" for i in range(12)],
        })

    def __len__(self) -> int:
        return 12

    def __getitem__(self, index: int):
        x = torch.tensor([[float(index % 3), float(index % 2)]])
        return (
            torch.zeros(1, 1),
            x,
            torch.tensor(0),
            torch.tensor(1.0 + index * 0.5),
            torch.tensor(0.0),
            ["clinical"],
            torch.tensor([True]),
        )


class _Loader:
    def __init__(self):
        self.dataset = _Dataset()


def _args(results_dir) -> types.SimpleNamespace:
    return types.SimpleNamespace(
        modality="clinic_cox",
        bag_loss="cox_surv",
        reg=0.001,
        cox_max_iter=1000,
        cox_grad_tol=1e-6,
        cox_loss_tol=1e-9,
        results_dir=str(results_dir),
    )


def test_invalid_or_insufficient_budget_does_not_report_convergence(tmp_path) -> None:
    model = CoxClinic(2, clinic_num_tokens=1)
    args = _args(tmp_path)
    args.cox_max_iter = 0
    with pytest.raises(ValueError, match="positive integer"):
        _fit_clinic_cox_converged(args, model, _Loader(), CoxSurvLoss(), 0)

    args.cox_max_iter = 1
    with pytest.raises(RuntimeError, match="did not reach the gradient tolerance"):
        _fit_clinic_cox_converged(args, model, _Loader(), CoxSurvLoss(), 0)
    report = json.loads((tmp_path / "cox_fit_fold0.json").read_text(encoding="utf-8"))
    assert report["converged"] is False


def test_converged_fit_decreases_objective_and_is_deterministic(tmp_path) -> None:
    model = CoxClinic(2, clinic_num_tokens=1)
    report = _fit_clinic_cox_converged(_args(tmp_path), model, _Loader(), CoxSurvLoss(), 0)
    assert report["loss_final"] < report["loss_initial"]
    assert report["converged"] is True
    assert report["n_train"] == 12
    assert report["n_events"] == 12

    model_again = CoxClinic(2, clinic_num_tokens=1)
    report_again = _fit_clinic_cox_converged(
        _args(tmp_path), model_again, _Loader(), CoxSurvLoss(), 0
    )
    assert report_again["loss_final"] == report["loss_final"]
    assert torch.equal(model.risk_head.weight, model_again.risk_head.weight)


class _ConstantDataset(_Dataset):
    """Zero clinic features: the zero initialization is stationary and LBFGS
    takes zero iterations, exactly the boundary the old iterations>0 check
    rejected."""

    def __getitem__(self, index: int):
        x = torch.tensor([[0.0, 0.0]])
        return (
            torch.zeros(1, 1),
            x,
            torch.tensor(0),
            torch.tensor(1.0 + index * 0.5),
            torch.tensor(0.0),
            ["clinical"],
            torch.tensor([True]),
        )


class _ConstantLoader(_Loader):
    def __init__(self):
        self.dataset = _ConstantDataset()


class _CensoredDataset(_Dataset):
    def __getitem__(self, index: int):
        x = torch.tensor([[float(index % 3), float(index % 2)]])
        return (
            torch.zeros(1, 1),
            x,
            torch.tensor(0),
            torch.tensor(1.0 + index * 0.5),
            torch.tensor(1.0),
            ["clinical"],
            torch.tensor([True]),
        )


class _CensoredLoader(_Loader):
    def __init__(self):
        self.dataset = _CensoredDataset()


def test_zero_initial_gradient_is_converged(tmp_path) -> None:
    model = CoxClinic(2, clinic_num_tokens=1)
    report = _fit_clinic_cox_converged(
        _args(tmp_path), model, _ConstantLoader(), CoxSurvLoss(), 0)
    assert report["converged"] is True
    assert report["iterations"] == 0
    assert report["gradient_max"] <= report["gradient_tolerance"]
    assert np.isfinite(report["loss_initial"])
    assert np.isfinite(report["loss_final"])


def test_no_events_still_rejected(tmp_path) -> None:
    with pytest.raises(ValueError, match="no training events"):
        _fit_clinic_cox_converged(
            _args(tmp_path), CoxClinic(2, clinic_num_tokens=1),
            _CensoredLoader(), CoxSurvLoss(), 0)


def test_convergence_predicate_rejects_non_finite_and_high_gradient() -> None:
    assert _cox_fit_converged(0.0, 1e-6, 5.0, 5.0, True) is True
    assert _cox_fit_converged(1e-3, 1e-6, 5.0, 5.0, True) is False
    assert _cox_fit_converged(float("nan"), 1e-6, 5.0, 5.0, True) is False
    assert _cox_fit_converged(0.0, 1e-6, float("nan"), 5.0, True) is False
    assert _cox_fit_converged(0.0, 1e-6, 5.0, float("inf"), True) is False
    assert _cox_fit_converged(0.0, 1e-6, 5.0, 5.0, False) is False
