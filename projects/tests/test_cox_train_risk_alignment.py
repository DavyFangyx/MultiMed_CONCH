from __future__ import annotations

import types

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")
from torch.utils.data import RandomSampler  # noqa: E402

import utils.core_utils as core_utils  # noqa: E402


class _Dataset:
    def __init__(self):
        self.metadata = pd.DataFrame({
            "case_id": ["c1", "c2", "c3"],
            "slide_id": ["s1", "s2", "s3"],
        })

    def __len__(self) -> int:
        return 3

    def __getitem__(self, index: int):
        return (
            torch.zeros(1, 1),
            torch.tensor([float(index), 1.0]),
            torch.tensor(0),
            torch.tensor(10.0 + index),
            torch.tensor(0.0),
            [f"clinic-{index}"],
            torch.tensor(True),
        )


class _Model(torch.nn.Module):
    def forward(self, x_path=None, x_clinic=None, clinic_mask=None, return_attn=False):
        return x_clinic[:, :1]


class _TrainLoader:
    def __init__(self):
        self.dataset = _Dataset()
        self.sampler = RandomSampler(range(len(self.dataset)))


def _fake_metrics(*args, **kwargs):
    return 0.0, 0.0, 0.0, 0.0, 0.0, 0.0


def _collect(batch_size: int):
    args = types.SimpleNamespace(
        modality="clinic_cox",
        bag_loss="cox_surv",
        batch_size=batch_size,
        return_attn=False,
        dataset_factory=types.SimpleNamespace(bins=[0.0, 1.0, 2.0]),
    )
    return core_utils._collect_train_survival_risks(
        args, _Model(), _TrainLoader(), lambda **kwargs: torch.tensor(0.5)
    )


def test_collect_train_risks_covers_each_patient_once_for_batch_sizes(monkeypatch) -> None:
    monkeypatch.setattr(core_utils, "_calculate_metrics", _fake_metrics)
    one = _collect(1)
    two = _collect(2)
    assert np.asarray(one[0]).tolist() == [10.0, 11.0, 12.0]
    assert np.asarray(one[1]).tolist() == [True, True, True]
    assert np.asarray(one[2]).tolist() == [0.0, 1.0, 2.0]
    for left, right in zip(one, two):
        assert np.asarray(left).tolist() == np.asarray(right).tolist()


def test_build_nll_train_metadata_uses_source_labels_and_requested_subset() -> None:
    class _LabelledLoader:
        def __init__(self):
            self.dataset = types.SimpleNamespace(
                metadata=pd.DataFrame({
                    "case_id": ["t1", "t2", "t3"],
                    "survival_months": [1.123456789012345, 2.5, 3.75],
                    "censorship": [0.0, 1.0, 0.0],
                }),
                label_col="survival_months",
                censorship_var="censorship",
            )

    out = core_utils._build_nll_train_metadata(
        _LabelledLoader(), patient_ids=["t3", "t1", "t2"], risks=[0.3, 0.1, 0.2]
    )
    assert out["patient_ids"] == ["t3", "t1", "t2"]
    assert out["time"].tolist() == [3.75, 1.123456789012345, 2.5]
    assert out["event"].tolist() == [True, True, False]
    assert out["risk"].tolist() == [0.3, 0.1, 0.2]
    with pytest.raises(ValueError, match="support differs"):
        core_utils._build_nll_train_metadata(
            _LabelledLoader(), patient_ids=["t1"], risks=[0.1]
        )


def test_summary_rejects_non_sequential_loader(monkeypatch) -> None:
    monkeypatch.setattr(core_utils, "_calculate_metrics", _fake_metrics)
    loader = _TrainLoader()
    with pytest.raises(ValueError, match="sequential"):
        core_utils._summary(
            types.SimpleNamespace(bag_loss="cox_surv", return_attn=False),
            types.SimpleNamespace(bins=[0.0, 1.0, 2.0]),
            _Model(),
            "clinic_cox",
            loader,
            lambda **kwargs: torch.tensor(0.5),
            None,
        )
