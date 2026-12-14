from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
for path in (PROJECT_ROOT, PROJECT_ROOT / "src", PROJECT_ROOT / "Clinic_Analyzer",
             PROJECT_ROOT / "scripts"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))


def test_conf_text_contains_fixed_epoch_and_onehot_protocol(tmp_path: Path) -> None:
    from manual_pipeline.cindex import conf_text

    text = conf_text(
        study="tcga_kirc",
        scheme="inv_full_lm0_TCGA-KIRC",
        modality="clinic_cox",
        clinic_dir=tmp_path / "bank",
        split_dir=tmp_path / "split",
        results_base=tmp_path / "results",
        field_full=True,
        onehot_snapshot=tmp_path / "snapshot.json",
        onehot_fields='["a", "b"]',
        fixed_final_epoch=True,
        run_name="tcga_kirc__inv_full_lm0_TCGA-KIRC__landmark_0__id_deadbeef",
    )
    assert "ONEHOT_SNAPSHOT=" in text
    assert "ONEHOT_FIELDS=" in text
    assert "FIXED_FINAL_EPOCH=1" in text
    assert "RUN_NAME='tcga_kirc__inv_full_lm0_TCGA-KIRC__landmark_0__id_deadbeef'" in text


def test_split_id_to_case_id() -> None:
    from datasets.dataset_survival import split_id_to_case_id

    assert split_id_to_case_id("TCGA-B0-4810.svs") == "TCGA-B0-4810"
    assert split_id_to_case_id("TCGA-B0-4810") == "TCGA-B0-4810"


def test_inventory_onehot_bank_requires_snapshot() -> None:
    from datasets.dataset_survival import _require_fold_internal_onehot

    index = {"encoding_family": "onehot_rv"}
    with pytest.raises(ValueError, match="onehot_snapshot"):
        _require_fold_internal_onehot(index, SimpleNamespace(onehot_snapshot=None))
    _require_fold_internal_onehot(
        index, SimpleNamespace(onehot_snapshot="/tmp/snapshot.json"))
    _require_fold_internal_onehot(
        {"encoding_family": "prompt"}, SimpleNamespace(onehot_snapshot=None))


def test_metric_status_writer_keeps_nan_and_reason(tmp_path: Path) -> None:
    from utils.core_utils import _write_metrics_status

    path = tmp_path / "status.json"
    _write_metrics_status(path, {
        "ipcw": {"status": "not_estimable", "reason": "time range", "value": float("nan")},
        "cindex": {"status": "ok", "value": 0.5},
    })
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["ipcw"]["status"] == "not_estimable"
    assert payload["ipcw"]["reason"] == "time range"
    assert payload["cindex"]["value"] == 0.5


def _make_bin_factory(tmp_path: Path):
    from datasets.dataset_survival import SurvivalDatasetFactory
    import numpy as np
    import pandas as pd

    factory = SurvivalDatasetFactory.__new__(SurvivalDatasetFactory)
    factory.label_col = "survival_months"
    factory.censorship_var = "censorship"
    factory.n_bins = 2
    factory.eps = 1e-6
    factory.label_file = str(tmp_path / "labels.csv")
    factory.patients_df = pd.DataFrame({
        "case_id": ["a", "b", "c", "d", "heldout"],
        "survival_months": [1.0, 3.0, 5.0, 7.0, 2.0],
        "censorship": [0, 0, 0, 0, 0],
    })
    factory.label_data = factory.patients_df.copy()
    factory.num_classes = 4
    factory.bins = None
    factory.label_dict = {}
    factory.patient_data = {}
    factory._get_label_dict = SurvivalDatasetFactory._get_label_dict.__get__(factory)
    factory._get_patient_data = SurvivalDatasetFactory._get_patient_data.__get__(factory)
    factory._cls_ids_prep = SurvivalDatasetFactory._cls_ids_prep.__get__(factory)
    (tmp_path / "labels.csv").write_text("case_id\n", encoding="utf-8")
    return factory


def test_global_binning_uses_full_label_min_max_and_uncensored_qcut(tmp_path: Path) -> None:
    import numpy as np
    import pandas as pd

    factory = _make_bin_factory(tmp_path)
    uncensored_df = factory.patients_df[factory.patients_df["censorship"] < 1]
    factory._discretize_survival_months(1e-6, uncensored_df)

    bins = np.asarray(factory.bins, dtype=float)
    assert bins[0] == pytest.approx(1.0 - 1e-6)
    assert bins[-1] == pytest.approx(7.0 + 1e-6)
    _, expected = pd.qcut(
        uncensored_df["survival_months"], q=factory.n_bins, retbins=True, labels=False
    )
    assert np.allclose(bins[1:-1], np.asarray(expected, dtype=float)[1:-1])


def test_fixed_final_epoch_is_rejected_by_formal_entry() -> None:
    from utils.process_args import _process_args

    with pytest.raises(ValueError, match="fixed_final_epoch is retired"):
        _process_args(["--fixed_final_epoch"])


def test_step_rejects_fixed_final_epoch() -> None:
    from utils.core_utils import _step

    args = SimpleNamespace(fixed_final_epoch=True)
    with pytest.raises(ValueError, match="fixed_final_epoch is retired"):
        _step(0, args, None, None, None, None, None, None, None)


def test_clinic_cox_defaults_to_epoch_protocol_not_fixed() -> None:
    from utils.process_args import _process_args

    args = _process_args(["--modality", "clinic_cox", "--study", "tcga_hnsc"])
    assert args.fixed_final_epoch is False
    assert args.bag_loss == "cox_surv"
    assert args.max_epochs == 12
    assert args.seed == 0
    assert args.save_best_from_epoch == 10


def test_historical_fold_binning_helper_ignores_heldout_time(tmp_path: Path) -> None:
    # Historical helper coverage only: the formal clinical entry now always
    # uses whole-cohort bins and never sets fold_internal_binning=True.
    import numpy as np
    import pandas as pd

    factory = _make_bin_factory(tmp_path)
    all_splits = pd.DataFrame({
        "train": ["a", "b", "c", "d", None],
        "val": [None, None, None, None, "heldout"],
        "test": [None, None, None, None, "heldout"],
    })
    args = SimpleNamespace(results_dir=str(tmp_path))
    factory._fit_fold_bins(all_splits, 0, args)
    bins_2 = np.asarray(factory.bins, dtype=float).copy()
    train_labels_2 = factory.label_data.loc[
        factory.label_data["case_id"].isin(["a", "b", "c", "d"]), "label"
    ].tolist()

    factory.patients_df.loc[factory.patients_df["case_id"] == "heldout", "survival_months"] = 100.0
    factory.label_data.loc[factory.label_data["case_id"] == "heldout", "survival_months"] = 100.0
    factory._fit_fold_bins(all_splits, 0, args)
    bins_100 = np.asarray(factory.bins, dtype=float)
    train_labels_100 = factory.label_data.loc[
        factory.label_data["case_id"].isin(["a", "b", "c", "d"]), "label"
    ].tolist()
    assert np.array_equal(bins_2, bins_100)
    assert train_labels_2 == train_labels_100
    identity = json.loads((tmp_path / "bin_support_fold0.json").read_text(encoding="utf-8"))
    assert identity["out_of_support"]["test"] == ["heldout"]


def test_fold_binning_rejects_invalid_training_times(tmp_path: Path) -> None:
    import pandas as pd

    factory = _make_bin_factory(tmp_path)
    all_splits = pd.DataFrame({
        "train": ["a", "b", "c", "d", None],
        "val": [None, None, None, None, "heldout"],
        "test": [None, None, None, None, "heldout"],
    })
    factory.patients_df.loc[factory.patients_df["case_id"] == "a", "survival_months"] = float("nan")
    factory.label_data.loc[factory.label_data["case_id"] == "a", "survival_months"] = float("nan")
    with pytest.raises(ValueError, match="non-finite training times"):
        factory._fit_fold_bins(all_splits, 0, SimpleNamespace(results_dir=str(tmp_path)))


def test_historical_train_only_metadata_helper() -> None:
    # Historical helper coverage only: the formal _step path always uses the
    # legacy train+val+test censoring reference.
    import numpy as np
    import pandas as pd
    from types import SimpleNamespace
    from utils.core_utils import _extract_survival_metadata

    def loader(times, cens):
        return SimpleNamespace(dataset=SimpleNamespace(
            metadata=pd.DataFrame({"survival_months": times, "censorship": cens}),
            label_col="survival_months", censorship_var="censorship"))

    train = loader([1.0, 2.0], [0, 0])
    val = loader([3.0], [0])
    test = loader([4.0], [0])
    train_only = _extract_survival_metadata(train, val, test, include_val_test=False)
    legacy = _extract_survival_metadata(train, val, test, include_val_test=True)
    assert len(train_only["time"]) == 2
    assert len(legacy["time"]) == 4


def test_strict_metrics_rejects_nan_risk() -> None:
    import numpy as np
    from types import SimpleNamespace
    from utils.core_utils import _calculate_metrics

    with pytest.raises(ValueError, match="non-finite risk"):
        _calculate_metrics(
            SimpleNamespace(), None,
            SimpleNamespace(bins=np.asarray([0.0, 1.0, 2.0, 3.0, 4.0])),
            None,
            np.asarray([0.9, np.nan, 0.2]),
            np.asarray([0.0, 1.0, 0.0]),
            np.asarray([1.0, 2.0, 3.0]),
            None,
            strict_metrics=True,
            patient_ids=["a", "b", "c"],
        )


def test_summary_discrete_nll_out_of_support_is_estimable_for_risk_only(tmp_path: Path) -> None:
    import math
    import numpy as np
    import pandas as pd
    import torch
    from utils.core_utils import _summary
    from utils.loss_func import NLLSurvLoss

    class _Dataset:
        def __init__(self):
            self.metadata = pd.DataFrame({
                "slide_id": ["TCGA-XX-0001.svs", "TCGA-XX-0002.svs"],
                "survival_months": [10.0, 100.0],
                "censorship": [0.0, 0.0],
            })
            self.label_col = "survival_months"
            self.censorship_var = "censorship"
            self.split_key = "test"

        def __len__(self):
            return 2

    class _Loader:
        def __init__(self):
            self.dataset = _Dataset()

        def __iter__(self):
            batches = []
            for label, time in ((0.0, 10.0), (float("nan"), 100.0)):
                batches.append((
                    torch.zeros(1, 1),
                    torch.zeros(1, 2),
                    torch.tensor([label]),
                    torch.tensor([time]),
                    torch.tensor([0.0]),
                    ["clinical"],
                    torch.ones(1, dtype=torch.bool),
                ))
            return iter(batches)

    class _Model(torch.nn.Module):
        def forward(self, x_path=None, x_clinic=None, clinic_mask=None, return_attn=False):
            return torch.zeros(x_clinic.shape[0], 4)

    status_path = tmp_path / "metrics_status.json"
    output = _summary(
        SimpleNamespace(bag_loss="nll_surv", return_attn=False, alpha_surv=0.5),
        SimpleNamespace(bins=np.asarray([0.0, 1.0, 2.0, 3.0, 4.0])),
        _Model(),
        "mlp_clinic_mean",
        _Loader(),
        NLLSurvLoss(alpha=0.5),
        None,
        strict_metrics=True,
        metrics_status_path=str(status_path),
    )
    result = output[0]
    total_loss = output[7]
    assert math.isnan(total_loss)
    status = json.loads(status_path.read_text(encoding="utf-8"))
    assert status["loss"]["status"] == "not_estimable"
    assert len(result) == 2
    assert all("risk" in result[key] for key in result)


def test_audit_recompute_rejects_nan_and_length_mismatch() -> None:
    import numpy as np
    import audit_inventory_full_20261203 as audit

    value, reason = audit.recompute_c({
        "all_risk_scores": np.asarray([0.9, np.nan, 0.2]),
        "all_censorships": np.asarray([0.0, 1.0, 0.0]),
        "all_event_times": np.asarray([1.0, 2.0, 3.0]),
        "slide_ids": ["a", "b", "c"],
    })
    assert value is None and "non-finite risk" in reason
    value, reason = audit.recompute_c({
        "all_risk_scores": np.asarray([0.9, 0.2]),
        "all_censorships": np.asarray([0.0, 1.0, 0.0]),
        "all_event_times": np.asarray([1.0, 2.0, 3.0]),
    })
    assert value is None and "length mismatch" in reason


def test_audit_ipcw_context_marks_ambiguous_after_train_risk() -> None:
    import audit_inventory_full_20261203 as audit

    segment = (
        "Epoch: 0\nStart testing\nCollecting train risks for the cox Breslow baseline\n"
        "An error occured while computing c-index ipcw: x\n"
        "Final test c-index: 0.5\n"
    )
    counts = audit.classify_ipcw_errors(segment)
    assert counts["ambiguous_after_train_risk"] == 1
    assert counts["test_after_start"] == 0
