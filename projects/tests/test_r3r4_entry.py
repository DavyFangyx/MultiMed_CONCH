from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("networkx")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
for _path in (PROJECT_ROOT / "src", PROJECT_ROOT / "Clinic_Analyzer"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from datasets.dataset_survival import SurvivalDataset, SurvivalDatasetFactory  # noqa: E402


def _fixture_paths() -> tuple[Path, Path, Path, Path]:
    bank_root = PROJECT_ROOT / "results" / "r3r4_smoke_banks_20261203"
    return (
        PROJECT_ROOT / "results/field_pool_snapshots_20261202_RSTATE/research/TCGA-KIRC/snapshot.json",
        bank_root / "onehot_r",
        bank_root / "onehot_full",
        bank_root / "prompt_r",
    )


def test_real_onehot_r_only_entry_refits_three_state_without_v(tmp_path) -> None:
    snapshot_path, onehot_r, onehot_full, _ = _fixture_paths()
    snapshot = json.loads(snapshot_path.read_text(encoding="utf-8"))
    fold = snapshot["folds"][0]
    n_rows = max(len(fold["train"]), len(fold["test"]))
    def column(values):
        return list(values) + [None] * (n_rows - len(values))
    splits = pd.DataFrame({
        "train": column(fold["train"]),
        "val": column(fold["test"]),
        "test": column(fold["test"]),
    })
    field = "demographic.age_at_index"
    factory = object.__new__(SurvivalDatasetFactory)
    factory._verified_onehot_snapshots = {}

    def run(bank: Path) -> dict:
        args = SimpleNamespace(
            clinic_dir=str(bank / "embeddings" / "pt"),
            onehot_snapshot=str(snapshot_path),
            onehot_fields=json.dumps([field]),
            field_idx=None,
            results_dir=str(tmp_path / bank.name),
            allow_management_fields=False,
        )
        rows = factory._prepare_onehot_rows(args, splits, 0)
        assert rows is not None
        assert args._onehot_encoding_family in {"onehot_r3", "onehot_rv"}
        assert args._onehot_num_tokens == 1
        return {
            "family": args._onehot_encoding_family,
            "width": args._onehot_feat_dim,
            "has_v": args._onehot_has_v,
            "rows": len(rows),
            "identity": args._onehot_fit_identity,
        }

    r_only = run(onehot_r)
    full = run(onehot_full)
    assert r_only["family"] == "onehot_r3" and r_only["width"] == 2 and not r_only["has_v"]
    assert full["family"] == "onehot_rv" and full["width"] == 4 and full["has_v"]
    assert r_only["identity"]["fit_equals_train_case_set"] is True
    assert r_only["identity"]["r_projection"] == "three_state"


def test_real_onehot_r_only_rejects_missing_fold_snapshot() -> None:
    _, onehot_r, _, _ = _fixture_paths()
    factory = object.__new__(SurvivalDatasetFactory)
    args = SimpleNamespace(
        clinic_dir=str(onehot_r / "embeddings" / "pt"),
        onehot_snapshot=None,
        onehot_fields=json.dumps(["demographic.age_at_index"]),
        field_idx=None,
        allow_management_fields=False,
        legacy_bank=False,
        _evaluate_entry=False,
    )
    with pytest.raises(ValueError, match="onehot_r3"):
        factory._validate_inventory_clinic_input(args)


def test_real_prompt_r_only_entry_has_no_v_row() -> None:
    snapshot_path, _, _, prompt_r = _fixture_paths()
    snapshot = json.loads(snapshot_path.read_text(encoding="utf-8"))
    patient = str(snapshot["patients"][0])
    dataset = object.__new__(SurvivalDataset)
    dataset.clinic_rows = None
    dataset.field_idx = None
    dataset._feature_path_cache = {}
    matrix, mask = dataset._load_clinic_embs_from_prompt(
        str(prompt_r / "embeddings" / "pt"), [patient], case_id=patient
    )
    assert matrix.shape == (1, 512)
    assert mask.tolist() == [True]
    full_dir = PROJECT_ROOT / "results/r3r4_smoke_banks_20261203/prompt_full/embeddings/pt"
    full_matrix, full_mask = dataset._load_clinic_embs_from_prompt(
        str(full_dir), [patient], case_id=patient
    )
    assert full_matrix.shape == (2, 512)
    assert full_mask.tolist() == [True, True]
