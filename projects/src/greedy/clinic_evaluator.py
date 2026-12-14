"""Real subset evaluator: slice Field Bank → Clinic_Analyzer → read c-index."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from common.paths import (
    PROJECT_ROOT,
    conda_env_python,
    dataset_greedy_dir,
    encoding_and_landmark_tag_from_path,
    experiment_from_path,
    require_landmark_tag,
    validate_encoding,
)

from .clinic import evaluate_clinic_dir
from .data import load_field_bank
from .embeddings import materialize_subset_embeddings_with_python, subset_embedding_dir, subset_scheme_name

DEFAULT_CONCH_PYTHON = conda_env_python("conch", "CONCH_PYTHON")
DEFAULT_SURVPGC_PYTHON = conda_env_python("SurvPGC", "SURVPGC_PYTHON")


class ClinicSubsetEvaluator:
    def __init__(
        self,
        dataset: str,
        fields: list[str],
        splits,
        *,
        field_bank_dir: Path | str | None = None,
        embeddings_root: Path | str | None = None,
        work_dir: Path | str | None = None,
        modality: str = "mlp_clinic_flatten",
        seed: int = 0,
        for_test: bool = False,
        # MLP/SNN 统一 max_epochs=12；clinic Cox 使用训练目标收敛拟合。
        max_epochs: int | None = 12,
        conch_python: Path | str | None = None,
        analyzer_python: Path | str | None = None,
        analyzer_dir: Path | str | None = None,
        extra_args: list[str] | None = None,
        overwrite_embeddings: bool = False,
        split_dir: Path | str | None = None,
        landmark_tag: str | None = None,
        experiment: str | None = None,
        exp_group: str | None = None,
        label_file: Path | str | None = None,
        results_dir_base: Path | str | None = None,
        strategy_spec=None,
        strategy_snapshot: Path | str | None = None,
        strategy_inventory: Path | str | None = None,
        strategy_pool: str = "formal",
    ):
        self.dataset = dataset
        self.fields = list(fields)
        if splits is None:
            self.splits = []
        elif isinstance(splits, (list, tuple)):
            self.splits = list(splits)
        else:
            self.splits = [splits]
        self.split = self.splits[0] if self.splits else splits
        bank = Path(field_bank_dir).resolve() if field_bank_dir else None
        if bank is None:
            raise ValueError("ClinicSubsetEvaluator 需要 field_bank_dir，才能确定 encoding 和 landmark_tag")
        self.field_bank_dir = bank
        inferred_encoding, inferred_tag = encoding_and_landmark_tag_from_path(bank)
        if bank.exists():
            loaded = load_field_bank(bank)
            self.encoding = loaded["encoding"]
            self.bank_index = loaded["index"]
        else:
            self.encoding = validate_encoding(inferred_encoding or "prompt")
            self.bank_index = {}
        self.inventory_onehot = (
            self.bank_index.get("encoding_family") in {"onehot_rv", "ordinary_rv"}
            and bool(self.bank_index.get("snapshot_path"))
        )
        self.inventory_prompt = (
            self.bank_index.get("encoding_family") in {"prompt_rv", "prompt_r3"}
            and bool(self.bank_index.get("inventory"))
        )
        self.landmark_tag = require_landmark_tag(landmark_tag or inferred_tag)
        self.experiment = experiment if experiment is not None else experiment_from_path(bank)
        self.kind = "univariate" if str(exp_group or "").find("univariate") >= 0 else "greedy"
        self.exp_group = exp_group
        self.embeddings_root = Path(embeddings_root or (PROJECT_ROOT / "outputs"))
        self.work_dir = Path(
            work_dir
            or dataset_greedy_dir(
                dataset, self.encoding, self.landmark_tag, experiment=self.experiment
            )
        )
        self.modality = modality
        self.seed = int(seed)
        self.for_test = bool(for_test)
        self.max_epochs = max_epochs
        self.conch_python = Path(conch_python or DEFAULT_CONCH_PYTHON)
        self.analyzer_python = Path(analyzer_python or DEFAULT_SURVPGC_PYTHON)
        self.analyzer_dir = analyzer_dir
        self.extra_args = list(extra_args or [])
        self.overwrite_embeddings = bool(overwrite_embeddings)
        self.split_dir = Path(split_dir).resolve() if split_dir is not None else None
        self.label_file = Path(label_file).resolve() if label_file is not None else None
        self.results_dir_base = Path(results_dir_base).resolve() if results_dir_base is not None else None
        self.strategy_spec = strategy_spec
        self.strategy_snapshot = Path(strategy_snapshot).resolve() if strategy_snapshot else None
        self.strategy_inventory = Path(strategy_inventory).resolve() if strategy_inventory else None
        self.strategy_pool = strategy_pool

    def _strategy_fold_fields(self, subset_fields: list[str], split_dir: Path, k: int) -> dict[int, list[str]]:
        """Fit the declared strategy separately on each fold's training patients."""
        if self.strategy_spec is None:
            return {fold: list(subset_fields) for fold in range(k)}
        if self.strategy_snapshot is None or self.strategy_inventory is None:
            raise ValueError("strategy-based evaluation requires snapshot and inventory")
        from common.field_policy import apply_strategy
        from common.paths import PROJECT_ROOT
        from discovery.candidate_pool import compute_field_stats, read_registry, resolve_candidate_pool
        from field_graph.data import load_snapshot

        spec = self.strategy_spec
        base_pool_name = "research" if spec.include_management else self.strategy_pool
        base = resolve_candidate_pool(
            self.dataset, inventory_dir=self.strategy_inventory, pool=base_pool_name,
        )
        snapshot_path = Path(self.strategy_snapshot)
        if not snapshot_path.is_absolute():
            snapshot_path = PROJECT_ROOT / snapshot_path
        snapshot = load_snapshot(snapshot_path)
        rows = read_registry(self.strategy_inventory, self.dataset)
        files = sorted(split_dir.glob("splits_*.csv"))[:k]
        if len(files) != k:
            raise FileNotFoundError(f"expected {k} split files under {split_dir}, got {len(files)}")
        fold_fields: dict[int, list[str]] = {}
        for fold, path in enumerate(files):
            with path.open("r", encoding="utf-8-sig", newline="") as handle:
                rows_in_fold = list(csv.DictReader(handle))
            split_ids: dict[str, list[str]] = {}
            for column in ("train", "val", "test"):
                ids = [str(row.get(column, "")).strip() for row in rows_in_fold]
                ids = [pid for pid in ids if pid]
                if len(set(ids)) != len(ids):
                    raise ValueError(f"fold {fold} {column} contains duplicate patients: {path}")
                split_ids[column] = ids
            train_ids = split_ids["train"]
            if not train_ids:
                raise ValueError(f"fold {fold} has no training patients: {path}")
            # Validation and test may intentionally coincide in this pipeline;
            # training must be isolated from both.
            for left, right in (("train", "val"), ("train", "test")):
                overlap = set(split_ids[left]) & set(split_ids[right])
                if overlap:
                    raise ValueError(
                        f"fold {fold} {left}/{right} overlap: {sorted(overlap)[:20]}"
                    )
            stats = compute_field_stats(snapshot, train_ids, base.fields)
            result = apply_strategy(spec, rows, stats=stats)
            allowed = set(result["fields"])
            fields = [field for field in subset_fields if field in allowed]
            if not fields:
                raise ValueError(
                    f"strategy excludes every selected field in fold {fold}; "
                    "the subset is not evaluable under this strategy"
                )
            fold_fields[fold] = fields
        return fold_fields

    def evaluate(self, subset_idx) -> dict:
        idx = [int(i) for i in list(subset_idx)]
        if not idx:
            return {
                "c_index_mean": 0.5,
                "c_index_std": 0.0,
                "per_fold": [0.5],
                "subset_idx": [],
                "scheme": "G0_empty",
                "empty": True,
            }

        if self.split_dir is None:
            raise ValueError("ClinicSubsetEvaluator requires an existing split_dir of splits_*.csv")
        split_dir = Path(self.split_dir)
        if self.splits:
            k = len(self.splits)
        else:
            split_files = sorted(split_dir.glob("splits_*.csv"))
            if not split_files:
                raise FileNotFoundError(f"no splits_*.csv files under {split_dir}")
            k = len(split_files)

        scheme = subset_scheme_name(idx)
        if self.modality == "clinic_cox":
            # Keep the converged linear Cox protocol separate from old
            # 12-epoch neural Cox result directories.
            scheme = f"{scheme}__coxconv_l2_0.001"
        extra_args = list(self.extra_args)
        if self.strategy_spec is not None:
            # Per-fold strategy: each fold's allowed fields are fitted on that
            # fold's training patients; the physical row map changes per fold.
            scheme = f"{scheme}__strat_{self.strategy_spec.strategy_id}_v{self.strategy_spec.version}"
            clinic_dir = Path(self.field_bank_dir) / "embeddings" / "pt"
            subset_fields = [self.fields[i] for i in idx]
            fold_fields = self._strategy_fold_fields(subset_fields, split_dir, k)
            if self.inventory_onehot:
                mapping = {str(fold): fields for fold, fields in fold_fields.items()}
                extra_args.extend([
                    "--onehot_snapshot", str(self.strategy_snapshot),
                    "--onehot_fields_by_fold", json.dumps(mapping, ensure_ascii=False),
                ])
            else:
                from discovery.candidate_pool import physical_rows_for_fields

                mapping = {
                    str(fold): physical_rows_for_fields(self.bank_index, fields)
                    for fold, fields in fold_fields.items()
                }
                extra_args.extend(["--field_idx_by_fold", json.dumps(mapping, ensure_ascii=False)])
            if self.strategy_spec.include_management or self.strategy_pool == "research":
                extra_args.append("--allow_management_fields")
        elif self.inventory_prompt:
            # Inventory prompt bank (R/V two rows per logical field): reference
            # the bank and pass physical row indices instead of materializing a
            # subset copy.  Materialized subsets would land in the legacy
            # outputs/{ds}/greedy subsets tree and could overwrite old-bank
            # subsets that share the same index scheme.
            scheme = f"{scheme}__rv2"
            clinic_dir = Path(self.field_bank_dir) / "embeddings" / "pt"
            subset_fields = [self.fields[i] for i in idx]
            from discovery.candidate_pool import physical_rows_for_fields

            rows = physical_rows_for_fields(self.bank_index, subset_fields)
            extra_args.extend(["--field_idx", ",".join(str(row) for row in rows)])
        elif self.inventory_onehot:
            # Training-side one-hot/ordinary: the encoder is fitted per training
            # split inside Clinic_Analyzer, so no prefit subset matrix is
            # materialized.
            family = str(self.bank_index.get("encoding_family") or "")
            suffix = "ordfit" if family == "ordinary_rv" else "ohfit"
            scheme = f"{scheme}__{suffix}"
            clinic_dir = Path(self.field_bank_dir) / "embeddings" / "pt"
            subset_fields = [self.fields[i] for i in idx]
            extra_args.extend([
                "--onehot_snapshot", str(self.bank_index["snapshot_path"]),
                "--onehot_fields", json.dumps(subset_fields, ensure_ascii=False),
            ])
        else:
            clinic_dir = subset_embedding_dir(
                self.dataset,
                scheme,
                self.embeddings_root,
                encoding=self.encoding,
                landmark_tag=self.landmark_tag,
                experiment=self.experiment,
            )
            materialize_subset_embeddings_with_python(
                self.conch_python,
                self.field_bank_dir,
                idx,
                clinic_dir,
                fields=self.fields,
                overwrite=self.overwrite_embeddings,
            )

        run_tag = scheme
        job_log = self.work_dir / "jobs" / f"{run_tag}.json"
        if self.label_file is not None:
            extra_args.extend(["--label_file", str(self.label_file)])
        payload = evaluate_clinic_dir(
            clinic_dir,
            dataset=self.dataset,
            scheme=run_tag,
            modality=self.modality,
            exp_group=self.exp_group,
            python_exe=self.analyzer_python,
            analyzer_dir=self.analyzer_dir,
            k=k,
            k_start=0,
            k_end=k,
            split_dir=split_dir,
            max_epochs=self.max_epochs,
            seed=self.seed,
            extra_args=extra_args,
            prefer_val=not self.for_test,
            reuse=True,
            job_log=job_log,
            results_dir_base=self.results_dir_base,
            encoding=self.encoding,
            landmark_tag=self.landmark_tag,
            experiment=self.experiment,
            kind=self.kind,
            min_folds=k,
        )
        payload["subset_idx"] = idx
        payload["scheme"] = scheme
        payload["clinic_dir"] = str(clinic_dir)
        payload["n_params"] = len(idx)
        return payload


def make_clinic_evaluator_factory(
    dataset: str,
    fields: list[str],
    field_bank_dir: Path | str,
    work_dir: Path | str,
    modality: str = "mlp_clinic_flatten",
    # 统一口径(2026-10-09):全链 max_epochs=12。
    max_epochs: int | None = 12,
    conch_python: Path | str | None = None,
    analyzer_python: Path | str | None = None,
    extra_args: list[str] | None = None,
    split_dir: Path | str | None = None,
    landmark_tag: str | None = None,
    experiment: str | None = None,
    exp_group: str | None = None,
):
    def factory(split, seed=0, for_test=False):
        return ClinicSubsetEvaluator(
            dataset=dataset,
            fields=fields,
            splits=split,
            field_bank_dir=field_bank_dir,
            work_dir=work_dir,
            modality=modality,
            seed=seed,
            for_test=for_test,
            max_epochs=max_epochs,
            conch_python=conch_python,
            analyzer_python=analyzer_python,
            extra_args=extra_args,
            split_dir=split_dir,
            landmark_tag=landmark_tag,
            experiment=experiment,
            exp_group=exp_group,
        )

    return factory
