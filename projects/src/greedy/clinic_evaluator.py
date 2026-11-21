"""Real subset evaluator: slice Field Bank → Clinic_Analyzer → read c-index."""

from __future__ import annotations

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
        # 统一口径(2026-10-09):全链 max_epochs=12。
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
        bank = Path(field_bank_dir) if field_bank_dir else None
        if bank is None:
            raise ValueError("ClinicSubsetEvaluator 需要 field_bank_dir，才能确定 encoding 和 landmark_tag")
        self.field_bank_dir = bank
        inferred_encoding, inferred_tag = encoding_and_landmark_tag_from_path(bank)
        if bank.exists():
            loaded = load_field_bank(bank)
            self.encoding = loaded["encoding"]
        else:
            self.encoding = validate_encoding(inferred_encoding or "prompt")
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
        self.split_dir = Path(split_dir) if split_dir is not None else None
        self.label_file = Path(label_file) if label_file is not None else None
        self.results_dir_base = Path(results_dir_base) if results_dir_base is not None else None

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
        extra_args = list(self.extra_args)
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
