#!/usr/bin/env python3
"""字段实验 09 执行入口:物化 4 臂子集并训练(复用 evaluate_clinic_dir)。

臂(每癌种):A=[F*];B=[F* + 其余诊断编码(字典序)]。合计 4 臂 × 5 折 = 20 训练折。
训练结果只写 results/field_signal/Exp01_field_effects/extensions/ext06_diagnosis_codes/。

运行环境:SurvPGC env python;CUDA_VISIBLE_DEVICES 由调用方设置(本次纯 CPU 置空)。
"""

from __future__ import annotations

import json
import os
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC = PROJECT_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import torch

from common.paths import conda_env_python
from greedy.clinic import evaluate_clinic_dir
from greedy.embeddings import materialize_subset_embeddings_with_python, subset_embedding_dir, subset_scheme_name

OUT_ROOT = PROJECT_ROOT / "outputs" / "field_signal" / "09_diagnosis_codes"
RESULTS_BASE = PROJECT_ROOT / "results" / "field_signal" / 'Exp01_field_effects/extensions/ext06_diagnosis_codes'
ANALYZER_DIR = PROJECT_ROOT / "Clinic_Analyzer"

DATASETS = [
    {
        "dataset": "TCGA-LUSC",
        "study": "tcga_lusc",
        "arms": [
            {"label": "arm_A", "idx": [0], "fields": ["diagnoses[].tissue_or_organ_of_origin"]},
            {
                "label": "arm_B",
                "idx": [0, 1],
                "fields": [
                    "diagnoses[].tissue_or_organ_of_origin",
                    "diagnoses[].icd_10_code",
                ],
            },
        ],
    },
    {
        "dataset": "TCGA-LAML",
        "study": "tcga_laml",
        "arms": [
            {"label": "arm_A", "idx": [0], "fields": ["diagnoses[].primary_diagnosis"]},
            {
                "label": "arm_B",
                "idx": [0, 1, 2],
                "fields": [
                    "diagnoses[].primary_diagnosis",
                    "diagnoses[].icd_10_code",
                    "diagnoses[].morphology",
                ],
            },
        ],
    },
]

FIXED_EXTRA_ARGS = [
    "--batch_size", "1",
    "--opt", "radam",
    "--lr", "0.0005",
    "--reg_type", "L2",
    "--reg", "0.001",
    "--bag_loss", "nll_surv",
    "--n_classes", "4",
    "--alpha_surv", "0.5",
    "--lr_scheduler", "cosine",
    "--warmup_epochs", "1",
    # weighted_sample 默认 false;wandb_mode=disabled 由 evaluate_clinic_dir 传
]


def main() -> int:
    started = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    conch_python = conda_env_python("conch", "CONCH_PYTHON")
    survpgc_python = conda_env_python("SurvPGC", "SURVPGC_PYTHON")
    print(f"[run] conch_python={conch_python}")
    print(f"[run] survpgc_python={survpgc_python}")
    print(f"[run] torch={torch.__version__} CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')}")

    runs = []
    for spec in DATASETS:
        dataset = spec["dataset"]
        study = spec["study"]
        iso_bank_dir = OUT_ROOT / dataset / "field_bank" / "prompt" / "landmark_0"
        split_dir = PROJECT_ROOT / "Clinic_Analyzer" / "data" / "splits" / "5foldcv" / study
        for arm in spec["arms"]:
            real_scheme = subset_scheme_name(arm["idx"])
            clinic_dir = subset_embedding_dir(
                dataset,
                real_scheme,
                OUT_ROOT,
                encoding="prompt",
                landmark_tag="landmark_0",
                experiment="",
            )
            mat = materialize_subset_embeddings_with_python(
                conch_python,
                iso_bank_dir,
                arm["idx"],
                clinic_dir,
                fields=arm["fields"],
                overwrite=False,
            )
            print(
                f"[run] 物化 {dataset}/{arm['label']} -> {clinic_dir} "
                f"(n={mat.get('n_patients')}, fields={mat.get('n_fields')}, skipped={mat.get('skipped')})"
            )

            job_log = OUT_ROOT / "jobs" / f"{dataset}__{arm['label']}.json"
            # exp_group 留空走嵌套约定(与 03 一致):
            # results/field_signal/Exp01_field_effects/extensions/ext06_diagnosis_codes/greedy/prompt/landmark_0/{dataset}/runs/{arm}/mlp_clinic_flatten
            payload = evaluate_clinic_dir(
                clinic_dir,
                dataset=dataset,
                scheme=arm["label"],
                modality="mlp_clinic_flatten",
                exp_group="",
                python_exe=survpgc_python,
                analyzer_dir=ANALYZER_DIR,
                k=5,
                k_start=0,
                k_end=5,
                split_dir=split_dir,
                max_epochs=12,
                seed=0,
                extra_args=list(FIXED_EXTRA_ARGS),
                prefer_val=True,
                reuse=True,
                job_log=job_log,
                results_dir_base=RESULTS_BASE,
                encoding="prompt",
                landmark_tag="landmark_0",
                experiment="",
                kind="greedy",
                min_folds=5,
            )
            runs.append(
                {
                    "dataset": dataset,
                    "study": study,
                    "arm": arm["label"],
                    "fields": arm["fields"],
                    "bank_rows": arm["idx"],
                    "clinic_dir": str(clinic_dir),
                    "scheme_materialized": real_scheme,
                    "results_dir": payload.get("results_dir"),
                    "c_index_mean": payload.get("c_index_mean"),
                    "c_index_std": payload.get("c_index_std"),
                    "per_fold": payload.get("per_fold"),
                    "source": payload.get("source"),
                    "skipped": payload.get("skipped", False),
                    "job_log": str(job_log),
                }
            )
            print(
                f"[run] {dataset}/{arm['label']} C={payload.get('c_index_mean')} "
                f"per_fold={payload.get('per_fold')} skipped={payload.get('skipped', False)}"
            )

    summary = {
        "started_at": started,
        "environment": {
            "python": sys.executable,
            "python_version": platform.python_version(),
            "torch": torch.__version__,
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        },
        "fixed_training_params": {
            "modality": "mlp_clinic_flatten",
            "max_epochs": 12,
            "seed": 0,
            "batch_size": 1,
            "opt": "radam",
            "lr": 0.0005,
            "reg_type": "L2",
            "reg": 0.001,
            "bag_loss": "nll_surv",
            "n_classes": 4,
            "alpha_surv": 0.5,
            "lr_scheduler": "cosine",
            "warmup_epochs": 1,
            "weighted_sample": False,
            "wandb_mode": "disabled",
            "save_best_from_epoch": 10,
            "results_dir_base": str(RESULTS_BASE),
        },
        "runs": runs,
    }
    out_path = OUT_ROOT / "runs.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2, default=str)
        f.write("\n")
    print(f"[run] 完成 -> {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
