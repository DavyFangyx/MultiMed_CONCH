"""字段实验 02（分期版本与诊断年份）:12 臂训练入口。

臂 A = [S, Y](bank 行 0,1);臂 B = [S, Y, V](bank 行 0,1,2)。
复用 ClinicSubsetEvaluator / evaluate_clinic_dir,产物全部落在隔离根:
  inputs : outputs/field_signal/02_stage_edition/
  results: results/field_signal/Exp01_field_effects/extensions/ext01_stage_edition/

运行环境:SurvPGC env python。GPU 由调用方用 CUDA_VISIBLE_DEVICES 指定。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
REPO_ROOT = PROJECT_ROOT.parent
SRC = PROJECT_ROOT / "src"

for path in (REPO_ROOT, SRC):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import pandas as pd

from common.paths import DEFAULT_CKPT
from greedy.clinic_evaluator import DEFAULT_CONCH_PYTHON, DEFAULT_SURVPGC_PYTHON, ClinicSubsetEvaluator
from greedy.data import default_analyzer_split_dir, load_analyzer_split_dir
from greedy.embeddings import subset_scheme_name

FIELD_S = "diagnoses[].ajcc_pathologic_stage"
FIELD_Y = "diagnoses[].year_of_diagnosis"
FIELD_V = "diagnoses[].ajcc_staging_system_edition"
FIELDS = [FIELD_S, FIELD_Y, FIELD_V]

DATASETS = ["TCGA-BRCA", "TCGA-KIRC", "TCGA-LUSC", "TCGA-SKCM", "TCGA-BLCA", "TCGA-LUAD"]
STUDY = {
    "TCGA-BRCA": "tcga_brca",
    "TCGA-KIRC": "tcga_kirc",
    "TCGA-LUSC": "tcga_lusc",
    "TCGA-SKCM": "tcga_skcm",
    "TCGA-BLCA": "tcga_blca",
    "TCGA-LUAD": "tcga_luad",
}
ARMS = {
    "A": [0, 1],
    "B": [0, 1, 2],
}

EXPERIMENT_ROOT = "field_signal/Exp01_field_effects/extensions/ext01_stage_edition"
INPUT_ROOT = PROJECT_ROOT / "outputs" / "field_signal" / "02_stage_edition"
RESULT_ROOT = PROJECT_ROOT / "results" / EXPERIMENT_ROOT

TRAIN_PARAMS = {
    "max_epochs": 12,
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
    "save_best_from_epoch": 10,
    "seed": 0,
    "modality": "mlp_clinic_flatten",
    "prefer_val": True,
}


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def dir_manifest(root: Path, glob: str = "*") -> list[dict]:
    out = []
    for path in sorted(root.glob(glob)):
        if path.is_file():
            out.append({"path": str(path.relative_to(PROJECT_ROOT)), "sha256": file_sha256(path)})
    return out


def env_record() -> dict:
    def py_info(exe: Path) -> dict:
        try:
            proc = subprocess.run(
                [str(exe), "-c", "import sys,platform;print(sys.version.split()[0]);import importlib.util as u;"
                 "print(importlib.util.find_spec('torch') and __import__('torch').__version__)"],
                capture_output=True, text=True, timeout=60,
            )
            lines = proc.stdout.strip().splitlines()
            return {"python": lines[0] if lines else None, "torch": lines[1] if len(lines) > 1 else None}
        except Exception as exc:
            return {"error": str(exc)}

    return {
        "host": platform.node(),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
        "survpgc_env": py_info(DEFAULT_SURVPGC_PYTHON),
        "conch_env": py_info(DEFAULT_CONCH_PYTHON),
        "sys_executable": sys.executable,
        "cwd": str(Path.cwd()),
    }


def fold_patients(dataset: str) -> dict:
    study = STUDY[dataset]
    split_dir = default_analyzer_split_dir(dataset)
    label = pd.read_csv(PROJECT_ROOT / "results" / "labels" / f"{study}__landmark_0.csv", low_memory=False)
    label_ids = set(label["case_id"].astype(str))
    label_events = {
        str(row["case_id"]): int(row["censorship"]) == 0
        for _, row in label.drop_duplicates("case_id").iterrows()
    }
    folds = {}
    union = set()
    for path in sorted(split_dir.glob("splits_*.csv")):
        df = pd.read_csv(path)
        fold = int(path.stem.split("_")[-1])
        train = [str(x) for x in df["train"].dropna().tolist()]
        val = [str(x) for x in df["val"].dropna().tolist()]
        test = [str(x) for x in df["test"].dropna().tolist()]
        union |= set(train) | set(val) | set(test)
        val_lab = [pid for pid in val if pid in label_ids]
        n_event = sum(1 for pid in val_lab if label_events.get(pid, False))
        folds[str(fold)] = {
            "train_ids": train,
            "val_ids": val,
            "test_ids": test,
            "val_in_label": val_lab,
            "n_val": len(val_lab),
            "n_event": n_event,
            "n_censored": len(val_lab) - n_event,
        }
    label_not_split = sorted(label_ids - union)
    split_not_label = sorted(union - label_ids)
    return {"folds": folds, "label_not_split": label_not_split, "split_not_label": split_not_label}


def build_evaluator(dataset: str, splits, split_dir: Path):
    bank_dir = INPUT_ROOT / dataset / "field_bank" / "prompt" / "landmark_0"
    label_file = PROJECT_ROOT / "results" / "labels" / f"{STUDY[dataset]}__landmark_0.csv"
    work_dir = INPUT_ROOT / dataset / "work"
    return ClinicSubsetEvaluator(
        dataset=dataset,
        fields=list(FIELDS),
        splits=splits,
        field_bank_dir=bank_dir,
        embeddings_root=INPUT_ROOT,
        work_dir=work_dir,
        modality=TRAIN_PARAMS["modality"],
        seed=TRAIN_PARAMS["seed"],
        max_epochs=TRAIN_PARAMS["max_epochs"],
        conch_python=DEFAULT_CONCH_PYTHON,
        analyzer_python=DEFAULT_SURVPGC_PYTHON,
        split_dir=split_dir,
        landmark_tag="landmark_0",
        label_file=label_file,
        results_dir_base=RESULT_ROOT,
    )


def run(args) -> None:
    datasets = args.datasets.split(",") if args.datasets else DATASETS
    arm_names = [a for a in args.arms.split(",") if a]
    unknown = [a for a in arm_names if a not in ARMS]
    if unknown:
        raise SystemExit(f"unknown arms: {unknown}")

    pre_run = {
        "experiment": "field_signal/02_stage_edition",
        "proposition": "控制诊断年份后,分期版本是否仍有预测增益(C(S+Y+V)-C(S+Y))",
        "fields_order": FIELDS,
        "arms": {name: [FIELDS[i] for i in ARMS[name]] for name in arm_names},
        "train_params": TRAIN_PARAMS,
        "env": env_record(),
        "ckpt": str(DEFAULT_CKPT),
        "ckpt_sha256": file_sha256(Path(DEFAULT_CKPT)),
        "datasets": {},
        "built_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    for dataset in datasets:
        study = STUDY[dataset]
        split_dir = default_analyzer_split_dir(dataset)
        bank_dir = INPUT_ROOT / dataset / "field_bank" / "prompt" / "landmark_0"
        orig_bank = PROJECT_ROOT / "outputs" / dataset / "field_bank" / "prompt" / "landmark_0"
        label_file = PROJECT_ROOT / "results" / "labels" / f"{study}__landmark_0.csv"
        pre_run["datasets"][dataset] = {
            "study": study,
            "split_dir": str(split_dir),
            "label_file": str(label_file),
            "label_sha256": file_sha256(label_file),
            "splits_sha256": {
                p.name: file_sha256(p) for p in sorted(split_dir.glob("splits_*.csv"))
            },
            "bank_dir": str(bank_dir),
            "bank_manifest": dir_manifest(bank_dir),
            "orig_bank_dir": str(orig_bank),
            "orig_bank_manifest": dir_manifest(orig_bank),
            "coverage": fold_patients(dataset),
        }
    RESULT_ROOT.mkdir(parents=True, exist_ok=True)
    gpu_tag = os.environ.get("CUDA_VISIBLE_DEVICES", "none")
    (RESULT_ROOT / f"run_config_gpu{gpu_tag}.json").write_text(
        json.dumps(pre_run, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"run_config_gpu{gpu_tag}.json 已写入(运行前记录) → {RESULT_ROOT}")

    arms_payload = {}
    for dataset in datasets:
        split_dir = default_analyzer_split_dir(dataset)
        splits = load_analyzer_split_dir(split_dir)
        evaluator = build_evaluator(dataset, splits, split_dir)
        for arm_name in arm_names:
            idx = ARMS[arm_name]
            scheme = subset_scheme_name(idx)
            print(f"[{dataset} arm {arm_name}] scheme={scheme} idx={idx}", flush=True)
            payload = evaluator.evaluate(idx)
            print(
                f"[{dataset} arm {arm_name}] c_index_mean={payload.get('c_index_mean')} "
                f"per_fold={payload.get('per_fold')}", flush=True,
            )
            job_log = INPUT_ROOT / dataset / "work" / "jobs" / f"{scheme}.json"
            if job_log.exists():
                job = json.loads(job_log.read_text(encoding="utf-8"))
                payload["cmd"] = job.get("cmd")
                payload["results_dir"] = job.get("results_dir")
            payload["gpu"] = os.environ.get("CUDA_VISIBLE_DEVICES", "")
            arms_payload[f"{dataset}__{arm_name}"] = payload

    gpu_tag = os.environ.get("CUDA_VISIBLE_DEVICES", "none")
    (RESULT_ROOT / f"arms_payload_gpu{gpu_tag}.json").write_text(
        json.dumps(arms_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"arms_payload_gpu{gpu_tag}.json → {RESULT_ROOT}")


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="字段实验 02 臂训练")
    parser.add_argument("--datasets", default=None, help="逗号分隔;默认 6 个固定癌种")
    parser.add_argument("--arms", default="A,B", help="A / B / A,B")
    run(parser.parse_args(argv))


if __name__ == "__main__":
    main()
