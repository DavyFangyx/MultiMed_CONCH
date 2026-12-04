#!/usr/bin/env python
"""实验三(单字段画像) SNN 线 conf 入队辅助。

为每个 OS 主集(有效事件 >= 100,从 label 患者集动态派生)生成 snn_clinic_flatten conf:
  prompt bank:  full(全字段) + solo_f{idx}(单字段) + del_f{idx}(全字段去掉该字段)  2n+1 臂
  onehot bank:  solo_f{idx}(稳健性;RUN_NAME 用 solo_oh_f{idx} 防与 prompt solo 撞目录) n 臂

机制口径:
  - 标签 = results/nested_lm0/labels/{study}__landmark_0.csv(实验一同款,记 SHA256)
  - 划分 = Clinic_Analyzer/data/splits/5foldcv/{study}/splits_*.csv(患者级、事件分层;不重生成)
  - 字段 = outputs/{DS}/field_bank/{prompt|onehot}/landmark_0/field_index.json 全部字段
  - solo/del 臂走 FIELD_TEMPLATE(本脚本物化仅含字段名单的 fields.json 到
    results/field_profile_lm0/field_lists/,与 work 臂同机制;evaluate.py 现场解析名单→位号,
    训练时切片 bank,不物化嵌入切片文件;run.sh 无 FIELD_IDX 键,已确认)
  - BANK_FP 按 Clinic_Analyzer/evaluate.py::_bank_fingerprint 同款公式计算
  - seed 0、max_epochs 12、5 折、prefer_val=True、wandb disabled
  - PYTHON_BIN 直指 SurvPGC env python(CONDA_ENV_NAME='无' 跳过 conda activate)

入队 Clinic_Analyzer/configs/os/queue/(与 MLP/Cox 线共享四桶,原子认领)。
执行: CUDA_VISIBLE_DEVICES=1 bash Clinic_Analyzer/scheduler.sh configs/os/queue
      (bg.sh 与 scheduler.sh 参数不匹配,直接用 scheduler.sh;见 run_config.json 命令记录)
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT, ROOT / "src"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from common.patient_set import main_datasets_by_label_events  # noqa: E402

RESULTS_BASE = ROOT / "results" / "field_profile_lm0"
FIELD_LISTS_DIR = RESULTS_BASE / "field_lists"
QUEUE_ROOT = ROOT / "Clinic_Analyzer" / "configs" / "os"
NESTED_LABELS = ROOT / "results" / "nested_lm0" / "labels"
SPLITS_ROOT = ROOT / "Clinic_Analyzer" / "data" / "splits" / "5foldcv"
BANK_ROOT = ROOT / "outputs"
PYTHON_BIN = "/data/fangyuxuan/miniconda3/envs/SurvPGC/bin/python"
EVENT_THRESHOLD = 100
MODALITY = "snn_clinic_flatten"
EXP_GROUP = "paper_lm0/runs"


def study_of(display_name: str) -> str:
    return display_name.replace("-", "_").lower()


def bank_fingerprint(fields: list[str]) -> str:
    """与 Clinic_Analyzer/evaluate.py::_bank_fingerprint 同款。"""
    blob = json.dumps(list(fields), ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]


def bank_dirs(ds: str, encoding: str):
    index = BANK_ROOT / ds / "field_bank" / encoding / "landmark_0" / "field_index.json"
    pt = BANK_ROOT / ds / "field_bank" / encoding / "landmark_0" / "embeddings" / "pt"
    if not index.exists() or not pt.is_dir():
        raise FileNotFoundError(f"{ds} {encoding} bank missing: {index}")
    fields = json.loads(index.read_text(encoding="utf-8"))["fields"]
    return pt, fields, bank_fingerprint(fields)


def write_field_list(arm: str, fields: list[str], bank_fp: str = "") -> Path:
    suffix = f"__id_{bank_fp}" if bank_fp else ""
    path = FIELD_LISTS_DIR / f"{arm}{suffix}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        path.write_text(
            json.dumps({"fields": list(fields)}, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    return path


def conf_text(*, study: str, ds: str, arm: str, run_arm: str, clinic_dir: Path,
              bank_fp: str, field_template: Path | None, field_full: bool) -> str:
    run_name = f"tcga_{study}__fp_{run_arm}_{ds}__landmark_0__id_{bank_fp}"
    lines = [
        "KIND=cindex",
        f"EXP_GROUP='{EXP_GROUP}'",
        f"RUN_NAME='{run_name}'",
        f"PRESET='{MODALITY}'",
        f"STUDY='{study}'",
        f"CLINIC_DIR_PATH='{clinic_dir}'",
        f"SPLIT_DIR_PATH='{SPLITS_ROOT / study}'",
        f"RESULTS_BASE='{RESULTS_BASE}'",
        "WANDB_MODE=disabled",
        "SEED=0",
        "MAX_EPOCHS=12",
        f"CONDA_ENV_NAME='无'",
        f"PYTHON_BIN='{PYTHON_BIN}'",
        f"BANK_FP='{bank_fp}'",
        f"LABEL_FILE_PATH='{NESTED_LABELS / (study + '__landmark_0.csv')}'",
    ]
    if field_full:
        lines.append("FIELD_FULL=1")
    else:
        lines.append(f"FIELD_TEMPLATE='{field_template}'")
    lines.append(f"# arm={arm}")
    return "\n".join(lines) + "\n"


def existing_conf(name: str) -> Path | None:
    for bucket in ("queue", "running", "done", "failed"):
        path = QUEUE_ROOT / bucket / name
        if path.exists():
            return path
    return None


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    datasets = main_datasets_by_label_events(EVENT_THRESHOLD)
    print(f"[fp-snn] OS 主集(有效事件>={EVENT_THRESHOLD}): {len(datasets)}")
    for ds in datasets:
        print(f"  - {ds}")

    manifest = {
        "experiment": "实验三_单字段画像 (SNN 线)",
        "dataset_derivation": {
            "function": "common.patient_set::main_datasets_by_label_events",
            "threshold": EVENT_THRESHOLD,
            "datasets": datasets,
        },
        "modality": MODALITY,
        "results_base": str(RESULTS_BASE),
        "exp_group": EXP_GROUP,
        "labels": {},
        "splits": {},
        "banks": {},
        "arms": {},
    }

    created = 0
    existing = 0
    for ds in datasets:
        study = study_of(ds)
        label = NESTED_LABELS / f"{study}__landmark_0.csv"
        if not label.exists():
            raise FileNotFoundError(f"label missing: {label}")
        manifest["labels"][study] = {"path": str(label), "sha256": sha256_file(label)}
        splits = sorted((SPLITS_ROOT / study).glob("splits_*.csv"))
        if len(splits) != 5:
            raise FileNotFoundError(f"{study}: expect 5 split files, got {len(splits)}")
        manifest["splits"][study] = {
            "dir": str(SPLITS_ROOT / study),
            "files": [p.name for p in splits],
        }

        pt_prompt, fields_prompt, fp_prompt = bank_dirs(ds, "prompt")
        pt_onehot, fields_onehot, fp_onehot = bank_dirs(ds, "onehot")
        if list(fields_prompt) != list(fields_onehot):
            raise ValueError(f"{ds}: prompt/onehot 字段名单不一致")
        manifest["banks"][ds] = {
            "prompt": {"n_fields": len(fields_prompt), "bank_fp": fp_prompt,
                       "clinic_dir": str(pt_prompt)},
            "onehot": {"n_fields": len(fields_onehot), "bank_fp": fp_onehot,
                       "clinic_dir": str(pt_onehot)},
        }
        n = len(fields_prompt)

        jobs = []
        # full
        jobs.append(("full", "full", pt_prompt, fp_prompt, None, True, "prompt"))
        for idx, field in enumerate(fields_prompt):
            arm = f"solo_f{idx}"
            tpl = write_field_list(f"{ds}/{arm}", [field], fp_prompt)
            jobs.append((arm, arm, pt_prompt, fp_prompt, tpl, False, "prompt"))
        for idx, field in enumerate(fields_prompt):
            arm = f"del_f{idx}"
            others = [f for j, f in enumerate(fields_prompt) if j != idx]
            tpl = write_field_list(f"{ds}/{arm}", others, fp_prompt)
            jobs.append((arm, arm, pt_prompt, fp_prompt, tpl, False, "prompt"))
        for idx, field in enumerate(fields_onehot):
            arm = f"solo_oh_f{idx}"   # RUN_NAME 与 prompt solo 区分,防同目录覆盖
            run_arm = f"solo_oh_f{idx}"
            tpl = write_field_list(f"{ds}/{arm}", [field], fp_onehot)
            jobs.append((arm, run_arm, pt_onehot, fp_onehot, tpl, False, "onehot"))

        manifest["arms"][ds] = {
            "n_fields": n,
            "prompt": 2 * n + 1,
            "onehot_solo": n,
            "total": 3 * n + 1,
        }

        for arm, run_arm, clinic_dir, bank_fp, tpl, full, encoding in jobs:
            if encoding == "prompt":
                name = f"fp_snn__{study}__{arm}__landmark_0__id_{bank_fp}.conf"
            else:
                name = f"fp_snn_oh__{study}__{arm}__landmark_0__id_{bank_fp}.conf"
            found = existing_conf(name)
            if found is not None:
                existing += 1
                continue
            text = conf_text(study=study, ds=ds, arm=arm, run_arm=run_arm,
                             clinic_dir=clinic_dir, bank_fp=bank_fp,
                             field_template=tpl, field_full=full)
            dest = QUEUE_ROOT / "queue" / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            flags = os.O_CREAT | os.O_EXCL | os.O_WRONLY
            try:
                fd = os.open(dest, flags, 0o644)
            except FileExistsError:
                existing += 1
                continue
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(text)
            created += 1

    (RESULTS_BASE / "snn").mkdir(parents=True, exist_ok=True)
    manifest_path = RESULTS_BASE / "snn" / "enqueue_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    total_arms = sum(m["total"] for m in manifest["arms"].values())
    print(f"[fp-snn] confs: created={created} existing={existing} "
          f"expected_total={total_arms}")
    print(f"[fp-snn] manifest -> {manifest_path}")
    print(f"[fp-snn] queue -> {QUEUE_ROOT / 'queue'}")
    print("[fp-snn] 执行: cd Clinic_Analyzer && CUDA_VISIBLE_DEVICES=1 "
          "nohup bash scheduler.sh configs/os/queue > logs/GPU1_scheduler.log 2>&1 &")
    return 0


if __name__ == "__main__":
    sys.exit(main())
