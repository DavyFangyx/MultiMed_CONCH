"""字段实验 02:合并双 GPU 进程的运行前记录 + 训练结果 + 核对/bootstrap 为最终交付。

只写 results/field_signal/Exp01_field_effects/extensions/ext01_stage_edition/。运行环境:SurvPGC env python。
"""

from __future__ import annotations

import json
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

RESULT_ROOT = PROJECT_ROOT / "results" / "field_signal" / 'Exp01_field_effects/extensions/ext01_stage_edition'


def main() -> None:
    pre_run_files = sorted(RESULT_ROOT.glob("run_config_gpu*.json"))
    merged = {"experiment": "field_signal/02_stage_edition", "datasets": {}}
    arms = {}
    for path in pre_run_files:
        part = json.loads(path.read_text(encoding="utf-8"))
        for key in ("proposition", "fields_order", "arms", "train_params", "ckpt", "ckpt_sha256"):
            if key in part:
                merged[key] = part[key]
        merged["datasets"].update(part.get("datasets") or {})
        env = part.get("env") or {}
        gpu = env.get("cuda_visible_devices", "?")
        merged.setdefault("env_by_gpu", {})[f"gpu{gpu}"] = env
    for path in sorted(RESULT_ROOT.glob("arms_payload_gpu*.json")):
        arms.update(json.loads(path.read_text(encoding="utf-8")))
    merged["env_by_gpu"] = dict(sorted(merged["env_by_gpu"].items()))
    merged["built_at"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    verify = json.loads((RESULT_ROOT / "verify_report.json").read_text(encoding="utf-8"))
    summary = pd.read_csv(RESULT_ROOT / "summary.csv").to_dict(orient="records")
    folds = pd.read_csv(RESULT_ROOT / "folds.csv").to_dict(orient="records")

    merged["post_run"] = {
        "completed_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "gpu_policy": "用户指定 GPU 限定 3/5/6/7;本实验使用空闲的 3 与 5",
        "arms": arms,
        "verification": verify,
        "summary": summary,
        "folds": folds,
        "deliverables": {
            "summary_csv": "results/field_signal/Exp01_field_effects/extensions/ext01_stage_edition/summary.csv",
            "folds_csv": "results/field_signal/Exp01_field_effects/extensions/ext01_stage_edition/folds.csv",
            "run_config_json": "results/field_signal/Exp01_field_effects/extensions/ext01_stage_edition/run_config.json",
        },
        "rerun_commands": {
            "build_bank": (
                "/data/fangyuxuan/miniconda3/envs/conch/bin/python "
                "scripts/field_experiment_02/build_bank.py"
            ),
            "train_gpu3": (
                "CUDA_VISIBLE_DEVICES=3 /data/fangyuxuan/miniconda3/envs/SurvPGC/bin/python "
                "scripts/field_experiment_02/run_arms.py "
                "--datasets TCGA-BRCA,TCGA-KIRC,TCGA-LUSC --arms A,B"
            ),
            "train_gpu5": (
                "CUDA_VISIBLE_DEVICES=5 /data/fangyuxuan/miniconda3/envs/SurvPGC/bin/python "
                "scripts/field_experiment_02/run_arms.py "
                "--datasets TCGA-SKCM,TCGA-BLCA,TCGA-LUAD --arms A,B"
            ),
            "analyze": (
                "/data/fangyuxuan/miniconda3/envs/SurvPGC/bin/python "
                "scripts/field_experiment_02/analyze.py"
            ),
        },
    }
    (RESULT_ROOT / "run_config.json").write_text(
        json.dumps(merged, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"run_config.json 已合并 → {RESULT_ROOT / 'run_config.json'}")


if __name__ == "__main__":
    main()
