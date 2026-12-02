#!/usr/bin/env python3
"""字段实验 08 运行:每癌种 6 臂顺序执行(5 折/臂),evaluate.py 入口。

用法(每癌种一个进程,GPU 由执行前 nvidia-smi 选定,只选 0-3 中空闲卡):
  python3 scripts/field_signal_08_run.py --dataset TCGA-KIRC --gpu 0
  python3 scripts/field_signal_08_run.py --dataset TCGA_LIHC --gpu 3
同一癌种全部臂绑定同一张卡(CUDA_VISIBLE_DEVICES=--gpu)。

臂: PG(survpg_f,无 field_template) / PGC_full(survpgc_f,无 field_template=全 bank 行)
    / PGC_k(survpgc_f + --field_template=07 组文件),k∈{stage,grade,age,mol}

结果根: results/field_signal/Exp03_context_dependence/multimodal/ext02_pgc/runs/{study}__fs08__{arm}/{modality}/
日志:   results/field_signal/Exp03_context_dependence/multimodal/ext02_pgc/logs/{study}__fs08__{arm}.log
失败:   results/field_signal/Exp03_context_dependence/multimodal/ext02_pgc/{study}/failures.json
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INPUT_ROOT = ROOT / "outputs" / "field_signal" / "08_pgc_completion"
RESULT_ROOT = ROOT / "results" / "field_signal" / 'Exp03_context_dependence/multimodal/ext02_pgc'
ANALYZER_DIR = ROOT / "Clinic_Analyzer"
ANALYZER_PYTHON = "/data/fangyuxuan/miniconda3/envs/SurvPGC/bin/python"
LABEL_DIR = ROOT / "results" / "labels"
SPLIT_DIR_BASE = ANALYZER_DIR / "data" / "splits" / "5foldcv"
CLINICAL_DIR = ANALYZER_DIR / "data" / "datasets_csv" / "clinical_data"
EXP_GROUP = "field_signal/Exp03_context_dependence/multimodal/ext02_pgc/runs"

MODALITY_OF = {
    "PG": "survpg_f",
    **{f"PGC_{g}": "survpgc_f" for g in ("full", "stage", "grade", "age", "mol")},
}

# 与 07 完全一致的训练超参(固定评估口径)
TRAIN_ARGS = [
    "--task", "survival",
    "--n_classes", "4",
    "--type_of_path", "combine",
    "--num_patches", "4096",
    "--label_col", "survival_months",
    "--k", "5",
    "--k_start", "-1",
    "--k_end", "-1",
    "--which_splits", "5foldcv",
    "--max_epochs", "12",
    "--lr", "0.0005",
    "--seed", "0",
    "--opt", "radam",
    "--reg_type", "L2",
    "--batch_size", "1",
    "--bag_loss", "nll_surv",
    "--alpha_surv", "0.5",
    "--reg", "0.001",
    "--lr_scheduler", "cosine",
    "--warmup_epochs", "1",
    "--wandb_mode", "disabled",
    "--encoding_dim", "1024",
]


def build_command(study: str, arm: str, modality: str, group: str | None,
                  bank_dir: str, bank_fp: str) -> list[str]:
    clinic_dir = str(Path(bank_dir) / "embeddings" / "pt")
    cmd = [ANALYZER_PYTHON, "-u", "evaluate.py",
           "--clinic_dir", clinic_dir,
           "--modality", modality,
           "--exp_group", EXP_GROUP,
           "--run_name", f"{study}__fs08__{arm}",
           "--study", study,
           "--results_dir", str(ROOT / "results"),
           "--label_file", str(LABEL_DIR / f"{study}__landmark_0_slide.csv"),
           "--clinical_file", str(CLINICAL_DIR / f"{study}_clinical.csv"),
           "--split_dir", str(SPLIT_DIR_BASE / study),
           ]
    cmd += TRAIN_ARGS
    if group is not None:
        cmd += ["--field_template", str(INPUT_ROOT / "_placeholder_"),
                "--bank_fp", bank_fp]
        # 组文件真实路径在 run_arm 里从 manifest 读入(07 组文件,不改动)
    return cmd


def run_arm(study: str, ds: str, spec: dict, manifest: dict, gpu: str,
            log_dir: Path, failures: list) -> tuple[str, str | None, float, int]:
    arm, modality, group = spec["arm"], spec["modality"], spec["group"]
    tag = f"{study}__fs08__{arm}"
    cmd = build_command(study, arm, modality, group,
                        manifest["bank_dir"], manifest["bank_fp"])
    if group is not None:
        tpl = manifest["groups"][group]["template"]
        cmd = [tpl if x == str(INPUT_ROOT / "_placeholder_") else x for x in cmd]
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = gpu
    log_path = log_dir / f"{tag}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with open(log_path, "w", encoding="utf-8") as fh:
        fh.write(f"[cmd] {' '.join(cmd)}\n[env] CUDA_VISIBLE_DEVICES={gpu}\n")
        fh.flush()
        proc = subprocess.run(cmd, cwd=ANALYZER_DIR, env=env,
                              stdout=fh, stderr=subprocess.STDOUT)
    dt = time.time() - t0
    results_dir = None
    text = log_path.read_text(encoding="utf-8", errors="replace")
    for line in text.splitlines():
        if "results_dir=" in line and "done modality" in line:
            results_dir = line.split("results_dir=")[-1].strip()
    if proc.returncode != 0:
        failures = [f for f in failures if f.get("arm") != arm]
        failures.append({"arm": arm, "modality": modality, "group": group,
                         "returncode": proc.returncode, "log": str(log_path)})
        print(f"[{study}] FAIL {arm} rc={proc.returncode} elapsed={dt:.0f}s log={log_path}",
              flush=True)
        return arm, results_dir, dt, proc.returncode
    failures = [f for f in failures if f.get("arm") != arm]
    print(f"[{study}] OK   {arm} elapsed={dt:.0f}s results_dir={results_dir}", flush=True)
    return arm, results_dir, dt, proc.returncode


def arm_complete(study: str, arm: str) -> bool:
    d = RESULT_ROOT / "runs" / f"{study}__fs08__{arm}" / MODALITY_OF[arm]
    if not d.is_dir():
        return False
    for f in range(5):
        if not (d / f"split_{f}_results_val.pkl").is_file():
            return False
        if not (d / f"val_result_fold{f}.csv").is_file():
            return False
    return True


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, choices=["TCGA-KIRC", "TCGA_LIHC"])
    parser.add_argument("--gpu", required=True, help="本癌种全部臂绑定的 GPU 编号(执行前 nvidia-smi 选定)")
    parser.add_argument("--arms", default=None, help="只跑逗号分隔的子集(调试用)")
    parser.add_argument("--skip-existing", action="store_true",
                        help="5 折产物齐全的臂直接跳过(幂等重跑)")
    args = parser.parse_args()

    ds = args.dataset
    study = "tcga_kirc" if ds == "TCGA-KIRC" else "tcga_lihc"
    manifest = json.loads((INPUT_ROOT / ds / "arm_manifest.json").read_text(encoding="utf-8"))
    log_dir = RESULT_ROOT / "logs"
    failures_path = RESULT_ROOT / ds / "failures.json"
    failures_path.parent.mkdir(parents=True, exist_ok=True)
    if failures_path.exists():
        failures = json.loads(failures_path.read_text(encoding="utf-8"))
    else:
        failures = []

    specs = manifest["arms"]
    if args.arms:
        wanted = set(args.arms.split(","))
        specs = [s for s in specs if s["arm"] in wanted]
    if args.skip_existing:
        kept = [s for s in specs if not arm_complete(study, s["arm"])]
        skipped = [s["arm"] for s in specs if arm_complete(study, s["arm"])]
        if skipped:
            print(f"[run] {ds} 跳过已完成臂: {skipped}", flush=True)
        specs = kept
    print(f"[run] {ds} gpu={args.gpu} arms={[s['arm'] for s in specs]}", flush=True)

    ok, total, dt_sum = 0, 0, 0.0
    for spec in specs:
        total += 1
        arm, results_dir, dt, rc = run_arm(study, ds, spec, manifest, args.gpu,
                                           log_dir, failures)
        dt_sum += dt
        if rc == 0:
            ok += 1
        failures_path.write_text(json.dumps(failures, ensure_ascii=False, indent=2) + "\n",
                                 encoding="utf-8")
    print(f"[run] {ds} 完成 {ok}/{total} 臂, 总耗时 {dt_sum/60:.1f} min, "
          f"失败 {len(failures)} 见 {failures_path}", flush=True)
    return 0 if ok == total else 2


if __name__ == "__main__":
    sys.exit(main())
