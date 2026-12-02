#!/usr/bin/env python3
"""字段实验 07 运行:每癌种 14 臂顺序执行(5 折/臂),evaluate.py 入口。

用法(每癌种一个进程,由用户指定 GPU):
  python3 scripts/field_signal_07_run.py --dataset TCGA-KIRC --gpu 3
  python3 scripts/field_signal_07_run.py --dataset TCGA_LIHC --gpu 1
  C_k 上下文臂用 CUDA_VISIBLE_DEVICES="" 纯 CPU;其余臂绑定 --gpu 指定的卡
  (07 文档:同一癌种全部配对臂绑定同一设备)。

结果根: results/field_signal/Exp03_context_dependence/multimodal/ext01_background/runs/{study}__fs07__{arm}/{modality}/
日志:   results/field_signal/Exp03_context_dependence/multimodal/ext01_background/logs/{study}__fs07__{arm}.log
失败:   results/field_signal/Exp03_context_dependence/multimodal/ext01_background/{study}/failures.json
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
INPUT_ROOT = ROOT / "outputs" / "field_signal" / "07_modality_background"
RESULT_ROOT = ROOT / "results" / "field_signal" / 'Exp03_context_dependence/multimodal/ext01_background'
ANALYZER_DIR = ROOT / "Clinic_Analyzer"
ANALYZER_PYTHON = "/data/fangyuxuan/miniconda3/envs/SurvPGC/bin/python"
LABEL_DIR = ROOT / "results" / "labels"
SPLIT_DIR_BASE = ANALYZER_DIR / "data" / "splits" / "5foldcv"
CLINICAL_DIR = ANALYZER_DIR / "data" / "datasets_csv" / "clinical_data"
EXP_GROUP = "field_signal/Exp03_context_dependence/multimodal/ext01_background/runs"

MODALITY_OF = {
    "P": "survp_f", "G": "survg_f",
    **{f"C_{g}": "mlp_clinic_flatten" for g in ("stage", "grade", "age", "mol")},
    **{f"PC_{g}": "survpc_f" for g in ("stage", "grade", "age", "mol")},
    **{f"GC_{g}": "survgc_f" for g in ("stage", "grade", "age", "mol")},
}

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


def build_command(study: str, ds: str, arm: str, modality: str, group: str | None,
                  bank_dir: str, bank_fp: str) -> list[str]:
    clinic_dir = str(Path(bank_dir) / "embeddings" / "pt")
    cmd = [ANALYZER_PYTHON, "-u", "evaluate.py",
           "--clinic_dir", clinic_dir,
           "--modality", modality,
           "--exp_group", EXP_GROUP,
           "--run_name", f"{study}__fs07__{arm}",
           "--study", study,
           "--results_dir", str(ROOT / "results"),
           "--label_file", str(LABEL_DIR / f"{study}__landmark_0_slide.csv"),
           "--clinical_file", str(CLINICAL_DIR / f"{study}_clinical.csv"),
           "--split_dir", str(SPLIT_DIR_BASE / study),
           ]
    cmd += TRAIN_ARGS
    if group is not None:
        cmd += ["--field_template", str(INPUT_ROOT / ds / f"{group}.fields.json"),
                "--bank_fp", bank_fp]
    return cmd


def run_arm(study: str, ds: str, spec: dict, bank_dir: str, bank_fp: str,
            gpu: str, log_dir: Path, failures: list) -> tuple[str, str | None, float, int]:
    arm, modality, group = spec["arm"], spec["modality"], spec["group"]
    tag = f"{study}__fs07__{arm}"
    cuda = "" if arm.startswith("C_") else gpu
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = cuda
    if not cuda:
        env["OMP_NUM_THREADS"] = "2"
        env["MKL_NUM_THREADS"] = "2"
    cmd = build_command(study, ds, arm, modality, group, bank_dir, bank_fp)
    log_path = log_dir / f"{tag}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with open(log_path, "w", encoding="utf-8") as fh:
        fh.write(f"[cmd] {' '.join(cmd)}\n[env] CUDA_VISIBLE_DEVICES={cuda}\n")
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
    d = RESULT_ROOT / "runs" / f"{study}__fs07__{arm}" / MODALITY_OF.get(arm, "")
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
    parser.add_argument("--gpu", required=True, help="本癌种配对臂绑定的 GPU 编号(用户指定)")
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
        arm, results_dir, dt, rc = run_arm(study, ds, spec, manifest["bank_dir"],
                                           manifest["bank_fp"], args.gpu, log_dir, failures)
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
