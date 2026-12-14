#!/usr/bin/env python3
"""实验一:rare1 臂训练驱动(2026-12-07 用户裁定后的选样)。

12 单元(按五折训练侧被合并患者数均值降序选择),每单元建 rare_threshold=1
的单字段 one-hot bank(fit-fold 0 仅作 schema 与阈值来源,训练时逐折在
snapshot 上重拟合),再按既有收敛 Cox 协议(evaluate.py clinic_cox,
seed0/max_epochs12/fixed_final_epoch,L-BFGS/Breslow/L2=.001 为训练器内默认)
跑 5 折。CPU:每 worker OMP 2 线程,最多 2 单元并发。
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable
SNAP = ROOT / "results" / "field_pool_snapshots_20261202_RSTATE" / "research"
PILOT = ROOT / "results" / "encoding_rare_category_pilot_20261207"
RUNS_BASE = PILOT / "exp1_rare1"

UNITS = [
    ("TCGA-BLCA", "exposures[].occupation_type"),
    ("TCGA-GBM", "diagnoses[].method_of_diagnosis"),
    ("TCGA-HNSC", "diagnoses[].tissue_or_organ_of_origin"),
    ("TCGA-KIRC", "follow_ups[].molecular_tests[].laboratory_test"),
    ("TCGA-LAML", "follow_ups[].molecular_tests[].antigen"),
    ("TCGA-LUAD", "diagnoses[].morphology"),
    ("TCGA-LUSC", "diagnoses[].treatments[].treatment_anatomic_sites"),
    ("TCGA-OV", "diagnoses[].figo_stage"),
    ("TCGA-PAAD", "diagnoses[].morphology"),
    ("TCGA-SKCM", "diagnoses[].icd_10_code"),
    ("TCGA-STAD", "diagnoses[].ajcc_pathologic_stage"),
    ("TCGA_LIHC", "follow_ups[].molecular_tests[].laboratory_test"),
]


def slug(field: str) -> str:
    return (field.replace("[", "").replace("]", "_").replace(".", "_")
            .replace("/", "_").strip("_"))


def is_complete(ds: str, field: str) -> bool:
    out = RUNS_BASE / "runs" / f"{ds}__{slug(field)}__clinic_cox__full" \
        / "clinic_cox"
    return all((out / f"split_{f}_results.pkl").is_file() for f in range(5))


def build_bank(ds: str, field: str) -> Path:
    out = ROOT / "outputs" / ds / "field_bank" / "onehot_inventory" \
        / "field-pool-inventory-2026-12-02-rstate" / "rv2_rare1" / "research" \
        / "fold0" / "landmark_0"
    index = out / "field_index.json"
    if index.exists():
        return out
    cmd = [
        PY, "scripts/build_inventory_field_bank.py", "onehot",
        "--dataset", ds, "--snapshots-dir", str(SNAP),
        "--fields", field, "--allow-partial",
        "--fit-fold", "0", "--rare-threshold", "1",
        "--out", str(out),
    ]
    proc = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True)
    if proc.returncode != 0:
        raise SystemExit(f"bank build failed {ds} {field}:\n{proc.stderr[-2000:]}")
    print(f"[bank] {ds} {field}", flush=True)
    return out


def train_unit(ds: str, field: str, bank: Path) -> None:
    if is_complete(ds, field):
        print(f"[skip] {ds} {field}", flush=True)
        return
    run_name = f"{ds}__{slug(field)}__clinic_cox__full"
    cmd = [
        PY, "evaluate.py",
        "--clinic_dir", str(bank / "embeddings" / "pt"),
        "--modality", "clinic_cox",
        "--exp_group", "runs",
        "--run_name", run_name,
        "--results_dir", str(RUNS_BASE),
        "--seed", "0",
        "--max_epochs", "12",
        "--fixed_final_epoch",
        "--k_start", "-1",
        "--k_end", "-1",
        "--onehot_snapshot", str(SNAP / ds / "snapshot.json"),
        "--onehot_fields", json.dumps([field], ensure_ascii=False),
    ]
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["OMP_NUM_THREADS"] = "2"
    log_path = PILOT / "exp1_rare1" / "logs" / f"{run_name}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as fh:
        fh.write("# " + " ".join(cmd) + "\n")
        fh.flush()
        proc = subprocess.run(cmd, cwd=str(ROOT / "Clinic_Analyzer"),
                              env=env, stdout=fh, stderr=subprocess.STDOUT)
    print(f"[{'done' if proc.returncode == 0 else 'FAILED rc=' + str(proc.returncode)}] "
          f"{ds} {field}", flush=True)


def main() -> None:
    tasks = []
    for ds, field in UNITS:
        bank = build_bank(ds, field)
        tasks.append((ds, field, bank))
    sem = threading.Semaphore(2)
    threads = []
    for ds, field, bank in tasks:
        def run(ds=ds, field=field, bank=bank):
            with sem:
                train_unit(ds, field, bank)
        t = threading.Thread(target=run)
        t.start()
        threads.append(t)
    for t in threads:
        t.join()
    ok = sum(1 for ds, f in UNITS if is_complete(ds, f))
    print(f"complete {ok}/{len(UNITS)}", flush=True)
    if ok != len(UNITS):
        raise SystemExit("some units incomplete")


if __name__ == "__main__":
    main()
