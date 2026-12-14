#!/usr/bin/env python3
"""Formal run preparation: 12-cancer screening + confs + private queue.

1. runs scripts/screening_baseline_run.py for the 12 OS cancers (RF 500 trees)
   into results/screening_baseline_20261206/formal/{DS}/;
2. generates field templates + confs for every fixed set (Cox-selected and
   every legal RF top-k) x predictor (clinic_cox/mlp_clinic_flatten/
   snn_clinic_flatten) into results/screening_baseline_20261206/formal/{DS}/confs/;
3. builds a private queue root results/screening_baseline_20261206/formal/_queue/
   (GPU jobs sort first so the four card-bound workers stay busy) and prints
   the four worker launch commands.

Nothing here enqueues into the shared Clinic_Analyzer/configs queue and
nothing trains.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PYTHON = "/data/fangyuxuan/miniconda3/envs/SurvPGC/bin/python"
DOWNSTREAM = ROOT / "scripts" / "screening_baseline_downstream.py"
SCREENING = ROOT / "scripts" / "screening_baseline_run.py"
FORMAL_ROOT = ROOT / "results" / "screening_baseline_20261206" / "formal"

DATASETS = [
    "TCGA-BLCA", "TCGA-GBM", "TCGA-HNSC", "TCGA-KIRC", "TCGA-LAML",
    "TCGA-LUAD", "TCGA-LUSC", "TCGA-OV", "TCGA-PAAD", "TCGA-SKCM",
    "TCGA-STAD", "TCGA_LIHC",
]
MODALITIES = ["mlp_clinic_flatten", "snn_clinic_flatten", "clinic_cox"]
GPU_MODALITIES = {"mlp_clinic_flatten", "snn_clinic_flatten"}


def run(command: list[str], label: str) -> subprocess.CompletedProcess:
    print(f"[prep] {label}: {' '.join(command)}", flush=True)
    proc = subprocess.run(command, cwd=str(ROOT), capture_output=True, text=True)
    if proc.returncode not in (0, 3):
        raise SystemExit(
            f"[prep] {label} failed rc={proc.returncode}\n{proc.stdout}\n{proc.stderr}"
        )
    if proc.returncode == 3:
        print(f"[prep] WARNING {label}: partial (exit 3); continuing", flush=True)
        print(proc.stderr)
    return proc


def step_screening(parallel: int) -> None:
    import concurrent.futures

    def one(dataset: str):
        return run(
            [PYTHON, str(SCREENING), "--dataset", dataset, "--endpoint", "OS",
             "--n-estimators", "500", "--n-jobs", "8",
             "--out", str(FORMAL_ROOT / dataset)],
            f"screening {dataset}",
        )

    with concurrent.futures.ThreadPoolExecutor(max_workers=parallel) as pool:
        list(pool.map(one, DATASETS))


def step_confs() -> None:
    for dataset in DATASETS:
        payload_path = FORMAL_ROOT / dataset / "selected_fields.json"
        payload = json.loads(payload_path.read_text(encoding="utf-8"))
        cox_selected = [str(f) for f in payload.get("cox_selected", [])]
        legal_ks = sorted((payload.get("rf_top_k") or {}).keys(), key=int)
        if not cox_selected and not legal_ks:
            print(f"[prep] {dataset}: no cox set and no legal top-k; skipping confs",
                  flush=True)
            continue
        confs_dir = FORMAL_ROOT / dataset / "confs"
        confs_dir.mkdir(parents=True, exist_ok=True)
        results_base = FORMAL_ROOT / dataset / "fivefold"
        jobs: list[tuple[str, list[str]]] = []
        if cox_selected:
            jobs.append(("cox_selected", []))
        for k in legal_ks:
            jobs.append(("rf_top_k", ["--top-k", k]))
        for source, extra in jobs:
            for modality in MODALITIES:
                argv = [
                    PYTHON, str(DOWNSTREAM),
                    "--dataset", dataset,
                    "--fields-file", str(payload_path),
                    "--fields-source", source,
                    *extra,
                    "--modality", modality,
                    "--endpoint", "OS",
                    "--out-dir", str(confs_dir),
                    "--results-base", str(results_base),
                ]
                run(argv, f"conf {dataset}/{source}{('_k'+extra[1]) if extra else ''}/{modality}")


def step_queue() -> Path:
    queue_root = FORMAL_ROOT / "_queue"
    if queue_root.exists():
        raise SystemExit(
            f"[prep] queue root already exists: {queue_root}; refusing to "
            "rebuild it (state preservation rule) — reuse the existing queue"
        )
    for bucket in ("queue", "running", "done", "failed"):
        (queue_root / bucket).mkdir(parents=True, exist_ok=True)
    order = 0
    for dataset in DATASETS:
        confs_dir = FORMAL_ROOT / dataset / "confs"
        if not confs_dir.is_dir():
            continue
        for path in sorted(confs_dir.glob("*.conf")):
            modality = next((m for m in MODALITIES if m in path.name), "")
            # GPU jobs first so the card-bound workers stay busy; clinic_cox is CPU
            prefix = "a" if modality in GPU_MODALITIES else "z"
            dest = queue_root / "queue" / f"{prefix}{order:04d}__{path.name}"
            dest.write_text(path.read_text(encoding="utf-8"), encoding="utf-8")
            order += 1
    print(f"[prep] queue root {queue_root}: {order} confs in queue/")
    return queue_root


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-screening", action="store_true")
    parser.add_argument("--screening-parallel", type=int, default=4)
    args = parser.parse_args()
    if not args.skip_screening:
        step_screening(args.screening_parallel)
    step_confs()
    queue_root = step_queue()
    print()
    print("worker launch commands (one per physical GPU 0-3, one job at a time):")
    for card in range(4):
        print(
            f"  nohup env PATH=/data/fangyuxuan/miniconda3/bin:$PATH "
            f"CUDA_VISIBLE_DEVICES={card} {PYTHON} "
            f"{ROOT / 'scripts' / 'exp_queue.py'} run "
            f"--queue_root {queue_root} --workers 1 --interval 30 "
            f"> {FORMAL_ROOT / '_logs' / f'worker_gpu{card}.log'} 2>&1 &"
        )
    print("log dir: results/screening_baseline_20261206/formal/_logs/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
