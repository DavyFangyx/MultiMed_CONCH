#!/usr/bin/env python3
"""Run the M-field univariate C-index jobs on GPUs 0/1/2.

Each unit trains ``mlp_clinic_flatten`` on exactly one M field (prompt R/V two
rows), seed 0, 12 epochs, fixed epoch-12 checkpoint, all 5 existing folds.
The launcher is resumable: units with all five fold pickles and ``test_result.csv``
are skipped.  It never touches GPUs outside ``--gpus``.
"""

from __future__ import annotations

import argparse
import json
import os
import queue
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT_ROOT = ROOT / "results/m_solo_cindex_20261203"
JOBS_PATH = OUT_ROOT / "preflight/jobs.json"
CLINIC_DIR = ROOT / "Clinic_Analyzer"
RESULTS_BASE = ROOT / "results"
EXP_GROUP = "m_solo_cindex_20261203"
MODALITY = "mlp_clinic_flatten"


def unit_result_dir(job: dict) -> Path:
    return RESULTS_BASE / EXP_GROUP / job["run_name"] / MODALITY


def is_complete(job: dict) -> bool:
    directory = unit_result_dir(job)
    have_folds = all((directory / f"split_{fold}_results.pkl").is_file() for fold in range(5))
    return have_folds and (directory / "test_result.csv").is_file()


def build_command(job: dict) -> list[str]:
    return [
        sys.executable, "evaluate.py",
        "--clinic_dir", job["clinic_dir"],
        "--modality", MODALITY,
        "--exp_group", EXP_GROUP,
        "--run_name", job["run_name"],
        "--field_template", job["template_path"],
        "--allow_management_fields",
        "--seed", "0",
        "--max_epochs", "12",
        "--save_best_from_epoch", "12",
        "--results_dir", str(RESULTS_BASE),
    ]


def gpu_snapshot(gpus: list[int]) -> str:
    query = subprocess.run(
        ["nvidia-smi", "--query-gpu=index,memory.used,memory.total,utilization.gpu",
         "--format=csv,noheader"],
        capture_output=True, text=True, check=False,
    ).stdout
    lines = [line for line in query.splitlines()
             if line.split(",")[0].strip() in {str(gpu) for gpu in gpus}]
    return "; ".join(lines) if lines else query.strip()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpus", default="0,1,2")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--only-dataset", default=None)
    parser.add_argument("--only-field", default=None)
    parser.add_argument("--job-timeout", type=int, default=7200)
    args = parser.parse_args()

    gpus = [int(item) for item in args.gpus.split(",") if item.strip()]
    if args.workers != len(gpus):
        args.workers = len(gpus)
    payload = json.loads(JOBS_PATH.read_text(encoding="utf-8"))
    jobs = payload["jobs"]
    if args.only_dataset:
        jobs = [job for job in jobs if job["dataset"] == args.only_dataset]
    if args.only_field:
        jobs = [job for job in jobs if job["slug"] == args.only_field]
    if not jobs:
        raise SystemExit("no jobs selected")

    pending = []
    complete = []
    for job in jobs:
        (complete if is_complete(job) else pending).append(job)

    print(f"[gpu] {gpu_snapshot(gpus)}", flush=True)
    print(f"[jobs] selected={len(jobs)} complete_existing={len(complete)} pending={len(pending)}",
          flush=True)
    for job in pending:
        print(f"  pending {job['dataset']:10s} {job['field_path']}", flush=True)
    if args.dry_run:
        return 0

    OUT_ROOT.joinpath("logs").mkdir(parents=True, exist_ok=True)
    status_path = OUT_ROOT / "run_status.json"
    status_lock = threading.Lock()
    status = {
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "gpus": gpus,
        "jobs": {
            job["run_name"]: {
                "dataset": job["dataset"],
                "field_path": job["field_path"],
                "status": "complete_existing" if is_complete(job) else "pending",
                "result_dir": str(unit_result_dir(job)),
            }
            for job in jobs
        },
    }

    def write_status() -> None:
        with status_lock:
            counts: dict[str, int] = {}
            for info in status["jobs"].values():
                counts[info["status"]] = counts.get(info["status"], 0) + 1
            status["counts"] = counts
            status["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
            tmp = status_path.with_suffix(".tmp")
            tmp.write_text(json.dumps(status, ensure_ascii=False, indent=2) + "\n",
                           encoding="utf-8")
            tmp.replace(status_path)

    write_status()
    work: queue.Queue = queue.Queue()
    for job in pending:
        work.put(job)

    def worker(gpu: int) -> None:
        while True:
            try:
                job = work.get_nowait()
            except queue.Empty:
                return
            run_name = job["run_name"]
            log_path = OUT_ROOT / "logs" / f"{run_name}.log"
            env = dict(os.environ)
            env["CUDA_VISIBLE_DEVICES"] = str(gpu)
            command = build_command(job)
            started = time.time()
            with status_lock:
                status["jobs"][run_name]["status"] = "running"
                status["jobs"][run_name]["gpu"] = gpu
                status["jobs"][run_name]["command"] = " ".join(command)
            write_status()
            with log_path.open("w", encoding="utf-8") as log_handle:
                log_handle.write(f"# gpu={gpu}\n# command={' '.join(command)}\n")
                log_handle.flush()
                try:
                    proc = subprocess.run(
                        command, cwd=str(CLINIC_DIR), env=env,
                        stdout=log_handle, stderr=subprocess.STDOUT,
                        timeout=args.job_timeout, check=False,
                    )
                    returncode = proc.returncode
                except subprocess.TimeoutExpired:
                    returncode = -9
                    log_handle.write(f"\n# TIMEOUT after {args.job_timeout}s\n")
            elapsed = time.time() - started
            ok = returncode == 0 and is_complete(job)
            with status_lock:
                status["jobs"][run_name].update({
                    "status": "complete" if ok else "failed",
                    "returncode": returncode,
                    "elapsed_sec": round(elapsed, 1),
                })
            write_status()
            print(f"[{'done' if ok else 'FAIL'}] {run_name} gpu={gpu} "
                  f"rc={returncode} {elapsed:.0f}s", flush=True)
            work.task_done()

    threads = [threading.Thread(target=worker, args=(gpu,), daemon=True) for gpu in gpus]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    write_status()
    counts = status["counts"]
    print(f"[finished] {json.dumps(counts, ensure_ascii=False)}", flush=True)
    return 0 if counts.get("failed", 0) == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
