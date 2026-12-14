#!/usr/bin/env python3
"""Run the R3/R4 formal tasks on GPUs 0/1/2.

One task = one cancer x field x model x view, all five folds in one evaluate
process.  Cox one-hot is fitted inside each fold from the snapshot (the
clinic_dir bank only supplies schema).  The launcher is resumable only for
results whose fold0 metrics record the formal legacy clinical protocol; old
fixed-epoch/train-only results are never reused.  It never uses GPU 3.
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import queue
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/r3r4_20261203"
JOBS = OUT / "jobs/train_jobs.json"
CLINIC = ROOT / "Clinic_Analyzer"
RESULTS_BASE = OUT


def _has_legacy_protocol(directory: Path) -> bool:
    path = directory / "fold0_metrics_input.pkl"
    if not path.is_file():
        return False
    try:
        with path.open("rb") as handle:
            payload = pickle.load(handle)
    except (OSError, pickle.UnpicklingError, EOFError):
        return False
    return (
        isinstance(payload, dict)
        and payload.get("metric_protocol") == "legacy_v0"
        and payload.get("censoring_reference_scope") == "legacy_train_val_test"
    )


def is_complete(job: dict) -> bool:
    directory = Path(job["output_dir"])
    return (
        _has_legacy_protocol(directory)
        and all((directory / f"split_{fold}_results.pkl").is_file()
                for fold in range(5))
    )


def build_command(job: dict) -> list[str]:
    command = [
        sys.executable, "evaluate.py",
        "--clinic_dir", job["clinic_dir"],
        "--modality", job["model"],
        "--exp_group", "runs",
        "--run_name", job["run_name"],
        "--results_dir", str(RESULTS_BASE),
        "--seed", "0",
        "--max_epochs", "12",
        "--k_start", "-1",
        "--k_end", "-1",
    ]
    if job.get("onehot_fields"):
        # Single readout-column arm: zero scalar fields + one readout column.
        command += [
            "--onehot_snapshot", job["snapshot"],
            "--onehot_fields", str(job["onehot_fields"]),
        ]
    elif job.get("group_fields"):
        # Group arm: zero scalar fields + all readout columns of the group.
        command += [
            "--onehot_snapshot", job["snapshot"],
            "--onehot_fields", "[]",
            "--group_fields", str(job["group_fields"]),
        ]
    elif job["model"] == "clinic_cox":
        command += [
            "--onehot_snapshot", job["snapshot"],
            "--onehot_fields", job["onehot_fields"],
        ]
    else:
        command += ["--field_template", job["field_template"]]
    if job.get("allow_management_fields"):
        command.append("--allow_management_fields")
    return command


def gpu_snapshot(gpus: list[int]) -> str:
    query = subprocess.run(
        ["nvidia-smi", "--query-gpu=index,memory.used,memory.total,utilization.gpu",
         "--format=csv,noheader"],
        capture_output=True, text=True, check=False,
    ).stdout
    return "; ".join(line for line in query.splitlines()
                     if line.split(",")[0].strip() in {str(gpu) for gpu in gpus})


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpus", default="0,1,2")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--max-tasks", type=int, default=None)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--only-dataset", default=None)
    parser.add_argument("--only-model", default=None)
    parser.add_argument("--only-view", default=None)
    parser.add_argument("--cox-workers-per-gpu", type=int, default=0,
                        help="extra Cox-only workers per GPU (in addition to one general worker)")
    parser.add_argument("--pause-cox", action="store_true",
                        help="do not schedule any clinic_cox task (MLP/SNN continue)")
    parser.add_argument("--job-timeout", type=int, default=7200)
    parser.add_argument("--out", type=Path, default=None,
                        help="independent results root (default: old r3r4 root)")
    parser.add_argument("--jobs", type=Path, default=None,
                        help="job JSON (default: <out>/jobs/train_jobs.json)")
    parser.add_argument("--cpu", action="store_true",
                        help="run workers with CUDA_VISIBLE_DEVICES unset")
    args = parser.parse_args()

    global OUT, JOBS, RESULTS_BASE
    if args.out is not None:
        OUT = args.out.resolve()
        RESULTS_BASE = OUT
    if args.jobs is not None:
        JOBS = args.jobs.resolve()
    elif args.out is not None:
        JOBS = OUT / "jobs/train_jobs.json"
    if args.cpu:
        gpus = [None] * max(1, int(args.workers))
    else:
        gpus = [int(item) for item in args.gpus.split(",") if item.strip()]
        if any(gpu not in (0, 1, 2) for gpu in gpus):
            raise SystemExit("only GPUs 0/1/2 are authorized")
        if args.workers != len(gpus):
            args.workers = len(gpus)
    payload = json.loads(JOBS.read_text(encoding="utf-8"))
    jobs = payload["tasks"]
    if args.only_dataset:
        jobs = [job for job in jobs if job["dataset"] == args.only_dataset]
    if args.only_model:
        jobs = [job for job in jobs if job["model"] == args.only_model]
    if args.only_view:
        jobs = [job for job in jobs if job["view"] == args.only_view]
    if args.pause_cox:
        jobs = [job for job in jobs if job["model"] != "clinic_cox"]
    pending = [job for job in jobs if not is_complete(job)]
    complete = [job for job in jobs if is_complete(job)]
    if args.max_tasks is not None:
        pending = pending[:args.max_tasks]
    if args.cox_workers_per_gpu > 0:
        slow_pending = [job for job in pending if job["model"] != "clinic_cox"]
        cox_pending = [job for job in pending if job["model"] == "clinic_cox"]
    else:
        slow_pending = list(pending)
        cox_pending = []

    if args.cpu:
        print("[gpu] CPU-only workers; no CUDA devices requested", flush=True)
    else:
        print(f"[gpu] {gpu_snapshot(gpus)}", flush=True)
    print(f"[jobs] selected={len(jobs)} complete_existing={len(complete)} "
          f"pending_to_run={len(pending)} slow={len(slow_pending)} "
          f"cox={len(cox_pending)} cox_extra_per_gpu={args.cox_workers_per_gpu}", flush=True)
    if args.dry_run:
        for job in pending[:10]:
            print(f"  {job['run_name']}", flush=True)
        return 0

    log_dir = OUT / "logs/train"
    log_dir.mkdir(parents=True, exist_ok=True)
    status_path = OUT / "run_status.json"
    lock = threading.Lock()
    status = {
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "gpus": gpus,
        "workers": args.workers,
        "jobs": {
            job["run_name"]: {
                "dataset": job["dataset"],
                "field": job["field"],
                "model": job["model"],
                "view": job["view"],
                "status": "complete_existing" if is_complete(job) else "pending",
                "output_dir": job["output_dir"],
            }
            for job in jobs
        },
    }

    aggregate_log = OUT / "run.log"
    aggregate = aggregate_log.open("a", encoding="utf-8")

    def write_status() -> None:
        with lock:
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
    slow_work: queue.Queue = queue.Queue()
    for job in slow_pending:
        slow_work.put(job)
    cox_work: queue.Queue = queue.Queue()
    for job in cox_pending:
        cox_work.put(job)

    def worker(work: queue.Queue, gpu) -> None:
        while True:
            try:
                job = work.get_nowait()
            except queue.Empty:
                return
            name = job["run_name"]
            log_path = log_dir / f"{name}.log"
            command = build_command(job)
            env = dict(os.environ)
            if gpu is None:
                env["CUDA_VISIBLE_DEVICES"] = ""
                env["OMP_NUM_THREADS"] = "2"
                env["MKL_NUM_THREADS"] = "2"
            else:
                env["CUDA_VISIBLE_DEVICES"] = str(gpu)
                env["OMP_NUM_THREADS"] = "4"
                env["MKL_NUM_THREADS"] = "4"
            started = time.time()
            with lock:
                status["jobs"][name]["status"] = "running"
                status["jobs"][name]["gpu"] = "cpu" if gpu is None else gpu
            write_status()
            with log_path.open("w", encoding="utf-8") as handle:
                handle.write(f"# gpu={gpu}\n# command={' '.join(command)}\n")
                handle.flush()
                try:
                    proc = subprocess.run(
                        command, cwd=str(CLINIC), env=env, stdout=handle,
                        stderr=subprocess.STDOUT, timeout=args.job_timeout, check=False,
                    )
                    returncode = proc.returncode
                except subprocess.TimeoutExpired:
                    returncode = -9
                    handle.write(f"\n# TIMEOUT after {args.job_timeout}s\n")
            elapsed = time.time() - started
            ok = returncode == 0 and is_complete(job)
            with lock:
                status["jobs"][name].update({
                    "status": "complete" if ok else "failed",
                    "returncode": returncode,
                    "elapsed_sec": round(elapsed, 1),
                })
                aggregate.write(f"{time.strftime('%Y-%m-%dT%H:%M:%S%z')} "
                                f"{'done' if ok else 'FAIL'} {name} "
                                f"gpu={'cpu' if gpu is None else gpu} "
                                f"rc={returncode} {elapsed:.0f}s\n")
                aggregate.flush()
            write_status()
            print(f"[{'done' if ok else 'FAIL'}] {name} "
                  f"gpu={'cpu' if gpu is None else gpu} "
                  f"rc={returncode} {elapsed:.0f}s", flush=True)
            work.task_done()

    threads = [threading.Thread(target=worker, args=(slow_work, gpu), daemon=True)
               for gpu in gpus]
    for gpu in gpus:
        for _ in range(max(0, args.cox_workers_per_gpu)):
            threads.append(threading.Thread(target=worker, args=(cox_work, gpu),
                                            daemon=True))
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    aggregate.close()
    write_status()
    print(f"[finished] {json.dumps(status['counts'], ensure_ascii=False)}", flush=True)
    return 0 if status["counts"].get("failed", 0) == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
