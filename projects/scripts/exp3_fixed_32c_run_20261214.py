#!/usr/bin/env python3
"""Experiment 3 Stage 1: fixed-scheme + FULL runner (2026-12-14).

Consumes ``results/experiment3_fixed_32c_20261214/job_plan_fixed_32c.csv``
(480 tasks: 32 cancers x 5 schemes x 3 models) and launches one
``Clinic_Analyzer/evaluate.py`` process over folds 0..4 per task through
``scripts/exp2_eval_one_20261212.py`` (unchanged driver, protocol
``legacy_clinical_v1_type_wise_r2_full_vocab``).

Scope guard:
  * only GPUs 5, 6 and 7 are authorized; at most one worker process per GPU;
  * no group arms, no Stepwise/RF/dual-field arms in this stage;
  * no ``--fixed_final_epoch`` and no training-semantics change.

Fields: each plan row carries the full-cohort ``onehot_fields`` list; the task
JSON passes it as ``--onehot_fields`` together with ``--onehot_snapshot``.
Plan rows with ``vocab_scope=full_cohort`` are trusted as the complete fixed
catalogue; there is no ``readout_declaration`` mechanism.

GPU hygiene: at startup, GPUs with less than 1.5 GiB free memory are dropped
(reported, never killed); before every launch the worker re-checks free memory
and waits (bounded) instead of stacking onto a full card.

Resumability: a task is skipped only when its model output directory has all
five ``split_*_results.pkl`` and its ``exp2_task.json`` records the current
formal protocol (``legacy_clinical_v1_type_wise_r2_full_vocab``).  Failed tasks are retried at most
twice (3 attempts).

Usage:
  # classification only (no GPU); a new type-wise root is required:
  python scripts/exp3_fixed_32c_run_20261214.py --out <new-root> --dry-run
  # one-task smoke on GPU 5:
  python scripts/exp3_fixed_32c_run_20261214.py --out <new-root> --execute --gpus 5 \
      --workers-per-gpu 5:1 --cox-cpu-workers 0 \
      --only-dataset TCGA-ACC --only-scheme MULTISURV \
      --only-model mlp_clinic_flatten
  # full run (one worker per GPU + 2 CPU Cox workers):
  python scripts/exp3_fixed_32c_run_20261214.py --out <new-root> --execute \
      --gpus 5,6,7 --workers-per-gpu 5:1,6:1,7:1 --cox-cpu-workers 2
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import queue
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / "results/experiment3_fixed_32c_20261214/job_plan_fixed_32c.csv"
OUT = ROOT / "results/experiment3_fixed_32c_20261214"
BANK_ROOT = ROOT / "results/main_pipeline_reconnect_20261212/banks_no_parent"
DRIVER = ROOT / "scripts/exp2_eval_one_20261212.py"
AUTHORIZED_GPUS = {5, 6, 7}
TASK_PROTOCOL = "legacy_clinical_v1_type_wise_r2_full_vocab"
TASK_ENCODING = "type_wise"
PFI_CANCERS = {"BRCA", "DLBC", "LGG", "PRAD", "READ", "TGCT", "THCA", "THYM"}
MIN_FREE_MIB = 1536
GPU_WAIT_SECONDS = 900


def study_for(dataset: str) -> str:
    return dataset.lower().replace("-", "_")


def endpoint_for(dataset: str) -> str:
    return "PFI" if dataset.replace("TCGA-", "").replace("TCGA_", "") in PFI_CANCERS else "OS"


def route_for(dataset: str) -> dict:
    study = study_for(dataset)
    if endpoint_for(dataset) == "PFI":
        return {
            "endpoint": "PFI",
            "study": study,
            "label_file": str(ROOT / "results/labels_cdr_pfi" / f"{study}__landmark_0.csv"),
            "split_dir": str(ROOT / "Clinic_Analyzer/data/splits/cdr_pfi" / study),
            "label_col": "survival_months",
        }
    return {
        "endpoint": "OS",
        "study": study,
        "label_file": None,  # evaluate.py standard inference
        "split_dir": None,
        "label_col": "survival_months",
        "default_label_file": str(ROOT / "Clinic_Analyzer/data/datasets_csv/metadata" / f"{study}.csv"),
        "default_split_dir": str(ROOT / "Clinic_Analyzer/data/splits/5foldcv" / study),
    }


def output_dir_for(row: dict) -> Path:
    return OUT / "runs" / row["run_name"] / row["model"]


def task_meta(directory: Path) -> tuple[str | None, bool]:
    path = directory / "exp2_task.json"
    if not path.is_file():
        return None, False
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None, False
    return (str(payload.get("protocol") or "") or None,
            bool(payload.get("validate_only", False)))


def is_complete(row: dict) -> bool:
    directory = output_dir_for(row)
    protocol, validate_only = task_meta(directory)
    return (
        protocol == TASK_PROTOCOL
        and not validate_only
        and all((directory / f"split_{fold}_results.pkl").is_file()
                for fold in range(5))
    )


def load_plan(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        row["onehot_fields"] = (json.loads(row["onehot_fields"])
                                if row.get("onehot_fields") else [])
        row["excluded_columns"] = (json.loads(row["excluded_columns"])
                                   if row.get("excluded_columns") else [])
    return rows


class FoldIndexCache:
    """Per (dataset, fold) scalar-field and readout-column identity sets."""

    def __init__(self) -> None:
        self._scalar: dict[tuple[str, int], set[str]] = {}
        self._readout: dict[tuple[str, int], set[str]] = {}
        self._errors: dict[tuple[str, int], str] = {}

    def _load(self, dataset: str, fold: int) -> None:
        key = (dataset, fold)
        if key in self._scalar or key in self._errors:
            return
        index_path = BANK_ROOT / dataset / f"fold{fold}" / "field_index.json"
        if not index_path.is_file():
            self._errors[key] = f"missing field_index: {index_path}"
            return
        try:
            index = json.loads(index_path.read_text(encoding="utf-8"))
            scalar = {str(field) for field in index.get("fields") or []}
            readout: set[str] = set()
            meta = index.get("semantic_readout") or {}
            if meta:
                readout_path = Path(str(meta.get("index") or ""))
                if not readout_path.is_absolute():
                    readout_path = ROOT / readout_path
                if not readout_path.is_file():
                    self._errors[key] = f"missing readout index: {readout_path}"
                    return
                readout_index = json.loads(readout_path.read_text(encoding="utf-8"))
                readout = {str(column["id"]) for column in readout_index.get("columns") or []}
            self._scalar[key] = scalar
            self._readout[key] = readout
        except Exception as exc:  # pragma: no cover - defensive
            self._errors[key] = f"{type(exc).__name__}: {exc}"

    def fold_error(self, dataset: str) -> str | None:
        for fold in range(5):
            self._load(dataset, fold)
            error = self._errors.get((dataset, fold))
            if error:
                return error
        return None

    def schedulable_all(self, dataset: str, fields: list[str]) -> list[str]:
        """Return the fields absent from at least one fold's available set."""
        missing: list[str] = []
        for field in fields:
            for fold in range(5):
                self._load(dataset, fold)
                if field in self._scalar.get((dataset, fold), set()):
                    continue
                if field in self._readout.get((dataset, fold), set()):
                    continue
                missing.append(field)
                break
        return missing


def classify(row: dict, cache: FoldIndexCache) -> tuple[str, str]:
    if row.get("status") != "ready":
        return "plan_not_ready", f"plan status={row.get('status')}: {row.get('reason', '')}"
    if is_complete(row):
        return "complete_existing", ""
    route = route_for(row["dataset"])
    label_file = route.get("label_file") or route.get("default_label_file")
    split_dir = route.get("split_dir") or route.get("default_split_dir")
    if not label_file or not Path(label_file).is_file():
        return "preflight_error", f"label file missing: {label_file}"
    if not split_dir or not Path(split_dir).is_dir():
        return "preflight_error", f"split dir missing: {split_dir}"
    for fold in range(5):
        split_path = Path(split_dir) / f"splits_{fold}.csv"
        if not split_path.is_file():
            return "preflight_error", f"split file missing: {split_path}"
    if not Path(row["snapshot"]).is_file():
        return "preflight_error", f"snapshot missing: {row['snapshot']}"
    if not Path(row["clinic_dir"]).is_dir():
        return "preflight_error", f"clinic_dir missing: {row['clinic_dir']}"
    if not row["onehot_fields"]:
        return "plan_not_ready", "empty onehot_fields (blocked_empty_common_support)"
    error = cache.fold_error(row["dataset"])
    if error:
        return "preflight_error", error
    if str(row.get("vocab_scope") or "") == "full_cohort":
        # Full-cohort catalogue: the plan row's complete expected column list is
        # authoritative; a fold is not allowed to shrink it by train support.
        return "pending", ""
    missing = cache.schedulable_all(row["dataset"], row["onehot_fields"])
    if missing:
        return ("blocked_fold_common_mismatch",
                f"plan common set not available in every fold: {missing[:8]}")
    return "pending", ""


def write_classification(rows: list[dict], classes: dict[str, tuple[str, str]],
                         path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = ["run_name", "dataset", "scheme", "arm", "model", "view", "encoding",
               "vocab_scope", "endpoint", "n_fields", "n_excluded", "class", "reason",
               "output_dir"]
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            cls, reason = classes[row["run_name"]]
            writer.writerow({
                "run_name": row["run_name"], "dataset": row["dataset"],
                "scheme": row["scheme"], "arm": row["arm"],
                "model": row["model"], "view": row["view"],
                "encoding": TASK_ENCODING,
                "vocab_scope": str(row.get("vocab_scope") or ""),
                "endpoint": endpoint_for(row["dataset"]),
                "n_fields": row["n_fields"],
                "n_excluded": len(row["excluded_columns"]),
                "class": cls, "reason": reason,
                "output_dir": str(output_dir_for(row)),
            })
    return path


def build_task_payload(row: dict) -> dict:
    route = route_for(row["dataset"])
    payload = {
        "dataset": row["dataset"],
        "scheme": row["scheme"],
        "arm": row["arm"],
        "field": row["onehot_fields"][0],
        "onehot_fields": row["onehot_fields"],
        "snapshot": row["snapshot"],
        "study": route["study"],
        "endpoint": route["endpoint"],
        "label_file": route.get("label_file"),
        "split_dir": route.get("split_dir"),
        "label_col": route.get("label_col", "survival_months"),
        "model": row["model"],
        "view": row["view"],
        "encoding": TASK_ENCODING,
        "clinic_dir": row["clinic_dir"],
        "results_base": str(OUT),
        "run_name": row["run_name"],
        "allow_management_fields": False,
        "vocab_scope": str(row.get("vocab_scope") or ""),
        "n_folds": 5,
    }
    if route["endpoint"] == "OS":
        payload["default_label_file"] = route["default_label_file"]
        payload["default_split_dir"] = route["default_split_dir"]
    return payload


def write_task_config(row: dict) -> Path:
    path = OUT / "task_configs" / f"{row['run_name']}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(build_task_payload(row), ensure_ascii=False, indent=2) + "\n"
    if path.exists():
        if path.read_text(encoding="utf-8") == text:
            return path
        # Never overwrite a config that a running task may be consuming.
        path = path.with_name(f"{row['run_name']}.{int(time.time())}.json")
    path.write_text(text, encoding="utf-8")
    return path


def gpu_memory_free() -> dict[int, int]:
    query = subprocess.run(
        ["nvidia-smi", "--query-gpu=index,memory.free", "--format=csv,noheader,nounits"],
        capture_output=True, text=True, check=False,
    ).stdout
    free: dict[int, int] = {}
    for line in query.splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) < 2:
            continue
        try:
            free[int(parts[0])] = int(float(parts[1]))
        except ValueError:
            continue
    return free


def gpu_snapshot(gpus: list[int]) -> str:
    query = subprocess.run(
        ["nvidia-smi", "--query-gpu=index,memory.used,memory.total,utilization.gpu",
         "--format=csv,noheader"],
        capture_output=True, text=True, check=False,
    ).stdout
    return "; ".join(line for line in query.splitlines()
                     if line.split(",")[0].strip() in {str(gpu) for gpu in gpus})


def wait_for_gpu(gpu: int, log_path: Path | None, threshold: int = MIN_FREE_MIB,
                 timeout: int = GPU_WAIT_SECONDS) -> int:
    """Block (bounded) until the assigned GPU has enough free memory."""
    waited = 0
    while True:
        free = gpu_memory_free().get(gpu, 0)
        if free >= threshold:
            return free
        if waited >= timeout:
            return free
        time.sleep(30)
        waited += 30
        if log_path is not None:
            with log_path.open("a", encoding="utf-8") as handle:
                handle.write(f"# waiting for gpu{gpu}: free={free}MiB "
                             f"waited={waited}s\n")


def main(argv: list[str] | None = None) -> int:
    global OUT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=PLAN)
    parser.add_argument("--out", type=Path, default=None,
                        help="new type-wise result root; required (the historical "
                             "three-state root is read-only)")
    parser.add_argument("--gpus", default="5,6,7")
    parser.add_argument("--workers-per-gpu", default=None,
                        help="per-GPU worker counts, e.g. '5:1,6:1,7:1'; "
                             "all GPUs listed in --gpus must be covered")
    parser.add_argument("--cox-cpu-workers", type=int, default=0,
                        help="extra CPU-only workers for clinic_cox tasks "
                             "(Cox fits on CPU float64 by design; no GPU slot)")
    parser.add_argument("--execute", action="store_true",
                        help="actually launch training; default is classification only")
    parser.add_argument("--dry-run", action="store_true",
                        help="print classification counts and the first pending tasks")
    parser.add_argument("--only-dataset", default=None)
    parser.add_argument("--only-model", default=None)
    parser.add_argument("--only-scheme", default=None)
    parser.add_argument("--only-view", default=None)
    parser.add_argument("--max-tasks", type=int, default=None)
    parser.add_argument("--job-timeout", type=int, default=7200)
    parser.add_argument("--retries", type=int, default=2)
    args = parser.parse_args(argv)
    if args.out is None:
        raise SystemExit(
            "--out is required: pass a new type-wise result root; the historical "
            "three-state root is not writable by default")
    OUT = args.out
    legacy_root = (ROOT / "results/experiment3_fixed_32c_20261214").resolve()
    if OUT.resolve() == legacy_root:
        raise SystemExit(
            "refusing to write the historical three-state experiment3 root; "
            "pass --out <new type-wise root>")

    gpus = [int(item) for item in args.gpus.split(",") if item.strip()]
    if not gpus:
        raise SystemExit("no GPUs requested")
    unauthorized = [gpu for gpu in gpus if gpu not in AUTHORIZED_GPUS]
    if unauthorized:
        raise SystemExit(f"only GPUs {sorted(AUTHORIZED_GPUS)} are authorized, "
                         f"got {unauthorized}")

    if args.workers_per_gpu:
        per_gpu: dict[int, int] = {}
        for part in args.workers_per_gpu.split(","):
            if not part.strip():
                continue
            try:
                key, value = part.split(":", 1)
                gpu, count = int(key), int(value)
            except ValueError:
                raise SystemExit(f"bad --workers-per-gpu item: {part!r}")
            if gpu not in gpus or gpu not in AUTHORIZED_GPUS:
                raise SystemExit(f"worker spec GPU {gpu} not in authorized set {gpus}")
            if count < 0:
                raise SystemExit(f"worker count must be >=0: {part!r}")
            per_gpu[gpu] = count
        missing = [gpu for gpu in gpus if gpu not in per_gpu]
        if missing:
            raise SystemExit(f"--workers-per-gpu must cover every GPU in --gpus; "
                             f"missing {missing}")
        worker_gpus = [gpu for gpu in gpus for _ in range(per_gpu[gpu])]
    else:
        worker_gpus = list(gpus)
    cox_cpu_workers = max(0, int(args.cox_cpu_workers))
    workers = len(worker_gpus) + cox_cpu_workers
    if workers == 0:
        raise SystemExit("no workers configured")

    rows = load_plan(args.plan)
    if args.only_dataset:
        rows = [row for row in rows if row["dataset"] == args.only_dataset]
    if args.only_model:
        rows = [row for row in rows if row["model"] == args.only_model]
    if args.only_scheme:
        rows = [row for row in rows if row["scheme"] == args.only_scheme]
    if args.only_view:
        rows = [row for row in rows if row["view"] == args.only_view]
    # A new encoding cannot resume or overwrite the old three-state batch.
    if (OUT / "runs").is_dir():
        for previous in (OUT / "runs").glob("*/*/exp2_task.json"):
            if json.loads(previous.read_text(encoding="utf-8")).get("protocol") != TASK_PROTOCOL:
                raise SystemExit("existing results use a different encoding; preserve the old root and use a separate two-state output directory")
    cache = FoldIndexCache()
    classes = {row["run_name"]: classify(row, cache) for row in rows}
    filtered = any([args.only_dataset, args.only_model, args.only_scheme, args.only_view])

    # Always refresh the full-plan classification; filtered runs get a second
    # scoped CSV so the deliverable is never a partial table.
    full_rows = load_plan(args.plan)
    full_classes = {row["run_name"]: classify(row, FoldIndexCache())
                    for row in full_rows}
    write_classification(full_rows, full_classes,
                         OUT / "preflight" / "job_classification.csv")
    classification_path = OUT / "preflight" / (
        "job_classification_filtered.csv" if filtered else "job_classification.csv"
    )
    if filtered:
        path = write_classification(rows, classes, classification_path)
    else:
        path = OUT / "preflight" / "job_classification.csv"
    counts: dict[str, int] = {}
    for cls, _reason in classes.values():
        counts[cls] = counts.get(cls, 0) + 1
    full_counts: dict[str, int] = {}
    for cls, _reason in full_classes.values():
        full_counts[cls] = full_counts.get(cls, 0) + 1
    print(f"[plan] rows={len(rows)} classification={json.dumps(counts, ensure_ascii=False)}")
    print(f"[plan] full_plan rows={len(full_rows)} "
          f"classification={json.dumps(full_counts, ensure_ascii=False)}")
    print(f"[plan] classification_csv={path}")

    pending = sorted(
        (row for row in rows if classes[row["run_name"]][0] == "pending"),
        key=lambda row: (row["dataset"], row["scheme"], row["model"]),
    )
    if args.max_tasks is not None:
        pending = pending[:args.max_tasks]
    print(f"[plan] pending_to_run={len(pending)} "
          f"complete_existing={counts.get('complete_existing', 0)}")
    if not args.execute:
        for row in pending[:10]:
            print(f"  {row['run_name']}")
        print("[plan] classification only; pass --execute to launch training")
        return 0

    # GPU hygiene: drop cards with <1.5 GiB free at launch time.
    free = gpu_memory_free()
    dropped = [(gpu, free.get(gpu)) for gpu in worker_gpus
               if free.get(gpu, 0) < MIN_FREE_MIB]
    if dropped:
        worker_gpus = [gpu for gpu in worker_gpus if gpu not in {g for g, _ in dropped}]
        print(f"[gpu] dropped GPUs with <{MIN_FREE_MIB}MiB free: "
              f"{[(g, f'{m}MiB') for g, m in dropped]}", flush=True)
    if not worker_gpus and cox_cpu_workers == 0:
        raise SystemExit("no usable GPU left after free-memory check")
    workers = len(worker_gpus) + cox_cpu_workers
    print(f"[plan] worker_gpus={worker_gpus} cox_cpu_workers={cox_cpu_workers} "
          f"total_workers={workers}", flush=True)
    print(f"[gpu] {gpu_snapshot(gpus)}", flush=True)

    OUT.mkdir(parents=True, exist_ok=True)
    log_dir = OUT / "logs/train"
    log_dir.mkdir(parents=True, exist_ok=True)
    status_path = OUT / "run_status.json"
    lock = threading.Lock()
    status: dict = {
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "gpus_requested": gpus,
        "gpu_free_at_start_mib": free,
        "dropped_gpus": [{"gpu": g, "free_mib": m} for g, m in dropped],
        "worker_gpus": worker_gpus,
        "cox_cpu_workers": cox_cpu_workers,
        "workers": workers,
        "job_timeout_sec": args.job_timeout,
        "retries": args.retries,
        "plan": str(args.plan),
        "classification": counts,
        "full_plan_classification": full_counts,
        "jobs": {},
    }
    for row in full_rows:
        cls, reason = full_classes[row["run_name"]]
        status["jobs"][row["run_name"]] = {
            "dataset": row["dataset"],
            "scheme": row["scheme"],
            "arm": row["arm"],
            "model": row["model"],
            "view": row["view"],
            "endpoint": endpoint_for(row["dataset"]),
            "n_fields": int(row["n_fields"]),
            "n_excluded": len(row["excluded_columns"]),
            "output_dir": str(output_dir_for(row)),
            "status": cls,
            "reason": reason,
        }

    aggregate = (OUT / "run.log").open("a", encoding="utf-8")

    def write_status() -> None:
        with lock:
            tally: dict[str, int] = {}
            for info in status["jobs"].values():
                tally[info["status"]] = tally.get(info["status"], 0) + 1
            status["counts"] = tally
            status["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
            tmp = status_path.with_suffix(".tmp")
            tmp.write_text(json.dumps(status, ensure_ascii=False, indent=2) + "\n",
                           encoding="utf-8")
            tmp.replace(status_path)

    write_status()
    gpu_work: queue.Queue = queue.Queue()
    cox_work: queue.Queue = queue.Queue()
    if cox_cpu_workers > 0:
        for row in pending:
            (cox_work if row["model"] == "clinic_cox" else gpu_work).put(row)
    else:
        for row in pending:
            gpu_work.put(row)

    def take_row(gpu):
        """One shared queue per class; GPU workers drain GPU work first and
        may help with Cox work when their GPU queue is empty."""
        if gpu is not None:
            try:
                return gpu_work.get_nowait(), gpu_work
            except queue.Empty:
                pass
        try:
            return cox_work.get_nowait(), cox_work
        except queue.Empty:
            return None, None

    def worker(gpu) -> None:
        while True:
            row, source = take_row(gpu)
            if row is None:
                return
            name = row["run_name"]
            config = write_task_config(row)
            log_path = log_dir / f"{name}.log"
            command = [sys.executable, str(DRIVER), "--task", str(config)]
            env = dict(os.environ)
            env["CUDA_VISIBLE_DEVICES"] = "" if gpu is None else str(gpu)
            env["OMP_NUM_THREADS"] = "2" if gpu is None else "4"
            env["MKL_NUM_THREADS"] = "2" if gpu is None else "4"
            label = "cpu" if gpu is None else gpu
            started = time.time()
            attempt = 0
            ok = False
            returncode = None
            while attempt <= args.retries and not ok:
                attempt += 1
                if gpu is not None:
                    wait_for_gpu(gpu, log_path)
                with lock:
                    status["jobs"][name].update({
                        "status": "running", "gpu": label, "attempt": attempt,
                    })
                write_status()
                with log_path.open("a", encoding="utf-8") as handle:
                    handle.write(
                        f"\n### attempt {attempt} gpu={label} "
                        f"{time.strftime('%Y-%m-%dT%H:%M:%S%z')}\n"
                        f"# command={' '.join(command)}\n"
                    )
                    handle.flush()
                    try:
                        proc = subprocess.run(
                            command, cwd=str(ROOT), env=env, stdout=handle,
                            stderr=subprocess.STDOUT, timeout=args.job_timeout,
                            check=False,
                        )
                        returncode = proc.returncode
                    except subprocess.TimeoutExpired:
                        returncode = -9
                        handle.write(f"\n# TIMEOUT after {args.job_timeout}s\n")
                ok = returncode == 0 and is_complete(row)
                if not ok and attempt <= args.retries:
                    time.sleep(5)
            elapsed = time.time() - started
            with lock:
                status["jobs"][name].update({
                    "status": "complete" if ok else "failed",
                    "returncode": returncode,
                    "attempts": attempt,
                    "elapsed_sec": round(elapsed, 1),
                    "gpu": label,
                })
                aggregate.write(
                    f"{time.strftime('%Y-%m-%dT%H:%M:%S%z')} "
                    f"{'done' if ok else 'FAIL'} {name} gpu={label} "
                    f"rc={returncode} attempts={attempt} {elapsed:.0f}s\n"
                )
                aggregate.flush()
            write_status()
            print(f"[{'done' if ok else 'FAIL'}] {name} gpu={label} "
                  f"rc={returncode} attempts={attempt} {elapsed:.0f}s", flush=True)
            source.task_done()

    threads = [threading.Thread(target=worker, args=(gpu,), daemon=True)
               for gpu in worker_gpus]
    threads += [threading.Thread(target=worker, args=(None,), daemon=True)
                for _ in range(cox_cpu_workers)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    aggregate.close()
    write_status()
    final = status["counts"]
    print(f"[finished] {json.dumps(final, ensure_ascii=False)}", flush=True)
    return 0 if final.get("failed", 0) == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
