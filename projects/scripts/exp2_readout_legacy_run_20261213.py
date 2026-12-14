#!/usr/bin/env python3
"""Experiment 2 (problem 2, 3a/3c) single-column arm runner.

Consumes ``results/main_pipeline_reconnect_20261212/r3r4_readout_no_parent/
job_plan_no_groups.csv`` (9,780 single-input arms: 1,630 columns x 3 models x
full/r_only).  One task = one cancer x column x model x view = one
``Clinic_Analyzer/evaluate.py`` process over folds 0..4, launched through
``scripts/exp2_eval_one_20261212.py``.

Scope guard:
  * only GPUs 5, 6, 7 are authorized; one worker process per GPU;
  * group arms (non-empty group_fields) are refused/skipped (out of scope);
  * no FULL / deletion-loss / SHAP / group / conditional arms.

Resumability: a task is skipped only when its output directory has all five
``split_*_results.pkl`` and its ``exp2_task.json`` records the current formal
protocol (``legacy_clinical_v1_type_wise_r2_full_vocab``).  Old fixed-epoch/train-only results are
therefore never reused as complete.  Failed tasks are retried at most twice
(3 attempts).

Preflight (CPU only, no training): for the current full-cohort catalogue,
plan rows with ``vocab_scope=full_cohort`` are authoritative (the full fixed
patient set defines schema/vocab; numeric mean/std remain train-fold).  For
older/train-vocab plans without that marker, a readout column is only
schedulable when it exists in the *train-fitted* semantic-readout index of
every one of the five fold banks; such tasks are classified
``blocked_fold_variant_column`` and not scheduled.  The counts are reported in
``preflight/job_classification.csv``.

Usage:
  # classification only (no GPU); a new type-wise root is required:
  python scripts/exp2_readout_run_20261212.py --dry-run --out <new-root>
  # one-task smoke on GPU 5:
  python scripts/exp2_readout_run_20261212.py --execute --out <new-root> --gpus 5 \
      --only-dataset TCGA-HNSC --only-field demographic.age_at_index \
      --only-model mlp_clinic_flatten --only-view full
  # full run (one worker per authorized GPU 5/6/7):
  python scripts/exp2_readout_run_20261212.py --execute --out <new-root> --gpus 5,6,7
  # raised parallelism: one worker per GPU + 2 CPU-only Cox workers
  python scripts/exp2_readout_run_20261212.py --execute --out <new-root> --gpus 5,6,7 \
      --workers-per-gpu 5:1,6:1,7:1 --cox-cpu-workers 2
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
PLAN = ROOT / "results/main_pipeline_reconnect_20261212/r3r4_readout_no_parent/job_plan_no_groups.csv"
OUT = ROOT / "results/experiment2_readout_20261212"
BANK_ROOT = ROOT / "results/main_pipeline_reconnect_20261212/banks_no_parent"
DRIVER = ROOT / "scripts/exp2_eval_one_20261212.py"
AUTHORIZED_GPUS = {5, 6, 7}
TASK_PROTOCOL = "legacy_clinical_v1_type_wise_r2_full_vocab"
TASK_ENCODING = "type_wise"
PFI_CANCERS = {"BRCA", "DLBC", "LGG", "PRAD", "READ", "TGCT", "THCA", "THYM"}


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


def vocab_scope_for_row(row: dict) -> str:
    """Plan row first, then the bank index's full-vocab declaration."""
    scope = str(row.get("vocab_scope") or "")
    if scope:
        return scope
    clinic_dir = row.get("clinic_dir")
    if not clinic_dir:
        return ""
    index_path = Path(clinic_dir).parent.parent / "field_index.json"
    if not index_path.is_file():
        return ""
    try:
        payload = json.loads(index_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return ""
    return str(payload.get("vocab_scope") or "")


def output_dir_for(row: dict) -> Path:
    return OUT / "runs" / row["run_name"] / row["model"]


def task_protocol(directory: Path) -> str | None:
    path = directory / "exp2_task.json"
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return str(payload.get("protocol") or "") or None


def is_complete(row: dict) -> bool:
    directory = output_dir_for(row)
    return (
        task_protocol(directory) == TASK_PROTOCOL
        and all((directory / f"split_{fold}_results.pkl").is_file()
                for fold in range(5))
    )


def load_plan() -> list[dict]:
    with PLAN.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        row["onehot_fields"] = json.loads(row["onehot_fields"]) if row["onehot_fields"] else []
    return rows


class FoldIndexCache:
    """Per (dataset, view, fold) scalar-field and readout-column identity sets."""

    def __init__(self) -> None:
        self._scalar: dict[tuple[str, str, int], set[str]] = {}
        self._readout: dict[tuple[str, str, int], set[str]] = {}
        self._errors: dict[tuple[str, str, int], str] = {}

    def _load(self, dataset: str, view: str, fold: int) -> None:
        key = (dataset, view, fold)
        if key in self._scalar or key in self._errors:
            return
        folder = f"fold{fold}" + ("_r3" if view == "r_only" else "")
        index_path = BANK_ROOT / dataset / folder / "field_index.json"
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

    def fold_error(self, dataset: str, view: str) -> str | None:
        for fold in range(5):
            self._load(dataset, view, fold)
            error = self._errors.get((dataset, view, fold))
            if error:
                return error
        return None

    def schedulable(self, dataset: str, view: str, field: str) -> bool:
        for fold in range(5):
            self._load(dataset, view, fold)
            if field in self._scalar[(dataset, view, fold)]:
                continue
            if field in self._readout[(dataset, view, fold)]:
                continue
            return False
        return True


def classify(row: dict, cache: FoldIndexCache) -> tuple[str, str]:
    if row.get("group_fields"):
        return "group_arm_skipped", "group arms are out of scope for this batch"
    if row.get("status") != "ready":
        return "plan_not_ready", f"job plan status={row.get('status')}"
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
    for bank in row["bank_paths"].split(";"):
        if not Path(bank).is_dir():
            return "preflight_error", f"bank missing: {bank}"
    error = cache.fold_error(row["dataset"], row["view"])
    if error:
        return "preflight_error", error
    if not row["onehot_fields"]:
        return "preflight_error", "empty onehot_fields"
    if str(row.get("vocab_scope") or "") == "full_cohort":
        # Full-cohort catalogue: membership in the plan is authoritative; a
        # column may be absent from a fold's train-fitted bank and still be a
        # declared, fixed identity for that fold.
        return "pending", ""
    field = row["onehot_fields"][0]
    if not cache.schedulable(row["dataset"], row["view"], field):
        return (
            "blocked_fold_variant_column",
            "column absent from at least one fold's train-fitted readout index; "
            "single-clinic_dir entry cannot express it",
        )
    return "pending", ""


def write_classification(rows: list[dict], classes: dict[str, tuple[str, str]],
                         path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = ["run_name", "dataset", "field", "model", "view", "encoding",
               "vocab_scope", "endpoint", "class", "reason", "output_dir"]
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            cls, reason = classes[row["run_name"]]
            writer.writerow({
                "run_name": row["run_name"], "dataset": row["dataset"],
                "field": row["field"], "model": row["model"], "view": row["view"],
                "encoding": TASK_ENCODING,
                "vocab_scope": vocab_scope_for_row(row),
                "endpoint": endpoint_for(row["dataset"]),
                "class": cls, "reason": reason,
                "output_dir": str(output_dir_for(row)),
            })
    return path


def build_task_payload(row: dict) -> dict:
    route = route_for(row["dataset"])
    payload = {
        "dataset": row["dataset"],
        "field": row["field"],
        "group_fields": row["group_fields"],
        "readout_columns": row["readout_columns"],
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
        "allow_management_fields": str(row["allow_management_fields"]).lower() == "true",
        "vocab_scope": vocab_scope_for_row(row),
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


def gpu_snapshot(gpus: list[int]) -> str:
    query = subprocess.run(
        ["nvidia-smi", "--query-gpu=index,memory.used,memory.total,utilization.gpu",
         "--format=csv,noheader"],
        capture_output=True, text=True, check=False,
    ).stdout
    return "; ".join(line for line in query.splitlines()
                     if line.split(",")[0].strip() in {str(gpu) for gpu in gpus})


def main(argv: list[str] | None = None) -> int:
    global OUT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=None,
                        help="new type-wise result root; required (the historical "
                             "experiment2 root is read-only)")
    parser.add_argument("--gpus", default="5,6,7")
    parser.add_argument("--workers-per-gpu", default=None,
                        help="per-GPU worker counts, e.g. '5:3,6:3,7:3'; "
                             "all GPUs listed in --gpus must be covered")
    parser.add_argument("--cox-cpu-workers", type=int, default=0,
                        help="extra CPU-only workers for clinic_cox tasks "
                             "(Cox fits on CPU float64 by design; no GPU slot)")
    parser.add_argument("--execute", action="store_true",
                        help="actually launch training; default is classification only")
    parser.add_argument("--dry-run", action="store_true",
                        help="print classification counts and the first pending tasks")
    parser.add_argument("--only-dataset", default=None)
    parser.add_argument("--only-field", default=None)
    parser.add_argument("--only-model", default=None)
    parser.add_argument("--only-view", default=None)
    parser.add_argument("--max-tasks", type=int, default=None)
    parser.add_argument("--job-timeout", type=int, default=7200)
    parser.add_argument("--retries", type=int, default=2)
    parser.add_argument("--skip-preflight-blocked", action="store_true",
                        help="proceed with the pending tasks and leave "
                             "blocked_fold_variant_column tasks unscheduled")
    parser.add_argument("--schedule-preflight-blocked", action="store_true",
                        help="schedule blocked_fold_variant_column tasks anyway "
                             "(diagnostic only; they will fail)")
    args = parser.parse_args(argv)
    if args.out is None:
        raise SystemExit(
            "--out is required: pass a new type-wise result root; the historical "
            "experiment2 root is not writable by default")
    OUT = args.out
    legacy_root = (ROOT / "results/experiment2_readout_20261212").resolve()
    if OUT.resolve() == legacy_root:
        raise SystemExit(
            "refusing to write the historical three-state experiment2 root; "
            "pass --out <new type-wise root>")

    gpus = [int(item) for item in args.gpus.split(",") if item.strip()]
    if not gpus or any(gpu not in AUTHORIZED_GPUS for gpu in gpus):
        raise SystemExit(f"only GPUs {sorted(AUTHORIZED_GPUS)} are authorized, got {gpus}")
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
    print(f"[plan] worker_gpus={worker_gpus} cox_cpu_workers={cox_cpu_workers} "
          f"total_workers={workers}", flush=True)

    rows = load_plan()
    if args.only_dataset:
        rows = [row for row in rows if row["dataset"] == args.only_dataset]
    if args.only_field:
        rows = [row for row in rows if row["field"] == args.only_field]
    if args.only_model:
        rows = [row for row in rows if row["model"] == args.only_model]
    if args.only_view:
        rows = [row for row in rows if row["view"] == args.only_view]
    # A new encoding cannot resume or overwrite the old three-state batch.
    if (OUT / "runs").is_dir():
        for previous in (OUT / "runs").glob("*/*/exp2_task.json"):
            if json.loads(previous.read_text(encoding="utf-8")).get("protocol") != TASK_PROTOCOL:
                raise SystemExit("existing results use a different encoding; preserve the old root and use a separate two-state output directory")
    cache = FoldIndexCache()
    classes = {row["run_name"]: classify(row, cache) for row in rows}
    filtered = any([args.only_dataset, args.only_field, args.only_model, args.only_view])
    classification_path = OUT / "preflight" / (
        "job_classification_filtered.csv" if filtered else "job_classification.csv"
    )
    path = write_classification(rows, classes, classification_path)
    counts: dict[str, int] = {}
    for cls, _reason in classes.values():
        counts[cls] = counts.get(cls, 0) + 1
    print(f"[plan] rows={len(rows)} classification={json.dumps(counts, ensure_ascii=False)}")
    print(f"[plan] classification_csv={path}")
    blocked = [row["run_name"] for row in rows
               if classes[row["run_name"]][0] == "blocked_fold_variant_column"]
    if blocked:
        print(f"[plan] blocked_fold_variant_column={len(blocked)}; first={blocked[:5]}")
    pending = sorted(
        (row for row in rows if classes[row["run_name"]][0] == "pending"
         or (args.schedule_preflight_blocked
             and classes[row["run_name"]][0] == "blocked_fold_variant_column")),
        key=lambda row: (row["dataset"], row["model"], row["view"], row["field"]),
    )
    if args.max_tasks is not None:
        pending = pending[:args.max_tasks]
    print(f"[plan] pending_to_run={len(pending)} complete_existing={counts.get('complete_existing', 0)}")
    if not args.execute:
        for row in pending[:10]:
            print(f"  {row['run_name']}")
        print("[plan] classification only; pass --execute to launch training")
        return 0
    if blocked and not (args.skip_preflight_blocked or args.schedule_preflight_blocked):
        print("[plan] refusing to launch with unscheduled blocked tasks; "
              "pass --skip-preflight-blocked to run the remaining pending tasks")
        return 3

    print(f"[gpu] {gpu_snapshot(gpus)}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    log_dir = OUT / "logs/train"
    log_dir.mkdir(parents=True, exist_ok=True)
    status_path = OUT / "run_status.json"
    lock = threading.Lock()
    status: dict = {
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "gpus": gpus,
        "worker_gpus": worker_gpus,
        "cox_cpu_workers": cox_cpu_workers,
        "workers": workers,
        "job_timeout_sec": args.job_timeout,
        "retries": args.retries,
        "plan": str(PLAN),
        "classification": counts,
        "jobs": {},
    }
    for row in rows:
        cls, reason = classes[row["run_name"]]
        status["jobs"][row["run_name"]] = {
            "dataset": row["dataset"],
            "field": row["field"],
            "model": row["model"],
            "view": row["view"],
            "endpoint": endpoint_for(row["dataset"]),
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
