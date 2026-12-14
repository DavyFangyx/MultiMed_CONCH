#!/usr/bin/env python3
"""Real five-fold CONCH entry validation for HNSC(OS) and BRCA(PFI).

Six tasks = {HNSC, BRCA} x {MLP flatten, SNN flatten, Cox}.  Each task runs
five folds through the stock ``evaluate.run_one`` path, with each fold loading
its own per-fold CONCH bank (formal scalar + D/P readout columns, Full R/V
rows).  The formal legacy clinical protocol is used: whole-cohort bins,
train+val+test censoring reference, best-val checkpoint and epoch-wise
``cox_surv``.  Labels, splits, patient sets, seed and model code are unchanged.
Cox is CPU-only and limited to two BLAS threads; MLP/SNN use one physical GPU
(5/6/7 only).

Outputs under ``results/conch_fivefold_entry_20261213``: per-fold logs,
``split_k_results.pkl``, exported patient predictions, task summaries and
``Main_CONCH五折结果.csv``.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import pickle
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DRIVER = ROOT / "scripts" / "conch_eval_one_fold_20261213.py"
DEFAULT_BANK_ROOT = ROOT / "results" / "conch_banks_20261213"
DEFAULT_OUT = ROOT / "results" / "conch_fivefold_entry_20261213"
TASK_PROTOCOL = "legacy_clinical_v1"
PFI_CANCERS = {"BRCA", "DLBC", "LGG", "PRAD", "READ", "TGCT", "THCA", "THYM"}
TASKS = [
    ("TCGA-HNSC", "mlp_clinic_flatten"),
    ("TCGA-HNSC", "snn_clinic_flatten"),
    ("TCGA-HNSC", "clinic_cox"),
    ("TCGA-BRCA", "mlp_clinic_flatten"),
    ("TCGA-BRCA", "snn_clinic_flatten"),
    ("TCGA-BRCA", "clinic_cox"),
]


def _study(dataset: str) -> str:
    return dataset.lower().replace("-", "_")


def _endpoint(dataset: str) -> str:
    return "PFI" if dataset.replace("TCGA-", "").replace("TCGA_", "") in PFI_CANCERS else "OS"


def _pfi_args(dataset: str) -> list[str]:
    study = _study(dataset)
    return [
        "--label-file", str(ROOT / "results/labels_cdr_pfi" / f"{study}__landmark_0.csv"),
        "--split-dir", str(ROOT / "Clinic_Analyzer/data/splits/cdr_pfi" / study),
        "--label-col", "survival_months",
    ]


def _bank_info(bank_dir: Path) -> dict[str, Any]:
    index = json.loads((bank_dir / "field_index.json").read_text(encoding="utf-8"))
    return {
        "n_fields": int(index.get("n_fields") or 0),
        "n_rows": int(index.get("n_rows") or 0),
        "embed_dim": int(index.get("embed_dim") or 0),
        "fields": [str(field) for field in index.get("fields") or []],
        "scalar_fields": [str(field) for field in index.get("scalar_fields") or []],
        "readout_columns": [str(field) for field in index.get("readout_columns") or []],
    }


def _export_predictions(pkl_path: Path, out_csv: Path) -> int:
    if not pkl_path.is_file():
        return 0
    with pkl_path.open("rb") as handle:
        payload = pickle.load(handle)
    rows = []
    if isinstance(payload, dict):
        for case_id, item in payload.items():
            if not isinstance(item, dict):
                continue
            rows.append({
                "case_id": case_id, "time": item.get("time"), "risk": item.get("risk"),
                "censorship": item.get("censorship"),
                "clinical": json.dumps(item.get("clinical"), ensure_ascii=False)
                if item.get("clinical") is not None else "",
                "logits": json.dumps(item.get("logits").tolist()
                                     if hasattr(item.get("logits"), "tolist")
                                     else item.get("logits")),
            })
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=[
            "case_id", "time", "risk", "censorship", "clinical", "logits"],
            lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return len(rows)


def _read_partial_metrics(task_dir: Path, fold: int) -> dict[str, Any]:
    path = task_dir / f"test_result_partial_{fold}_{fold + 1}.csv"
    if not path.is_file():
        return {}
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    return rows[0] if rows else {}


def _log_has_current_protocol(log_path: Path | None) -> bool:
    if log_path is None or not log_path.is_file():
        return False
    lines = log_path.read_text(encoding="utf-8", errors="ignore").splitlines()
    # Only the last run segment counts.  The worker appends a "### ..." marker
    # before every fold attempt, so a protocol line from an earlier run cannot
    # make a later failed attempt look complete.
    last_marker = -1
    for index, line in enumerate(lines):
        if line.startswith("### "):
            last_marker = index
    for line in lines[last_marker + 1:]:
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            payload = json.loads(line)
        except json.JSONDecodeError:
            continue
        if payload.get("status") == "complete" and payload.get("protocol") == TASK_PROTOCOL:
            return True
    return False


def _actual_run_dir(task_dir: Path, task_name: str, model: str,
                    log_path: Path | None = None) -> Path:
    """Return the nested results_dir produced by evaluate.run_one.

    run_one/_prepare_for_experiment writes under
    ``task_dir/runs/<run_name>/<model>``.  Prefer the driver's final JSON
    ``results_dir`` and fall back to that deterministic nested path.
    """
    fallback = task_dir / "runs" / task_name / model
    if log_path is not None and log_path.is_file():
        for line in reversed(log_path.read_text(encoding="utf-8", errors="ignore").splitlines()):
            line = line.strip()
            if not line.startswith("{") or '"status": "complete"' not in line:
                continue
            try:
                payload = json.loads(line)
            except Exception:
                continue
            path = Path(str(payload.get("results_dir") or ""))
            if path.is_dir():
                return path
    return fallback


def _collect_fold(dataset: str, model: str, fold: int, bank_root: Path,
                  out_root: Path) -> dict[str, Any]:
    """Collect one completed fold without training."""
    endpoint = _endpoint(dataset)
    task_name = f"{dataset}__{model}__conch_full"
    task_dir = out_root / "runs" / task_name / model
    log_path = out_root / "logs" / f"{task_name}_fold{fold}.log"
    actual_dir = _actual_run_dir(task_dir, task_name, model, log_path)
    bank_dir = bank_root / dataset / f"fold{fold}"
    info = _bank_info(bank_dir) if (bank_dir / "field_index.json").is_file() else {}
    metrics = _read_partial_metrics(actual_dir, fold)
    cox_path = actual_dir / f"cox_fit_fold{fold}.json"
    cox = json.loads(cox_path.read_text(encoding="utf-8")) if cox_path.is_file() else {}
    predictions_csv = out_root / "predictions" / task_name / f"fold{fold}.csv"
    pkl_path = actual_dir / f"split_{fold}_results.pkl"
    n_predictions = _export_predictions(pkl_path, predictions_csv) if pkl_path.is_file() else 0
    trained = (bool(metrics or pkl_path.is_file())
               and _log_has_current_protocol(log_path))
    return {
        "dataset": dataset, "endpoint": endpoint, "model": model,
        "view": "full", "fold": fold,
        "n_fields": info.get("n_fields", ""), "n_rows": info.get("n_rows", ""),
        "embed_dim": info.get("embed_dim", ""),
        "status": "trained" if trained else "failed",
        "returncode": 0 if trained else "",
        "test_cindex": metrics.get("test_cindex", ""),
        "test_IBS": metrics.get("test_IBS", ""),
        "cox_converged": cox.get("converged", ""),
        "cox_iterations": cox.get("iterations", ""),
        "cox_grad_max": cox.get("gradient_max", ""),
        "n_predictions": n_predictions,
        "predictions_csv": str(predictions_csv) if n_predictions else "",
        "run_dir": str(actual_dir),
        "log": str(log_path),
        "elapsed_sec": "",
    }


def _run_fold(dataset: str, model: str, fold: int, bank_root: Path, out_root: Path,
              epochs: int, gpu: str) -> dict[str, Any]:
    study = _study(dataset)
    endpoint = _endpoint(dataset)
    task_name = f"{dataset}__{model}__conch_full"
    task_dir = out_root / "runs" / task_name / model
    bank_dir = bank_root / dataset / f"fold{fold}"
    clinic_dir = bank_dir / "embeddings/pt"
    log_path = out_root / "logs" / f"{task_name}_fold{fold}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    command = [
        sys.executable, str(DRIVER),
        "--clinic-dir", str(clinic_dir),
        "--study", study,
        "--run-name", task_name,
        "--modality", model,
        "--results-dir", str(task_dir),
        "--fold", str(fold),
        "--endpoint", endpoint,
        "--epochs", str(epochs),
    ]
    if endpoint == "PFI":
        command += _pfi_args(dataset)
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = "" if model == "clinic_cox" else str(gpu)
    threads = "2" if model == "clinic_cox" else "4"
    env["OMP_NUM_THREADS"] = threads
    env["MKL_NUM_THREADS"] = threads
    started = time.time()
    with log_path.open("a", encoding="utf-8") as handle:
        handle.write(f"\n### {time.strftime('%Y-%m-%dT%H:%M:%S%z')} fold={fold}\n")
        handle.write("# " + " ".join(command) + "\n")
        handle.flush()
        proc = subprocess.run(command, cwd=str(ROOT), env=env,
                              stdout=handle, stderr=subprocess.STDOUT, check=False)
    info = _bank_info(bank_dir) if (bank_dir / "field_index.json").is_file() else {}
    actual_dir = _actual_run_dir(task_dir, task_name, model, log_path)
    metrics = _read_partial_metrics(actual_dir, fold)
    cox_path = actual_dir / f"cox_fit_fold{fold}.json"
    cox = json.loads(cox_path.read_text(encoding="utf-8")) if cox_path.is_file() else {}
    predictions_csv = out_root / "predictions" / task_name / f"fold{fold}.csv"
    pkl_path = actual_dir / f"split_{fold}_results.pkl"
    n_predictions = _export_predictions(pkl_path, predictions_csv) if pkl_path.is_file() else 0
    trained = (proc.returncode == 0 and (bool(metrics) or pkl_path.is_file())
               and _log_has_current_protocol(log_path))
    return {
        "dataset": dataset, "endpoint": endpoint, "model": model,
        "view": "full", "fold": fold,
        "n_fields": info.get("n_fields", ""), "n_rows": info.get("n_rows", ""),
        "embed_dim": info.get("embed_dim", ""),
        "status": "trained" if trained else "failed",
        "returncode": proc.returncode,
        "test_cindex": metrics.get("test_cindex", ""),
        "test_IBS": metrics.get("test_IBS", ""),
        "cox_converged": cox.get("converged", ""),
        "cox_iterations": cox.get("iterations", ""),
        "cox_grad_max": cox.get("gradient_max", ""),
        "n_predictions": n_predictions,
        "predictions_csv": str(predictions_csv) if n_predictions else "",
        "run_dir": str(actual_dir),
        "log": str(log_path),
        "elapsed_sec": round(time.time() - started, 1),
    }


def _run_task(dataset: str, model: str, folds: list[int], bank_root: Path,
              out_root: Path, epochs: int, gpu: str) -> list[dict[str, Any]]:
    return [_run_fold(dataset, model, fold, bank_root, out_root, epochs, gpu)
            for fold in folds]


def _update_bank_table(table_path: Path, results: list[dict[str, Any]]) -> None:
    if not table_path.is_file():
        return
    with table_path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    fieldnames = list(rows[0]) if rows else []
    status = {(row["dataset"], int(row["fold"])): row["status"] for row in results
              if row.get("view") == "full"}
    for row in rows:
        key = (row.get("dataset"), int(row.get("fold", -1)))
        if row.get("view") == "full" and key in status:
            row["load_status"] = "loaded" if status[key] == "trained" else "failed"
            row["train_status"] = status[key]
    with table_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _execute_tasks(tasks, folds, bank_root, out_root, epochs, jobs, device):
    results: list[dict[str, Any]] = []
    gpu_slots = [value.strip() for value in str(device).split(",") if value.strip()]
    task_gpus: dict[tuple[str, str], str] = {}
    gpu_index = 0
    for dataset, model in tasks:
        if model == "clinic_cox":
            task_gpus[(dataset, model)] = ""
        else:
            task_gpus[(dataset, model)] = gpu_slots[gpu_index % len(gpu_slots)]
            gpu_index += 1

    def task_runner(dataset: str, model: str) -> list[dict[str, Any]]:
        return _run_task(dataset, model, folds, bank_root, out_root,
                         epochs, task_gpus[(dataset, model)])

    if jobs <= 1:
        for dataset, model in tasks:
            results.extend(task_runner(dataset, model))
    else:
        with ThreadPoolExecutor(max_workers=jobs) as executor:
            future_map = {executor.submit(task_runner, dataset, model): (dataset, model)
                          for dataset, model in tasks}
            for future in as_completed(future_map):
                results.extend(future.result())
    return results


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", default=None)
    parser.add_argument("--models", default=None)
    parser.add_argument("--folds", default="0,1,2,3,4")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--bank-root", type=Path, default=DEFAULT_BANK_ROOT)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--device", default="5",
                        help="physical GPU for MLP/SNN (5/6/7 only); Cox is CPU")
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--collect-only", action="store_true",
                        help="re-collect existing run_one outputs without training")
    args = parser.parse_args(argv)
    out_root = Path(args.out)
    if (out_root.exists() and any(out_root.iterdir()) and not args.overwrite
            and not args.dry_run and not args.collect_only):
        raise SystemExit(f"refusing to overwrite existing five-fold products: {out_root}")
    if not args.dry_run:
        out_root.mkdir(parents=True, exist_ok=True)
    datasets = ([value.strip() for value in args.datasets.split(",") if value.strip()]
                if args.datasets else None)
    models = ([value.strip() for value in args.models.split(",") if value.strip()]
              if args.models else None)
    folds = [int(value) for value in args.folds.split(",") if value.strip()]
    tasks = [(dataset, model) for dataset, model in TASKS
             if (datasets is None or dataset in datasets)
             and (models is None or model in models)]

    if args.dry_run:
        for dataset, model in tasks:
            for fold in folds:
                bank_dir = args.bank_root / dataset / f"fold{fold}"
                print(dataset, model, fold, bank_dir)
        return 0

    if args.collect_only:
        results = [_collect_fold(dataset, model, fold, args.bank_root, out_root)
                   for dataset, model in tasks for fold in folds]
    else:
        results = _execute_tasks(tasks, folds, args.bank_root, out_root,
                                 args.epochs, args.jobs, args.device)

    results.sort(key=lambda row: (row["dataset"], row["model"], row["fold"]))
    table = out_root / "Main_CONCH五折结果.csv"
    with table.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(results[0]) if results else [
            "dataset", "endpoint", "model", "view", "fold", "status"], lineterminator="\n")
        writer.writeheader()
        writer.writerows(results)
    summary = {}
    for dataset, model in tasks:
        rows = [row for row in results if row["dataset"] == dataset and row["model"] == model]
        cindices = [float(row["test_cindex"]) for row in rows
                    if row["test_cindex"] not in ("", None)]
        summary[f"{dataset}__{model}"] = {
            "dataset": dataset, "model": model, "endpoint": _endpoint(dataset),
            "view": "full", "folds": len(rows),
            "folds_trained": sum(1 for row in rows if row["status"] == "trained"),
            "complete": all(row["status"] == "trained" for row in rows) and len(rows) == 5,
            "mean_test_cindex": (sum(cindices) / len(cindices)) if cindices else None,
            "per_fold_cindex": {str(row["fold"]): row["test_cindex"] for row in rows},
        }
    (out_root / "task_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    _update_bank_table(args.bank_root / "Main_CONCH编码准备与五折接通.csv", results)
    print(json.dumps({"table": str(table), "tasks": summary}, ensure_ascii=False))
    return 0 if all(item["complete"] for item in summary.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
