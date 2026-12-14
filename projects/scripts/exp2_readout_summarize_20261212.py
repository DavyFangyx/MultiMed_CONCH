#!/usr/bin/env python3
"""Experiment 2 (problem 2, 3a/3c) batch scoring / export / summary.

Consumes completed single-column arms under ``--out/runs/<run_name>/<model>``
(a new type-wise root; the historical experiment2 root is rejected by default)
and applies the official R3/R4 tools:

  * scoring  -> ``scripts/r3r4_score_predictions.py`` (one call per fold)
  * export   -> ``scripts/r3r4_export_predictions.py`` (one call per fold)
  * summary  -> ``scripts/r3r4_summarize.py`` (one call per dataset,
                bootstrap=2000, seed=0, 95% CI)

Scoring is run for both views by default (``--score-views r_only`` scores only
the R-only view).  The official v(R->O) quantity is still computed for R-only
only.  If a fold's scoring artifact is ``not_estimable`` the export keeps the
risk rows without NLL and the summary records v as not_estimable, as the
scripts prescribe.

Outputs (all new, under OUT):
  scoring/<run_name>/fold<K>/scoring_artifact.json
  predictions/<run_name>/fold<K>/predictions.json
  predictions/<run_name>/predictions_all_folds.json
  summary/<dataset>/...                     (official bundle)
  summary/per_task_summary.csv              (one row per arm)
  summary/aggregate_dataset_model_view.csv
  summary/summary.json
  报告.md
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/experiment2_readout_20261212"
STATS_ROOT = ROOT / "results/main_pipeline_reconnect_20261212/r3r4_readout_no_parent"
SCORE = ROOT / "scripts/r3r4_score_predictions.py"
EXPORT = ROOT / "scripts/r3r4_export_predictions.py"
SUMMARIZE = ROOT / "scripts/r3r4_summarize.py"
PYTHON = sys.executable
TASK_PROTOCOL = "legacy_clinical_v1_type_wise_r2_full_vocab"
TASK_ENCODING = "type_wise"
FORMAL_BOOTSTRAP_SCHEME = "within_fold_event_censor_stratified_paired"
PFI_CANCERS = {"BRCA", "DLBC", "LGG", "PRAD", "READ", "TGCT", "THCA", "THYM"}
_CASE_ID_RE = re.compile(r"^(TCGA-[A-Z0-9]{2}-[A-Z0-9]{4})", re.IGNORECASE)


def _case_id(value: str) -> str:
    text = str(value).strip()
    match = _CASE_ID_RE.match(text)
    return match.group(1).upper() if match else text


def _set_out_root(path: str | Path) -> None:
    global OUT
    OUT = Path(path)


def endpoint_for(dataset: str) -> str:
    return "PFI" if dataset.replace("TCGA-", "").replace("TCGA_", "") in PFI_CANCERS else "OS"


def safe(value: str) -> str:
    return "".join(ch if ch.isalnum() or ch in "-_." else "_" for ch in str(value))[:180]


def load_task_configs() -> dict[str, dict]:
    configs = {}
    directory = OUT / "task_configs"
    if not directory.is_dir():
        return configs
    latest: dict[str, tuple[float, dict]] = {}
    for path in directory.glob("*.json"):
        payload = json.loads(path.read_text(encoding="utf-8"))
        run_name = payload["run_name"]
        mtime = path.stat().st_mtime
        if run_name not in latest or mtime > latest[run_name][0]:
            latest[run_name] = (mtime, payload)
    return {run_name: payload for run_name, (_mtime, payload) in latest.items()}


def _vocab_scope_for_job(job: dict) -> str:
    scope = str(job.get("vocab_scope") or "")
    if scope:
        return scope
    clinic_dir = job.get("clinic_dir")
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


def _task_protocol(model_dir: Path) -> str | None:
    path = model_dir / "exp2_task.json"
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return str(payload.get("protocol") or "") or None


def completed_tasks(configs: dict[str, dict]) -> dict[str, Path]:
    tasks = {}
    runs = OUT / "runs"
    if not runs.is_dir():
        return tasks
    for model_dir in sorted(runs.glob("*/*")):
        run_name = model_dir.parent.name
        if run_name not in configs:
            continue
        if _task_protocol(model_dir) != TASK_PROTOCOL:
            continue
        if all((model_dir / f"split_{fold}_results.pkl").is_file() for fold in range(5)):
            tasks[run_name] = model_dir
    return tasks


def run_cli(command: list[str], log_path: Path) -> tuple[int, str]:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as handle:
        handle.write(f"\n### {time.strftime('%Y-%m-%dT%H:%M:%S%z')} "
                     f"{' '.join(command)}\n")
        handle.flush()
        proc = subprocess.run(command, cwd=str(ROOT), stdout=handle,
                              stderr=subprocess.STDOUT, check=False)
    return proc.returncode, str(log_path)


def score_and_export(job: dict) -> dict:
    """Score + export all five folds of one arm.  Returns a metrics record."""
    run_name = job["run_name"]
    run_dir = Path(job["run_dir"])
    tag = safe(run_name)
    scoring_root = OUT / "scoring" / tag
    prediction_root = OUT / "predictions" / tag
    score_views = set(job["score_views"])
    fold_records = []
    errors = []
    for fold in range(5):
        scoring_path = scoring_root / f"fold{fold}" / "scoring_artifact.json"
        status = "not_requested"
        if job["view"] in score_views:
            if scoring_path.is_file():
                artifact = json.loads(scoring_path.read_text(encoding="utf-8"))
                status = artifact.get("status", "unknown")
            else:
                rc, log = run_cli([
                    PYTHON, str(SCORE), "--run-dir", str(run_dir),
                    "--out", str(scoring_root / f"fold{fold}"),
                    "--fold", str(fold), "--dataset", job["dataset"],
                    "--field", job["field"], "--model", job["model"],
                    "--view", job["view"],
                ], OUT / "logs/score" / f"{tag}.log")
                if rc not in (0, 2) or not scoring_path.is_file():
                    errors.append({"fold": fold, "stage": "score", "rc": rc, "log": log})
                    status = "score_failed"
                else:
                    status = json.loads(
                        scoring_path.read_text(encoding="utf-8")).get("status", "unknown")
        export_out = prediction_root / f"fold{fold}"
        export_path = export_out / "predictions.json"
        if (status == "complete" and export_path.is_file()
                and not any(row.get("nll") is not None
                            for row in json.loads(export_path.read_text(encoding="utf-8"))[0]["patients"])):
            # A plain export exists but a scoring artifact is now available;
            # re-export into a sibling directory (the official export refuses
            # to overwrite different content in place).
            export_out = prediction_root / f"fold{fold}__scored"
            export_path = export_out / "predictions.json"
        if not export_path.is_file():
            command = [
                PYTHON, str(EXPORT), "--run-dir", str(run_dir),
                "--out", str(export_out), "--fold", str(fold),
                "--dataset", job["dataset"], "--field", job["field"],
                "--model", job["model"], "--view", job["view"],
            ]
            if status == "complete":
                command += ["--scoring", str(scoring_path)]
            rc, log = run_cli(command, OUT / "logs/export" / f"{tag}.log")
            if rc != 0 or not export_path.is_file():
                errors.append({"fold": fold, "stage": "export", "rc": rc, "log": log})
                continue
        fold_payload = json.loads(export_path.read_text(encoding="utf-8"))
        patients = fold_payload[0]["patients"]
        nll_values = [row["nll"] for row in patients if row.get("nll") is not None]
        base_values = [row["baseline_nll"] for row in patients
                       if row.get("baseline_nll") is not None]
        fold_records.append({
            "fold": fold,
            "scoring_status": status,
            "export_path": str(export_path),
            "n_patients": len(patients),
            "nll_n": len(nll_values),
            "nll_mean": (sum(nll_values) / len(nll_values)) if nll_values else None,
            "baseline_nll_mean": (sum(base_values) / len(base_values)) if base_values else None,
        })
    combined_path = prediction_root / "predictions_all_folds.json"
    rows = []
    for record in fold_records:
        path = Path(record["export_path"])
        if path.is_file():
            rows.extend(json.loads(path.read_text(encoding="utf-8")))
    combined_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = combined_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(rows, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(combined_path)
    return {
        "run_name": run_name, "dataset": job["dataset"], "field": job["field"],
        "model": job["model"], "view": job["view"], "run_dir": str(run_dir),
        "endpoint": job["endpoint"], "snapshot": job.get("snapshot"),
        "vocab_scope": _vocab_scope_for_job(job),
        "split_dir": job.get("split_dir") or job.get("default_split_dir"),
        "label_file": job.get("label_file") or job.get("default_label_file"),
        "label_col": job.get("label_col") or "survival_months",
        "prediction_path": str(combined_path),
        "n_fold_entries": len(rows), "folds": fold_records, "errors": errors,
    }


def _parallel(jobs: list[dict], workers: int, label: str) -> list[dict]:
    results = []
    if workers <= 1:
        for job in jobs:
            results.append(score_and_export(job))
            print(f"[{label}] {job['run_name']}", flush=True)
        return results
    with ProcessPoolExecutor(
            max_workers=workers,
            initializer=_set_out_root,
            initargs=(str(OUT),)) as pool:
        futures = {pool.submit(score_and_export, job): job for job in jobs}
        for done, future in enumerate(as_completed(futures), 1):
            job = futures[future]
            try:
                results.append(future.result())
            except Exception as exc:  # pragma: no cover - defensive
                results.append({"run_name": job["run_name"], "dataset": job["dataset"],
                                "field": job["field"], "model": job["model"],
                                "view": job["view"], "run_dir": job["run_dir"],
                                "endpoint": job["endpoint"], "prediction_path": "",
                                "n_fold_entries": 0, "folds": [],
                                "errors": [{"stage": "exception", "error": repr(exc)}]})
            if done % 25 == 0 or done == len(futures):
                print(f"[{label}] {done}/{len(futures)} {job['run_name']}", flush=True)
    return results


def _record_arms(records: list[dict]) -> set[tuple[str, str]]:
    return {(str(record["field"]), str(record["model"])) for record in records}


def _cached_arms(payload: dict) -> set[tuple[str, str]]:
    return {(str(row["field"]), str(row["model"]))
            for row in (payload.get("rows") or [])
            if row.get("field") is not None and row.get("model") is not None}


def _bundle_reusable(payload: dict, records: list[dict]) -> bool:
    """A cached bundle is reusable only for the current support/scheme/encoding."""
    return (
        payload.get("support_contract") == "expected_support_v1"
        and payload.get("bootstrap_scheme") == FORMAL_BOOTSTRAP_SCHEME
        and str(payload.get("protocol") or "") == TASK_PROTOCOL
        and str(payload.get("encoding") or "") == TASK_ENCODING
        and str(payload.get("vocab_scope") or "") == "full_cohort"
        and _cached_arms(payload) == _record_arms(records)
    )


def summarize_dataset(dataset: str, records: list[dict], tag: str,
                      allow_partial: bool) -> dict:
    scopes = {str(record.get("vocab_scope") or "") for record in records}
    if records and scopes != {"full_cohort"}:
        return {
            "status": "failed",
            "reason": "vocab_scope must be exactly {'full_cohort'}; got "
                      f"{sorted(scopes)}",
            "rows": [],
        }
    out_dir = OUT / tag / dataset
    # The official runner writes a timestamped run_config.json and refuses to
    # re-enter an existing output directory, so an existing bundle is reused
    # verbatim; refresh into a new --tag instead of rewriting it.
    summary_path = out_dir / "summary.json"
    if summary_path.is_file():
        payload = json.loads(summary_path.read_text(encoding="utf-8"))
        if _bundle_reusable(payload, records):
            payload["_reused"] = True
            return payload
        # An old bundle without the expected-support contract or without the
        # formal stratified bootstrap may hide a missing fold or carry
        # non-stratified CIs.  A cached frozen bundle must also cover exactly
        # the current field×model records: a Cox-only bundle must not be reused
        # when NN models are added to the same tag.  Refresh into the existing
        # retry directory instead.
        out_dir = out_dir.with_name(
            f"{dataset}__retry_{time.strftime('%Y%m%dT%H%M%S')}")
        summary_path = out_dir / "summary.json"
    if out_dir.exists():
        # A previous attempt left a config/log but no summary; use a fresh
        # directory instead of re-entering the timestamped run record.
        out_dir = out_dir.with_name(
            f"{dataset}__retry_{time.strftime('%Y%m%dT%H%M%S')}")
    predictions = []
    for record in records:
        path = Path(record["prediction_path"])
        if path.is_file():
            predictions.extend(json.loads(path.read_text(encoding="utf-8")))
    if not predictions:
        return {"status": "skipped", "reason": "no predictions", "rows": []}
    pred_path = OUT / "predictions" / f"{dataset}__all_present_tasks.json"
    tmp = pred_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(predictions, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(pred_path)
    stats_path = STATS_ROOT / dataset / "stats/field_stats.csv"
    command = [
        PYTHON, str(SUMMARIZE), "--predictions", str(pred_path),
        "--out", str(out_dir), "--n-bootstrap", "2000", "--seed", "0",
    ]
    # Expected support is the fixed outer split actually consumed by this
    # training entry (PFI uses the CDR split dir; OS uses 5foldcv).  The
    # content snapshot folds are only a fallback.  The expected field list is
    # the fields present in this dataset's completed records, not
    # snapshot.fields (which contains scalar paths only and would reject every
    # readout column).
    split_dir = next(
        (record.get("split_dir") for record in records if record.get("split_dir")),
        None,
    )
    expected_folds = None
    if split_dir and Path(split_dir).is_dir():
        expected_folds = {}
        for fold in range(5):
            split_path = Path(split_dir) / f"splits_{fold}.csv"
            if not split_path.is_file():
                expected_folds = None
                break
            with split_path.open("r", encoding="utf-8-sig", newline="") as handle:
                ids = {
                    _case_id(row.get("test", ""))
                    for row in csv.DictReader(handle)
                    if str(row.get("test", "")).strip()
                }
            expected_folds[str(fold)] = sorted(ids)
    if expected_folds is None:
        snapshot_path = next(
            (record.get("snapshot") for record in records
             if record.get("snapshot") and Path(record["snapshot"]).is_file()),
            None,
        )
        if snapshot_path is not None:
            snapshot = json.loads(Path(snapshot_path).read_text(encoding="utf-8"))
            expected_folds = {
                str(index): [str(pid) for pid in fold.get("test", [])]
                for index, fold in enumerate(snapshot.get("folds") or [])
            }
    if expected_folds is None or set(expected_folds) != {str(i) for i in range(5)} or any(
            not ids for ids in expected_folds.values()):
        return {
            "status": "failed",
            "reason": "expected support unavailable or not five non-empty folds; "
                      "refusing to summarize a missing-fold batch",
            "rows": [],
        }
    if expected_folds is not None:
        expected_fields = sorted({str(record["field"]) for record in records})
        expected_path = OUT / tag / "expected_support" / f"{safe(dataset)}.json"
        expected_path.parent.mkdir(parents=True, exist_ok=True)
        expected_path.write_text(
            json.dumps({dataset: {"folds": expected_folds, "fields": expected_fields}},
                       ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        command += ["--expected-support", str(expected_path)]
        # Label validation uses the exact label file consumed by training, not
        # the float32-rounded content snapshot.  The r3r4 summary keeps its
        # existing source-precision check; no tolerance is changed here.
        label_file = next(
            (record.get("label_file") for record in records
             if record.get("label_file") and Path(record["label_file"]).is_file()),
            None,
        )
        if label_file is not None:
            label_col = next(
                (str(record.get("label_col") or "survival_months")
                 for record in records if record.get("label_file") == label_file),
                "survival_months",
            )
            labels = {}
            with Path(label_file).open("r", encoding="utf-8-sig", newline="") as handle:
                for raw in csv.DictReader(handle):
                    cid = str(raw.get("case_id", "")).strip().upper()
                    if not cid:
                        continue
                    try:
                        label_time = float(raw.get(label_col, ""))
                        event = 1 - int(float(raw.get("censorship", "")))
                    except (TypeError, ValueError):
                        continue
                    labels[cid] = {"time": label_time, "event": event}
            if labels:
                labels_path = OUT / tag / "expected_labels" / f"{safe(dataset)}.json"
                labels_path.parent.mkdir(parents=True, exist_ok=True)
                labels_path.write_text(
                    json.dumps({dataset: labels}, ensure_ascii=False, indent=2) + "\n",
                    encoding="utf-8",
                )
                command += ["--expected-labels", str(labels_path)]
    if stats_path.is_file():
        command += ["--stats", str(stats_path)]
    rc, log = run_cli(command, OUT / "logs/summary" / f"{dataset}.log")
    summary_path = out_dir / "summary.json"
    if rc in (0, 2) and summary_path.is_file():
        payload = json.loads(summary_path.read_text(encoding="utf-8"))
        payload["_log"] = log
        # Persist the encoding identity with the bundle so a later run can
        # distinguish this type-wise bundle from an old three-state bundle.
        payload["protocol"] = TASK_PROTOCOL
        payload["encoding"] = TASK_ENCODING
        payload["vocab_scope"] = "full_cohort"
        tmp_summary = summary_path.with_suffix(".tmp")
        tmp_summary.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8")
        tmp_summary.replace(summary_path)
        failed_arms = [
            {"field": str(record.get("field", "")),
             "model": str(record.get("model", "")),
             "view": str(record.get("view", "")),
             "reason": "no exported fold predictions (scoring/export failed)"}
            for record in records
            if int(record.get("n_fold_entries") or 0) == 0
        ]
        if failed_arms:
            payload["failed_arms"] = failed_arms
            if payload.get("status") == "complete":
                payload["status"] = "partial"
        return payload
    return {"status": "failed", "rc": rc, "log": log, "rows": []}


def output_rows(dataset: str, summary: dict, records: list[dict]) -> list[dict]:
    if not summary.get("rows"):
        return []
    bundle_protocol = str(summary.get("protocol") or "")
    bundle_encoding = str(summary.get("encoding") or "")
    bundle_scope = str(summary.get("vocab_scope") or "")
    if (bundle_protocol != TASK_PROTOCOL or bundle_encoding != TASK_ENCODING
            or bundle_scope != "full_cohort"):
        raise ValueError(
            f"{dataset}: summary bundle protocol={bundle_protocol!r}, "
            f"encoding={bundle_encoding!r}, vocab_scope={bundle_scope!r}; "
            f"refusing to label old/unknown statistics as "
            f"{TASK_PROTOCOL!r}/{TASK_ENCODING!r}/full_cohort")
    by_arm = {(r["field"], r["model"], r["view"]): r for r in records}
    rows = []
    seen = set()
    for row in summary.get("rows") or []:
        field, model = str(row["field"]), str(row["model"])
        for view, c_key, ci_key in (
            ("full", "c_full", "c_full_ci"),
            ("r_only", "c_r_only", "c_r_only_ci"),
        ):
            record = by_arm.get((field, model, view))
            if record is None:
                continue
            seen.add((field, model, view))
            ci = row.get(ci_key) or [None, None]
            fold_values = row.get("c_full_folds" if view == "full" else "c_r_only_folds") or []
            n_complete = sum(value is not None for value in fold_values)
            folds = record.get("folds") or []
            nll_means = [f["nll_mean"] for f in folds if f.get("nll_mean") is not None]
            base_means = [f["baseline_nll_mean"] for f in folds if f.get("baseline_nll_mean") is not None]
            nll_complete = len(folds) == 5 and len(nll_means) == 5
            statuses = [f.get("scoring_status") for f in folds]
            if nll_complete:
                nll_status = "complete"
            elif nll_means:
                nll_status = "partial"
            elif statuses and all(value == "not_estimable" for value in statuses):
                nll_status = "not_estimable"
            elif statuses and all(value == "not_requested" for value in statuses):
                nll_status = "not_requested"
            else:
                nll_status = "not_run"
            v_value = row.get("v_r_only") if view == "r_only" else None
            v_ci = (row.get("v_r_only_ci") or [None, None]) if view == "r_only" else [None, None]
            category = str(row.get("category") or "")
            rows.append({
                "dataset": dataset,
                "field": field,
                "column_type": "readout" if "::" in field else "scalar",
                "model": model,
                "view": view,
                "endpoint": record.get("endpoint") or endpoint_for(dataset),
                "category": category,
                "is_management": "yes" if category == "M" else "no",
                "formal_dp": "yes" if category in ("D", "P") else "no",
                "coverage": row.get("coverage"),
                "v_mode_ratio": row.get("v_mode_ratio"),
                "n_folds": row.get("n_folds"),
                "n_folds_complete": n_complete,
                "C_mean": row.get(c_key),
                "C_ci_low": ci[0] if isinstance(ci, (list, tuple)) and len(ci) == 2 else None,
                "C_ci_high": ci[1] if isinstance(ci, (list, tuple)) and len(ci) == 2 else None,
                "nll_mean": (sum(nll_means) / len(nll_means)) if nll_complete else None,
                "baseline_nll_mean": (sum(base_means) / len(base_means)) if nll_complete else None,
                "nll_folds_complete": len(nll_means),
                "nll_status": nll_status,
                "v_mean": v_value,
                "v_ci_low": v_ci[0] if isinstance(v_ci, (list, tuple)) and len(v_ci) == 2 else None,
                "v_ci_high": v_ci[1] if isinstance(v_ci, (list, tuple)) and len(v_ci) == 2 else None,
                "v_status": row.get("v_status") if view == "r_only" else "not_applicable",
                "c_status": row.get("c_status"),
                "protocol": bundle_protocol,
                "encoding": bundle_encoding,
                "vocab_scope": record.get("vocab_scope", ""),
                "run_dir": record.get("run_dir", ""),
                "status": (
                    "complete" if n_complete == 5
                    else "partial" if n_complete else "not_estimable"
                ),
                "status_reason": "",
            })
    # Preserve an arm whose five-fold export failed even when another model of
    # the same field succeeded.  Such an arm must stay visible as failed, not
    # disappear from the per-task table as if the whole batch succeeded.
    for record in records:
        key = (str(record["field"]), str(record["model"]), str(record["view"]))
        if key in seen:
            continue
        folds = record.get("folds") or []
        rows.append({
            "dataset": dataset,
            "field": key[0],
            "column_type": "readout" if "::" in key[0] else "scalar",
            "model": key[1],
            "view": key[2],
            "endpoint": record.get("endpoint") or endpoint_for(dataset),
            "category": "",
            "is_management": "no",
            "formal_dp": "no",
            "coverage": None,
            "v_mode_ratio": None,
            "n_folds": 5,
            "n_folds_complete": 0,
            "C_mean": None,
            "C_ci_low": None,
            "C_ci_high": None,
            "nll_mean": None,
            "baseline_nll_mean": None,
            "nll_folds_complete": 0,
            "nll_status": "not_run",
            "v_mean": None,
            "v_ci_low": None,
            "v_ci_high": None,
            "v_status": "not_run",
            "c_status": "failed",
            "protocol": bundle_protocol,
            "encoding": bundle_encoding,
            "vocab_scope": record.get("vocab_scope", ""),
            "run_dir": record.get("run_dir", ""),
            "status": "failed",
            "status_reason": "no exported fold predictions (scoring/export failed)",
        })
    return rows


def plan_status_rows(datasets: set[str]) -> list[dict]:
    """Per-arm rows for arms that could not run (blocked / failed)."""
    rows: list[dict] = []
    classification = OUT / "preflight/job_classification.csv"
    classes: dict[str, dict] = {}
    if classification.is_file():
        for item in csv.DictReader(classification.open(encoding="utf-8-sig")):
            classes[item["run_name"]] = item
    failed: dict[str, dict] = {}
    status_path = OUT / "run_status.json"
    if status_path.is_file():
        payload = json.loads(status_path.read_text(encoding="utf-8"))
        for run_name, info in (payload.get("jobs") or {}).items():
            if info.get("status") == "failed":
                failed[run_name] = info
    stats_cache: dict[str, dict] = {}
    for run_name, item in classes.items():
        dataset = item["dataset"]
        if datasets and dataset not in datasets:
            continue
        cls = item["class"]
        if cls in ("pending", "complete_existing"):
            continue
        if dataset not in stats_cache:
            stats_path = STATS_ROOT / dataset / "stats/field_stats.csv"
            stats_cache[dataset] = (
                {str(row["field"]): row
                 for row in csv.DictReader(stats_path.open(encoding="utf-8-sig"))}
                if stats_path.is_file() else {}
            )
        stat = stats_cache[dataset].get(item["field"], {})
        category = str(stat.get("category") or "")
        rows.append({
            "dataset": dataset,
            "field": item["field"],
            "column_type": "readout" if "::" in item["field"] else "scalar",
            "model": item["model"], "view": item["view"],
            "endpoint": item["endpoint"], "category": category,
            "is_management": "yes" if category == "M" else "no",
            "formal_dp": "yes" if category in ("D", "P") else "no",
            "coverage": stat.get("coverage"),
            "v_mode_ratio": stat.get("v_mode_ratio"),
            "n_folds": 5, "n_folds_complete": 0,
            "C_mean": None, "C_ci_low": None, "C_ci_high": None,
            "nll_mean": None, "baseline_nll_mean": None,
            "nll_folds_complete": 0, "nll_status": "not_run",
            "v_mean": None, "v_ci_low": None, "v_ci_high": None,
            "v_status": "not_estimable" if cls == "blocked_fold_variant_column" else "not_run",
            "c_status": "not_estimable" if cls == "blocked_fold_variant_column" else "not_run",
            "protocol": "",
            "encoding": TASK_ENCODING,
            "vocab_scope": str(item.get("vocab_scope") or ""),
            "run_dir": item.get("output_dir", ""),
            "status": cls if cls != "blocked_fold_variant_column" else "not_estimable",
            "status_reason": item.get("reason", ""),
        })
    for run_name, info in failed.items():
        dataset = info.get("dataset", "")
        if datasets and dataset not in datasets:
            continue
        rows.append({
            "dataset": dataset, "field": info.get("field", ""),
            "column_type": "readout" if "::" in info.get("field", "") else "scalar",
            "model": info.get("model", ""), "view": info.get("view", ""),
            "endpoint": info.get("endpoint", endpoint_for(dataset)),
            "category": "", "is_management": "no", "formal_dp": "no",
            "coverage": None, "v_mode_ratio": None,
            "n_folds": 5, "n_folds_complete": 0,
            "C_mean": None, "C_ci_low": None, "C_ci_high": None,
            "nll_mean": None, "baseline_nll_mean": None,
            "nll_folds_complete": 0, "nll_status": "not_run",
            "v_mean": None, "v_ci_low": None, "v_ci_high": None,
            "v_status": "not_run", "c_status": "not_run",
            "protocol": "",
            "encoding": TASK_ENCODING,
            "vocab_scope": "",
            "run_dir": info.get("output_dir", ""),
            "status": "failed",
            "status_reason": f"returncode={info.get('returncode')} "
                             f"attempts={info.get('attempts')}",
        })
    return rows


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    columns: list[str] = []
    for row in rows:
        for key in row:
            if key not in columns:
                columns.append(key)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, lineterminator="\n",
                                extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: "" if value is None else value
                             for key, value in row.items()})
    print(f"[write] {path} ({len(rows)} rows)", flush=True)


def aggregate(rows: list[dict]) -> list[dict]:
    import statistics
    groups: dict[tuple[str, str, str], list[dict]] = {}
    for row in rows:
        groups.setdefault((row["dataset"], row["model"], row["view"]), []).append(row)
    output = []
    for (dataset, model, view), items in sorted(groups.items()):
        complete = [row for row in items if row["status"] == "complete" and row["C_mean"] is not None]
        values = [float(row["C_mean"]) for row in complete]
        ci_low = [row for row in complete if row["C_ci_low"] not in (None, "")]
        output.append({
            "dataset": dataset, "model": model, "view": view,
            "n_arms": len(items), "n_C_estimable": len(values),
            "n_complete_5fold": sum(1 for row in items if row["status"] == "complete"),
            "n_management": sum(1 for row in items if row["is_management"] == "yes"),
            "C_mean_of_means": round(statistics.mean(values), 6) if values else None,
            "C_median": round(statistics.median(values), 6) if values else None,
            "n_ci_low_gt_0.505": sum(1 for row in ci_low if float(row["C_ci_low"]) > 0.505),
            "n_ci_high_lt_0.495": sum(1 for row in complete
                                      if row["C_ci_high"] not in (None, "")
                                      and float(row["C_ci_high"]) < 0.495),
        })
    return output


def write_report(rows: list[dict], aggregates: list[dict], meta: dict,
                 tag: str = "summary") -> None:
    path = OUT / ("报告.md" if tag == "summary" else f"{tag}/报告.md")
    lines = [
        "# 实验二 问题二 3a/3c 单列基础画像",
        "",
        "## 结论式摘要",
        "",
    ]
    n_arms = len(rows)
    n_c = sum(1 for row in rows if row["status"] == "complete" and row["C_mean"] is not None)
    n_complete = sum(1 for row in rows if row["status"] == "complete")
    n_m = sum(1 for row in rows if row["is_management"] == "yes")
    ds_count = len({row["dataset"] for row in rows})
    lines += [
        f"- 数据集：32 个 TCGA 癌种（排除 PCPG）；24 OS + 8 PFI；固定 split 10,494 患者。",
        f"- 对象：标量列与语义读出列的单输入臂，3 模型（MLP/SNN/Cox）× full/r_only × 5 折。",
        f"- 口径：type-wise encoding（模型 R 一维二态），Full=[R|V]，R-only 同 R，无 gate；"
        f"schema/vocab/rare 使用 full_cohort 固定患者，数值 mean/std 仅训练折拟合。",
        f"- 汇总结果：{n_arms} 个臂行，{n_c} 个 C 可估计（{n_complete} 个五折完整），M 研究对照 {n_m} 行，覆盖 {ds_count} 个数据集。",
        f"- 运行记录：训练任务 {meta.get('n_tasks_trained', '')}，评分/导出 {meta.get('n_scored', '')} 臂；bootstrap 2000，95% CI。",
        "",
        "## 主表",
        "",
        "### 数据集×模型×视图聚合",
        "",
        "| dataset | model | view | n_arms | n_C_estimable | n_complete_5fold | C_mean_of_means | C_median | n_ci_low>0.505 | n_ci_high<0.495 |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for row in aggregates:
        lines.append(
            f"| {row['dataset']} | {row['model']} | {row['view']} | {row['n_arms']} | "
            f"{row['n_C_estimable']} | {row['n_complete_5fold']} | "
            f"{row['C_mean_of_means'] if row['C_mean_of_means'] is not None else ''} | "
            f"{row['C_median'] if row['C_median'] is not None else ''} | "
            f"{row['n_ci_low_gt_0.505']} | {row['n_ci_high_lt_0.495']} |"
        )
    lines += [
        "",
        "逐臂结果见 `summary/per_task_summary.csv`；官方逐数据集汇总在 `summary/<dataset>/`。",
        "NLL/v 按训练侧冻结网格估计；测试时间超出训练网格支持的折按脚本约定记 not_estimable，未填造。",
        "M 字段单独标记（is_management=yes），未混入正式 D/P 结论。",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[write] {path}", flush=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=12,
                        help="parallel score/export processes")
    parser.add_argument("--dataset-workers", type=int, default=6,
                        help="parallel per-dataset summarize processes")
    parser.add_argument("--only-dataset", default=None)
    parser.add_argument("--only-model", default=None)
    parser.add_argument("--only-view", default=None)
    parser.add_argument("--score-views", choices=("r_only", "both", "none"),
                        default="both",
                        help="both: score full and R-only (NLL for every arm); "
                             "official v(R->O) is still computed for R-only only")
    parser.add_argument("--out", type=Path, default=None,
                        help="results root for the current type-wise batch; required "
                             "(the historical experiment2 root is read-only)")
    parser.add_argument("--tag", default="summary")
    parser.add_argument("--allow-partial", action="store_true",
                        help="summarize datasets even when not all tasks are complete")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--include-plan-status", action=argparse.BooleanOptionalAction,
                        default=True,
                        help="append not-run/failed arms (blocked fold-variant columns, "
                             "training failures) to the per-task table")
    args = parser.parse_args(argv)
    if args.out is None:
        raise SystemExit(
            "--out is required: pass a new type-wise result root; the historical "
            "experiment2 root is not writable by default")
    _set_out_root(args.out)
    legacy_root = (ROOT / "results/experiment2_readout_20261212").resolve()
    if OUT.resolve() == legacy_root:
        raise SystemExit(
            "refusing to summarize the historical three-state experiment2 root; "
            "pass --out <new type-wise root>")
    old_protocol = []
    if (OUT / "runs").is_dir():
        for previous in (OUT / "runs").glob("*/*/exp2_task.json"):
            if json.loads(previous.read_text(encoding="utf-8")).get("protocol") != TASK_PROTOCOL:
                old_protocol.append(str(previous))
    if old_protocol:
        raise SystemExit(
            "existing results use a different protocol than "
            f"{TASK_PROTOCOL!r}: {old_protocol[:3]} (and {len(old_protocol)} total); "
            "preserve the old root and use a new type-wise output directory")
    configs = load_task_configs()
    tasks = completed_tasks(configs)
    selected = []
    for run_name, run_dir in tasks.items():
        job = configs[run_name]
        job = dict(job)
        job["run_name"] = run_name
        job["run_dir"] = str(run_dir)
        if args.only_dataset and job["dataset"] != args.only_dataset:
            continue
        if args.only_model and job["model"] != args.only_model:
            continue
        if args.only_view and job["view"] != args.only_view:
            continue
        job["score_views"] = (
            [] if args.score_views == "none"
            else ["full", "r_only"] if args.score_views == "both"
            else ["r_only"]
        )
        selected.append(job)
    if args.limit is not None:
        selected = selected[:args.limit]
    print(f"[summary] completed tasks={len(tasks)} selected={len(selected)}", flush=True)
    if not selected:
        print("[summary] nothing to do", flush=True)
        return 0
    records = _parallel(selected, args.workers, "score/export")
    status_payload = {
        record["run_name"]: {
            "dataset": record["dataset"], "field": record["field"],
            "model": record["model"], "view": record["view"],
            "scoring_status_by_fold": [f.get("scoring_status") for f in record.get("folds", [])],
            "n_fold_entries": record.get("n_fold_entries", 0),
            "errors": record.get("errors", []),
        }
        for record in records
    }
    (OUT / args.tag).mkdir(parents=True, exist_ok=True)
    (OUT / args.tag / "score_export_status.json").write_text(
        json.dumps(status_payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8")
    by_dataset: dict[str, list[dict]] = {}
    for record in records:
        by_dataset.setdefault(record["dataset"], []).append(record)
    all_rows: list[dict] = []
    dataset_status: dict[str, str] = {}
    summaries: dict[str, dict] = {}
    if args.dataset_workers > 1 and len(by_dataset) > 1:
        with ProcessPoolExecutor(
                max_workers=args.dataset_workers,
                initializer=_set_out_root,
                initargs=(str(OUT),)) as pool:
            futures = {
                pool.submit(summarize_dataset, dataset, dataset_records,
                            args.tag, args.allow_partial): dataset
                for dataset, dataset_records in sorted(by_dataset.items())
            }
            for future in as_completed(futures):
                dataset = futures[future]
                summaries[dataset] = future.result()
    else:
        for dataset, dataset_records in sorted(by_dataset.items()):
            summaries[dataset] = summarize_dataset(dataset, dataset_records,
                                                   args.tag, args.allow_partial)
    for dataset, dataset_records in sorted(by_dataset.items()):
        summary = summaries[dataset]
        if summary.get("status") == "failed":
            print(f"[summary] {dataset} FAILED: {summary.get('log')}", flush=True)
            dataset_status[dataset] = f"failed rc={summary.get('rc')}"
            continue
        rows = output_rows(dataset, summary, dataset_records)
        all_rows.extend(rows)
        dataset_status[dataset] = str(summary.get("status"))
    if args.include_plan_status:
        datasets = {args.only_dataset} if args.only_dataset else {
            configs[run_name]["dataset"] for run_name in configs}
        all_rows.extend(plan_status_rows(datasets))
    write_csv(OUT / args.tag / "per_task_summary.csv", all_rows)
    aggregates = aggregate(all_rows)
    write_csv(OUT / args.tag / "aggregate_dataset_model_view.csv", aggregates)
    meta = {
        "n_tasks_trained": len(selected),
        "n_scored": len(selected),
        "datasets": dataset_status,
        "protocol": TASK_PROTOCOL,
        "encoding": TASK_ENCODING,
        "vocab_scope": "full_cohort",
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    (OUT / args.tag / "summary.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    write_report(all_rows, aggregates, meta, args.tag)
    print(f"[summary] done rows={len(all_rows)}", flush=True)
    return 0 if all(status != "failed" for status in dataset_status.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
