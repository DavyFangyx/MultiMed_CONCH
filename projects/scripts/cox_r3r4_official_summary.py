#!/usr/bin/env python3
"""Official R3/R4 scoring and summary for converged Cox predictions.

For every converged Cox run: export full/R-only patient rows; for R-only compute
the official NLL/baseline scoring artifact; then call the official
``write_summary_bundle`` per dataset to obtain C (full/R-only), v(R-only), 95%
bootstrap CIs, and figures.  CPU only; no training.
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT, ROOT / "src"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from discovery.r3r4_scoring import compute_scoring_artifact  # noqa: E402
from discovery.r3r4_summary import write_summary_bundle  # noqa: E402

OUT = ROOT / "results/cox_converged_recompute_20261203"
JOBS = OUT / "jobs/train_jobs.csv"
STATS = OUT / "stats/field_stats.csv"
SUMMARY = OUT / "r3r4_summary"


def score_one(job: dict, fold: int) -> dict:
    run_dir = Path(job["output_dir"])
    out_dir = SUMMARY / "scoring" / job["run_name"] / f"fold{fold}"
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "scoring_artifact.json"
    task = {"dataset": job["dataset"], "field": job["field"],
            "model": job["model"], "view": job["view"]}
    if path.is_file():
        artifact = json.loads(path.read_text(encoding="utf-8"))
    else:
        artifact = compute_scoring_artifact(task, run_dir, fold)
        path.write_text(json.dumps(artifact, ensure_ascii=False, indent=2,
                                   allow_nan=False) + "\n", encoding="utf-8")
    return {"run_name": job["run_name"], "fold": fold,
            "status": artifact.get("status"), "reason": artifact.get("reason", "")}


def load_patients(job: dict, fold: int) -> list[dict]:
    run_dir = Path(job["output_dir"])
    with (run_dir / f"split_{fold}_results.pkl").open("rb") as handle:
        payload = pickle.load(handle)
    rows = []
    for pid, values in payload.items():
        censorship = float(values["censorship"])
        rows.append({
            "patient_id": str(pid),
            "time": float(values["time"]),
            "event": int(1 - censorship),
            "risk": float(values["risk"]),
        })
    return rows


def build_predictions(jobs: pd.DataFrame, dataset: str) -> list[dict]:
    predictions = []
    for job in jobs[jobs["dataset"] == dataset].to_dict("records"):
        for fold in range(5):
            rows = load_patients(job, fold)
            if job["view"] == "r_only":
                path = SUMMARY / "scoring" / job["run_name"] / f"fold{fold}" / "scoring_artifact.json"
                if not path.is_file():
                    raise FileNotFoundError(f"scoring missing: {path}")
                artifact = json.loads(path.read_text(encoding="utf-8"))
                if artifact.get("status") != "complete":
                    # Keep the risk rows without nll/baseline; the official
                    # summary marks v not estimable instead of fabricating a
                    # subset score.  The failure is recorded in status.json.
                    pass
                else:
                    scores = artifact["scores"]
                    for row in rows:
                        row.update(scores[row["patient_id"]])
            predictions.append({
                "dataset": dataset,
                "field": job["field"],
                "model": job["model"],
                "view": job["view"],
                "fold": fold,
                "patients": rows,
            })
    return predictions


def summarize_dataset(dataset: str) -> dict:
    jobs = pd.read_csv(JOBS)
    jobs = jobs[(jobs["model"] == "clinic_cox") & (jobs["dataset"] == dataset)]
    predictions = build_predictions(jobs, dataset)
    stats_rows = []
    with STATS.open("r", encoding="utf-8-sig", newline="") as handle:
        import csv
        reader = csv.DictReader(handle)
        for row in reader:
            if row.get("dataset") == dataset:
                for key in ("coverage", "v_mode_ratio"):
                    row[key] = float(row[key]) if row.get(key) not in (None, "") else None
                stats_rows.append(row)
    out_dir = SUMMARY / dataset
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = write_summary_bundle(predictions, out_dir, stats_rows=stats_rows,
                                   expected_support=None, expected_labels=None,
                                   n_bootstrap=2000, seed=0)
    return {"dataset": dataset, "status": summary["status"],
            "rows": len(summary["rows"]), "out": str(out_dir),
            "figures": summary.get("figures")}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", default=None)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    SUMMARY.mkdir(parents=True, exist_ok=True)
    jobs = pd.read_csv(JOBS)
    cox = jobs[jobs["model"] == "clinic_cox"]
    datasets = sorted(cox["dataset"].unique())
    if args.datasets:
        wanted = {item.strip() for item in args.datasets.split(",") if item.strip()}
        datasets = [dataset for dataset in datasets if dataset in wanted]

    scoring_jobs = []
    for job in cox.to_dict("records"):
        if job["view"] != "r_only":
            continue
        for fold in range(5):
            scoring_jobs.append((job, fold))
    print(f"[scoring] {len(scoring_jobs)} fold artifacts, workers={args.workers}", flush=True)
    statuses = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(score_one, job, fold) for job, fold in scoring_jobs]
        for index, future in enumerate(as_completed(futures), 1):
            statuses.append(future.result())
            if index % 100 == 0:
                print(f"[scoring] {index}/{len(scoring_jobs)}", flush=True)
    failures = [item for item in statuses if item["status"] != "complete"]
    print(f"[scoring] complete={len(statuses)-len(failures)} failed={len(failures)}", flush=True)

    results = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(summarize_dataset, dataset): dataset for dataset in datasets}
        for future in as_completed(futures):
            result = future.result()
            results.append(result)
            print(f"[summary] {result['dataset']} {result['status']} rows={result['rows']}", flush=True)
    payload = {"status": "complete" if not failures else "partial",
               "scoring_failures": failures, "datasets": sorted(results, key=lambda x: x["dataset"]),
               "summary_dir": str(SUMMARY)}
    (SUMMARY / "status.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
                                         encoding="utf-8")
    print(json.dumps({"status": payload["status"], "datasets": len(results),
                      "scoring_failures": len(failures)}, ensure_ascii=False))
    return 0 if not failures else 2


if __name__ == "__main__":
    raise SystemExit(main())
