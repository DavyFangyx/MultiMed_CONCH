#!/usr/bin/env python3
"""Batch R3/R4 C-index summaries for completed MLP/SNN cancer cohorts.

Builds full/R-only patient prediction rows from existing run pickles, calls the
official ``write_summary_bundle`` per dataset, writes per-model single-field
handoff tables, and records key points (low coverage, R-only signal, near
constant).  No training, no GPU, no v scoring.
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT, ROOT / "src"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from discovery.r3r4_summary import write_summary_bundle  # noqa: E402

OUT = ROOT / "results/r3r4_20261203"
JOBS = OUT / "jobs/train_jobs.csv"
STATS = OUT / "stats/field_stats.csv"
SUMMARY = OUT / "r3r4_summary_mlp_snn"
HANDOFF = SUMMARY / "handoff"
MODELS = ("mlp_clinic_flatten", "snn_clinic_flatten")


def task_complete(job: dict) -> bool:
    directory = Path(job["output_dir"])
    return all((directory / f"split_{fold}_results.pkl").is_file() for fold in range(5))


def load_rows(job: dict, fold: int) -> list[dict]:
    directory = Path(job["output_dir"])
    with (directory / f"split_{fold}_results.pkl").open("rb") as handle:
        payload = pickle.load(handle)
    return [{
        "patient_id": str(pid),
        "time": float(values["time"]),
        "event": int(1 - float(values["censorship"])),
        "risk": float(values["risk"]),
    } for pid, values in payload.items()]


def build_predictions(dataset: str, jobs: pd.DataFrame) -> list[dict]:
    predictions = []
    for job in jobs.to_dict("records"):
        for fold in range(5):
            predictions.append({
                "dataset": dataset,
                "field": job["field"],
                "model": job["model"],
                "view": job["view"],
                "fold": fold,
                "patients": load_rows(job, fold),
            })
    return predictions


def status_from_ci(low, high):
    if low is None or high is None or pd.isna(low) or pd.isna(high):
        return "not_estimable"
    if float(low) > 0.505:
        return "positive_ci_lower_gt_0.505"
    if float(high) < 0.495:
        return "reverse_ci_upper_lt_0.495"
    return "uncertain"


def summarize_dataset(dataset: str) -> dict:
    jobs = pd.read_csv(JOBS)
    jobs = jobs[(jobs["dataset"] == dataset) & (jobs["model"].isin(MODELS))]
    if jobs.empty:
        return {"dataset": dataset, "status": "skipped", "reason": "no jobs"}
    incomplete = [job["run_name"] for job in jobs.to_dict("records")
                  if not task_complete(job)]
    if incomplete:
        return {"dataset": dataset, "status": "skipped",
                "reason": f"incomplete tasks: {len(incomplete)}",
                "examples": incomplete[:5]}
    predictions = build_predictions(dataset, jobs)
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
    frame = pd.DataFrame(summary["rows"])
    handoff = {}
    for model in MODELS:
        sub = frame[frame["model"] == model].copy()
        if sub.empty:
            continue
        stat_by = {(str(row["dataset"]), str(row["field"])): row for row in stats_rows}
        rows = []
        for _, row in sub.iterrows():
            stat = stat_by.get((dataset, row["field"]), {})
            ci = row.get("c_full_ci")
            low = ci[0] if isinstance(ci, (list, tuple)) and len(ci) == 2 else None
            high = ci[1] if isinstance(ci, (list, tuple)) and len(ci) == 2 else None
            rci = row.get("c_r_only_ci")
            rlow = rci[0] if isinstance(rci, (list, tuple)) and len(rci) == 2 else None
            rhigh = rci[1] if isinstance(rci, (list, tuple)) and len(rci) == 2 else None
            category = str(stat.get("category", row.get("category", "")))
            role = str(stat.get("role", ""))
            rows.append({
                "dataset": dataset,
                "field": row["field"],
                "category": category,
                "role": role,
                "legal_dp": category in {"D", "P"} and role == "field",
                "n_patients": stat.get("n_patients", ""),
                "events": stat.get("total_events", ""),
                "coverage": row.get("coverage"),
                "v_mode_ratio": row.get("v_mode_ratio"),
                "v_observed": row.get("v_observed"),
                "minority_support": row.get("minority_support"),
                "minority_events": row.get("minority_events"),
                "v_constant": row.get("v_constant"),
                "c_full": row.get("c_full"),
                "c_full_ci_low": low,
                "c_full_ci_high": high,
                "c_r_only": row.get("c_r_only"),
                "c_r_only_ci_low": rlow,
                "c_r_only_ci_high": rhigh,
                "v_r_only": row.get("v_r_only"),
                "status": status_from_ci(low, high),
                "run_dir": str(next((Path(job["output_dir"]) for job in jobs.to_dict("records")
                                     if job["model"] == model and job["field"] == row["field"]),
                                    "")),
            })
        handoff_frame = pd.DataFrame(rows).sort_values(
            ["legal_dp", "c_full"], ascending=[False, False])
        path = HANDOFF / f"{dataset}__{model}_single_field.csv"
        path.parent.mkdir(parents=True, exist_ok=True)
        handoff_frame.to_csv(path, index=False)
        handoff[model] = str(path)
    key_points = {}
    for model in MODELS:
        path = handoff.get(model)
        if not path:
            continue
        df = pd.read_csv(path)
        legal = df[df["legal_dp"] == True]  # noqa: E712
        low = legal[legal["coverage"].notna() & (legal["coverage"] < 0.30)]
        near = legal[legal["v_mode_ratio"].notna() & (legal["v_mode_ratio"] > 0.95)]
        rpos = legal[legal["c_r_only_ci_low"].notna() & (legal["c_r_only_ci_low"] > 0.505)]
        key_points[model] = {
            "legal_dp": int(len(legal)),
            "positive_full": int((legal["status"] == "positive_ci_lower_gt_0.505").sum()),
            "low_coverage_lt_0.30": int(len(low)),
            "low_coverage_positive": int((low["status"] == "positive_ci_lower_gt_0.505").sum()),
            "near_constant_mode_gt_0.95": int(len(near)),
            "r_only_c_gt_0.505": int(len(rpos)),
            "examples_low": low[["field", "coverage", "c_full", "status"]].head(5).to_dict("records"),
            "examples_near": near[["field", "v_mode_ratio", "c_full", "status"]].head(5).to_dict("records"),
        }
    return {"dataset": dataset, "status": summary["status"],
            "rows": len(frame), "out": str(out_dir), "handoff": handoff,
            "key_points": key_points, "figures": summary.get("figures")}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", default=None)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    SUMMARY.mkdir(parents=True, exist_ok=True)
    jobs = pd.read_csv(JOBS)
    jobs = jobs[jobs["model"].isin(MODELS)]
    datasets = sorted(jobs["dataset"].unique())
    if args.datasets:
        wanted = {item.strip() for item in args.datasets.split(",") if item.strip()}
        datasets = [dataset for dataset in datasets if dataset in wanted]
    results = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(summarize_dataset, dataset): dataset for dataset in datasets}
        for future in as_completed(futures):
            result = future.result()
            results.append(result)
            print(json.dumps({k: result.get(k) for k in ("dataset", "status", "rows", "out")},
                             ensure_ascii=False), flush=True)
    payload = {"status": "complete" if all(r["status"] in ("complete", "partial")
                                           for r in results) else "partial",
               "datasets": sorted(results, key=lambda item: item["dataset"]),
               "summary_dir": str(SUMMARY)}
    (SUMMARY / "status.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
                                         encoding="utf-8")
    print(json.dumps({"status": payload["status"], "datasets": len(results)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
