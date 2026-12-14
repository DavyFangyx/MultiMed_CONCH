#!/usr/bin/env python3
"""Per-cancer Cox full single-field C/CI table for the pair-combination study.

Reads only completed R3/R4 Cox full run directories (5 fold pickles), recomputes
each fold C from per-patient risks, runs the 2000-draw patient bootstrap
(stratified by event/censoring within fold, rng(0)), and writes a table with all
fields (not only significant ones).  A dataset table is written only when every
Cox full field for that dataset has all five folds; partial datasets are
reported in the status JSON.  No training, no GPU.
"""

from __future__ import annotations

import argparse
import json
import pickle
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
from sksurv.metrics import concordance_index_censored

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/r3r4_20261203"
JOBS = OUT / "jobs/train_jobs.csv"
STATS = OUT / "stats/field_stats.csv"
TABLE_DIR = OUT / "cox_full_summary"
N_BOOT = 2000
EPS = 0.005


def cindex(events, times, risks) -> float:
    return float(concordance_index_censored(
        np.asarray(events, dtype=bool), np.asarray(times, dtype=float),
        np.asarray(risks, dtype=float), tied_tol=1e-8,
    )[0])


def load_fold(directory: Path, fold: int):
    path = directory / f"split_{fold}_results.pkl"
    if not path.is_file():
        return None
    with path.open("rb") as handle:
        payload = pickle.load(handle)
    return [{
        "patient_id": str(pid),
        "time": float(values["time"]),
        "censorship": float(values["censorship"]),
        "event": bool(1.0 - float(values["censorship"]) > 0.5),
        "risk": float(values["risk"]),
    } for pid, values in payload.items()]


def bootstrap_mean_c(folds: dict[int, list[dict]], n_boot: int, seed: int = 0):
    rng = np.random.default_rng(seed)
    fold_ids = sorted(folds)
    strata = {}
    for fold in fold_ids:
        events = np.array([row["event"] for row in folds[fold]], dtype=bool)
        times = np.array([row["time"] for row in folds[fold]], dtype=float)
        risks = np.array([row["risk"] for row in folds[fold]], dtype=float)
        strata[fold] = (times, risks, events,
                        np.flatnonzero(events), np.flatnonzero(~events))
    draws = np.empty(n_boot, dtype=float)
    invalid = 0
    for draw in range(n_boot):
        values = []
        ok = True
        for fold in fold_ids:
            times, risks, events, event_idx, censor_idx = strata[fold]
            take = np.concatenate([
                rng.choice(event_idx, size=len(event_idx), replace=True),
                rng.choice(censor_idx, size=len(censor_idx), replace=True),
            ])
            try:
                values.append(cindex(events[take], times[take], risks[take]))
            except Exception:
                ok = False
                break
        if ok and values:
            draws[draw] = float(np.mean(values))
        else:
            draws[draw] = np.nan
            invalid += 1
    valid = draws[np.isfinite(draws)]
    if valid.size == 0:
        return None, None, invalid
    low, high = np.percentile(valid, [2.5, 97.5])
    return float(low), float(high), invalid


def status_of(ci_low, ci_high):
    if ci_low is None or ci_high is None:
        return "not_estimable"
    if ci_low > 0.5 + EPS:
        return "positive_ci_lower_gt_0.505"
    if ci_high < 0.5 - EPS:
        return "reverse_ci_upper_lt_0.495"
    return "uncertain"


def compute_one(job: dict, n_boot: int = N_BOOT) -> dict:
    directory = Path(job["output_dir"])
    folds = {}
    missing = []
    for fold in range(5):
        rows = load_fold(directory, fold)
        if rows is None:
            missing.append(fold)
        else:
            folds[fold] = rows
    base = {
        "dataset": job["dataset"],
        "field": job["field"],
        "category": job.get("category", ""),
        "role": job.get("role", ""),
        "legal_dp": job.get("legal_dp", ""),
        "n_patients": job.get("n_patients", ""),
        "events": job.get("events", ""),
        "coverage": job.get("coverage", ""),
        "v_mode_ratio": job.get("v_mode_ratio", ""),
        "support_flag": job.get("support_flag", ""),
        "run_dir": str(directory),
    }
    if missing:
        return {**base, "n_folds": len(folds), "missing_folds": ",".join(map(str, missing)),
                "status": "blocked_missing_folds"}
    fold_c = {}
    for fold, rows in sorted(folds.items()):
        fold_c[fold] = cindex([row["event"] for row in rows],
                              [row["time"] for row in rows],
                              [row["risk"] for row in rows])
    values = np.array([fold_c[fold] for fold in sorted(fold_c)], dtype=float)
    mean_c = float(values.mean())
    sd_c = float(values.std(ddof=1)) if values.size > 1 else None
    ci_low, ci_high, invalid = bootstrap_mean_c(folds, n_boot, seed=0)
    return {
        **base,
        "n_folds": 5,
        "fold_0_c": fold_c[0], "fold_1_c": fold_c[1], "fold_2_c": fold_c[2],
        "fold_3_c": fold_c[3], "fold_4_c": fold_c[4],
        "mean_c": mean_c,
        "sd_c": sd_c,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "c_minus_0_5": mean_c - 0.5,
        "status": status_of(ci_low, ci_high),
        "bootstrap_invalid": invalid,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", default=None)
    parser.add_argument("--n-boot", type=int, default=N_BOOT)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--jobs", type=Path, default=None)
    parser.add_argument("--stats", type=Path, default=None)
    parser.add_argument("--table-dir", type=Path, default=None)
    parser.add_argument("--view", choices=("full", "r_only"), default="full")
    parser.add_argument("--model", default="clinic_cox",
                        help="single-field model to summarize (default clinic_cox)")
    args = parser.parse_args()

    jobs_path = args.jobs or (args.out / "jobs/train_jobs.csv")
    stats_path = args.stats or (args.out / "stats/field_stats.csv")
    if args.model == "clinic_cox":
        model_tag = "cox"
    elif "mlp" in args.model:
        model_tag = "mlp"
    elif "snn" in args.model:
        model_tag = "snn"
    else:
        model_tag = args.model
    table_dir = args.table_dir or (
        args.out / (f"{model_tag}_full_summary" if args.view == "full"
                     else f"{model_tag}_r_only_summary"))
    jobs = pd.read_csv(jobs_path)
    stats = pd.read_csv(stats_path)
    stats_by = {(str(r["dataset"]), str(r["field"])): r for _, r in stats.iterrows()}
    selected = jobs[(jobs["model"] == args.model) & (jobs["view"] == args.view)].copy()
    if args.datasets:
        wanted = {item.strip() for item in args.datasets.split(",") if item.strip()}
        selected = selected[selected["dataset"].isin(wanted)]
    table_dir.mkdir(parents=True, exist_ok=True)

    status = {"generated_at": pd.Timestamp.now().isoformat(), "n_boot": N_BOOT,
              "view": args.view, "model": args.model, "out": str(args.out),
              "jobs": str(jobs_path), "stats": str(stats_path),
              "datasets": {}, "ready_datasets": []}
    frames = []
    for dataset, group in selected.groupby("dataset", sort=True):
        entries = []
        for _, job in group.iterrows():
            row = job.to_dict()
            stat = stats_by.get((str(row["dataset"]), str(row["field"])))
            if stat is not None:
                row["category"] = stat.get("category", "")
                row["role"] = stat.get("role", "")
                row["n_patients"] = stat.get("n_patients", "")
                row["events"] = stat.get("total_events", "")
                row["coverage"] = stat.get("coverage", "")
                row["v_mode_ratio"] = stat.get("v_mode_ratio", "")
                row["support_flag"] = stat.get("support_flag", "")
                row["legal_dp"] = (str(stat.get("category")) in {"D", "P"}
                                   and str(stat.get("role")) == "field")
            entries.append(row)
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            future_map = {pool.submit(compute_one, entry, args.n_boot): entry
                          for entry in entries}
            rows = [future.result() for future in as_completed(future_map)]
        rows.sort(key=lambda row: (row["dataset"], row["field"]))
        frame = pd.DataFrame(rows)
        total = len(frame)
        complete = int((frame["n_folds"] == 5).sum())
        status["datasets"][dataset] = {
            "total_fields": total, "complete_fields": complete,
            "pending_fields": total - complete,
            "ready": complete == total,
            "table": "",
        }
        if complete == total:
            path = table_dir / f"{dataset}_{model_tag}_{args.view}.csv"
            frame.to_csv(path, index=False)
            status["datasets"][dataset]["table"] = str(path)
            status["ready_datasets"].append(dataset)
            frames.append(frame)
    combined = table_dir / f"{model_tag}_{args.view}_all_ready.csv"
    table_files = sorted(table_dir.glob(f"*_{model_tag}_{args.view}.csv"))
    if table_files:
        pd.concat([pd.read_csv(path) for path in table_files],
                  ignore_index=True).to_csv(combined, index=False)
        status["combined_table"] = str(combined)
        status["ready_datasets"] = sorted(
            path.name[:-len(f"_{model_tag}_{args.view}.csv")] for path in table_files)
    (table_dir / f"{model_tag}_{args.view}_status.json").write_text(
        json.dumps(status, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "ready_datasets": status["ready_datasets"],
        "pending": {d: v["pending_fields"] for d, v in status["datasets"].items()
                    if not v["ready"]},
        "combined": str(combined) if frames else "",
    }, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
