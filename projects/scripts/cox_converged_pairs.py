#!/usr/bin/env python3
"""Prepare and analyze all unordered pair combinations from the new Cox pool.

The input pool is rebuilt from a completed single-field Cox table using the
same rule as before: legal D/P, positive 95% CI lower bound > 0.505.  Pair
training uses the ordinary ``r3r4_run_jobs.py`` launcher with a pair job file;
this module only writes the job table and later reads the actual fold pickles.
No hash/receipt/task identity is introduced.
"""

from __future__ import annotations

import argparse
import json
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

from r3r4_cox_full_table import (
    N_BOOT,
    bootstrap_mean_c,
    cindex,
    load_fold,
    status_of,
)

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "results/cox_converged_recompute_20261203"


def _single_table(out: Path) -> Path:
    return out / "cox_full_summary/cox_full_all_ready.csv"


def _pair_job_dir(out: Path) -> Path:
    return out / "pairs"


def prepare(out: Path, *, table: Path | None = None) -> dict:
    table = table or _single_table(out)
    singles = pd.read_csv(table)
    singles = singles[singles["legal_dp"].astype(bool)].copy()
    singles = singles[singles["status"] == "positive_ci_lower_gt_0.505"].copy()
    jobs_path = out / "jobs/train_jobs.csv"
    singles_jobs = pd.read_csv(jobs_path)
    single_by_field = {
        (str(row["dataset"]), str(row["field"])): row
        for _, row in singles_jobs[
            (singles_jobs["model"] == "clinic_cox") & (singles_jobs["view"] == "full")
        ].iterrows()
    }
    pair_dir = _pair_job_dir(out)
    pair_dir.mkdir(parents=True, exist_ok=True)
    jobs = []
    manifest = []
    pools = []
    missing_bank = []
    for dataset, group in singles.groupby("dataset", sort=True):
        group = group.sort_values("field")
        fields = [str(field) for field in group["field"]]
        pools.append({
            "dataset": dataset,
            "pool_N": len(fields),
            "fields": json.dumps(fields, ensure_ascii=False),
        })
        source = single_by_field.get((dataset, fields[0])) if fields else None
        if source is None:
            missing_bank.append(dataset)
            continue
        clinic_dir = Path(str(source["clinic_dir"]))
        snapshot = Path(str(source["snapshot"]))
        if not clinic_dir.is_dir() or not snapshot.is_file():
            missing_bank.append(dataset)
            continue
        for index, (field_a, field_b) in enumerate(combinations(fields, 2), start=1):
            run_name = f"{dataset}__pair_{index:02d}__clinic_cox__full"
            job = {
                "dataset": dataset,
                "field": f"{field_a} + {field_b}",
                "field_a": field_a,
                "field_b": field_b,
                "category": "D/P",
                "model": "clinic_cox",
                "view": "full",
                "encoding": "onehot",
                "n_folds": 5,
                "clinic_dir": str(clinic_dir),
                "snapshot": str(snapshot),
                "onehot_fields": json.dumps([field_a, field_b], ensure_ascii=False),
                "field_template": "",
                "run_name": run_name,
                "output_dir": str((out / "runs" / run_name / "clinic_cox").resolve()),
                "allow_management_fields": False,
                "status": "ready",
            }
            jobs.append(job)
            manifest.append({
                "dataset": dataset, "pair_index": index,
                "field_a": field_a, "field_b": field_b, "run_name": run_name,
            })
    (pair_dir / "pair_jobs.json").write_text(
        json.dumps({"tasks": jobs, "missing_bank": missing_bank}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    pd.DataFrame(jobs).to_csv(pair_dir / "pair_jobs.csv", index=False)
    pd.DataFrame(manifest).to_csv(pair_dir / "pair_manifest.csv", index=False)
    pd.DataFrame(pools).to_csv(pair_dir / "pools.csv", index=False)
    summary = {
        "status": "complete" if not missing_bank else "partial",
        "pool_datasets": int(len(pools)),
        "pairs": len(jobs),
        "fold_trainings": len(jobs) * 5,
        "missing_bank": missing_bank,
        "jobs": str(pair_dir / "pair_jobs.json"),
    }
    (pair_dir / "prepare_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False))
    return summary


def _fold_map(rows):
    return {str(row["patient_id"]): row for row in rows}


def _bootstrap_delta(pair_folds, single_folds, n_boot: int, seed: int = 0):
    rng = np.random.default_rng(seed)
    fold_ids = sorted(pair_folds)
    folds = {}
    for fold in fold_ids:
        pair = _fold_map(pair_folds[fold])
        single = _fold_map(single_folds[fold])
        if set(pair) != set(single):
            raise ValueError(f"pair/single patient support differs in fold {fold}")
        ids = sorted(pair)
        times = np.array([pair[pid]["time"] for pid in ids], dtype=float)
        events = np.array([pair[pid]["event"] for pid in ids], dtype=bool)
        pair_risk = np.array([pair[pid]["risk"] for pid in ids], dtype=float)
        single_risk = np.array([single[pid]["risk"] for pid in ids], dtype=float)
        folds[fold] = (times, events, pair_risk, single_risk,
                       np.flatnonzero(events), np.flatnonzero(~events))
    draws = []
    for _ in range(n_boot):
        values = []
        ok = True
        for fold in fold_ids:
            times, events, pair_risk, single_risk, event_idx, censor_idx = folds[fold]
            take = np.concatenate([
                rng.choice(event_idx, size=len(event_idx), replace=True),
                rng.choice(censor_idx, size=len(censor_idx), replace=True),
            ])
            try:
                values.append(
                    cindex(events[take], times[take], pair_risk[take])
                    - cindex(events[take], times[take], single_risk[take])
                )
            except Exception:
                ok = False
                break
        draws.append(float(np.mean(values)) if ok and values else np.nan)
    values = np.asarray(draws, dtype=float)
    values = values[np.isfinite(values)]
    if not values.size:
        return None, None, len(draws)
    low, high = np.percentile(values, [2.5, 97.5])
    return float(low), float(high), int(len(draws) - values.size)


def _analyze_pair_task(task: dict) -> dict:
    """Compute one pair's C/CI/deltas and risks; safe to run in a process pool."""
    dataset = task["dataset"]
    run_dir = Path(task["run_dir"])
    idx = task["idx"]
    pair_folds = {}
    missing = []
    for fold in range(5):
        values = load_fold(run_dir, fold)
        if values is None:
            missing.append(fold)
        else:
            pair_folds[fold] = values
    if missing:
        return {"idx": idx, "dataset": dataset, "risks": [], "row": {
            "dataset": dataset, "field_a": task["field_a"], "field_b": task["field_b"],
            "status": "blocked_missing_folds", "missing_folds": ",".join(map(str, missing)),
            "run_dir": str(run_dir),
        }}
    single_a = task["single_a"]
    single_b = task["single_b"]
    if single_a is None or single_b is None:
        return {"idx": idx, "dataset": dataset, "risks": [], "row": {
            "dataset": dataset, "field_a": task["field_a"], "field_b": task["field_b"],
            "status": "blocked_missing_single", "run_dir": str(run_dir),
        }}
    n_boot = task["n_boot"]
    fold_c = {
        fold: cindex([row["event"] for row in values],
                     [row["time"] for row in values],
                     [row["risk"] for row in values])
        for fold, values in pair_folds.items()
    }
    pair_mean = float(np.mean(list(fold_c.values())))
    ci_low, ci_high, invalid = bootstrap_mean_c(pair_folds, n_boot, seed=0)
    run_a = Path(str(single_a["run_dir"]))
    run_b = Path(str(single_b["run_dir"]))
    single_a_folds = {fold: load_fold(run_a, fold) for fold in range(5)}
    single_b_folds = {fold: load_fold(run_b, fold) for fold in range(5)}
    if any(value is None for value in single_a_folds.values()) or \
            any(value is None for value in single_b_folds.values()):
        return {"idx": idx, "dataset": dataset, "risks": [], "row": {
            "dataset": dataset, "field_a": task["field_a"], "field_b": task["field_b"],
            "status": "blocked_missing_single_folds", "run_dir": str(run_dir),
        }}
    delta_b_low, delta_b_high, delta_b_invalid = _bootstrap_delta(
        pair_folds, single_a_folds, n_boot, seed=0)
    delta_a_low, delta_a_high, delta_a_invalid = _bootstrap_delta(
        pair_folds, single_b_folds, n_boot, seed=0)
    delta_b = pair_mean - float(single_a["mean_c"])
    delta_a = pair_mean - float(single_b["mean_c"])
    row = {
        "dataset": dataset,
        "field_a": task["field_a"],
        "field_b": task["field_b"],
        "category_a": single_a.get("category", ""),
        "category_b": single_b.get("category", ""),
        "n_patients": single_a.get("n_patients", ""),
        "events": single_a.get("events", ""),
        **{f"fold_{fold}_c": fold_c[fold] for fold in range(5)},
        "mean_c": pair_mean,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "bootstrap_invalid": invalid,
        "status": status_of(ci_low, ci_high),
        "single_a_mean_c": float(single_a["mean_c"]),
        "single_a_ci_low": float(single_a["ci_low"]),
        "single_a_ci_high": float(single_a["ci_high"]),
        "single_b_mean_c": float(single_b["mean_c"]),
        "single_b_ci_low": float(single_b["ci_low"]),
        "single_b_ci_high": float(single_b["ci_high"]),
        "delta_b_given_a": delta_b,
        "delta_a_given_b": delta_a,
        "delta_vs_best_single": pair_mean - max(
            float(single_a["mean_c"]), float(single_b["mean_c"])),
        "run_dir": str(run_dir),
        "delta_b_ci_low": delta_b_low,
        "delta_b_ci_high": delta_b_high,
        "delta_a_ci_low": delta_a_low,
        "delta_a_ci_high": delta_a_high,
        "delta_bootstrap_invalid": max(delta_a_invalid, delta_b_invalid),
    }
    risks = []
    for fold, values in pair_folds.items():
        for patient in values:
            risks.append({
                "dataset": dataset,
                "run_name": task["run_name"],
                "fold": fold,
                "patient_id": patient["patient_id"],
                "time": patient["time"],
                "event": int(patient["event"]),
                "risk": patient["risk"],
            })
    return {"idx": idx, "dataset": dataset, "row": row, "risks": risks}


def analyze(out: Path, *, table: Path | None = None, n_boot: int = N_BOOT,
            basename: str = "cox_pairs", datasets: set[str] | None = None,
            workers: int = 1) -> dict:
    table = table or _single_table(out)
    singles = pd.read_csv(table).set_index(["dataset", "field"])
    pair_path = _pair_job_dir(out) / "pair_jobs.csv"
    pairs = pd.read_csv(pair_path)
    if datasets:
        pairs = pairs[pairs["dataset"].isin(datasets)].copy()
    pair_dir = _pair_job_dir(out)

    tasks = []
    for dataset, group in pairs.groupby("dataset", sort=True):
        for _, job in group.iterrows():
            key_a = (dataset, job["field_a"])
            key_b = (dataset, job["field_b"])
            single_a = singles.loc[key_a].to_dict() if key_a in singles.index else None
            single_b = singles.loc[key_b].to_dict() if key_b in singles.index else None
            tasks.append({
                "idx": len(tasks), "dataset": dataset, "run_name": job["run_name"],
                "field_a": job["field_a"], "field_b": job["field_b"],
                "run_dir": str(job["output_dir"]), "single_a": single_a,
                "single_b": single_b, "n_boot": n_boot,
            })
    if workers > 1 and len(tasks) > 1:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(max_workers=workers) as executor:
            results = list(executor.map(_analyze_pair_task, tasks, chunksize=1))
    else:
        results = [_analyze_pair_task(task) for task in tasks]

    rows = []
    all_risk_rows = []
    by_dataset = {}
    for result in results:
        by_dataset.setdefault(result["dataset"], []).append(result)
        all_risk_rows.extend(result["risks"])

    summaries = {}
    for dataset, group in pairs.groupby("dataset", sort=True):
        datasets_rows = [result["row"] for result in
                         sorted(by_dataset.get(dataset, []), key=lambda item: item["idx"])]
        rows.extend(datasets_rows)
        frame = pd.DataFrame(datasets_rows)
        frame.to_csv(pair_dir / f"pairs_{dataset}.csv", index=False)
        valid = frame[frame["mean_c"].notna()] if "mean_c" in frame else frame.iloc[0:0]
        pool_fields = sorted(set(group["field_a"]) | set(group["field_b"]))
        expected = len(pool_fields) * (len(pool_fields) - 1) // 2
        summaries[dataset] = {
            "dataset": dataset,
            "pool_N": len(pool_fields),
            "pool_fields": pool_fields,
            "pairs_expected": expected,
            "pairs_completed": int(len(valid)),
            "pair_mean_c_min": float(valid["mean_c"].min()) if len(valid) else None,
            "pair_mean_c_max": float(valid["mean_c"].max()) if len(valid) else None,
            "pairs_above_best_single": int((valid["delta_vs_best_single"] > 0).sum()) if len(valid) else 0,
            "pairs_delta_b_ci_high_below_0": int((valid["delta_b_ci_high"] < 0).sum()) if len(valid) else 0,
            "pairs_delta_a_ci_high_below_0": int((valid["delta_a_ci_high"] < 0).sum()) if len(valid) else 0,
            "status_counts": valid["status"].value_counts().to_dict() if len(valid) else {},
        }
        if len(valid):
            best = valid.loc[valid["mean_c"].idxmax()]
            summaries[dataset]["best_pair"] = {
                "field_a": best["field_a"], "field_b": best["field_b"],
                "mean_c": float(best["mean_c"]), "ci_low": float(best["ci_low"]),
                "ci_high": float(best["ci_high"]),
                "delta_vs_best_single": float(best["delta_vs_best_single"]),
            }
        pool_fields = summaries[dataset]["pool_fields"]
        heatmaps = _write_heatmaps(pair_dir, dataset, valid, singles, pool_fields)
        summaries[dataset]["figures"] = heatmaps
        (pair_dir / f"summary_{dataset}.json").write_text(
            json.dumps(summaries[dataset], ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    pd.DataFrame(rows).to_csv(pair_dir / f"{basename}_all.csv", index=False)
    pd.DataFrame(all_risk_rows).to_csv(pair_dir / f"{basename}_patient_risks.csv", index=False)
    (pair_dir / f"{basename}_summary.json").write_text(
        json.dumps(summaries, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "datasets": summaries,
        "pairs": len(rows),
        "pair_ok": int(sum(1 for row in rows if row.get("status") not in
                          {"blocked_missing_folds", "blocked_missing_single",
                           "blocked_missing_single_folds"})),
    }, ensure_ascii=False))
    return summaries




def _write_heatmaps(pair_dir: Path, dataset: str, frame: pd.DataFrame,
                    singles: pd.DataFrame, pool_fields: list[str]) -> list[str]:
    if not len(frame) or not pool_fields:
        return []
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return []
    n = len(pool_fields)
    index = {field: i for i, field in enumerate(pool_fields)}
    mean = np.full((n, n), np.nan, dtype=float)
    delta = np.full((n, n), np.nan, dtype=float)
    for field in pool_fields:
        i = index[field]
        mean[i, i] = float(singles.loc[(dataset, field), "mean_c"])
        delta[i, i] = 0.0
    for _, row in frame.iterrows():
        if pd.isna(row.get("mean_c")):
            continue
        i, j = index[row["field_a"]], index[row["field_b"]]
        mean[i, j] = mean[j, i] = float(row["mean_c"])
        d = float(row["delta_vs_best_single"])
        delta[i, j] = delta[j, i] = d
    labels = [field.split(".")[-1][:28] for field in pool_fields]
    files = []
    for values, name, title, cmap in (
        (mean, f"Main_{dataset}_pair_C_heatmap.png", f"{dataset} pair C", "viridis"),
        (delta, f"Appx_{dataset}_pair_delta_vs_best.png", f"{dataset} pair C - best single", "coolwarm"),
    ):
        fig, ax = plt.subplots(figsize=(max(5, n * 0.55), max(4, n * 0.5)))
        im = ax.imshow(values, cmap=cmap)
        ax.set_xticks(range(n)); ax.set_yticks(range(n))
        ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=7)
        ax.set_yticklabels(labels, fontsize=7)
        ax.set_title(title, fontsize=9)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        fig.tight_layout()
        path = pair_dir / name
        fig.savefig(path, dpi=150)
        plt.close(fig)
        files.append(name)
    return files


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--out", type=Path, default=DEFAULT_OUT)
    p.add_argument("--table", type=Path, default=None)
    a = sub.add_parser("analyze")
    a.add_argument("--out", type=Path, default=DEFAULT_OUT)
    a.add_argument("--table", type=Path, default=None)
    a.add_argument("--n-boot", type=int, default=N_BOOT)
    a.add_argument("--datasets", type=str, default=None,
                   help="comma-separated dataset filter; aggregate files get a _partial suffix")
    a.add_argument("--workers", type=int, default=1,
                   help="parallel worker processes for per-pair bootstrap")
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.out, table=args.table)
    else:
        datasets = ({item.strip() for item in args.datasets.split(",") if item.strip()}
                    if args.datasets else None)
        if datasets:
            import re
            tag = "_".join(sorted(re.sub(r"[^A-Za-z0-9]+", "_", item) for item in datasets))
            basename = f"cox_pairs_partial_{tag}"
        else:
            basename = "cox_pairs"
        analyze(args.out, table=args.table, n_boot=args.n_boot,
                basename=basename, datasets=datasets, workers=args.workers)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
