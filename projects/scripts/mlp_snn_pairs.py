#!/usr/bin/env python3
"""Prepare/analyze MLP/SNN significant single-field pair combinations.

Reads the project-3 handoff single-field tables and the existing R3/R4 MLP/SNN
fold outputs.  No new single-field training, no new pool, no GPU work in this
module; pair jobs are ordinary ``r3r4_run_jobs.py`` tasks.
"""
from __future__ import annotations

import argparse
import json
import pickle
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("/data/fangyuxuan/projects/medical_dl/trident_project/CONCH-main/projects")
R3R4 = ROOT / "results/r3r4_20261203"
HANDOFF = R3R4 / "r3r4_summary_mlp_snn/handoff"
OUT = ROOT / "results/mlp_snn_significant_pairs_20261204"
JOBS_CSV = R3R4 / "jobs/train_jobs.csv"
STRUCT = ROOT / "results/field_structure_pairwise_20261203_rstate_research"
MODELS = {"mlp": "mlp_clinic_flatten", "snn": "snn_clinic_flatten"}
N_BOOT = 2000
EPS = 0.005
THRESH = 0.5 + EPS
TOL = 1e-8
S_HIGH = 0.95

sys.path.insert(0, str(ROOT / "scripts"))
from r3r4_cox_full_table import cindex, load_fold  # noqa: E402
import cox_pair_structure_analysis_20261204 as cps  # noqa: E402


def slug(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", str(text)).strip("_")[:100]


def _num(value):
    try:
        if value is None or str(value).strip() == "":
            return np.nan
        return float(value)
    except (TypeError, ValueError):
        return np.nan


def _pool_from_table(table: pd.DataFrame) -> pd.DataFrame:
    legal = table["legal_dp"].astype(str).str.lower().isin(["true", "1"])
    ci_low = pd.to_numeric(table["c_full_ci_low"], errors="coerce")
    return table[legal & (ci_low > THRESH)].copy().sort_values("field")


def prepare(out: Path = OUT) -> dict:
    out = out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    base_jobs = pd.read_csv(JOBS_CSV)
    summaries = []
    all_jobs = []
    for model_tag, model in MODELS.items():
        model_jobs = []
        table_dir = out / "pools" / model_tag
        template_dir = out / "templates" / model_tag
        table_dir.mkdir(parents=True, exist_ok=True)
        template_dir.mkdir(parents=True, exist_ok=True)
        handoff_paths = sorted(set(HANDOFF.glob(f"*__{model_tag}_single_field.csv"))
                               | set(HANDOFF.glob(f"*__{model}_single_field.csv")))
        for path in handoff_paths:
            dataset = path.name.split("__")[0]
            table = pd.read_csv(path, encoding="utf-8-sig")
            pool = _pool_from_table(table)
            fields = [str(field) for field in pool["field"]]
            n = len(fields)
            pool.to_csv(table_dir / f"{dataset}__{model_tag}_pool.csv",
                        index=False, encoding="utf-8-sig")
            source = base_jobs[(base_jobs["dataset"] == dataset)
                               & (base_jobs["model"] == model)
                               & (base_jobs["view"] == "full")]
            if source.empty:
                summaries.append({"model": model_tag, "dataset": dataset,
                                  "pool_N": n, "pairs": 0, "status": "blocked_no_job_row"})
                continue
            source = source.iloc[0]
            pair_count = 0
            for index, (field_a, field_b) in enumerate(combinations(fields, 2), start=1):
                run_name = f"{dataset}__pair_{index:02d}__{model}__full"
                template = template_dir / dataset / f"pair_{index:02d}.json"
                template.parent.mkdir(parents=True, exist_ok=True)
                template.write_text(json.dumps({
                    "dataset": dataset, "field": f"{field_a} + {field_b}",
                    "fields": [field_a, field_b],
                }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
                job = {
                    "dataset": dataset, "field": f"{field_a} + {field_b}",
                    "field_a": field_a, "field_b": field_b,
                    "category": "D/P", "model": model, "view": "full",
                    "encoding": "prompt", "n_folds": 5,
                    "clinic_dir": str(source["clinic_dir"]),
                    "snapshot": "", "onehot_fields": "",
                    "field_template": str(template),
                    "run_name": run_name,
                    "output_dir": str((out / "runs" / run_name / model).resolve()),
                    "allow_management_fields": False, "status": "ready",
                }
                model_jobs.append(job)
                all_jobs.append(job)
                pair_count += 1
            summaries.append({"model": model_tag, "dataset": dataset,
                              "pool_N": n, "pairs": pair_count, "status": "ready"})
        (out / "jobs").mkdir(parents=True, exist_ok=True)
        (out / "jobs" / f"{model_tag}_pair_jobs.json").write_text(
            json.dumps({"tasks": model_jobs}, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8")
    (out / "jobs").mkdir(parents=True, exist_ok=True)
    all_jobs.sort(key=lambda job: (job["dataset"], job["model"], job["run_name"]))
    (out / "jobs" / "pair_jobs.json").write_text(
        json.dumps({"tasks": all_jobs}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8")
    pd.DataFrame(all_jobs).to_csv(out / "jobs/pair_jobs.csv", index=False)
    result = {
        "status": "complete",
        "datasets": summaries,
        "pairs_total": len(all_jobs),
        "fold_trainings": len(all_jobs) * 5,
        "jobs": str(out / "jobs/pair_jobs.json"),
    }
    (out / "prepare_summary.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False))
    return result


def _pkl_map(directory: Path, fold: int):
    path = directory / f"split_{fold}_results.pkl"
    if not path.is_file():
        return None
    with path.open("rb") as handle:
        payload = pickle.load(handle)
    return {
        str(pid): (float(values["time"]),
                   bool(1.0 - float(values["censorship"]) > 0.5),
                   float(values["risk"]))
        for pid, values in payload.items()
    }


def _bootstrap(frames: dict, n_boot: int, seed: int = 0):
    """Pair CI and same-draw Delta_max/G_norm intervals; frames fold -> risks."""
    rng = np.random.default_rng(seed)
    strata = {}
    for fold, data in frames.items():
        times, events, ra, rb, rp = data
        strata[fold] = (times, events, ra, rb, rp,
                        np.flatnonzero(events), np.flatnonzero(~events))
    deltas, pair_ci, dir_a, dir_b, gnorm = [], [], [], [], []
    invalid = 0
    for _ in range(n_boot):
        cas, cbs, cabs = [], [], []
        ok = True
        for fold, (times, events, ra, rb, rp, ei, ci) in strata.items():
            take = np.concatenate([
                rng.choice(ei, size=len(ei), replace=True),
                rng.choice(ci, size=len(ci), replace=True),
            ])
            try:
                cas.append(float(cindex(events[take], times[take], ra[take])))
                cbs.append(float(cindex(events[take], times[take], rb[take])))
                cabs.append(float(cindex(events[take], times[take], rp[take])))
            except Exception:
                ok = False
                break
        if not ok:
            invalid += 1
            continue
        ca, cb, cab = float(np.mean(cas)), float(np.mean(cbs)), float(np.mean(cabs))
        cmax = max(ca, cb)
        pair_ci.append(cab)
        deltas.append(cab - cmax)
        dir_a.append(cab - ca)
        dir_b.append(cab - cb)
        if 1.0 - cmax != 0.0:
            gnorm.append((cab - cmax) / (1.0 - cmax))
    def interval(values):
        values = np.asarray(values, dtype=float)
        values = values[np.isfinite(values)]
        if not values.size:
            return None, None
        low, high = np.percentile(values, [2.5, 97.5])
        return float(low), float(high)
    out = {
        "ci_low": interval(pair_ci)[0], "ci_high": interval(pair_ci)[1],
        "delta_ci_low": interval(deltas)[0], "delta_ci_high": interval(deltas)[1],
        "dir_b_ci_low": interval(dir_a)[0], "dir_b_ci_high": interval(dir_a)[1],
        "dir_a_ci_low": interval(dir_b)[0], "dir_a_ci_high": interval(dir_b)[1],
        "g_norm_ci_low": interval(gnorm)[0], "g_norm_ci_high": interval(gnorm)[1],
        "bootstrap_invalid": invalid,
    }
    return out


_STRUCT_CTX = {}


def _structure_ctx(dataset: str):
    if dataset not in _STRUCT_CTX:
        _STRUCT_CTX[dataset] = cps.load_structure_context(dataset)
    return _STRUCT_CTX[dataset]


def analyze_pair(task: dict) -> dict:
    dataset = task["dataset"]
    model = task["model"]
    run_dir = Path(task["output_dir"])
    single_a_dir = Path(task["single_a_dir"])
    single_b_dir = Path(task["single_b_dir"])
    folds = {}
    missing = []
    for fold in range(5):
        pa = _pkl_map(run_dir, fold)
        aa = _pkl_map(single_a_dir, fold)
        bb = _pkl_map(single_b_dir, fold)
        if pa is None or aa is None or bb is None:
            missing.append(fold)
            continue
        ids = sorted(pa)
        if set(ids) != set(aa) or set(ids) != set(bb):
            missing.append(fold)
            continue
        times = np.array([pa[pid][0] for pid in ids])
        events = np.array([pa[pid][1] for pid in ids], dtype=bool)
        ra = np.array([aa[pid][2] for pid in ids])
        rb = np.array([bb[pid][2] for pid in ids])
        rp = np.array([pa[pid][2] for pid in ids])
        folds[fold] = (times, events, ra, rb, rp)
    if missing:
        return {"row": {"dataset": dataset, "model": model,
                        "field_a": task["field_a"], "field_b": task["field_b"],
                        "analysis_status": "blocked_missing_folds",
                        "status": "blocked_missing_folds", "missing_folds": missing},
                "rank_rows": []}
    fold_c = {}
    for fold, (times, events, ra, rb, rp) in folds.items():
        fold_c[fold] = (float(cindex(events, times, rp)),
                        float(cindex(events, times, ra)),
                        float(cindex(events, times, rb)))
    c_ab = float(np.mean([v[0] for v in fold_c.values()]))
    c_a = float(np.mean([v[1] for v in fold_c.values()]))
    c_b = float(np.mean([v[2] for v in fold_c.values()]))
    c_max, c_min = max(c_a, c_b), min(c_a, c_b)
    delta_max = c_ab - c_max
    g_norm = delta_max / (1.0 - c_max) if (1.0 - c_max) != 0 else np.nan
    boot = _bootstrap(folds, N_BOOT, seed=0)
    ref_best = "A" if c_a >= c_b else "B"
    rank_rows = []
    for fold, (times, events, ra, rb, rp) in folds.items():
        rr = cps._rank_fold(times, events, ra, rb, rp, fold, dataset,
                            task["field_a"], task["field_b"], ref_best)
        if rr:
            for rank_row in rr:
                rank_row["model"] = model
            rank_rows.extend(rr)
    rank_summary = {}
    for reference in ["A", "B"]:
        rows_ref = [r for r in rank_rows if r["reference"] == reference]
        if rows_ref:
            rank_summary[f"rank_gain_{reference}"] = float(np.mean([r["gain"] for r in rows_ref]))
            rank_summary[f"rank_loss_{reference}"] = float(np.mean([r["loss"] for r in rows_ref]))
            rank_summary[f"rank_delta_{reference}"] = float(np.mean([r["delta_from_q"] for r in rows_ref]))
            rank_summary[f"rank_n_comparable_mean_{reference}"] = float(
                np.mean([r["n_comparable"] for r in rows_ref]))
            rank_summary[f"rank_identity_maxdiff_{reference}"] = float(
                np.max(np.abs([r["identity_diff"] for r in rows_ref])))
            rank_summary[f"rank_c_ref_mean_{reference}"] = float(
                np.mean([r["c_reference"] for r in rows_ref]))
    for suffix in ["gain", "loss", "delta", "n_comparable_mean", "identity_maxdiff",
                   "c_ref_mean"]:
        key = f"rank_{suffix}_{ref_best}"
        if key in rank_summary:
            rank_summary[f"rank_{suffix}_best"] = rank_summary[key]
    struct = cps.structure_for_pair(dataset, task["field_a"], task["field_b"],
                                    int(task["n_patients"]), _structure_ctx(dataset))
    row = {
        "dataset": dataset, "model": model,
        "field_a": task["field_a"], "field_b": task["field_b"],
        "C_A": c_a, "C_B": c_b, "C_AB": c_ab, "C_max": c_max, "C_min": c_min,
        "Delta_max": delta_max, "G_norm": g_norm,
        "Delta_B_given_A": c_ab - c_a, "Delta_A_given_B": c_ab - c_b,
        "delta_b_given_a": c_ab - c_a, "delta_a_given_b": c_ab - c_b,
        "fold_0_c": fold_c[0][0], "fold_1_c": fold_c[1][0],
        "fold_2_c": fold_c[2][0], "fold_3_c": fold_c[3][0],
        "fold_4_c": fold_c[4][0],
        "ci_low": boot["ci_low"], "ci_high": boot["ci_high"],
        "Delta_max_ci_low": boot["delta_ci_low"],
        "Delta_max_ci_high": boot["delta_ci_high"],
        "delta_b_ci_low": boot["dir_b_ci_low"], "delta_b_ci_high": boot["dir_b_ci_high"],
        "delta_a_ci_low": boot["dir_a_ci_low"], "delta_a_ci_high": boot["dir_a_ci_high"],
        "G_norm_ci_low": boot["g_norm_ci_low"], "G_norm_ci_high": boot["g_norm_ci_high"],
        "bootstrap_invalid": boot["bootstrap_invalid"],
        **rank_summary, **struct,
        "geometry_status": "not_applicable",
        "geometry_skip_reason": "MLP/SNN joint risk is nonlinear; additive uA+uB/Var identity/angle not applicable",
        "analysis_status": "ok",
        "status": ("positive_ci_lower_gt_0.505" if boot["ci_low"] is not None
                   and boot["ci_low"] > THRESH else
                   ("uncertain" if boot["ci_low"] is not None else "not_estimable")),
        "run_dir": str(run_dir),
    }
    return {"row": row, "rank_rows": rank_rows}


def _heatmap(frame: pd.DataFrame, model_tag: str, dataset: str, out_dir: Path,
             pool_path: Path | None = None):
    plt = cps._mpl()
    fields = sorted(set(frame["field_a"]) | set(frame["field_b"]))
    if len(fields) < 2:
        return
    index = {field: i for i, field in enumerate(fields)}
    single = {}
    if pool_path is not None and pool_path.is_file():
        pool = pd.read_csv(pool_path, encoding="utf-8-sig")
        single.update({str(row["field"]): float(row["c_full"])
                       for _, row in pool.iterrows()})
    # Also recover single values from either side of the pair table, so a field
    # that only occurs as field_b still gets its own diagonal cell.
    for field in fields:
        if field in single and np.isfinite(single[field]):
            continue
        rows = frame[(frame["field_a"] == field) | (frame["field_b"] == field)]
        candidates = []
        for row in rows.itertuples():
            if row.field_a == field:
                candidates.append(row.C_A)
            if row.field_b == field:
                candidates.append(row.C_B)
        candidates = [float(value) for value in candidates if np.isfinite(value)]
        single[field] = float(np.median(candidates)) if candidates else np.nan
    mat = np.full((len(fields), len(fields)), np.nan)
    delta = np.full_like(mat, np.nan)
    missing_diag = [field for field in fields if not np.isfinite(single.get(field, np.nan))]
    if missing_diag:
        print(f"[heatmap] {model_tag}/{dataset} missing diagonal: {missing_diag}", flush=True)
    for i, field in enumerate(fields):
        mat[i, i] = single.get(field, np.nan)
        delta[i, i] = 0.0
    for row in frame[frame["analysis_status"] == "ok"].itertuples():
        i, j = index[row.field_a], index[row.field_b]
        mat[i, j] = mat[j, i] = row.C_AB
        delta[i, j] = delta[j, i] = row.Delta_max
    labels = [field.split(".")[-1][:28] for field in fields]
    for values, name, title, cmap in (
        (mat, f"Main_{model_tag}_{dataset}_pair_C_heatmap.png",
         f"{model_tag} {dataset}: pair C (diagonal=single)", "viridis"),
        (delta, f"Appx_{model_tag}_{dataset}_pair_delta_vs_best.png",
         f"{model_tag} {dataset}: pair C - best single", "coolwarm"),
    ):
        fig, ax = plt.subplots(figsize=(max(5, len(fields) * 0.6 + 2),
                                        max(4, len(fields) * 0.5 + 2)))
        im = ax.imshow(values, cmap=cmap)
        ax.set_xticks(range(len(fields)))
        ax.set_yticks(range(len(fields)))
        ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=7)
        ax.set_yticklabels(labels, fontsize=7)
        ax.set_title(title, fontsize=9)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        fig.tight_layout()
        fig.savefig(out_dir / name, dpi=180, bbox_inches="tight")
        plt.close(fig)


def _model_figures(frame: pd.DataFrame, rank_fold: pd.DataFrame, out: Path):
    for model, group in frame.groupby("model"):
        model_tag = "mlp" if "mlp" in model else "snn"
        if not len(group[group["analysis_status"] == "ok"]):
            continue
        fig_dir = out / "figures" / model_tag
        fig_dir.mkdir(parents=True, exist_ok=True)
        try:
            cps.figure_vv_s_vs_delta(group, fig_dir)
            cps.figure_rr_s_vs_delta(group, fig_dir)
            cps.figure_type_delta(group, fig_dir)
            dummy_geom = pd.DataFrame(columns=["status", "dataset", "field_a",
                                               "field_b", "rho_risk", "theta_deg"])
            cps.figure_gain_loss_geometry(group, rank_fold, dummy_geom, fig_dir)
        except Exception as exc:
            print(f"[figures] {model_tag} shared failed: {exc}", flush=True)
        for dataset, sub in group.groupby("dataset"):
            if not len(sub[sub["analysis_status"] == "ok"]):
                continue
            try:
                pool_path = out / "pools" / model_tag / f"{dataset}__{model_tag}_pool.csv"
                _heatmap(sub, model_tag, dataset, fig_dir, pool_path=pool_path)
            except Exception as exc:
                print(f"[figures] {model_tag}/{dataset} heatmap failed: {exc}", flush=True)
        valid = group[group["analysis_status"] == "ok"]
        if len(valid):
            plt = cps._mpl()
            fig, ax = plt.subplots(figsize=(7.8, 5.4))
            for dataset, sub in valid.groupby("dataset"):
                ax.scatter(sub["delta_b_given_a"], sub["delta_a_given_b"],
                           s=18, alpha=0.65, label=dataset, linewidths=0)
            ax.axhline(0, color="#666666", linewidth=0.7)
            ax.axvline(0, color="#666666", linewidth=0.7)
            ax.set_xlabel("Delta_B_given_A = C_AB - C_A")
            ax.set_ylabel("Delta_A_given_B = C_AB - C_B")
            ax.set_title(f"{model_tag}: directional gains")
            ax.legend(fontsize=6.5, frameon=False)
            ax.grid(alpha=0.12)
            fig.tight_layout()
            fig.savefig(fig_dir / f"Main_{model_tag}_directional_gains.png",
                        dpi=180, bbox_inches="tight")
            plt.close(fig)
            fig, ax = plt.subplots(figsize=(7.8, 5.4))
            sup = valid[valid["vv_s_min"].notna()]
            ax.scatter(sup["vv_s_min"], sup["G_norm"], s=16, alpha=0.65, linewidths=0)
            ax.axhline(0, color="#666666", linewidth=0.7)
            ax.set_xlabel("min(sVV, sVV reverse)")
            ax.set_ylabel("G_norm = Delta_max / (1 - C_max)")
            ax.set_title(f"{model_tag}: normalized gain vs VV overlap")
            ax.grid(alpha=0.12)
            fig.tight_layout()
            fig.savefig(fig_dir / f"Main_{model_tag}_gnorm_vs_overlap.png",
                        dpi=180, bbox_inches="tight")
            plt.close(fig)
            fig, ax = plt.subplots(figsize=(7.2, 5.2))
            ax.scatter(valid["rank_loss_best"], valid["rank_gain_best"],
                       s=16, alpha=0.65, linewidths=0)
            ax.plot([0, max(valid["rank_loss_best"].max(), valid["rank_gain_best"].max())],
                    [0, max(valid["rank_loss_best"].max(), valid["rank_gain_best"].max())],
                    color="#999999", linewidth=0.7, linestyle="--")
            ax.set_xlabel("rank loss (best single reference)")
            ax.set_ylabel("rank gain (best single reference)")
            ax.set_title(f"{model_tag}: ranking repair vs damage")
            ax.grid(alpha=0.12)
            fig.tight_layout()
            fig.savefig(fig_dir / f"Main_{model_tag}_rank_repair_vs_damage.png",
                        dpi=180, bbox_inches="tight")
            plt.close(fig)


def analyze(out: Path = OUT, workers: int = 1, datasets: set[str] | None = None):
    out = out.resolve()
    jobs = pd.read_csv(out / "jobs/pair_jobs.csv")
    if datasets:
        jobs = jobs[jobs["dataset"].isin(datasets)].copy()
    singles = pd.read_csv(out / "single_field_handoff_all.csv") if False else None
    # singles are resolved from the handoff tables directly
    existing_path = out / "pairs_all.csv"
    existing = pd.read_csv(existing_path, encoding="utf-8-sig") if existing_path.is_file() else pd.DataFrame()
    existing_map = {}
    if len(existing):
        for _, row in existing.iterrows():
            existing_map[(str(row.get("model")), str(row.get("dataset")),
                          str(row.get("field_a")), str(row.get("field_b")))] = row.to_dict()
    tasks = []
    reused = []
    for _, job in jobs.iterrows():
        model = str(job["model"])
        model_tag = "mlp" if "mlp" in model else "snn"
        table_path = HANDOFF / f"{job['dataset']}__{model}_single_field.csv"
        if not table_path.is_file():
            table_path = HANDOFF / f"{job['dataset']}__{model_tag}_single_field.csv"
        table = pd.read_csv(table_path, encoding="utf-8-sig").set_index("field")
        if "field_a" in job and "field_b" in job:
            a, b = str(job["field_a"]), str(job["field_b"])
        else:
            a, b = [item.strip() for item in str(job["field"]).split(" + ", 1)]
        cached = existing_map.get((str(model), str(job["dataset"]), a, b))
        if cached is not None and cached.get("analysis_status") == "ok":
            reused.append(cached)
            continue
        tasks.append({
            "dataset": job["dataset"], "model": model,
            "field_a": a, "field_b": b,
            "output_dir": job["output_dir"],
            "single_a_dir": str(table.loc[a, "run_dir"]),
            "single_b_dir": str(table.loc[b, "run_dir"]),
            "n_patients": int(table.loc[a, "n_patients"]),
        })
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as executor:
            results = list(executor.map(analyze_pair, tasks, chunksize=1))
    else:
        results = [analyze_pair(task) for task in tasks]
    rows = reused + [r["row"] for r in results]
    rank_rows = [row for r in results for row in r.get("rank_rows", [])]
    frame = pd.DataFrame(rows)
    if len(existing):
        job_keys = set()
        for _, job in jobs.iterrows():
            model = str(job["model"])
            if "field_a" in job and "field_b" in job:
                a, b = str(job["field_a"]), str(job["field_b"])
            else:
                a, b = [item.strip() for item in str(job["field"]).split(" + ", 1)]
            job_keys.add((model, str(job["dataset"]), a, b))
        old_mask = ~existing.apply(
            lambda row: (str(row.get("model")), str(row.get("dataset")),
                         str(row.get("field_a")), str(row.get("field_b"))) in job_keys,
            axis=1)
        if old_mask.any():
            frame = pd.concat([existing[old_mask], frame], ignore_index=True)
    frame.to_csv(out / "pairs_all.csv", index=False, encoding="utf-8-sig")
    rank_path = out / "rank_decomposition_by_fold.csv"
    old_rank = pd.read_csv(rank_path, encoding="utf-8-sig") if rank_path.is_file() else pd.DataFrame()
    new_rank = pd.DataFrame(rank_rows)
    if len(old_rank) and len(new_rank):
        rk = ["model", "dataset", "field_a", "field_b", "fold", "reference"]
        old_rank = old_rank[~old_rank.set_index(rk).index.isin(
            new_rank.set_index(rk).index)]
        new_rank = pd.concat([old_rank, new_rank], ignore_index=True)
    elif len(old_rank) and not len(new_rank):
        new_rank = old_rank
    new_rank.to_csv(rank_path, index=False, encoding="utf-8-sig")
    rank_rows = new_rank.to_dict("records") if len(new_rank) else []
    summary = {}
    for (model, dataset), group in frame.groupby(["model", "dataset"]):
        model_tag = "mlp" if "mlp" in model else "snn"
        target = out / "pairs" / model_tag
        target.mkdir(parents=True, exist_ok=True)
        group.to_csv(target / f"{dataset}.csv", index=False, encoding="utf-8-sig")
        valid = group[group["analysis_status"] == "ok"]
        summary[f"{model_tag}/{dataset}"] = {
            "pairs": int(len(group)),
            "analyzed": int(len(valid)),
            "median_Delta_max": float(valid["Delta_max"].median()) if len(valid) else None,
            "pairs_Delta_ci_low_gt_0": int((valid["Delta_max_ci_low"] > 0).sum()) if len(valid) else 0,
            "median_G_norm": float(valid["G_norm"].median()) if len(valid) else None,
            "vv_type_counts": valid["vv_type"].value_counts().to_dict() if len(valid) else {},
            "geometry_status": "not_applicable",
        }
    (out / "pair_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    model_summaries = {}
    for model, sub in frame.groupby("model"):
        model_tag = "mlp" if "mlp" in model else "snn"
        target = out / "pairs" / model_tag
        target.mkdir(parents=True, exist_ok=True)
        ok = sub[sub["analysis_status"] == "ok"]
        try:
            type_summary = cps.summarize_types(sub)
            type_summary.to_csv(target / "structure_type_summary.csv",
                                index=False, encoding="utf-8-sig")
        except Exception as exc:
            print(f"[summary] {model_tag} types failed: {exc}", flush=True)
        model_summaries[model_tag] = {
            "pairs": int(len(sub)), "analyzed": int(len(ok)),
            "median_Delta_max": float(ok["Delta_max"].median()) if len(ok) else None,
            "pairs_Delta_ci_low_gt_0": int((ok["Delta_max_ci_low"] > 0).sum())
            if len(ok) else 0,
            "pairs_Delta_ci_high_lt_0": int((ok["Delta_max_ci_high"] < 0).sum())
            if len(ok) else 0,
            "median_G_norm": float(ok["G_norm"].median()) if len(ok) else None,
            "geometry_status": "not_applicable",
            "hypotheses": cps.hypothesis_summary(sub) if len(sub) else {},
        }
    total_analyzed = sum(item["analyzed"] for item in model_summaries.values())
    (out / "summary.json").write_text(
        json.dumps({"status": "complete" if total_analyzed == len(frame) else "partial",
                    "models": model_summaries, "pairs": int(len(frame)),
                    "analyzed": int(total_analyzed),
                    "geometry_status": "not_applicable",
                    "geometry_reason": "MLP/SNN joint risk is nonlinear"},
                   ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    try:
        _model_figures(frame, pd.DataFrame(rank_rows), out)
    except Exception as exc:
        print(f"[figures] failed: {exc}", flush=True)
    print(json.dumps({"rows": len(frame), "summary": summary}, ensure_ascii=False))
    return frame


def main() -> int:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--out", type=Path, default=OUT)
    a = sub.add_parser("analyze")
    a.add_argument("--out", type=Path, default=OUT)
    a.add_argument("--workers", type=int, default=1)
    a.add_argument("--datasets", type=str, default=None)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.out)
    else:
        datasets = ({item.strip() for item in args.datasets.split(",") if item.strip()}
                    if args.datasets else None)
        analyze(args.out, workers=args.workers, datasets=datasets)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
