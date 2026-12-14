#!/usr/bin/env python3
"""Max-statistic bootstrap: re-select best single/pair in every draw."""
from __future__ import annotations
import json, sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path("/data/fangyuxuan/projects/medical_dl/trident_project/CONCH-main/projects")
OUT = ROOT / "results/deduplicated_compatibility_groups_20261205"
R3R4 = ROOT / "results/r3r4_20261203"
COX_SINGLES = ROOT / "results/cox_converged_recompute_20261203/cox_full_summary/cox_full_all_ready.csv"
COX_PAIRS = ROOT / "results/cox_pair_structure_analysis_20261204/pair_structure_metrics.csv"
NN_PAIRS = ROOT / "results/mlp_snn_significant_pairs_20261204/pairs_all.csv"
sys.path.insert(0, str(ROOT / "scripts"))
from r3r4_cox_full_table import cindex, load_fold  # noqa: E402

N_BOOT = 2000
_MAPS = None


def jload(text):
    try: return json.loads(text)
    except Exception: return []


def fold_map(directory: Path, fold: int):
    rows = load_fold(directory, fold)
    if rows is None:
        return None
    return {str(r["patient_id"]): (float(r["time"]), bool(r["event"]), float(r["risk"]))
            for r in rows}


def maps():
    global _MAPS
    if _MAPS is not None:
        return _MAPS
    cox_s = {}
    frame = pd.read_csv(COX_SINGLES, encoding="utf-8-sig")
    for _, r in frame.iterrows():
        cox_s[(str(r.dataset), str(r.field))] = str(r.run_dir)
    nn_s = {}
    for tag in ("mlp", "snn"):
        frame = pd.read_csv(R3R4 / f"r3r4_summary_mlp_snn/handoff_all_{tag}_clinic_flatten.csv",
                            encoding="utf-8-sig")
        nn_s[tag] = {(str(r.dataset), str(r.field)): str(r.run_dir)
                     for _, r in frame.iterrows()}
    cox_p = {}
    frame = pd.read_csv(COX_PAIRS, encoding="utf-8-sig")
    for _, r in frame.iterrows():
        key = (str(r.dataset),) + tuple(sorted((str(r.field_a), str(r.field_b))))
        cox_p[key] = str(r.run_dir)
    nn_p = {}
    for tag in ("mlp", "snn"):
        frame = pd.read_csv(NN_PAIRS, encoding="utf-8-sig")
        frame = frame[frame.model.str.contains(tag)]
        nn_p[tag] = {}
        for _, r in frame.iterrows():
            key = (str(r.dataset),) + tuple(sorted((str(r.field_a), str(r.field_b))))
            nn_p[tag][key] = str(r.run_dir)
    _MAPS = (cox_s, nn_s, cox_p, nn_p)
    return _MAPS


def analyze_task(task):
    model = task["model"]
    dataset = task["dataset"]
    fields = task["fields"]
    group_dir = Path(task["group_dir"])
    cox_s, nn_s, cox_p, nn_p = maps()
    if model == "Cox":
        single_map = cox_s
        pair_map = cox_p
    else:
        tag = "mlp" if model == "MLP" else "snn"
        single_map = nn_s[tag]
        pair_map = nn_p[tag]
    singles = [(f, Path(single_map[(dataset, f)])) for f in fields
               if (dataset, f) in single_map]
    pairs = []
    for i, a in enumerate(fields):
        for b in fields[i + 1:]:
            key = (dataset,) + tuple(sorted((a, b)))
            if key in pair_map:
                pairs.append(((a, b), Path(pair_map[key])))
    # load all folds
    group_folds = {}
    single_folds = {}
    pair_folds = {}
    for fold in range(5):
        g = fold_map(group_dir, fold)
        if g is None:
            return {"group_id": task["group_id"], "status": "blocked_group_missing_fold"}
        group_folds[fold] = g
        for f, directory in singles:
            value = fold_map(directory, fold)
            if value is None:
                return {"group_id": task["group_id"], "status": "blocked_single_missing_fold"}
            single_folds.setdefault(f, {})[fold] = value
        for key, directory in pairs:
            value = fold_map(directory, fold)
            if value is None:
                return {"group_id": task["group_id"], "status": "blocked_pair_missing_fold"}
            pair_folds.setdefault(key, {})[fold] = value
    # align ids within fold
    for fold in range(5):
        ids = set(group_folds[fold])
        for f, _ in singles:
            if set(single_folds[f][fold]) != ids:
                return {"group_id": task["group_id"], "status": "blocked_single_alignment"}
        for key, _ in pairs:
            if set(pair_folds[key][fold]) != ids:
                return {"group_id": task["group_id"], "status": "blocked_pair_alignment"}
    rng = np.random.default_rng(0)
    group_draws, ds_draws, dp_draws = [], [], []
    win_s, win_p = Counter(), Counter()
    valid = 0
    for _ in range(N_BOOT):
        gvals, svals, pvals = [], {f: [] for f, _ in singles}, {k: [] for k, _ in pairs}
        ok = True
        for fold in range(5):
            ids = sorted(group_folds[fold])
            times = np.array([group_folds[fold][p][0] for p in ids])
            events = np.array([group_folds[fold][p][1] for p in ids], dtype=bool)
            ei = np.flatnonzero(events)
            ci = np.flatnonzero(~events)
            take = np.concatenate([rng.choice(ei, len(ei), True),
                                   rng.choice(ci, len(ci), True)])
            try:
                gvals.append(float(cindex(events[take], times[take],
                                          np.array([group_folds[fold][p][2] for p in ids])[take])))
                for f, _ in singles:
                    svals[f].append(float(cindex(events[take], times[take],
                                                 np.array([single_folds[f][fold][p][2] for p in ids])[take])))
                for key, _ in pairs:
                    pvals[key].append(float(cindex(events[take], times[take],
                                                   np.array([pair_folds[key][fold][p][2] for p in ids])[take])))
            except Exception:
                ok = False
                break
        if not ok:
            continue
        g = float(np.mean(gvals))
        s_means = {f: float(np.mean(v)) for f, v in svals.items()}
        p_means = {k: float(np.mean(v)) for k, v in pvals.items()}
        smax = max(s_means.values()) if s_means else np.nan
        pmax = max(p_means.values()) if p_means else np.nan
        group_draws.append(g)
        ds_draws.append(g - smax)
        dp_draws.append(g - pmax)
        if s_means:
            win_s[max(s_means, key=s_means.get)] += 1
        if p_means:
            win_p[max(p_means, key=p_means.get)] += 1
        valid += 1
    def ci(vals):
        vals = np.asarray(vals, dtype=float)
        vals = vals[np.isfinite(vals)]
        if not vals.size:
            return None, None
        return tuple(float(x) for x in np.percentile(vals, [2.5, 97.5]))
    gc = ci(group_draws); dsc = ci(ds_draws); dpc = ci(dp_draws)
    return {
        "group_id": task["group_id"], "model": model, "dataset": dataset,
        "status": "complete", "bootstrap_valid": valid,
        "group_C_ci_low_per_draw": gc[0], "group_C_ci_high_per_draw": gc[1],
        "Delta_vs_best_single_ci_low_per_draw": dsc[0],
        "Delta_vs_best_single_ci_high_per_draw": dsc[1],
        "Delta_vs_best_pair_ci_low_per_draw": dpc[0],
        "Delta_vs_best_pair_ci_high_per_draw": dpc[1],
        "single_winners": json.dumps(dict(win_s), ensure_ascii=False),
        "pair_winners": json.dumps({f"{a}+{b}": n for (a, b), n in win_p.items()},
                                   ensure_ascii=False),
    }


def main():
    e = pd.read_csv(OUT / "group_effects.csv", encoding="utf-8-sig")
    tasks = []
    for _, row in e.iterrows():
        job = pd.read_csv(OUT / "jobs/group_jobs.csv", encoding="utf-8-sig")
        # group dir from job row
        j = job[(job.group_id == row.group_id) & (job.model == {"Cox": "clinic_cox",
              "MLP": "mlp_clinic_flatten", "SNN": "snn_clinic_flatten"}[row.model])]
        if j.empty:
            continue
        tasks.append({"group_id": row.group_id, "model": row.model,
                      "dataset": row.dataset, "fields": jload(row.fields),
                      "group_dir": str(j.iloc[0].output_dir)})
    with ProcessPoolExecutor(max_workers=24) as pool:
        results = list(pool.map(analyze_task, tasks, chunksize=1))
    rdf = pd.DataFrame(results)
    rdf.to_csv(OUT / "rebootstrap_reference_selection.csv", index=False,
               encoding="utf-8-sig")
    # merge corrected columns into group_effects
    e = e.merge(rdf[["group_id", "group_C_ci_low_per_draw", "group_C_ci_high_per_draw",
                     "Delta_vs_best_single_ci_low_per_draw",
                     "Delta_vs_best_single_ci_high_per_draw",
                     "Delta_vs_best_pair_ci_low_per_draw",
                     "Delta_vs_best_pair_ci_high_per_draw",
                     "bootstrap_valid", "status"]].rename(columns={"status": "rebootstrap_status"}),
                on="group_id", how="left")
    e["reference_rule"] = "per_draw_max"
    e.to_csv(OUT / "group_effects.csv", index=False, encoding="utf-8-sig")
    print(json.dumps({"groups": len(e), "rebootstrap_complete": int((e.rebootstrap_status == "complete").sum()),
                      "blocked": int((e.rebootstrap_status != "complete").sum())},
                     ensure_ascii=False))


if __name__ == "__main__":
    main()
