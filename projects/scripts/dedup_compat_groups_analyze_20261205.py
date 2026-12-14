#!/usr/bin/env python3
"""Analyze trained deduplicated compatibility groups (>=3 fields)."""
from __future__ import annotations
import json, pickle, sys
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


def jload(text):
    try: return json.loads(text)
    except Exception: return []


def fold_map(directory: Path, fold: int):
    rows = load_fold(directory, fold)
    if rows is None:
        return None
    return {str(r["patient_id"]): (float(r["time"]), bool(r["event"]), float(r["risk"]))
            for r in rows}


def bootstrap_vs_ref(group_dir: Path, ref_dir: Path, n_boot: int = N_BOOT):
    folds = {}
    for fold in range(5):
        g = fold_map(group_dir, fold)
        r = fold_map(ref_dir, fold)
        if g is None or r is None or set(g) != set(r):
            return None
        ids = sorted(g)
        folds[fold] = (
            np.array([g[p][0] for p in ids]),
            np.array([g[p][1] for p in ids], dtype=bool),
            np.array([g[p][2] for p in ids]),
            np.array([r[p][2] for p in ids]),
        )
    rng = np.random.default_rng(0)
    group_c, delta = [], []
    for _ in range(n_boot):
        gc, rc = [], []
        for fold, (times, events, rg, rr) in folds.items():
            ei = np.flatnonzero(events)
            ci = np.flatnonzero(~events)
            take = np.concatenate([rng.choice(ei, len(ei), True),
                                   rng.choice(ci, len(ci), True)])
            try:
                gc.append(float(cindex(events[take], times[take], rg[take])))
                rc.append(float(cindex(events[take], times[take], rr[take])))
            except Exception:
                return None
        group_c.append(float(np.mean(gc)))
        delta.append(float(np.mean(gc) - np.mean(rc)))
    def ci(values):
        values = np.asarray(values, dtype=float)
        values = values[np.isfinite(values)]
        if not values.size:
            return None, None
        return tuple(float(v) for v in np.percentile(values, [2.5, 97.5]))
    return ci(group_c), ci(delta)


def load_single_maps():
    cox = {}
    frame = pd.read_csv(COX_SINGLES, encoding="utf-8-sig")
    for _, r in frame.iterrows():
        cox[(str(r.dataset), str(r.field))] = {
            "C": float(r.mean_c), "ci_low": float(r.ci_low),
            "ci_high": float(r.ci_high), "run_dir": str(r.run_dir),
        }
    nn = {}
    for tag in ("mlp", "snn"):
        frame = pd.read_csv(R3R4 / f"r3r4_summary_mlp_snn/handoff_all_{tag}_clinic_flatten.csv",
                            encoding="utf-8-sig")
        nn[tag] = {
            (str(r.dataset), str(r.field)): {
                "C": float(r.c_full), "ci_low": float(r.c_full_ci_low),
                "ci_high": float(r.c_full_ci_high), "run_dir": str(r.run_dir),
            } for _, r in frame.iterrows()
        }
    return cox, nn


def load_pair_maps():
    cox = {}
    frame = pd.read_csv(COX_PAIRS, encoding="utf-8-sig")
    for _, r in frame.iterrows():
        key = (str(r.dataset),) + tuple(sorted((str(r.field_a), str(r.field_b))))
        cox[key] = {"C": float(r.Delta_max + max(float(r.single_a_mean_c),
                                                   float(r.single_b_mean_c))),
                    "run_dir": str(r.run_dir)}
    nn = {}
    for tag in ("mlp", "snn"):
        frame = pd.read_csv(NN_PAIRS, encoding="utf-8-sig")
        frame = frame[frame.model.str.contains(tag)]
        nn[tag] = {}
        for _, r in frame.iterrows():
            key = (str(r.dataset),) + tuple(sorted((str(r.field_a), str(r.field_b))))
            nn[tag][key] = {"C": float(r.C_AB), "run_dir": str(r.run_dir)}
    return cox, nn


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', choices=['Cox','MLP','SNN'], default=None)
    args = parser.parse_args()
    groups = pd.read_csv(OUT / "unique_train_groups.csv")
    if args.model:
        groups = groups[groups.model == args.model].copy()
    jobs = pd.read_csv(OUT / "jobs/group_jobs.csv")
    job_map = {(str(r.model), str(r.group_id)): r for _, r in jobs.iterrows()}
    cox_single, nn_single = load_single_maps()
    cox_pair, nn_pair = load_pair_maps()
    effects, members, folds_out = [], [], []
    for _, group in groups.iterrows():
        model = str(group.model)
        model_name = {"Cox": "clinic_cox", "MLP": "mlp_clinic_flatten",
                      "SNN": "snn_clinic_flatten"}[model]
        job = job_map.get((model_name, str(group.group_id)))
        if job is None:
            continue
        run_dir = Path(str(job.output_dir))
        if not all((run_dir / f"split_{f}_results.pkl").is_file() for f in range(5)):
            effects.append({"dataset": group.dataset, "group_id": group.group_id,
                            "model": model, "size": int(group["size"]),
                            "fields": group.fields, "status": "blocked_missing_folds"})
            continue
        fold_c = []
        for fold in range(5):
            rows = fold_map(run_dir, fold)
            fold_c.append(float(cindex([r[1] for r in rows.values()],
                                       [r[0] for r in rows.values()],
                                       [r[2] for r in rows.values()])))
        group_c = float(np.mean(fold_c))
        fields = [str(f) for f in jload(group.fields)]
        # best member single
        singles = cox_single if model == "Cox" else nn_single["mlp" if model == "MLP" else "snn"]
        best_single = max(((singles[(group.dataset, f)]["C"], f) for f in fields),
                          key=lambda item: (item[0], item[1]))
        best_single_fields = sorted(f for f in fields
                                    if abs(singles[(group.dataset, f)]["C"] - best_single[0]) < 1e-12)
        single_ref = singles[(group.dataset, best_single_fields[0])]
        # best existing pair among members
        pairs = cox_pair if model == "Cox" else nn_pair["mlp" if model == "MLP" else "snn"]
        pair_candidates = []
        for i, a in enumerate(fields):
            for b in fields[i + 1:]:
                key = (group.dataset,) + tuple(sorted((a, b)))
                if key in pairs:
                    pair_candidates.append((pairs[key]["C"], a, b, pairs[key]["run_dir"]))
        if pair_candidates:
            best_pair = max(pair_candidates, key=lambda item: (item[0], item[1], item[2]))
            pair_ref = {"run_dir": best_pair[3], "C": best_pair[0]}
        else:
            best_pair = (float("nan"), "", "", "")
            pair_ref = None
        b_single = bootstrap_vs_ref(run_dir, Path(single_ref["run_dir"]))
        b_pair = bootstrap_vs_ref(run_dir, Path(pair_ref["run_dir"])) if pair_ref else None
        if b_single is None:
            effects.append({"dataset": group.dataset, "group_id": group.group_id,
                            "model": model, "size": int(group["size"]),
                            "fields": group.fields, "group_C": group_c,
                            "status": "blocked_bootstrap_alignment"})
            continue
        group_ci, delta_single_ci = b_single
        delta_pair_ci = b_pair[1] if b_pair else (None, None)
        effects.append({
            "dataset": group.dataset, "group_id": group.group_id, "model": model,
            "size": int(group["size"]), "fields": group.fields,
            "layers": group.layers, "group_C": group_c,
            "group_C_ci_low": group_ci[0], "group_C_ci_high": group_ci[1],
            "best_single_fields": json.dumps(best_single_fields, ensure_ascii=False),
            "best_single_C": best_single[0],
            "Delta_vs_best_single": group_c - best_single[0],
            "Delta_vs_best_single_ci_low": delta_single_ci[0],
            "Delta_vs_best_single_ci_high": delta_single_ci[1],
            "best_pair_fields": json.dumps([best_pair[1], best_pair[2]], ensure_ascii=False),
            "best_pair_C": best_pair[0],
            "Delta_vs_best_pair": group_c - best_pair[0] if pair_ref else np.nan,
            "Delta_vs_best_pair_ci_low": delta_pair_ci[0],
            "Delta_vs_best_pair_ci_high": delta_pair_ci[1],
            "status": "complete",
        })
        for f in fields:
            single = singles[(group.dataset, f)]
            members.append({"dataset": group.dataset, "group_id": group.group_id,
                            "model": model, "field": f, "single_C": single["C"],
                            "single_ci_low": single["ci_low"],
                            "single_ci_high": single["ci_high"]})
        for fold, value in enumerate(fold_c):
            folds_out.append({"dataset": group.dataset, "group_id": group.group_id,
                              "model": model, "fold": fold, "C": value})
    suffix = f"_{args.model}" if args.model else ""
    pd.DataFrame(effects).to_csv(OUT / f"group_effects{suffix}.csv", index=False,
                                 encoding="utf-8-sig")
    pd.DataFrame(members).to_csv(OUT / f"member_effects{suffix}.csv", index=False,
                                 encoding="utf-8-sig")
    pd.DataFrame(folds_out).to_csv(OUT / f"fold_cindex{suffix}.csv", index=False,
                                   encoding="utf-8-sig")
    print(json.dumps({
        "groups": len(effects),
        "complete": sum(1 for e in effects if e.get("status") == "complete"),
        "blocked": sum(1 for e in effects if e.get("status") != "complete"),
        "by_model": pd.DataFrame(effects).groupby("model").size().to_dict(),
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
