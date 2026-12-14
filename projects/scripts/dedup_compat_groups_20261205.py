#!/usr/bin/env python3
"""Plan/run the user-authorized deduplicated compatibility-group experiment."""
from __future__ import annotations
import argparse, itertools, json, re
from pathlib import Path
import networkx as nx
import numpy as np
import pandas as pd

ROOT = Path("/data/fangyuxuan/projects/medical_dl/trident_project/CONCH-main/projects")
R5 = ROOT / "results/r5_equivalent_overlap_review_20261205"
FORMAL = ROOT / "results/field_pool_snapshots_20261202_RSTATE/formal"
R3R4 = ROOT / "results/r3r4_20261203"
COX_PAIRS = ROOT / "results/cox_pair_structure_analysis_20261204/pair_structure_metrics.csv"
NN_PAIRS = ROOT / "results/mlp_snn_significant_pairs_20261204/pairs_all.csv"
COX_SINGLES = ROOT / "results/cox_converged_recompute_20261203/cox_full_summary/cox_full_all_ready.csv"
OUT = ROOT / "results/deduplicated_compatibility_groups_20261205"
MODELS = {"Cox": "clinic_cox", "MLP": "mlp_clinic_flatten", "SNN": "snn_clinic_flatten"}
STRICT_CI = 0.005


def jload(text):
    try: return json.loads(text)
    except Exception: return []


def build_sprime():
    groups = pd.read_csv(R5 / "groups.csv")
    members = pd.read_csv(R5 / "group_members.csv")
    independent = pd.read_csv(R5 / "independent_fields_after_ruling.csv")
    isolated = pd.read_csv(R5 / "isolated_fields.csv")
    zh = {r.field_en: r.field_zh for _, r in members.iterrows()}
    zh.update({r.field_en: r.field_zh for _, r in independent.iterrows()})
    all_fields = {}
    for dsdir in FORMAL.iterdir():
        if dsdir.is_dir():
            all_fields[dsdir.name] = list(json.loads(
                (dsdir / "snapshot.json").read_text())["fields"])
    decisions, keep_rows, drop_rows = [], [], []
    for model, ccol in (("Cox", "C_Cox"), ("MLP", "C_MLP"), ("SNN", "C_SNN")):
        keep = set()
        for _, group in groups.iterrows():
            dataset, gid = group["dataset"], group["group_id"]
            fields = jload(group["fields"])
            sub = members[(members.dataset == dataset)
                          & (members.group_id == gid)
                          & members.field_en.isin(fields)]
            values = [(float(r[ccol]), r.field_en) for _, r in sub.iterrows()
                      if pd.notna(r[ccol])]
            if not values:
                raise ValueError(f"no {model} C for {gid}")
            best = max(v for v, _ in values)
            tied = sorted(f for v, f in values if abs(v - best) < 1e-12)
            chosen = tied[0]
            keep.add((dataset, chosen))
            dropped = sorted(f for f in fields if f != chosen)
            decisions.append({
                "model": model, "dataset": dataset, "group_id": gid,
                "kept_field": chosen, "kept_field_zh": zh.get(chosen, chosen),
                "kept_C": best, "cmax_ties": json.dumps(tied, ensure_ascii=False),
                "dropped_fields": json.dumps(dropped, ensure_ascii=False),
            })
        group_fields = set()
        for _, group in groups.iterrows():
            group_fields.update((group["dataset"], f) for f in jload(group["fields"]))
        for dataset, fields in all_fields.items():
            for field in fields:
                if (dataset, field) not in group_fields:
                    keep.add((dataset, field))
        for dataset, fields in all_fields.items():
            for field in fields:
                row = {"model": model, "dataset": dataset, "field": field,
                       "field_zh": zh.get(field, field)}
                if (dataset, field) in keep:
                    keep_rows.append(row)
                else:
                    drop_rows.append(row)
        n_keep = sum(1 for r in keep_rows if r["model"] == model)
        n_drop = sum(1 for r in drop_rows if r["model"] == model)
        print(model, "keep", n_keep, "drop", n_drop, "total", n_keep + n_drop)
    (OUT / "sprime").mkdir(parents=True, exist_ok=True)
    pd.DataFrame(decisions).to_csv(OUT / "sprime/sprime_decisions.csv", index=False,
                                   encoding="utf-8-sig")
    pd.DataFrame(keep_rows).to_csv(OUT / "sprime/keep_all_models.csv", index=False,
                                   encoding="utf-8-sig")
    pd.DataFrame(drop_rows).to_csv(OUT / "sprime/drop_all_models.csv", index=False,
                                   encoding="utf-8-sig")
    return pd.DataFrame(decisions), pd.DataFrame(keep_rows)


def model_single_pool(model):
    if model == "Cox":
        frame = pd.read_csv(COX_SINGLES, encoding="utf-8-sig")
        frame = frame[frame["legal_dp"].astype(str).str.lower().isin(["true", "1"])]
        return {(str(r["dataset"]), str(r["field"])): float(r["ci_low"])
                for _, r in frame.iterrows() if float(r["ci_low"]) > 0.505}
    tag = "mlp" if model == "MLP" else "snn"
    frame = pd.read_csv(R3R4 / f"r3r4_summary_mlp_snn/handoff_all_{tag}_clinic_flatten.csv",
                        encoding="utf-8-sig")
    frame = frame[frame["legal_dp"].astype(str).str.lower().isin(["true", "1"])]
    return {(str(r["dataset"]), str(r["field"])): float(r["c_full_ci_low"])
            for _, r in frame.iterrows() if float(r["c_full_ci_low"]) > 0.505}


def pair_map(model):
    if model == "Cox":
        frame = pd.read_csv(COX_PAIRS, encoding="utf-8-sig")
    else:
        frame = pd.read_csv(NN_PAIRS, encoding="utf-8-sig")
        frame = frame[frame["model"].str.contains("mlp" if model == "MLP" else "snn")]
    result = {}
    for _, r in frame.iterrows():
        key = (str(r["dataset"]),) + tuple(sorted((str(r["field_a"]), str(r["field_b"]))))
        result[key] = r
    return result


def build_graph(nodes, pairs, mode):
    graph = nx.Graph()
    graph.add_nodes_from(nodes)
    for dataset, fields in nodes.items():
        for a, b in itertools.combinations(sorted(fields), 2):
            row = pairs.get((dataset, a, b))
            if row is None:
                continue
            delta = float(row["Delta_max"])
            ci_low = float(row["Delta_max_ci_low"])
            ok = ci_low > STRICT_CI if mode == "strict" else delta >= 0
            if ok:
                graph.add_edge((dataset, a), (dataset, b))
    return graph


def plan():
    OUT.mkdir(parents=True, exist_ok=True)
    decisions, keep = build_sprime()
    nodes_by_model = {}
    layer_rows = []
    unique_sets = {}
    for model in MODELS:
        pool = model_single_pool(model)
        keep_model = {(r.dataset, r.field) for _, r in keep[keep.model == model].iterrows()}
        nodes = {}
        for dataset, field in sorted(keep_model & set(pool)):
            nodes.setdefault(dataset, set()).add(field)
        nodes = {k: sorted(v) for k, v in nodes.items()}
        nodes_by_model[model] = nodes
        pd.DataFrame([{"dataset": ds, "field": f, "single_ci_low": pool[(ds, f)]}
                      for ds in nodes for f in nodes[ds]]).to_csv(
            OUT / f"nodes_{model}.csv", index=False, encoding="utf-8-sig")
        pairs = pair_map(model)
        for layer in ("strict", "lenient"):
            graph = build_graph(nodes, pairs, layer)
            cliques = sorted({tuple(sorted(c)) for c in nx.find_cliques(graph)
                              if len(c) >= 2})
            for members in cliques:
                ds = members[0][0]
                fields = tuple(f for _, f in members)
                layer_rows.append({
                    "model": model, "layer": layer, "dataset": ds,
                    "size": len(fields),
                    "fields": json.dumps(list(fields), ensure_ascii=False),
                })
                if len(fields) >= 3:
                    unique_sets.setdefault((model, ds, fields), set()).add(layer)
        print(model, "nodes", sum(len(v) for v in nodes.values()),
              "strict", sum(1 for r in layer_rows if r["model"] == model and r["layer"] == "strict"),
              "lenient", sum(1 for r in layer_rows if r["model"] == model and r["layer"] == "lenient"))
    layers = pd.DataFrame(layer_rows)
    layers.to_csv(OUT / "maximal_groups_by_layer.csv", index=False, encoding="utf-8-sig")
    group_rows = []
    for idx, ((model, ds, fields), layerset) in enumerate(sorted(unique_sets.items()), 1):
        group_rows.append({
            "group_id": f"{model}_{ds}_DG{idx:03d}",
            "model": model, "dataset": ds, "size": len(fields),
            "fields": json.dumps(list(fields), ensure_ascii=False),
            "layers": json.dumps(sorted(layerset), ensure_ascii=False),
        })
    groups = pd.DataFrame(group_rows)
    groups.to_csv(OUT / "unique_train_groups.csv", index=False, encoding="utf-8-sig")
    summary = {
        "nodes": {m: sum(len(v) for v in nodes_by_model[m].values()) for m in MODELS},
        "layer_groups": {f"{model}/{layer}": int(count)
                         for (model, layer), count in layers.groupby(["model", "layer"]).size().items()},
        "unique_train_groups": len(groups),
        "by_model": groups.groupby("model").size().to_dict() if len(groups) else {},
        "sprime_keep": {str(k): int(v) for k, v in keep.groupby("model").size().items()},
        "sprime_drop": {str(k): int(441 - v) for k, v in keep.groupby("model").size().items()},
        "training": False,
    }
    (OUT / "plan_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    plan()
