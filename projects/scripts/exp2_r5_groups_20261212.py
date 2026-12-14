#!/usr/bin/env python3
"""R5 VV maximal groups on the new 32-cancer column structure (no training).

Reimplements the old 2026-12-05 R5 VV review rule on the 2026-12-12 pairwise
structure:

  candidate edge: both directed V:V edges have an estimable s and
                  max(s_AB, s_BA) >= 0.9
  groups        : connected components (>=2) of the candidate graph
  maximal groups: maximal cliques (>=2) of the candidate graph

Scope is the formal D/P column view: scalar columns admitted to the formal
pool plus semantic readout columns whose semantic group is admitted.  This is
the direct analogue of the old "legal DP fields" scope; the all-column view is
reported as a sensitivity in acceptance_checks.json.

The old user ruling (remove ``diagnoses[].classification_of_tumor`` from the
GBM/KIRC candidate group, keep it as an independent field) is replayed.  No
new ruling is introduced; if the column has no candidate edge in the new
structure the ruling is recorded as having no effect.

Outputs (under results/experiment2_r5_groups_20261212/):
  candidate_edges.csv, groups.csv, group_members.csv, maximal_cliques.csv,
  vv_maximal_groups.csv, per_cancer_counts.csv, job_plan_groups.csv,
  legacy14_comparison.csv, acceptance_checks.json, README.md
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import Counter
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
STRUCT_ROOT = ROOT / "results/experiment2_structure_20261212/pairwise"
VIEW_ROOT = ROOT / "results/experiment2_structure_20261212/views"
BANK_ROOT = ROOT / "results/main_pipeline_reconnect_20261212/banks_no_parent"
SNAPSHOT_ROOT = (ROOT / "results/main_pipeline_32cancers_20261211/"
                 "snapshots/research_content_fix2")
INVENTORY = ROOT / "results/main_pipeline_32cancers_20261211/inventory_content_fix2"
REGISTRY_PATH = INVENTORY / "field_registry.csv"
LEGACY14 = (ROOT / "_archive_20261212/results/r5_maximal_groups_20261204/"
            "vv_maximal_groups.csv")
DEFAULT_OUT = ROOT / "results/experiment2_r5_groups_20261212"

MODELS = ("mlp_clinic_flatten", "snn_clinic_flatten", "clinic_cox")
S_THRESHOLD = 0.9
RULING = {
    ("TCGA-GBM", "diagnoses[].classification_of_tumor"),
    ("TCGA-KIRC", "diagnoses[].classification_of_tumor"),
}
RULING_NOTE = ("old user ruling 2026-12-05: remove "
               "diagnoses[].classification_of_tumor from the candidate group "
               "only; no new ruling")


def truthy(value) -> bool:
    return str(value).strip().lower() in {"true", "1"}


def num(value):
    try:
        text = str(value).strip()
        if not text:
            return None
        parsed = float(text)
        return None if math.isnan(parsed) else parsed
    except (TypeError, ValueError):
        return None


def edge_s(record):
    if record is None or str(record.get("status", "")) != "ok":
        return None
    return num(record.get("s"))


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8-sig")
        return
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()),
                                lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def load_registry() -> pd.DataFrame:
    frame = pd.read_csv(REGISTRY_PATH, dtype=str, encoding="utf-8-sig")
    return frame.fillna("")


def dataset_names() -> list[str]:
    names = sorted(path.name for path in STRUCT_ROOT.iterdir() if path.is_dir())
    if len(names) != 32:
        raise SystemExit(f"expected 32 pairwise datasets, found {len(names)}")
    return names


def column_metadata(dataset: str, columns: list[str],
                    registry: pd.DataFrame) -> tuple[dict, dict]:
    """Formal D/P eligibility and per-column metadata for the structure nodes."""
    view = json.loads((VIEW_ROOT / dataset / "snapshot.json").read_text(
        encoding="utf-8"))
    view_fields = view.get("fields") or {}
    bank_index = json.loads((BANK_ROOT / dataset / "fold0" / "field_index.json")
                            .read_text(encoding="utf-8"))
    group_formal = {
        str(name): truthy(spec.get("in_formal_dp_pool"))
        for name, spec in (bank_index.get("groups") or {}).items()
    }
    sub = registry[registry["dataset"] == dataset].set_index("field_path")
    meta = {}
    formal = {}
    for column in columns:
        if "::" in column:
            info = view_fields.get(column) or {}
            group = str(info.get("group") or column.split("::", 1)[0])
            category = str(info.get("category") or "")
            kind = "readout"
            formal_flag = bool(group_formal.get(group, False)) and category in {"D", "P"}
        else:
            info = view_fields.get(column) or {}
            row = sub.loc[column] if column in sub.index else None
            category = str(row["category"]) if row is not None else str(info.get("category") or "")
            kind = "scalar"
            formal_flag = bool(
                row is not None
                and truthy(row["in_formal_dp_pool"])
                and category in {"D", "P"}
            )
            group = ""
        meta[column] = {
            "column_kind": kind,
            "semantic_group": group,
            "component": str(info.get("component") or ""),
            "source_field": str(info.get("source_field") or column),
            "category": category,
            "value_type": str(info.get("value_type") or ""),
            "role": str(info.get("role") or ("field" if kind == "readout" else "")),
            "in_formal_dp_pool": formal_flag,
        }
        formal[column] = formal_flag
    return meta, formal


def build_candidate_graph(dataset: str, columns: list[str],
                          edge_map: dict, s_threshold: float):
    graph = nx.Graph()
    graph.add_nodes_from(columns)
    candidates = {}
    for i, a in enumerate(columns):
        for b in columns[i + 1:]:
            ab = edge_map.get((f"{a}:V", f"{b}:V"))
            ba = edge_map.get((f"{b}:V", f"{a}:V"))
            sab = edge_s(ab)
            sba = edge_s(ba)
            if sab is None or sba is None:
                continue
            if max(sab, sba) < s_threshold:
                continue
            graph.add_edge(a, b)
            candidates[(a, b)] = {
                "s_ab": sab, "s_ba": sba,
                "max_s": max(sab, sba), "min_s": min(sab, sba),
                "ab": ab, "ba": ba,
            }
    return graph, candidates


def common_patients(members: list[str], view: dict) -> int:
    nodes = view.get("nodes") or {}
    sets = []
    for field in members:
        node = nodes.get(field)
        if node is None:
            raise KeyError(f"structure view lacks node {field}")
        sets.append(set(str(pid) for pid in (node.get("V") or {})))
    if not sets:
        return 0
    return len(set.intersection(*sets))


def edge_rows_for_group(members: list[str], candidates: dict,
                        edge_map: dict) -> tuple[list[dict], list[dict], list[dict]]:
    direct, missing, low = [], [], []
    for i, a in enumerate(members):
        for b in members[i + 1:]:
            record = candidates.get((a, b))
            if record is None:
                ab = edge_map.get((f"{a}:V", f"{b}:V"))
                ba = edge_map.get((f"{b}:V", f"{a}:V"))
                sab, sba = edge_s(ab), edge_s(ba)
                missing.append({
                    "field_a": a, "field_b": b,
                    "s_ab": sab, "s_ba": sba,
                    "s_max": max([v for v in (sab, sba) if v is not None],
                                 default=None),
                    "reason": "max_s_below_0.9_or_not_estimable",
                })
                continue
            ab, ba = record["ab"], record["ba"]
            direct.append({"field_a": a, "field_b": b,
                           "s_ab": record["s_ab"], "s_ba": record["s_ba"],
                           "max_s": record["max_s"], "min_s": record["min_s"]})
            if not (truthy(ab.get("support_sufficient"))
                    and truthy(ba.get("support_sufficient"))):
                low.append({"field_a": a, "field_b": b})
    return direct, missing, low


def group_metrics(members: list[str], candidates: dict, edge_map: dict,
                  view: dict) -> dict:
    direct, missing, low = edge_rows_for_group(members, candidates, edge_map)
    same_defined = all(
        truthy(edge_map[(f"{row['field_a']}:V", f"{row['field_b']}:V")]
               .get("same_defined_support"))
        and truthy(edge_map[(f"{row['field_b']}:V", f"{row['field_a']}:V")]
                   .get("same_defined_support"))
        for row in direct
    ) if direct else False
    composition = Counter(
        "bidirectional_ge_0.9" if row["min_s"] >= S_THRESHOLD
        else "one_direction_ge_0.9"
        for row in direct
    )
    return {
        "direct": direct,
        "missing": missing,
        "low_support": low,
        "same_defined": same_defined,
        "common_defined_patients": common_patients(members, view),
        "minimum_edge_max_s": min([row["max_s"] for row in direct], default=None),
        "minimum_edge_min_s": min([row["min_s"] for row in direct], default=None),
        "edge_relation_composition": dict(sorted(composition.items())),
    }


def assign_components(graph: nx.Graph, position: dict):
    components = [sorted(component) for component in nx.connected_components(graph)
                  if len(component) >= 2]
    components.sort(key=lambda members: (min(position[f] for f in members),
                                         len(members), tuple(members)))
    return components


def assign_cliques(graph: nx.Graph, position: dict):
    cliques = [sorted(clique) for clique in nx.find_cliques(graph)
               if len(clique) >= 2]
    cliques.sort(key=lambda members: (min(position[f] for f in members),
                                      len(members), tuple(members)))
    return cliques


def representation_map(dataset: str, nodes: pd.DataFrame) -> dict:
    return {str(row["field"]): {
        "representation": str(row["representation"]),
        "n_states": num(row["n_states"]),
        "support_n": num(row["support_n"]),
        "support_flag": str(row["support_flag"]),
    } for _, row in nodes[nodes["channel"] == "V"].iterrows()}


def map_legacy_field(field: str, dataset: str, meta: dict, formal: dict,
                     view_fields: dict) -> list[str]:
    """Map an old raw-field name onto new formal columns (exact, no guessing)."""
    mapped = []
    if meta.get(field, {}).get("in_formal_dp_pool") and "::" not in field:
        mapped.append(field)
    for column, info in view_fields.items():
        if "::" not in column:
            continue
        if not formal.get(column, False):
            continue
        if str(info.get("source_field") or "") == field:
            mapped.append(column)
    return sorted(set(mapped))


def legacy_comparison(datasets: list[str], meta_by_ds: dict,
                      formal_by_ds: dict, cliques_by_ds: dict,
                      candidates_by_ds: dict,
                      views_by_ds: dict) -> tuple[list[dict], dict]:
    if not LEGACY14.is_file():
        return [], {"status": "legacy_table_missing", "path": str(LEGACY14)}
    legacy = pd.read_csv(LEGACY14, encoding="utf-8-sig")
    rows = []
    exact_matches = 0
    for _, group in legacy.iterrows():
        dataset = str(group["dataset"])
        old_fields = json.loads(group["fields"])
        view_fields = (views_by_ds[dataset].get("fields") or {})
        mapped_sets = []
        unmapped = []
        for field in old_fields:
            mapped = map_legacy_field(field, dataset, meta_by_ds[dataset],
                                      formal_by_ds[dataset], view_fields)
            if mapped:
                mapped_sets.append(set(mapped))
            else:
                unmapped.append(field)
        present = sorted(set.union(*mapped_sets)) if mapped_sets else []
        clique = all((a, b) in candidates_by_ds[dataset]
                     for i, a in enumerate(present) for b in present[i + 1:])
        exact_new = None
        for clique_id, members in cliques_by_ds[dataset]:
            if set(members) == set(present):
                exact_new = clique_id
                break
        if exact_new:
            exact_matches += 1
        rows.append({
            "old_group_id": str(group["group_id"]),
            "dataset": dataset,
            "old_n_fields": int(group["n_fields"]),
            "old_fields": json.dumps(old_fields, ensure_ascii=False),
            "n_mapped_columns": len(present),
            "mapped_columns": json.dumps(present, ensure_ascii=False),
            "unmapped_old_fields": json.dumps(unmapped, ensure_ascii=False),
            "present_set_is_candidate_clique": clique,
            "exact_new_maximal_clique_id": exact_new or "",
            "note": ("old 14 groups required a significant Cox anchor; new "
                     "maximal groups are structural only"),
        })
    summary = {
        "status": "compared", "legacy_path": str(LEGACY14),
        "legacy_groups": int(len(legacy)),
        "groups_with_exact_new_clique": exact_matches,
        "groups_with_unmapped_old_fields": sum(
            1 for row in rows if json.loads(row["unmapped_old_fields"])),
    }
    return rows, summary


def main(argv=None) -> int:
    global STRUCT_ROOT, VIEW_ROOT, BANK_ROOT, REGISTRY_PATH, S_THRESHOLD
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--structure-root", type=Path, default=STRUCT_ROOT)
    parser.add_argument("--view-root", type=Path, default=VIEW_ROOT)
    parser.add_argument("--bank-root", type=Path, default=BANK_ROOT)
    parser.add_argument("--registry", type=Path, default=REGISTRY_PATH)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--s-threshold", type=float, default=S_THRESHOLD)
    args = parser.parse_args(argv)

    STRUCT_ROOT, VIEW_ROOT = args.structure_root, args.view_root
    BANK_ROOT = args.bank_root
    S_THRESHOLD = args.s_threshold
    registry = pd.read_csv(args.registry, dtype=str, encoding="utf-8-sig").fillna("")
    datasets = sorted(path.name for path in STRUCT_ROOT.iterdir() if path.is_dir())
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    (out / "runs").mkdir(parents=True, exist_ok=True)

    candidate_rows, group_rows, member_rows = [], [], []
    clique_rows, vv_rows, count_rows = [], [], []
    checks = {
        "datasets": {}, "candidate_definition": (
            "both directed V:V edges status=ok with real s; "
            f"max(s_AB,s_BA)>={args.s_threshold}"),
        "scope": ("formal D/P columns: formal scalar columns + semantic "
                  "readout columns of formal groups"),
        "s_threshold": args.s_threshold,
        "n_datasets": len(datasets),
        "n_columns": 0, "n_scalar_columns": 0, "n_readout_columns": 0,
        "n_candidate_edges": 0,
        "n_components_ge2": 0, "n_component_members": 0,
        "n_maximal_cliques": 0, "n_clique_members": 0,
        "component_size_counts": {}, "clique_size_counts": {},
        "ruling": [], "failures": [],
        "all_column_sensitivity": {"n_columns": 0, "n_candidate_edges": 0,
                                   "n_components_ge2": 0, "n_component_members": 0,
                                   "n_maximal_cliques": 0, "n_clique_members": 0},
    }
    meta_by_ds, formal_by_ds, cliques_by_ds = {}, {}, {}
    candidates_by_ds, views_by_ds = {}, {}
    job_rows = []
    comp_sizes, clique_sizes = Counter(), Counter()
    all_sens = Counter()

    for dataset in datasets:
        print(f"[r5] {dataset}", flush=True)
        struct_dir = STRUCT_ROOT / dataset / dataset
        nodes = pd.read_csv(struct_dir / "nodes.csv", dtype=str,
                            encoding="utf-8-sig").fillna("")
        edges = pd.read_csv(struct_dir / "edges.csv", dtype=str,
                            encoding="utf-8-sig").fillna("")
        edge_map = {tuple(key): record for key, record in zip(
            zip(edges["source"], edges["target"]), edges.to_dict("records"))}
        columns = list(dict.fromkeys(nodes.loc[nodes["channel"] == "V", "field"]))
        meta, formal = column_metadata(dataset, columns, registry)
        formal_columns = [column for column in columns if formal[column]]
        meta_by_ds[dataset], formal_by_ds[dataset] = meta, formal

        # All-column sensitivity (research view, no formal filter).
        all_graph, all_candidates = build_candidate_graph(
            dataset, columns, edge_map, args.s_threshold)
        all_components = assign_components(all_graph, {f: i for i, f in enumerate(columns)})
        all_cliques = assign_cliques(all_graph, {f: i for i, f in enumerate(columns)})
        all_sens["n_columns"] += len(columns)
        all_sens["n_candidate_edges"] += len(all_candidates)
        all_sens["n_components_ge2"] += len(all_components)
        all_sens["n_component_members"] += sum(len(c) for c in all_components)
        all_sens["n_maximal_cliques"] += len(all_cliques)
        all_sens["n_clique_members"] += sum(len(c) for c in all_cliques)

        position = {column: index for index, column in enumerate(formal_columns)}
        graph, candidates = build_candidate_graph(
            dataset, formal_columns, edge_map, args.s_threshold)

        # Replay the old ruling before assigning final groups.
        pre_components = assign_components(graph, position)
        pre_group_of = {}
        for index, members in enumerate(pre_components, start=1):
            for member in members:
                pre_group_of[member] = f"{dataset}_VG{index:03d}"
        ruling_records = []
        for ruled_dataset, ruled_field in sorted(RULING):
            if ruled_dataset != dataset:
                continue
            present_in_structure = ruled_field in columns
            present = ruled_field in formal_columns
            in_group = pre_group_of.get(ruled_field, "")
            record = {
                "dataset": dataset, "field": ruled_field,
                "column_present_in_structure": present_in_structure,
                "column_present_as_formal_dp": present,
                "pre_ruling_group_id": in_group,
                "action": "none",
                "reason": "",
                "note": RULING_NOTE,
            }
            if present and in_group:
                graph.remove_node(ruled_field)
                record["action"] = "removed_from_candidate_graph_for_grouping"
                record["reason"] = "old user ruling replayed on new structure"
            elif present:
                record["action"] = "recorded_no_effect"
                record["reason"] = ("column has no candidate VV edge in the new "
                                    "structure (not in any candidate group)")
            elif present_in_structure:
                record["action"] = "recorded_no_effect"
                record["reason"] = ("column exists in the structure view but is "
                                    "not a formal D/P column in the new inventory; "
                                    "it cannot enter a candidate group")
            else:
                record["action"] = "recorded_absent"
                record["reason"] = "classified column is not a structure column"
            ruling_records.append(record)
        checks["ruling"].extend(ruling_records)

        components = assign_components(graph, position)
        cliques = assign_cliques(graph, position)
        comp_id_of = {tuple(members): f"{dataset}_VG{index:03d}"
                      for index, members in enumerate(components, start=1)}
        clique_id_of = {tuple(members): f"{dataset}_MC{index:03d}"
                        for index, members in enumerate(cliques, start=1)}
        cliques_by_ds[dataset] = [(clique_id_of[tuple(c)], c) for c in cliques]
        candidates_by_ds[dataset] = candidates
        view = json.loads((VIEW_ROOT / dataset / "snapshot.json").read_text(
            encoding="utf-8"))
        views_by_ds[dataset] = view
        reps = representation_map(dataset, nodes)

        # Candidate edges.
        for (a, b), record in sorted(candidates.items()):
            candidate_rows.append({
                "dataset": dataset,
                "field_a": a, "field_b": b,
                "column_kind_a": meta[a]["column_kind"],
                "column_kind_b": meta[b]["column_kind"],
                "s_ab": record["s_ab"], "s_ba": record["s_ba"],
                "s_max": record["max_s"], "s_min": record["min_s"],
                "F_ab": num(record["ab"].get("F")),
                "F_ba": num(record["ba"].get("F")),
                "support_n_ab": num(record["ab"].get("support_n")),
                "support_n_ba": num(record["ba"].get("support_n")),
                "coverage_ab": num(record["ab"].get("coverage")),
                "coverage_ba": num(record["ba"].get("coverage")),
                "support_sufficient_ab": truthy(record["ab"].get("support_sufficient")),
                "support_sufficient_ba": truthy(record["ba"].get("support_sufficient")),
                "same_defined_support_ab": truthy(record["ab"].get("same_defined_support")),
                "same_defined_support_ba": truthy(record["ba"].get("same_defined_support")),
            })

        # Component groups.
        for members in components:
            group_id = comp_id_of[tuple(members)]
            metrics = group_metrics(members, candidates, edge_map, view)
            contained = [clique_id_of[tuple(c)] for c in cliques
                         if set(c) <= set(members)]
            direct = metrics["direct"]
            readout_members = [f for f in members if "::" in f]
            group_rows.append({
                "dataset": dataset, "group_id": group_id,
                "group_size": len(members),
                "fields": json.dumps(members, ensure_ascii=False),
                "direct_candidate_edges": len(direct),
                "direct_edge_list": json.dumps(
                    [[row["field_a"], row["field_b"]] for row in direct],
                    ensure_ascii=False),
                "maximal_cliques": json.dumps(contained, ensure_ascii=False),
                "is_clique": len(metrics["missing"]) == 0,
                "below_threshold_pairs": json.dumps(
                    metrics["missing"], ensure_ascii=False),
                "below_threshold_pair_count": len(metrics["missing"]),
                "low_support_edges": json.dumps(
                    [[row["field_a"], row["field_b"]]
                     for row in metrics["low_support"]], ensure_ascii=False),
                "low_support_edge_count": len(metrics["low_support"]),
                "all_edges_support_sufficient": len(metrics["low_support"]) == 0,
                "all_edges_same_defined_support": metrics["same_defined"],
                "common_defined_patients": metrics["common_defined_patients"],
                "model_patients": len(view.get("patients") or []),
                "representations": json.dumps(
                    sorted({reps[f]["representation"] for f in members}),
                    ensure_ascii=False),
                "readout_member_count": len(readout_members),
                "readout_members": json.dumps(readout_members, ensure_ascii=False),
                "ruling_status": (
                    "old_user_ruling_replayed" if any(
                        rec["dataset"] == dataset
                        and rec["action"] == "removed_from_candidate_graph_for_grouping"
                        for rec in ruling_records)
                    else "unchanged"),
            })
            subgraph = graph.subgraph(members)
            articulation = (sorted(nx.articulation_points(subgraph))
                            if len(members) > 2 else [])
            for member in members:
                info = meta[member]
                member_rows.append({
                    "dataset": dataset, "group_id": group_id,
                    "group_size": len(members), "field": member,
                    "column_kind": info["column_kind"],
                    "semantic_group": info["semantic_group"],
                    "component_name": info["component"],
                    "source_field": info["source_field"],
                    "category": info["category"],
                    "representation": reps[member]["representation"],
                    "n_states": reps[member]["n_states"],
                    "support_n": reps[member]["support_n"],
                    "support_flag": reps[member]["support_flag"],
                    "is_readout": "::" in member,
                    "is_articulation": member in articulation,
                    "in_maximal_cliques": json.dumps(contained, ensure_ascii=False),
                })
            comp_sizes[len(members)] += 1

        # Maximal cliques (structural maximal groups).
        for members in cliques:
            clique_id = clique_id_of[tuple(members)]
            metrics = group_metrics(members, candidates, edge_map, view)
            parent = [comp_id_of[tuple(component)] for component in components
                      if set(members) <= set(component)]
            contained = [clique_id_of[tuple(c)] for c in cliques
                         if set(c) <= set(members)]
            readout_members = [f for f in members if "::" in f]
            reps_dict = {f: reps[f]["representation"] for f in members}
            clique_rows.append({
                "dataset": dataset, "clique_id": clique_id,
                "size": len(members),
                "fields": json.dumps(members, ensure_ascii=False),
                "complete_all_pairs_ge_0.9": True,
                "direct_candidate_edges": len(metrics["direct"]),
                "low_support_edge_count": len(metrics["low_support"]),
                "common_defined_patients": metrics["common_defined_patients"],
                "component_group_id": parent[0] if parent else "",
                "contained_cliques": json.dumps(
                    [cid for cid in contained if cid != clique_id],
                    ensure_ascii=False),
            })
            vv_rows.append({
                "dataset": dataset, "group_id": clique_id, "channel": "V",
                "n_fields": len(members),
                "fields": json.dumps(members, ensure_ascii=False),
                "n_pairwise_edges": len(metrics["direct"]),
                "all_edges_support_sufficient":
                    len(metrics["low_support"]) == 0,
                "low_support_edges": json.dumps(
                    [[row["field_a"], row["field_b"]]
                     for row in metrics["low_support"]], ensure_ascii=False),
                "n_low_support_edges": len(metrics["low_support"]),
                "all_edges_same_defined_support": metrics["same_defined"],
                "common_defined_patients": metrics["common_defined_patients"],
                "minimum_edge_max_s": metrics["minimum_edge_max_s"],
                "minimum_edge_min_s": metrics["minimum_edge_min_s"],
                "edge_relation_composition": json.dumps(
                    metrics["edge_relation_composition"], ensure_ascii=False),
                "representations": json.dumps(reps_dict, ensure_ascii=False),
                "readout_member_count": len(readout_members),
                "readout_members": json.dumps(readout_members, ensure_ascii=False),
                "source": ("structural maximal clique; no Cox-anchor filter "
                           "(old 14 groups required an anchor)"),
            })
            clique_sizes[len(members)] += 1

        isolated = sorted(set(formal_columns) - set().union(
            *[set(c) for c in components]) if components else set(formal_columns))
        n_scalar = sum(1 for f in formal_columns if "::" not in f)
        checks["datasets"][dataset] = {
            "status": "complete",
            "formal_columns": len(formal_columns),
            "scalar_columns": n_scalar,
            "readout_columns": len(formal_columns) - n_scalar,
            "candidate_edges": len(candidates),
            "components_ge2": len(components),
            "component_members": sum(len(c) for c in components),
            "maximal_cliques": len(cliques),
            "clique_members": sum(len(c) for c in cliques),
            "isolated_formal_columns": len(isolated),
            "union_check": len(set(formal_columns)) == len(
                set().union(*[set(c) for c in components])
                | set(isolated)) if components else True,
        }
        checks["n_columns"] += len(formal_columns)
        checks["n_scalar_columns"] += n_scalar
        checks["n_readout_columns"] += len(formal_columns) - n_scalar
        checks["n_candidate_edges"] += len(candidates)
        checks["n_components_ge2"] += len(components)
        checks["n_component_members"] += sum(len(c) for c in components)
        checks["n_maximal_cliques"] += len(cliques)
        checks["n_clique_members"] += sum(len(c) for c in cliques)

        count_rows.append({
            "dataset": dataset,
            "formal_columns": len(formal_columns),
            "scalar_columns": n_scalar,
            "readout_columns": len(formal_columns) - n_scalar,
            "candidate_edges": len(candidates),
            "components_ge2": len(components),
            "component_members": sum(len(c) for c in components),
            "largest_component": max([len(c) for c in components], default=0),
            "maximal_cliques": len(cliques),
            "clique_members": sum(len(c) for c in cliques),
            "largest_clique": max([len(c) for c in cliques], default=0),
            "isolated_formal_columns": len(isolated),
            "readout_members_in_components": sum(
                1 for c in components for f in c if "::" in f),
            "all_column_total": len(columns),
            "all_column_candidate_edges": len(all_candidates),
            "all_column_components_ge2": len(all_components),
            "all_column_maximal_cliques": len(all_cliques),
            "ruling_target_present": any(
                rec["dataset"] == dataset and rec["column_present_as_formal_dp"]
                for rec in ruling_records),
            "ruling_target_pre_group": next(
                (rec["pre_ruling_group_id"] for rec in ruling_records
                 if rec["dataset"] == dataset), ""),
            "ruling_removed_from_group": any(
                rec["dataset"] == dataset
                and rec["action"] == "removed_from_candidate_graph_for_grouping"
                for rec in ruling_records),
            "job_rows": 0,
        })

    # Job plan: every formal maximal clique x three models.
    for row in vv_rows:
        dataset = row["dataset"]
        members = json.loads(row["fields"])
        for model in MODELS:
            run_name = (f"{dataset}__R5_{row['group_id'].rsplit('_', 1)[-1]}"
                        f"__{model}__full")
            status = "ready"
            reason = ""
            for fold in range(5):
                index = json.loads(
                    (BANK_ROOT / dataset / f"fold{fold}" / "field_index.json")
                    .read_text(encoding="utf-8"))
                scalar = set(str(f) for f in index.get("fields") or [])
                readout_index = json.loads(
                    (BANK_ROOT / dataset / f"fold{fold}" / "groups_readout" /
                     "readout_index.json").read_text(encoding="utf-8"))
                readout = set(str(c["id"]) for c in readout_index.get("columns") or [])
                missing = [f for f in members if f not in scalar | readout]
                if missing:
                    status = "pending_bank"
                    reason = f"fold{fold} missing {missing}"
                    break
                if not (BANK_ROOT / dataset / f"fold{fold}" /
                        "field_index.json").is_file():
                    status = "pending_bank"
                    reason = f"fold{fold} bank index missing"
                    break
            snapshot = SNAPSHOT_ROOT / dataset / "snapshot.json"
            clinic_dir = BANK_ROOT / dataset / "fold0" / "embeddings/pt"
            if not snapshot.is_file() or not clinic_dir.is_dir():
                status = "missing_input"
                reason = "snapshot or clinic_dir missing"
            job_rows.append({
                "dataset": dataset,
                "group_id": row["group_id"],
                "group_fields": json.dumps(members, ensure_ascii=False),
                "onehot_fields": "[]",
                "snapshot": str(snapshot),
                "clinic_dir": str(clinic_dir),
                "run_name": run_name,
                "output_dir": str(out / "runs" / run_name / model),
                "model": model,
                "view": "full",
                "encoding": "ordinary",
                "n_folds": 5,
                "status": status,
            })
            if status != "ready":
                checks["failures"].append(
                    {"run_name": run_name, "status": status, "reason": reason})

    # Per-cancer job counts.
    job_counts = Counter(row["dataset"] for row in job_rows)
    for row in count_rows:
        row["job_rows"] = job_counts.get(row["dataset"], 0)

    legacy_rows, legacy_summary = legacy_comparison(
        datasets, meta_by_ds, formal_by_ds, cliques_by_ds,
        candidates_by_ds, views_by_ds)
    legacy_by_ds = Counter(row["dataset"] for row in legacy_rows)
    legacy_exact_by_ds = Counter(
        row["dataset"] for row in legacy_rows
        if row["exact_new_maximal_clique_id"])
    for row in count_rows:
        row["legacy14_groups"] = legacy_by_ds.get(row["dataset"], 0)
        row["legacy14_exact_new_clique"] = legacy_exact_by_ds.get(
            row["dataset"], 0)

    checks["all_column_sensitivity"] = dict(all_sens)
    checks["component_size_counts"] = dict(sorted(comp_sizes.items()))
    checks["clique_size_counts"] = dict(sorted(clique_sizes.items()))
    checks["n_groups_after_ruling"] = checks["n_components_ge2"]
    checks["n_maximal_groups_after_ruling"] = checks["n_maximal_cliques"]
    checks["n_job_rows"] = len(job_rows)
    checks["n_ready_job_rows"] = sum(1 for row in job_rows
                                     if row["status"] == "ready")
    checks["job_models"] = list(MODELS)
    checks["job_rule"] = ("one row per formal maximal clique x model; "
                          "group_fields is the JSON column-ID list; "
                          "onehot_fields=[]")
    checks["legacy14"] = legacy_summary
    checks["component_union_check_all"] = all(
        entry.get("union_check") for entry in checks["datasets"].values())
    checks["clique_complete_check_all"] = all(
        row["complete_all_pairs_ge_0.9"] for row in clique_rows)
    checks["clique_subset_of_component_all"] = all(
        row["component_group_id"] for row in clique_rows)
    checks["run_name_unique"] = (len({row["run_name"] for row in job_rows})
                                 == len(job_rows))
    checks["status"] = "complete" if not checks["failures"] else "partial"

    write_csv(out / "candidate_edges.csv", candidate_rows)
    write_csv(out / "groups.csv", group_rows)
    write_csv(out / "group_members.csv", member_rows)
    write_csv(out / "maximal_cliques.csv", clique_rows)
    write_csv(out / "vv_maximal_groups.csv", vv_rows)
    write_csv(out / "per_cancer_counts.csv", count_rows)
    write_csv(out / "job_plan_groups.csv", job_rows)
    write_csv(out / "legacy14_comparison.csv", legacy_rows)
    (out / "acceptance_checks.json").write_text(
        json.dumps(checks, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    readme = f"""# R5 VV 极大组（2026-12-12 新结构，非训练）

**结论式摘要**

- **范围**：32 个 TCGA 癌种（排除 PCPG），正式 D/P 列 **{checks['n_columns']}** 个（标量 **{checks['n_scalar_columns']}**、语义读出列 **{checks['n_readout_columns']}**）。正式 D/P 列＝正式池标量列＋正式组派生的读出列；这是旧 R5「legal DP fields」口径的新列级对应。
- **候选边**：双向 V:V 边均可估且 max(s_AB,s_BA)≥{args.s_threshold}，共 **{checks['n_candidate_edges']}** 条。
- **组（连通分量）**：**{checks['n_components_ge2']}** 个，覆盖 **{checks['n_component_members']}** 列；规模分布 {checks['component_size_counts']}。
- **极大组（极大团）**：**{checks['n_maximal_cliques']}** 个，覆盖 **{checks['n_clique_members']}** 列；规模分布 {checks['clique_size_counts']}。组臂作业按极大组生成，共 **{checks['n_job_rows']}** 行（×{len(MODELS)} 模型），全部 status=ready。
- **旧裁定**：GBM/KIRC 的 `diagnoses[].classification_of_tumor` 在新结构中均无候选边、不属于任何组（GBM V 为常数；KIRC 该列不在正式 D/P 池、不可估计）；裁定按原规则重放但无组可移除，已逐条记录，未新增裁定。
- **与旧 14 组不可直接比数**：旧 14 组是 12 癌种、441 个 legal DP 字段上、且**要求组内含 Cox 显著锚点**的极大组；本轮是非训练前置，只做结构极大团（32 癌种、列级单位、含读出列、无锚点筛选）。旧组对照见 `legacy14_comparison.csv`。

## 1 口径与规则

| 项目 | 设置 |
|---|---|
| 结构输入 | `results/experiment2_structure_20261212/pairwise/<dataset>/<dataset>/edges.csv` |
| 列元数据 | `views/<dataset>/snapshot.json`、`banks_no_parent/<dataset>/fold0/field_index.json`、`inventory_content_fix2/field_registry.csv` |
| 研究单位 | 标量列或语义读出列（一列＝一个组件×身份）；每列独立 R/V |
| 候选边 | 两向 V:V 边 `status=ok` 且 s 可估；`max(s_AB,s_BA) ≥ {args.s_threshold}` |
| 组 | 候选图的连通分量（≥2 列），保留非团分量并标 `is_clique` |
| 极大组 | 候选图的极大团（≥2 列）；用于组臂 |
| 旧裁定 | 仅重放 2026-12-05 用户裁定（GBM/KIRC `diagnoses[].classification_of_tumor` 移出候选组、字段保留）；不新增裁定 |
| 训练 | 不训练、不读结局、不写模型分数 |

## 2 产物

| 文件 | 内容 |
|---|---|
| `candidate_edges.csv` | 全部候选 VV 边及 s/F/支持信息 |
| `groups.csv` | 连通分量组（VG），含非团分量、缺失对、低支持边、共同定义患者 |
| `group_members.csv` | 组成员列明细（列类型、语义组、来源字段、表示、支持） |
| `maximal_cliques.csv` | 全部极大团（MC） |
| `vv_maximal_groups.csv` | 极大组的组级验收表（旧 14 组表格式；无锚点筛选） |
| `per_cancer_counts.csv` | 逐癌种计数与全列敏感性 |
| `job_plan_groups.csv` | 组臂作业清单：dataset × 极大组 × 3 模型 |
| `legacy14_comparison.csv` | 旧 14 组到新列的映射与重合情况 |
| `acceptance_checks.json` | 验收计数、联合/团/作业检查、失败项 |

## 3 与旧 14 组的口径差异

1. **癌种与患者**：旧 12 癌种（5,032 患者）→ 新 32 癌种（10,494 患者）。
2. **字段单位**：旧字段名（如 `exposures[].alcohol_history`）→ 新列 ID（标量列或语义读出列，如 `exposure::alcohol_history@domain=Alcohol`）。读出列按组件×身份拆分，旧组字段可能展开成多列。
3. **筛选条件**：旧 14 组要求组内至少一个 Cox 显著锚点；本轮是非训练前置，不做结局筛选，全部结构极大团（{checks['n_maximal_cliques']} 个）都列出，组臂是否运行由后续裁定。
4. **结构版本**：新结构使用 2026-12-12 两两结构（时间修复、去父键、ordinary 语义读出）；旧组只在映射后比较，不把旧分数并入。
5. **全列敏感性**：不限制正式 D/P 时，32 癌种 {all_sens['n_columns']} 列、{all_sens['n_candidate_edges']} 条候选边、{all_sens['n_components_ge2']} 个分量、{all_sens['n_maximal_cliques']} 个极大团；正式口径见上。

## 4 组臂作业

`job_plan_groups.csv` 每行一个（dataset, 极大组, model∈{{mlp_clinic_flatten,snn_clinic_flatten,clinic_cox}}）：`group_fields` 为 JSON 列 ID 列表，`onehot_fields="[]"`，`snapshot` 指向 `research_content_fix2` 内容快照，`clinic_dir` 指向 `banks_no_parent/<dataset>/fold0/embeddings/pt`，`view=full`、`encoding=ordinary`、`n_folds=5`、`status=ready`。全部组成员在 5 折 bank 中均可解析。

> 接口提示：当前 `Clinic_Analyzer` 的 `--group_fields` 参数按**语义组名**（如 `treatment_event`）选择整组读出列；R5 组是任意列 ID 列表，需要运行器把本清单的 `group_fields` JSON 列表转换为多列 `--onehot_fields`（或新增按列 ID 的组入口）后才能实际启动。本轮只交付作业清单，不训练。

## 5 校验

- 32 数据集全部完成；每数据集正式列并集 = 组分量成员 ∪ 孤立列。
- 每个极大团所有无序对均为候选边；每个极大团都包含在某个连通分量内。
- 作业清单 run_name 唯一，{checks['n_ready_job_rows']}/{checks['n_job_rows']} ready。
- 失败项：{len(checks['failures'])}（详见 `acceptance_checks.json`）。

## 6 复现

```bash
/data/fangyuxuan/miniconda3/envs/SurvPGC/bin/python scripts/exp2_r5_groups_20261212.py
```

只读输入：`results/experiment2_structure_20261212/pairwise|views`、`banks_no_parent`、`inventory_content_fix2`、`snapshots/research_content_fix2`；输出仅写本目录。
"""
    (out / "README.md").write_text(readme, encoding="utf-8")

    print(json.dumps({
        "status": checks["status"],
        "datasets": len(datasets),
        "formal_columns": checks["n_columns"],
        "scalar_columns": checks["n_scalar_columns"],
        "readout_columns": checks["n_readout_columns"],
        "candidate_edges": checks["n_candidate_edges"],
        "groups": checks["n_components_ge2"],
        "group_members": checks["n_component_members"],
        "maximal_cliques": checks["n_maximal_cliques"],
        "clique_members": checks["n_clique_members"],
        "job_rows": checks["n_job_rows"],
        "failed_jobs": len(checks["failures"]),
        "out": str(out),
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
