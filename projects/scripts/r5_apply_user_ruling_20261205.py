#!/usr/bin/env python3
"""Apply the user's explicit R5 ruling without changing structure statistics.

Removed from the candidate groups (kept as independent fields):
  TCGA-GBM_VG002: diagnoses[].classification_of_tumor
  TCGA-KIRC_VG002: diagnoses[].classification_of_tumor
"""
from __future__ import annotations
import json, shutil
from pathlib import Path
import networkx as nx
import pandas as pd

ROOT = Path("/data/fangyuxuan/projects/medical_dl/trident_project/CONCH-main/projects")
OUT = ROOT / "results/r5_equivalent_overlap_review_20261205"
STRUCT = ROOT / "results/field_structure_pairwise_20261203_rstate_research"
FORMAL = ROOT / "results/field_pool_snapshots_20261202_RSTATE/formal"
REMOVE = {
    ("TCGA-GBM", "TCGA-GBM_VG002", "diagnoses[].classification_of_tumor"),
    ("TCGA-KIRC", "TCGA-KIRC_VG002", "diagnoses[].classification_of_tumor"),
}
REMOVED_FIELD = "diagnoses[].classification_of_tumor"


def jload(text):
    try:
        return json.loads(text)
    except Exception:
        return []


def backup(name):
    src = OUT / name
    dst = OUT / name.replace(".csv", "_machine_before_ruling.csv")
    if src.is_file() and not dst.exists():
        shutil.copy2(src, dst)


def main():
    for name in ["groups.csv", "group_members.csv", "cmax_representatives.csv",
                 "per_dataset_summary.csv", "below_threshold_pairs.csv",
                 "isolated_fields.csv", "candidate_edges.csv",
                 "maximal_cliques.csv", "report.md"]:
        backup(name)
    groups = pd.read_csv(OUT / "groups.csv")
    members = pd.read_csv(OUT / "group_members.csv")
    cliques = pd.read_csv(OUT / "maximal_cliques.csv")
    edges = pd.read_csv(OUT / "candidate_edges.csv")
    summary = pd.read_csv(OUT / "per_dataset_summary.csv")
    zh = {str(r["field_en"]): str(r["field_zh"]) for _, r in members.iterrows()}
    snapshots = {}
    for dataset in groups["dataset"].unique():
        snapshots[dataset] = json.loads((FORMAL / dataset / "snapshot.json").read_text(
            encoding="utf-8"))
        nodes = pd.read_csv(STRUCT / dataset / "nodes.csv", dtype=str,
                            encoding="utf-8-sig").fillna("")
        snapshots[dataset]["_nodes"] = {
            str(r["node"]): r for _, r in nodes.iterrows()}

    updated_groups = []
    updated_members = []
    removed_member_rows = []
    for _, group in groups.iterrows():
        dataset, gid = str(group["dataset"]), str(group["group_id"])
        original_fields = jload(group["fields"])
        removed = [f for f in original_fields if (dataset, gid, f) in REMOVE]
        fields = [f for f in original_fields if f not in removed]
        # candidate edges among current members
        sub_edges = edges[(edges["dataset"] == dataset)
                          & edges["field_a"].isin(fields)
                          & edges["field_b"].isin(fields)]
        direct = [(str(r["field_a"]), str(r["field_b"])) for _, r in sub_edges.iterrows()]
        graph = nx.Graph()
        graph.add_nodes_from(fields)
        graph.add_edges_from(direct)
        missing = []
        for i, a in enumerate(fields):
            for b in fields[i + 1:]:
                if not graph.has_edge(a, b):
                    missing.append([a, b])
        low_support = []
        for _, r in sub_edges.iterrows():
            if not (str(r["support_sufficient_ab"]) == "True"
                    and str(r["support_sufficient_ba"]) == "True"):
                low_support.append([str(r["field_a"]), str(r["field_b"])])
        clique_ids = []
        for _, clique in cliques[cliques["dataset"] == dataset].iterrows():
            cfields = set(jload(clique["fields"]))
            if cfields <= set(fields):
                clique_ids.append(str(clique["clique_id"]))
        snap = snapshots[dataset]
        support_sets = [set(snap["nodes"][f].get("V", {})) for f in fields]
        common_n = len(set.intersection(*support_sets)) if support_sets else 0
        representations = sorted({str(snap["_nodes"].get(f"{f}:V", {}).get("representation", ""))
                                   for f in fields})
        articulation = sorted(set(nx.articulation_points(graph))) if len(fields) > 2 else []
        # member rows and Cmax
        sub_members = members[(members["dataset"] == dataset)
                              & (members["group_id"] == gid)
                              & members["field_en"].isin(fields)].copy()
        sub_members["group_size"] = len(fields)
        cmax = {}
        for model, ccol in (("Cox", "C_Cox"), ("MLP", "C_MLP"), ("SNN", "C_SNN")):
            values = [(float(r[ccol]), str(r["field_en"])) for _, r in sub_members.iterrows()]
            values = [(v, f) for v, f in values if pd.notna(v)]
            if values:
                best = max(v for v, _ in values)
                best_fields = sorted(f for v, f in values if abs(v - best) < 1e-12)
                cmax[model] = (best_fields, best)
            else:
                cmax[model] = ([], float("nan"))
            sub_members[f"is_Cmax_{model}"] = sub_members["field_en"].isin(cmax[model][0])
        sub_members["is_articulation"] = sub_members["field_en"].isin(articulation)
        sub_members["ruling_status"] = "kept_in_group"
        updated_members.extend(sub_members.to_dict("records"))
        for field in removed:
            row = members[(members["dataset"] == dataset)
                          & (members["group_id"] == gid)
                          & (members["field_en"] == field)].iloc[0].to_dict()
            row["ruling_status"] = "removed_to_independent_by_user_ruling"
            removed_member_rows.append(row)
        updated_groups.append({
            **group.to_dict(),
            "original_group_size": int(group["group_size"]),
            "group_size": len(fields),
            "fields": json.dumps(fields, ensure_ascii=False),
            "fields_zh": json.dumps([zh.get(f, f) for f in fields], ensure_ascii=False),
            "removed_fields": json.dumps(removed, ensure_ascii=False),
            "removed_fields_zh": json.dumps([zh.get(f, f) for f in removed], ensure_ascii=False),
            "ruling_status": "user_ruling_removed_classification" if removed else "machine_group_unchanged",
            "direct_candidate_edges": len(direct),
            "direct_edge_list": json.dumps([list(e) for e in direct], ensure_ascii=False),
            "maximal_cliques": json.dumps(clique_ids, ensure_ascii=False),
            "complete_all_pairs_ge_0.9": len(missing) == 0,
            "below_threshold_pairs": json.dumps(missing, ensure_ascii=False),
            "below_threshold_pair_count": len(missing),
            "low_support_edges": json.dumps(low_support, ensure_ascii=False),
            "low_support_edge_count": len(low_support),
            "common_defined_patients": common_n,
            "representations": json.dumps(representations, ensure_ascii=False),
            "articulation_fields": json.dumps(articulation, ensure_ascii=False),
            "cmax_Cox_fields": json.dumps(cmax["Cox"][0], ensure_ascii=False),
            "cmax_MLP_fields": json.dumps(cmax["MLP"][0], ensure_ascii=False),
            "cmax_SNN_fields": json.dumps(cmax["SNN"][0], ensure_ascii=False),
        })
    groups_out = pd.DataFrame(updated_groups)
    groups_out.to_csv(OUT / "groups.csv", index=False, encoding="utf-8-sig")
    members_out = pd.DataFrame(updated_members)
    members_out.to_csv(OUT / "group_members.csv", index=False, encoding="utf-8-sig")

    # independent fields kept outside groups
    independent_rows = []
    for row in removed_member_rows:
        independent_rows.append({
            "dataset": row["dataset"], "field_en": row["field_en"],
            "field_zh": row["field_zh"], "representation": row["representation"],
            "original_group_id": row["group_id"],
            "C_Cox": row["C_Cox"], "C_MLP": row["C_MLP"], "C_SNN": row["C_SNN"],
            "status": "user_ruling_independent_but_has_candidate_edges",
            "reason": "user ruled it should not be removed from the field pool; excluded from this candidate group only",
        })
    independent = pd.DataFrame(independent_rows)
    independent.to_csv(OUT / "independent_fields_after_ruling.csv", index=False,
                       encoding="utf-8-sig")

    # updated isolated table: original 366 + two ruling-independent fields
    iso = pd.read_csv(OUT / "isolated_fields.csv")
    iso["status"] = "no_candidate_edge"
    for row in independent_rows:
        iso = pd.concat([iso, pd.DataFrame([{
            "dataset": row["dataset"], "field_en": row["field_en"],
            "field_zh": row["field_zh"], "representation": row["representation"],
            "C_Cox": row["C_Cox"], "C_MLP": row["C_MLP"], "C_SNN": row["C_SNN"],
            "status": "user_ruling_independent_but_has_candidate_edges",
        }])], ignore_index=True)
    iso = iso.sort_values(["dataset", "field_en"]).reset_index(drop=True)
    iso.to_csv(OUT / "isolated_fields.csv", index=False, encoding="utf-8-sig")

    # updated below-threshold pairs (effective groups only)
    below = pd.read_csv(OUT / "below_threshold_pairs.csv")
    keep_mask = below.apply(lambda r: not (
        (r["dataset"], r["group_id"], REMOVED_FIELD) in REMOVE), axis=1)
    below_after = below[keep_mask].copy()
    below_after.to_csv(OUT / "below_threshold_pairs.csv", index=False,
                       encoding="utf-8-sig")

    # recompute all Cmax rows from updated members
    cmax_rows = []
    for (dataset, gid), sub in members_out.groupby(["dataset", "group_id"]):
        for model, ccol in (("Cox", "C_Cox"), ("MLP", "C_MLP"), ("SNN", "C_SNN")):
            values = [(float(r[ccol]), str(r["field_en"])) for _, r in sub.iterrows()]
            values = [(v, f) for v, f in values if pd.notna(v)]
            if not values:
                continue
            best = max(v for v, _ in values)
            best_fields = sorted(f for v, f in values if abs(v - best) < 1e-12)
            cmax_rows.append({
                "dataset": dataset, "group_id": gid, "model": model,
                "cmax_fields": json.dumps(best_fields, ensure_ascii=False),
                "cmax_fields_zh": json.dumps([zh.get(f, f) for f in best_fields],
                                             ensure_ascii=False),
                "cmax_C": best,
                "note": "draft only; not an executed S reduction; after user ruling",
            })
    pd.DataFrame(cmax_rows).to_csv(OUT / "cmax_representatives.csv", index=False,
                                   encoding="utf-8-sig")

    # candidate edges and cliques: keep raw structure, add ruling notes
    edges_out = edges.copy()
    edges_out["ruling_membership"] = "in_group_or_unaffected"
    for i, row in edges_out.iterrows():
        if (row["dataset"], row["field_a"]) in {(d, REMOVED_FIELD) for d, _, _ in REMOVE} or \
           (row["dataset"], row["field_b"]) in {(d, REMOVED_FIELD) for d, _, _ in REMOVE}:
            edges_out.at[i, "ruling_membership"] = "incident_to_user_ruling_independent_field"
    edges_out.to_csv(OUT / "candidate_edges.csv", index=False, encoding="utf-8-sig")
    cliques_out = cliques.copy()
    cliques_out["ruling_note"] = cliques_out.apply(
        lambda r: "contains_user_ruling_independent_field"
        if (r["dataset"], REMOVED_FIELD) in {(d, REMOVED_FIELD) for d, _, _ in REMOVE}
        and REMOVED_FIELD in jload(r["fields"]) else "unchanged", axis=1)
    cliques_out.to_csv(OUT / "maximal_cliques.csv", index=False, encoding="utf-8-sig")

    # per-dataset summary: original columns retained; after-ruling columns added
    rows = []
    for _, s in summary.iterrows():
        dataset = str(s["dataset"])
        gsub = groups_out[groups_out["dataset"] == dataset]
        members_after = int(gsub["group_size"].sum())
        independent_n = sum(1 for d, _, _ in REMOVE if d == dataset)
        isolated_after = int(s["isolated_fields"]) + independent_n
        below_count = int(below_after[below_after["dataset"] == dataset].shape[0])
        sprime = int(s["S_fields"] - sum(int(v) - 1 for v in gsub["group_size"]))
        rows.append({
            **s.to_dict(),
            "members_after_ruling": members_after,
            "independent_fields_after_ruling": independent_n,
            "isolated_fields_after_ruling": isolated_after,
            "below_threshold_pairs_after_ruling": below_count,
            "Sprime_if_one_per_group": sprime,
            "ruling_note": "GBM/KIRC classification removed from group only" if independent_n else "",
        })
    summary_out = pd.DataFrame(rows)
    summary_out.to_csv(OUT / "per_dataset_summary.csv", index=False,
                       encoding="utf-8-sig")

    decisions = pd.DataFrame([{
        "dataset": d, "group_id": g, "field_en": f, "field_zh": zh.get(f, f),
        "action": "remove_from_candidate_group_only",
        "reason": "user ruled classification should remain as independent field; not deleted, original edges kept",
    } for d, g, f in sorted(REMOVE)])
    decisions.to_csv(OUT / "ruling_decisions.csv", index=False, encoding="utf-8-sig")

    checks = json.loads((OUT / "acceptance_checks.json").read_text())
    checks.update({
        "ruling": "GBM/KIRC classification removed from candidate groups only",
        "groups_after_ruling": int(len(groups_out)),
        "members_after_ruling": int(len(members_out)),
        "independent_fields_after_ruling": int(len(independent)),
        "isolated_fields_after_ruling": int(len(iso)),
        "below_threshold_pairs_after_ruling": int(len(below_after)),
        "Sprime_if_one_per_group_total": int(summary_out["Sprime_if_one_per_group"].sum()),
        "raw_structure_edges_unchanged": int(len(edges_out)),
        "raw_maximal_cliques_unchanged": int(len(cliques_out)),
        "original_machine_members": 75,
        "original_machine_below_pairs": 5,
        "member_C_nan_after_ruling": int(members_out[["C_Cox", "C_MLP", "C_SNN"]].isna().sum().sum()),
    })
    (OUT / "acceptance_checks.json").write_text(
        json.dumps(checks, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: checks[k] for k in [
        "groups_after_ruling", "members_after_ruling",
        "independent_fields_after_ruling", "isolated_fields_after_ruling",
        "below_threshold_pairs_after_ruling", "Sprime_if_one_per_group_total",
        "raw_structure_edges_unchanged", "raw_maximal_cliques_unchanged",
        "member_C_nan_after_ruling"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
