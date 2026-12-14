#!/usr/bin/env python3
"""Read-only R5 V-V overlap connected-component review.

Candidate edge: both directed V:V edges have a real estimable s and
max(s_AB, s_BA) >= 0.9.  Components of this graph are "equivalent-overlap
group candidates"; no field is removed and no model is trained.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd

ROOT = Path("/data/fangyuxuan/projects/medical_dl/trident_project/CONCH-main/projects")
FORMAL = ROOT / "results/field_pool_snapshots_20261202_RSTATE/formal"
STRUCT = ROOT / "results/field_structure_pairwise_20261203_rstate_research"
HANDOFF = ROOT / "results/r3r4_20261203/r3r4_summary_mlp_snn"
COX_DIR = ROOT / "results/cox_converged_recompute_20261203/cox_full_summary"
OUT = ROOT / "results/r5_equivalent_overlap_review_20261205"
ZH_SOURCE = ROOT / "results/pair_compatibility_groups_20261205/field_names.csv"

DATASETS = ["TCGA-BLCA", "TCGA-GBM", "TCGA-HNSC", "TCGA-KIRC", "TCGA-LAML",
            "TCGA-LUAD", "TCGA-LUSC", "TCGA-OV", "TCGA-PAAD", "TCGA-SKCM",
            "TCGA-STAD", "TCGA_LIHC"]
S_THRESHOLD = 0.9

FIELD_ZH_EXTRA = {
    "demographic.population_group": "人群分组",
    "demographic.race": "种族",
    "demographic.year_of_birth": "出生年份",
    "diagnoses[].ajcc_clinical_m": "临床 AJCC M 分期",
    "diagnoses[].ajcc_clinical_n": "临床 AJCC N 分期",
    "diagnoses[].ajcc_clinical_stage": "临床 AJCC 分期",
    "diagnoses[].ajcc_clinical_t": "临床 AJCC T 分期",
    "diagnoses[].clark_level": "Clark 分级",
    "diagnoses[].fab_morphology_code": "FAB 形态学编码",
    "diagnoses[].melanoma_known_primary": "黑色素瘤已知原发灶",
    "diagnoses[].method_of_diagnosis": "诊断方法",
    "diagnoses[].pathology_details[].breslow_thickness_category": "Breslow 厚度分类",
    "diagnoses[].pathology_details[].consistent_pathology_review": "病理复核一致",
    "diagnoses[].pathology_details[].extracapsular_extension": "包膜外侵犯",
    "diagnoses[].pathology_details[].margin_status": "切缘状态",
    "diagnoses[].pathology_details[].tumor_largest_dimension_diameter": "肿瘤最大径",
    "diagnoses[].treatments[].regimen_or_line_of_therapy": "治疗方案或治疗线",
    "diagnoses[].treatments[].therapeutic_agents": "治疗药物",
    "diagnoses[].treatments[].treatment_anatomic_sites": "治疗解剖部位",
    "diagnoses[].treatments[].treatment_intent_type": "治疗意图",
    "diagnoses[].treatments[].treatment_or_therapy": "是否接受治疗",
    "diagnoses[].ulceration_indicator": "溃疡指示",
    "disease_type": "疾病类型",
    "exposures[].age_at_last_exposure": "末次暴露年龄",
    "exposures[].age_at_onset": "发病年龄",
    "exposures[].alcohol_days_per_week": "每周饮酒天数",
    "exposures[].alcohol_drinks_per_day": "每日饮酒杯数",
    "exposures[].alcohol_history": "饮酒史",
    "exposures[].alcohol_intensity": "饮酒强度",
    "exposures[].chemical_exposure_type": "化学暴露类型",
    "exposures[].cigarettes_per_day": "每日吸烟支数",
    "exposures[].exposure_type": "暴露类型",
    "exposures[].occupation_duration_years": "职业暴露年限",
    "exposures[].pack_years_smoked": "吸烟包年",
    "exposures[].use_per_day": "每日使用量",
    "family_histories[].relationship_primary_diagnosis": "亲属原发诊断关系",
    "family_histories[].relationship_type": "亲属关系类型",
    "family_histories[].relative_with_cancer_history": "患癌亲属",
    "family_histories[].relatives_with_cancer_history_count": "患癌亲属数",
    "follow_ups[].molecular_tests[].aa_change": "氨基酸改变",
    "follow_ups[].molecular_tests[].antigen": "抗原",
    "follow_ups[].molecular_tests[].biospecimen_type": "生物样本类型",
    "follow_ups[].molecular_tests[].chromosome": "染色体",
    "follow_ups[].molecular_tests[].chromosome_arm": "染色体臂",
    "follow_ups[].molecular_tests[].variant_type": "变异类型",
    "follow_ups[].other_clinical_attributes[].comorbidities": "合并症",
    "follow_ups[].other_clinical_attributes[].reflux_treatment_type": "反流治疗类型",
    "follow_ups[].other_clinical_attributes[].weight": "体重",
}


def num(value):
    try:
        text = str(value).strip()
        return float(text) if text else np.nan
    except (TypeError, ValueError):
        return np.nan


def truthy(value):
    return str(value).strip() == "True"


def field_zh(field: str, mapping: dict) -> str:
    if field in mapping:
        return mapping[field]
    if field in FIELD_ZH_EXTRA:
        return FIELD_ZH_EXTRA[field]
    return field


def load_zh():
    mapping = {}
    if ZH_SOURCE.is_file():
        frame = pd.read_csv(ZH_SOURCE, encoding="utf-8-sig")
        mapping.update({str(r["field_en"]): str(r["field_zh"])
                        for _, r in frame.iterrows()})
    mapping.update(FIELD_ZH_EXTRA)
    return mapping


def load_single_field_maps():
    cox = {}
    for path in sorted(COX_DIR.glob("*_cox_full.csv")):
        frame = pd.read_csv(path, encoding="utf-8-sig")
        frame = frame[frame["legal_dp"].astype(str).str.lower().isin(["true", "1"])]
        for _, row in frame.iterrows():
            cox[(str(row["dataset"]), str(row["field"]))] = (
                float(row["mean_c"]), float(row["ci_low"]), float(row["ci_high"]))
    nn = {}
    for tag in ("mlp", "snn"):
        path = HANDOFF / f"handoff_all_{tag}_clinic_flatten.csv"
        frame = pd.read_csv(path, encoding="utf-8-sig")
        frame = frame[frame["legal_dp"].astype(str).str.lower().isin(["true", "1"])]
        nn[tag] = {
            (str(row["dataset"]), str(row["field"])): (
                float(row["c_full"]), float(row["c_full_ci_low"]),
                float(row["c_full_ci_high"]))
            for _, row in frame.iterrows()
        }
    return cox, nn


def edge_values(edge):
    if edge is None:
        return None
    if str(edge.get("status", "")) != "ok":
        return None
    s = num(edge.get("s"))
    return s


def build():
    OUT.mkdir(parents=True, exist_ok=True)
    zh = load_zh()
    cox, nn = load_single_field_maps()

    legal_sets = {}
    for tag in ("mlp", "snn"):
        frame = pd.read_csv(HANDOFF / f"handoff_all_{tag}_clinic_flatten.csv",
                            encoding="utf-8-sig")
        for dataset, group in frame[frame["legal_dp"].astype(str).str.lower()
                                    .isin(["true", "1"])].groupby("dataset"):
            legal_sets.setdefault(dataset, set()).update(str(f) for f in group["field"])

    edge_rows, clique_rows, group_rows, member_rows = [], [], [], []
    below_rows, isolated_rows, summary_rows, cmax_rows = [], [], [], []
    checks = {
        "datasets": {}, "candidate_edges": 0, "maximal_cliques": 0,
        "components": 0, "below_threshold_pairs": 0, "isolated_fields": 0,
        "members": 0, "union_check": {}, "S_vs_legal_set": {},
    }
    for dataset in DATASETS:
        snapshot = json.loads((FORMAL / dataset / "snapshot.json").read_text(
            encoding="utf-8"))
        fields = list(snapshot["fields"])
        checks["S_vs_legal_set"][dataset] = (set(fields) == legal_sets.get(dataset, set()))
        nodes_frame = pd.read_csv(STRUCT / dataset / "nodes.csv",
                                  dtype=str, encoding="utf-8-sig").fillna("")
        nodes = {str(row["node"]): row for _, row in nodes_frame.iterrows()}
        edges_frame = pd.read_csv(STRUCT / dataset / "edges.csv",
                                  dtype=str, encoding="utf-8-sig").fillna("")
        edges = {(str(row["source"]), str(row["target"])): row
                 for _, row in edges_frame.iterrows()}
        graph = nx.Graph()
        graph.add_nodes_from(fields)
        candidate = {}
        for i, a in enumerate(fields):
            for b in fields[i + 1:]:
                ab = edges.get((f"{a}:V", f"{b}:V"))
                ba = edges.get((f"{b}:V", f"{a}:V"))
                sab = edge_values(ab)
                sba = edge_values(ba)
                if sab is None or sba is None:
                    continue
                if max(sab, sba) < S_THRESHOLD:
                    continue
                graph.add_edge(a, b)
                candidate[(a, b)] = (ab, ba, sab, sba)
                edge_rows.append({
                    "dataset": dataset,
                    "field_a": a, "field_b": b,
                    "field_a_zh": field_zh(a, zh), "field_b_zh": field_zh(b, zh),
                    "s_ab": sab, "s_ba": sba,
                    "s_max": max(sab, sba), "s_min": min(sab, sba),
                    "F_ab": num(ab.get("F")), "F_ba": num(ba.get("F")),
                    "status_ab": str(ab.get("status", "")),
                    "status_ba": str(ba.get("status", "")),
                    "support_n_ab": num(ab.get("support_n")),
                    "support_n_ba": num(ba.get("support_n")),
                    "coverage_ab": num(ab.get("coverage")),
                    "coverage_ba": num(ba.get("coverage")),
                    "support_sufficient_ab": truthy(ab.get("support_sufficient")),
                    "support_sufficient_ba": truthy(ba.get("support_sufficient")),
                    "same_defined_support_ab": truthy(ab.get("same_defined_support")),
                    "same_defined_support_ba": truthy(ba.get("same_defined_support")),
                    "representation_a": str(nodes.get(f"{a}:V", {}).get("representation", "")),
                    "representation_b": str(nodes.get(f"{b}:V", {}).get("representation", "")),
                    "boundaries_a": str(nodes.get(f"{a}:V", {}).get("boundaries", "")),
                    "boundaries_b": str(nodes.get(f"{b}:V", {}).get("boundaries", "")),
                })
        checks["candidate_edges"] += len(candidate)

        cliques = sorted([sorted(c) for c in nx.find_cliques(graph) if len(c) >= 2])
        clique_ids = {}
        for index, members in enumerate(cliques, start=1):
            cid = f"{dataset}_MC{index:03d}"
            clique_ids[tuple(members)] = cid
            complete = all(graph.has_edge(a, b)
                           for i, a in enumerate(members) for b in members[i + 1:])
            clique_rows.append({
                "dataset": dataset, "clique_id": cid, "size": len(members),
                "fields": json.dumps(members, ensure_ascii=False),
                "fields_zh": json.dumps([field_zh(f, zh) for f in members],
                                        ensure_ascii=False),
                "complete_all_pairs_ge_0.9": complete,
            })
        checks["maximal_cliques"] += len(cliques)

        components = []
        for component in nx.connected_components(graph):
            if len(component) >= 2:
                components.append(sorted(component))
        components.sort(key=lambda members: (len(members), members))
        groups = []
        for index, members in enumerate(components, start=1):
            gid = f"{dataset}_VG{index:03d}"
            groups.append((gid, members))
            checks["components"] += 1
            member_set = set(members)
            contained = [clique_ids[tuple(c)] for c in cliques if set(c) <= member_set]
            direct_edges = [(a, b) for i, a in enumerate(members)
                            for b in members[i + 1:] if graph.has_edge(a, b)]
            missing_pairs = []
            for i, a in enumerate(members):
                for b in members[i + 1:]:
                    if graph.has_edge(a, b):
                        continue
                    ab = edges.get((f"{a}:V", f"{b}:V"))
                    ba = edges.get((f"{b}:V", f"{a}:V"))
                    missing_pairs.append((a, b, edge_values(ab), edge_values(ba)))
                    below_rows.append({
                        "dataset": dataset, "group_id": gid,
                        "field_a": a, "field_b": b,
                        "field_a_zh": field_zh(a, zh), "field_b_zh": field_zh(b, zh),
                        "s_ab": edge_values(ab), "s_ba": edge_values(ba),
                        "s_max": np.nanmax([v for v in [edge_values(ab), edge_values(ba)]
                                            if v is not None]) if any(
                                            v is not None for v in [edge_values(ab), edge_values(ba)]) else np.nan,
                        "reason": "max_s_below_0.9_or_not_estimable",
                    })
            checks["below_threshold_pairs"] += len(missing_pairs)

            # exact common observed V support in this group
            support_sets = [set(snapshot["nodes"][f].get("V", {})) for f in members]
            common = set.intersection(*support_sets) if support_sets else set()
            representations = sorted({str(nodes.get(f"{f}:V", {}).get("representation", ""))
                                       for f in members})
            low_support = [e for e in direct_edges
                           if not (truthy(edges[(f"{e[0]}:V", f"{e[1]}:V")].get("support_sufficient"))
                                   and truthy(edges[(f"{e[1]}:V", f"{e[0]}:V")].get("support_sufficient")))]
            subgraph = graph.subgraph(members)
            articulation = sorted(set(nx.articulation_points(subgraph))) if len(members) > 2 else []

            cmax = {}
            for model, table in (("Cox", cox), ("MLP", nn["mlp"]), ("SNN", nn["snn"])):
                values = []
                for field in members:
                    key = (dataset, field)
                    if key in table:
                        values.append((table[key][0], field))
                if values:
                    best = max(value for value, _ in values)
                    best_fields = sorted(field for value, field in values
                                         if abs(value - best) < 1e-12)
                    cmax[model] = (best_fields, best)
                    cmax_rows.append({
                        "dataset": dataset, "group_id": gid, "model": model,
                        "cmax_fields": json.dumps(best_fields, ensure_ascii=False),
                        "cmax_fields_zh": json.dumps([field_zh(f, zh) for f in best_fields],
                                                     ensure_ascii=False),
                        "cmax_C": best,
                        "note": "draft only; not an executed S reduction",
                    })

            group_rows.append({
                "dataset": dataset, "group_id": gid, "group_size": len(members),
                "fields": json.dumps(members, ensure_ascii=False),
                "fields_zh": json.dumps([field_zh(f, zh) for f in members],
                                        ensure_ascii=False),
                "direct_candidate_edges": len(direct_edges),
                "direct_edge_list": json.dumps([list(e) for e in direct_edges],
                                               ensure_ascii=False),
                "maximal_cliques": json.dumps(contained, ensure_ascii=False),
                "complete_all_pairs_ge_0.9": len(missing_pairs) == 0,
                "below_threshold_pairs": json.dumps(
                    [[a, b, sab, sba] for a, b, sab, sba in missing_pairs],
                    ensure_ascii=False),
                "below_threshold_pair_count": len(missing_pairs),
                "low_support_edges": json.dumps([list(e) for e in low_support],
                                                ensure_ascii=False),
                "low_support_edge_count": len(low_support),
                "common_defined_patients": len(common),
                "model_patients": len(snapshot.get("patients", [])),
                "representations": json.dumps(representations, ensure_ascii=False),
                "articulation_fields": json.dumps(articulation, ensure_ascii=False),
                "cmax_Cox_fields": json.dumps(cmax.get("Cox", ([], np.nan))[0], ensure_ascii=False),
                "cmax_MLP_fields": json.dumps(cmax.get("MLP", ([], np.nan))[0], ensure_ascii=False),
                "cmax_SNN_fields": json.dumps(cmax.get("SNN", ([], np.nan))[0], ensure_ascii=False),
            })

            for field in members:
                member_rows.append({
                    "dataset": dataset, "group_id": gid, "group_size": len(members),
                    "field_en": field, "field_zh": field_zh(field, zh),
                    "representation": str(nodes.get(f"{field}:V", {}).get("representation", "")),
                    "boundaries": str(nodes.get(f"{field}:V", {}).get("boundaries", "")),
                    "n_states": num(nodes.get(f"{field}:V", {}).get("n_states")),
                    "C_Cox": cox.get((dataset, field), (np.nan, np.nan, np.nan))[0],
                    "Cox_ci_low": cox.get((dataset, field), (np.nan, np.nan, np.nan))[1],
                    "Cox_ci_high": cox.get((dataset, field), (np.nan, np.nan, np.nan))[2],
                    "C_MLP": nn["mlp"].get((dataset, field), (np.nan, np.nan, np.nan))[0],
                    "MLP_ci_low": nn["mlp"].get((dataset, field), (np.nan, np.nan, np.nan))[1],
                    "MLP_ci_high": nn["mlp"].get((dataset, field), (np.nan, np.nan, np.nan))[2],
                    "C_SNN": nn["snn"].get((dataset, field), (np.nan, np.nan, np.nan))[0],
                    "SNN_ci_low": nn["snn"].get((dataset, field), (np.nan, np.nan, np.nan))[1],
                    "SNN_ci_high": nn["snn"].get((dataset, field), (np.nan, np.nan, np.nan))[2],
                    "is_articulation": field in articulation,
                    "is_Cmax_Cox": field in cmax.get("Cox", ([], np.nan))[0],
                    "is_Cmax_MLP": field in cmax.get("MLP", ([], np.nan))[0],
                    "is_Cmax_SNN": field in cmax.get("SNN", ([], np.nan))[0],
                })
            checks["members"] += len(members)
        grouped_fields = set().union(*[set(m) for _, m in groups]) if groups else set()
        isolated = sorted(set(fields) - grouped_fields)
        checks["isolated_fields"] += len(isolated)
        checks["union_check"][dataset] = len(grouped_fields | set(isolated)) == len(fields)
        for field in isolated:
            isolated_rows.append({
                "dataset": dataset, "field_en": field, "field_zh": field_zh(field, zh),
                "representation": str(nodes.get(f"{field}:V", {}).get("representation", "")),
                "C_Cox": cox.get((dataset, field), (np.nan, np.nan, np.nan))[0],
                "C_MLP": nn["mlp"].get((dataset, field), (np.nan, np.nan, np.nan))[0],
                "C_SNN": nn["snn"].get((dataset, field), (np.nan, np.nan, np.nan))[0],
            })
        summary_rows.append({
            "dataset": dataset, "S_fields": len(fields),
            "candidate_edges": len(candidate), "maximal_cliques": len(cliques),
            "components_ge2": len(groups), "fields_in_groups": len(grouped_fields),
            "isolated_fields": len(isolated),
            "below_threshold_pairs": sum(len(g[2]) for g in
                                         [(gid, members, [
                                             (a, b) for i, a in enumerate(members)
                                             for b in members[i + 1:]
                                             if not graph.has_edge(a, b)])
                                          for gid, members in groups]),
        })

    def write(name, rows):
        pd.DataFrame(rows).to_csv(OUT / name, index=False, encoding="utf-8-sig")

    write("candidate_edges.csv", edge_rows)
    write("maximal_cliques.csv", clique_rows)
    write("groups.csv", group_rows)
    write("group_members.csv", member_rows)
    write("below_threshold_pairs.csv", below_rows)
    write("isolated_fields.csv", isolated_rows)
    write("per_dataset_summary.csv", summary_rows)
    write("cmax_representatives.csv", cmax_rows)
    (OUT / "acceptance_checks.json").write_text(
        json.dumps(checks, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (OUT / "run_config.json").write_text(json.dumps({
        "datasets": DATASETS, "formal_pool": str(FORMAL),
        "edges": str(STRUCT), "s_threshold": S_THRESHOLD,
        "candidate_definition": "both directed V:V edges estimable; max(s_AB,s_BA)>=0.9",
        "group_definition": "connected components (>=2) of candidate graph",
        "training": False, "bootstrap": False,
        "single_field_models": ["Cox", "MLP", "SNN"],
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return checks


if __name__ == "__main__":
    print(json.dumps(build(), ensure_ascii=False, indent=2))
