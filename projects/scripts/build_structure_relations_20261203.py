#!/usr/bin/env python3
"""Build the user-requested pairwise relation CSVs from the RSTATE structure output.

Read-only over results/field_structure_pairwise_20261203_rstate_research/;
writes a new results/field_structure_relations_20261203/ directory.
"""
from __future__ import annotations

import csv
import hashlib
import itertools
import json
from pathlib import Path

ROOT = Path("/data/fangyuxuan/projects/medical_dl/trident_project/CONCH-main/projects")
SRC = ROOT / "results/field_structure_pairwise_20261203_rstate_research"
OUT = ROOT / "results/field_structure_relations_20261203"
OUT.mkdir(parents=True, exist_ok=True)
TSS = "field_signal_03_tss_code"


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def write_csv(path: Path, rows: list[dict], columns: list[str]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=columns, extrasaction="ignore",
                                lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def is_strong_exact(edge: dict) -> bool:
    if not edge or edge.get("status") != "ok":
        return False
    if str(edge.get("support_sufficient")) != "True":
        return False
    if str(edge.get("same_defined_support")) != "True":
        return False
    try:
        f_value = float(edge["F"])
        s_value = float(edge["s"])
    except (TypeError, ValueError):
        return False
    return abs(f_value - 1.0) < 1e-12 and s_value >= 0.95


datasets = sorted(path.name for path in SRC.iterdir()
                  if path.is_dir() and (path / "edges.csv").is_file())

edges_all, equal_rows, derivation_rows, co_missing_rows, center_rows = [], [], [], [], []
summary = {"datasets": len(datasets), "edges": 0, "edge_status": {},
           "support_sufficient_true": 0, "equivalence_classes_total": 0,
           "equivalence_classes_non_singleton": 0, "equal_pairs": 0,
           "derivation_edges": 0, "missing_blocks": 0, "co_missing_pairs": 0,
           "center_rows": 0, "center_direction": {}}

for dataset in datasets:
    d = SRC / dataset
    edges = read_csv(d / "edges.csv")
    lookup = {(row["source"], row["target"]): row for row in edges}
    for row in edges:
        row = dict(row)
        row["dataset"] = dataset
        edges_all.append(row)
        summary["edge_status"][row["status"]] = summary["edge_status"].get(row["status"], 0) + 1
        summary["support_sufficient_true"] += str(row["support_sufficient"]) == "True"

    classes = read_csv(d / "equivalence_classes.csv")
    summary["equivalence_classes_total"] += len(classes)
    for cls in classes:
        nodes = json.loads(cls["nodes"])
        if len(nodes) < 2:
            continue
        summary["equivalence_classes_non_singleton"] += 1
        for a, b in itertools.combinations(sorted(nodes), 2):
            ab = lookup.get((a, b))
            ba = lookup.get((b, a))
            ok = is_strong_exact(ab) and is_strong_exact(ba)
            equal_rows.append({
                "dataset": dataset, "class_id": cls["class_id"],
                "support_id": cls["support_id"], "node_a": a, "node_b": b,
                "F_a_to_b": ab.get("F") if ab else None,
                "s_a_to_b": ab.get("s") if ab else None,
                "F_b_to_a": ba.get("F") if ba else None,
                "s_b_to_a": ba.get("s") if ba else None,
                "both_directions_strong_exact": ok,
                "criteria": "same_defined_support; support_sufficient; F=1 both; s>=0.95 both",
            })

    derivations = read_csv(d / "derivation_edges.csv")
    for row in derivations:
        row = dict(row)
        edge = lookup.get((row["source"], row["target"]), {})
        row.update({
            "dataset": dataset, "support_id": edge.get("support_id"),
            "support_n": edge.get("support_n"), "F": edge.get("F"),
            "s": edge.get("s"), "reverse_s": edge.get("reverse_s"),
            "criteria": "same_defined_support; support_sufficient; F=1 forward; s>=0.95 forward; reverse F<1",
        })
        derivation_rows.append(row)

    missing_pairs = read_csv(d / "missing_pairs.csv")
    pair_lookup = {tuple(sorted((row["left"], row["right"]))): row for row in missing_pairs}
    blocks = read_csv(d / "missing_blocks.csv")
    summary["missing_blocks"] += len(blocks)
    for block in blocks:
        fields = sorted(json.loads(block["fields"]))
        for a, b in itertools.combinations(fields, 2):
            pair = pair_lookup.get((a, b), {})
            co_missing_rows.append({
                "dataset": dataset, "block_id": block["block_id"],
                "fields_in_block": json.dumps(fields, ensure_ascii=False),
                "field_a": a, "field_b": b,
                "support_id": pair.get("support_id"),
                "both_missing": pair.get("both_missing"),
                "jaccard": pair.get("jaccard"),
                "identical": pair.get("identical"),
                "variable_left": pair.get("variable_left"),
                "variable_right": pair.get("variable_right"),
                "missing_definition": "R state not observed (placeholder or missing); not a full R enumeration",
            })

    centers = read_csv(d / "center_fingerprints.csv")
    for row in centers:
        forward_ok = is_strong_exact(row)
        reverse = {
            "status": row.get("status"), "support_sufficient": row.get("support_sufficient"),
            "same_defined_support": row.get("same_defined_support"),
            "F": row.get("F_tss_to_field"), "s": row.get("s_tss_to_field"),
        }
        reverse_ok = is_strong_exact(reverse)
        if forward_ok and reverse_ok:
            direction = "bidirectional"
        elif forward_ok:
            direction = "field_to_tss"
        elif reverse_ok:
            direction = "tss_to_field"
        elif row.get("status") != "ok" or str(row.get("support_sufficient")) != "True":
            direction = "insufficient_or_not_estimable"
        else:
            direction = "undetermined"
        out = dict(row)
        out.update({"dataset": dataset, "direction": direction,
                    "forward_strong_exact": forward_ok,
                    "reverse_strong_exact": reverse_ok})
        center_rows.append(out)
        summary["center_direction"][direction] = summary["center_direction"].get(direction, 0) + 1

summary["edges"] = len(edges_all)
summary["equal_pairs"] = len(equal_rows)
summary["derivation_edges"] = len(derivation_rows)
summary["co_missing_pairs"] = len(co_missing_rows)
summary["center_rows"] = len(center_rows)
summary["equal_pairs_both_directions_ok"] = sum(
    1 for row in equal_rows if row["both_directions_strong_exact"])

write_csv(OUT / "edges.csv", edges_all,
          ["dataset", "source", "target", "support_n", "support_id", "coverage",
           "support_sufficient", "same_defined_support", "status", "F",
           "permutation_F", "s", "H_target", "min_state_count"])
write_csv(OUT / "equal.csv", equal_rows,
          ["dataset", "class_id", "support_id", "node_a", "node_b",
           "F_a_to_b", "s_a_to_b", "F_b_to_a", "s_b_to_a",
           "both_directions_strong_exact", "criteria"])
write_csv(OUT / "derivation.csv", derivation_rows,
          ["dataset", "source", "target", "source_class", "target_class",
           "support_id", "support_n", "F", "s", "reverse_s", "criteria"])
write_csv(OUT / "co_missing.csv", co_missing_rows,
          ["dataset", "block_id", "fields_in_block", "field_a", "field_b",
           "support_id", "both_missing", "jaccard", "identical",
           "variable_left", "variable_right", "missing_definition"])
write_csv(OUT / "center.csv", center_rows,
          ["dataset", "source", "target", "support_n", "support_id", "coverage",
           "support_sufficient", "same_defined_support", "status", "F",
           "permutation_F", "s", "H_target", "min_state_count",
           "s_tss_to_field", "F_tss_to_field", "direction",
           "forward_strong_exact", "reverse_strong_exact"])

summary["files"] = {name: {"sha256": sha256(OUT / name)}
                    for name in ("edges.csv", "equal.csv", "derivation.csv",
                                 "co_missing.csv", "center.csv")}
(OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
                                  encoding="utf-8")
print(json.dumps(summary, ensure_ascii=False, indent=2))
