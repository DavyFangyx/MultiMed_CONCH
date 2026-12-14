#!/usr/bin/env python3
"""Summarize the 32-cancer experiment-2 pairwise structure run (2026-12-12).

Reads the derived structure views and pairwise outputs only.  Produces:
  - per_dataset_structure_summary.csv
  - structure_reads/*.csv (merged reuse of the pairwise tables, with provenance)
  - validation.json
No outcome, fold-label, model or feature input is read here.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "results" / "experiment2_structure_20261212"
VIEWS = BASE / "views"
PAIRWISE = BASE / "pairwise"
READS = BASE / "structure_reads"
TSS = "field_signal_03_tss_code"


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def write_csv(path: Path, rows: list[dict], columns: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in columns})


def main() -> int:
    datasets = sorted(p.name for p in VIEWS.iterdir() if (p / "snapshot.json").exists())
    summary_rows, validation, errors = [], [], []
    merged = {key: [] for key in (
        "nodes", "equivalence_classes", "equivalence_nodes", "derivation_edges",
        "missing_blocks", "center_fingerprints", "edge_channel_counts")}
    totals = dict(fields=0, edges=0, nodes_r=0, nodes_v=0, multi_classes=0,
                  multi_class_nodes=0, derivation_edges=0, missing_blocks=0,
                  center_rows=0, center_supported=0)
    for ds in datasets:
        view_path = VIEWS / ds / "snapshot.json"
        view = json.loads(view_path.read_text(encoding="utf-8"))
        target = PAIRWISE / ds / ds
        required = ["structure.json", "nodes.csv", "edges.csv",
                    "equivalence_classes.csv", "derivation_edges.csv",
                    "missing_blocks.csv", "center_fingerprints.csv", "supports.json"]
        missing = [name for name in required if not (target / name).exists()]
        if missing:
            errors.append(f"{ds}: missing pairwise outputs {missing}")
            validation.append(dict(dataset=ds, status="failed", missing=missing))
            continue
        structure = json.loads((target / "structure.json").read_text(encoding="utf-8"))
        nodes = read_csv(target / "nodes.csv")
        edges = read_csv(target / "edges.csv")
        classes = read_csv(target / "equivalence_classes.csv")
        derivations = read_csv(target / "derivation_edges.csv")
        missing_blocks = read_csv(target / "missing_blocks.csv")
        center = read_csv(target / "center_fingerprints.csv")

        n_fields = len(nodes) // 2
        n_r = sum(row["channel"] == "R" for row in nodes)
        n_v = sum(row["channel"] == "V" for row in nodes)
        bound = 4 * n_fields * (n_fields - 1)
        support_values = [int(row["support_n"]) for row in edges]
        checks = {
            "snapshot_fields_equal_view_nodes": len(view["fields"]) == len(view["nodes"]),
            "fields_equal_summary": n_fields == int(structure["fields"]) == len(view["nodes"]),
            "nodes_are_r_v_pairs": n_r == n_v == n_fields,
            "edge_count_equals_4n_n_minus_1": len(edges) == bound == int(structure["directed_edges"]),
            "edge_count_within_bound": len(edges) <= bound,
            "every_edge_has_support_n": all(row.get("support_n", "") != "" for row in edges),
            "status_complete": structure.get("status") == "complete",
        }
        ds_ok = all(checks.values())
        if not ds_ok:
            errors.append(f"{ds}: validation failed {checks}")
        multi = [row for row in classes if len(json.loads(row["nodes"])) > 1]
        center_supported = sum(row["support_sufficient"] == "True" for row in center)
        tss_v = next((row for row in nodes if row["node"] == TSS + ":V"), None)
        tss_r = next((row for row in nodes if row["node"] == TSS + ":R"), None)
        summary_rows.append({
            "dataset": ds,
            "patients": len(view["patients"]),
            "fields": n_fields,
            "edges": len(edges),
            "nodes_R": n_r,
            "nodes_V": n_v,
            "edge_support_min": min(support_values),
            "edge_support_max": max(support_values),
            "tss_R_support": tss_r["support_n"] if tss_r else "absent",
            "tss_V_support": tss_v["support_n"] if tss_v else "absent",
            "tss_V_states": tss_v["n_states"] if tss_v else "absent",
            "tss_V_min_state": tss_v["min_state_count"] if tss_v else "absent",
            "equivalence_classes_total": len(classes),
            "equivalence_classes_multi": len(multi),
            "equivalence_nodes_multi": sum(len(json.loads(row["nodes"])) for row in multi),
            "derivation_edges": len(derivations),
            "missing_blocks": len(missing_blocks),
            "center_fingerprint_rows": len(center),
            "center_support_sufficient_rows": center_supported,
            "status": "complete" if ds_ok else "failed",
        })
        validation.append(dict(dataset=ds, status="complete" if ds_ok else "failed", **checks,
                               snapshot_fields=len(view["fields"]),
                               snapshot_nodes=len(view["nodes"]), fields=n_fields,
                               nodes_R=n_r, nodes_V=n_v, edges=len(edges), edge_bound=bound))
        totals["fields"] += n_fields
        totals["edges"] += len(edges)
        totals["nodes_r"] += n_r
        totals["nodes_v"] += n_v
        totals["multi_classes"] += len(multi)
        totals["multi_class_nodes"] += sum(len(json.loads(row["nodes"])) for row in multi)
        totals["derivation_edges"] += len(derivations)
        totals["missing_blocks"] += len(missing_blocks)
        totals["center_rows"] += len(center)
        totals["center_supported"] += center_supported
        for row in nodes:
            merged["nodes"].append({"dataset": ds, **row})
            field, channel = row["node"].rsplit(":", 1)
            merged["equivalence_nodes"].append(dict(dataset=ds, node=row["node"],
                                                    field=field, channel=channel,
                                                    support_n=row["support_n"]))
        for row in classes:
            members = json.loads(row["nodes"])
            merged["equivalence_classes"].append({"dataset": ds, **row, "class_size": len(members)})
        for row in derivations:
            merged["derivation_edges"].append({"dataset": ds, **row})
        for row in missing_blocks:
            members = json.loads(row["fields"])
            merged["missing_blocks"].append({"dataset": ds, **row, "block_size": len(members)})
        for row in center:
            source_field, source_channel = row["source"].rsplit(":", 1)
            merged["center_fingerprints"].append({
                "dataset": ds, **row, "source_field": source_field,
                "source_channel": source_channel,
                "reverse_estimable": row["s_tss_to_field"] != "",
                "support_flag": "sufficient" if row["support_sufficient"] == "True" else "insufficient_support",
            })
        for pair_type in ("RR", "RV", "VR", "VV"):
            subset = [row for row in edges
                      if row["source"].rsplit(":", 1)[1] == pair_type[0]
                      and row["target"].rsplit(":", 1)[1] == pair_type[1]]
            merged["edge_channel_counts"].append({
                "dataset": ds, "pair_type": pair_type, "edges": len(subset),
                "estimable": sum(row["s"] != "" for row in subset),
                "undefined_target": sum(row["status"] == "constant_target" for row in subset),
                "insufficient_pair_support": sum(row["status"] == "insufficient_support" for row in subset),
                "support_sufficient_edges": sum(row["support_sufficient"] == "True" for row in subset),
            })
    status = "complete" if not errors and len(datasets) == 32 else "partial"
    write_csv(BASE / "per_dataset_structure_summary.csv", summary_rows,
              list(summary_rows[0]) if summary_rows else ["dataset"])
    columns = {
        "nodes": ["dataset", "node", "field", "channel", "category", "support_n",
                  "support_id", "n_states", "min_state_count", "representation",
                  "boundaries", "schema_type", "support_flag"],
        "equivalence_classes": ["dataset", "class_id", "nodes", "support_id", "class_size"],
        "equivalence_nodes": ["dataset", "node", "field", "channel", "support_n"],
        "derivation_edges": ["dataset", "source", "target", "support_n", "support_id",
                             "coverage", "support_sufficient", "same_defined_support",
                             "status", "F", "permutation_F", "s", "H_target",
                             "min_state_count", "source_class", "target_class", "reverse_s"],
        "missing_blocks": ["dataset", "block_id", "fields", "block_size"],
        "center_fingerprints": ["dataset", "source", "source_field", "source_channel",
                                "target", "support_n", "support_id", "coverage",
                                "support_sufficient", "support_flag", "same_defined_support",
                                "status", "F", "permutation_F", "s", "H_target",
                                "min_state_count", "s_tss_to_field", "F_tss_to_field",
                                "reverse_estimable"],
        "edge_channel_counts": ["dataset", "pair_type", "edges", "estimable",
                                "undefined_target", "insufficient_pair_support",
                                "support_sufficient_edges"],
    }
    for key, rows in merged.items():
        write_csv(READS / (key + ".csv"), rows, columns[key])
    source_notes = (
        "# structure_reads 来源说明\n\n"
        "本目录全部表直接复用 pairwise 主干的 `nodes.csv`、`equivalence_classes.csv`、"
        "`derivation_edges.csv`、`missing_blocks.csv`、`center_fingerprints.csv` 与 `edges.csv` 通道计数，"
        "按数据集拼接并补充 dataset / 解析列与计数列；没有重新计算或改动阈值。\n\n"
        "- 等价类：相同支持集上双向 F=1、双向 s>=0.95，且支持人数>=20、每状态>=5；"
        "`equivalence_classes.csv` 含单节点类，`class_size>1` 才是合并类。\n"
        "- 派生链：相同支持集上正向 F=1 且 s>=0.95、反向 F<1。\n"
        "- 缺失块：按完全相同且非常数的 R 缺失掩码分组（占位词/未记录视为无实值）。\n"
        "- 中心指纹：pairwise 以 TSS:V 为目标节点的边；`s` 为字段/列节点→TSS:V，"
        "`s_tss_to_field` 为 TSS:V→字段/列节点；支持人数与 insufficient_support 标记均保留。\n"
        "- 来源：`results/experiment2_structure_20261212/pairwise/<dataset>/<dataset>/`；"
        "脚本 `scripts/summarize_experiment2_structure_20261212.py`。\n"
    )
    (READS / "来源说明.md").write_text(source_notes, encoding="utf-8")
    report = {
        "status": status,
        "datasets_total": len(datasets),
        "datasets_complete": sum(row["status"] == "complete" for row in summary_rows),
        "totals": totals,
        "checks": {
            "all_datasets_present": len(datasets) == 32,
            "per_dataset_validation": validation,
        },
        "errors": errors,
        "scope": {
            "outcomes_used": False, "models_trained": False,
            "encoded_features_used": False, "columns_deleted": False,
            "note": "pairwise s on all scalar + semantic readout columns; thresholds are display rules only",
        },
    }
    (BASE / "validation.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": status, "datasets": len(datasets),
                      "totals": totals, "errors": errors}, ensure_ascii=False))
    return 0 if status == "complete" else 2


if __name__ == "__main__":
    raise SystemExit(main())
