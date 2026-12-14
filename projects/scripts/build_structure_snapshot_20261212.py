#!/usr/bin/env python3
"""Build a small structure view snapshot with scalar + semantic readout nodes.

The content snapshot remains unchanged.  This derived view materialises each
readout column as a field with R/V nodes so the existing pairwise structure
entry can consume object-family content.  Fold edges still use the fold train
support; no training or outcome-based column selection is performed here.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT / "src", ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from field_graph.data import load_snapshot  # noqa: E402
from field_graph.patient_readout import (  # noqa: E402
    fit_semantic_readout,
    readout_node_maps,
)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--per-group", type=int, default=2,
                        help="max readout columns kept per group in the smoke view")
    parser.add_argument("--all-columns", action="store_true",
                        help="keep all semantic readout columns (R3/R4 stats view)")
    args = parser.parse_args()
    snapshot = load_snapshot(args.snapshot)
    patients = [str(pid) for pid in snapshot["patients"]]
    encoder = fit_semantic_readout(snapshot, patients, categories=("D", "P", "M"))
    by_group: dict[str, list[dict]] = {}
    for column in encoder["columns"]:
        by_group.setdefault(column["group"], []).append(column)
    selected = []
    for group, columns in by_group.items():
        selected.extend(columns if args.all_columns else columns[: max(1, int(args.per_group))])
    selected_ids = {column["id"] for column in selected}
    nodes = {str(field): value for field, value in (snapshot.get("nodes") or {}).items()}
    nodes.update(readout_node_maps(encoder, snapshot, patients))
    nodes = {field: value for field, value in nodes.items() if field in snapshot.get("nodes") or field in selected_ids}
    fields = {field: value for field, value in (snapshot.get("fields") or {}).items()
              if field in (snapshot.get("nodes") or {})}
    for column in selected:
        fields[column["id"]] = {
            "category": column["component_category"],
            "role": "field",
            "field_kind": "group_column",
            "group": column["group"],
            "component": column["component"],
            "key": dict(column["key"]),
            "value_type": column["value_type"],
            "source_field": column["source_field"],
            "entity": column["classification_entity"],
            "field": column["classification_field"],
            "derived_coordinate": bool(column["derived_coordinate"]),
            "source": "semantic_readout_view",
        }
    provenance = dict(snapshot.get("provenance") or {})
    provenance.update({
        "field_pool_source": "derived_readout_view",
        "source_snapshot": str(args.snapshot),
        "note": "scalar nodes + selected semantic readout columns; no content change",
    })
    derived = {
        "schema": "field_graph.snapshot.v2",
        "dataset": snapshot.get("dataset"),
        "pool": snapshot.get("pool", "research"),
        "patients": patients,
        "labels": snapshot.get("labels"),
        "fields": fields,
        "nodes": nodes,
        "groups": {},
        "object_rows": {},
        "unknown_object_rows": [],
        "pending_C_fields": [],
        "folds": snapshot.get("folds"),
        "provenance": provenance,
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "snapshot.json").write_text(
        json.dumps(derived, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "status": "complete", "dataset": derived["dataset"],
        "scalar_fields": len(snapshot.get("nodes") or {}),
        "readout_columns": len(selected),
        "total_fields": len(fields),
        "out": str(args.out / "snapshot.json"),
    }, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
