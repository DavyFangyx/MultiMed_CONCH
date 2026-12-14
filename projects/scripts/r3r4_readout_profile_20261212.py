#!/usr/bin/env python3
"""R3/R4 statistics and a group-arm job list for semantic readout columns.

The derived all-columns snapshot is produced by
``build_structure_snapshot_20261212.py --all-columns``.  Statistics reuse the
existing ``discovery.r3r4.compute_field_stats`` implementation, so every new
readout column is a real R3/R4 field row.  The job list keeps the group as the
joint add/remove unit (``group_fields``) and points at the reconnect ordinary
banks; it is a dry-run list, no training.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT / "src", ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from discovery.r3r4 import MODEL_VIEWS, compute_field_stats, write_stats_bundle  # noqa: E402
from field_graph.data import load_snapshot  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--bank-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    snapshot = load_snapshot(args.snapshot)
    rows = compute_field_stats(snapshot)
    stats_dir = args.out / "stats"
    summary = write_stats_bundle(stats_dir, rows, source={
        "snapshot": str(args.snapshot),
        "encoding": "semantic_readout",
        "training": False,
        "queue": False,
    })
    group_of = {}
    for field, info in (snapshot.get("fields") or {}).items():
        if str(info.get("field_kind", "")) in {"group", "group_column"}:
            group_of[str(field)] = str(info.get("group") or "")
    groups = sorted(set(group_of.values()))
    dataset = str(snapshot.get("dataset"))
    content_snapshot = str((snapshot.get("provenance") or {}).get("source_snapshot") or "")
    tasks = []

    def _safe(value: str) -> str:
        import re
        text = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value))
        return text.strip("_")[:180]

    def add_task(field, group_fields, readout_columns, onehot_fields, example_column):
        for model, view, encoding in MODEL_VIEWS:
            model_encoding = "ordinary_r3" if view == "r_only" else "ordinary"
            banks = [str(args.bank_root / dataset / (f"fold{fold}" + ("_r3" if view == "r_only" else "")))
                     for fold in range(5)]
            missing = [path for path in banks
                       if not (Path(path) / "field_index.json").is_file()]
            run_name = f"{dataset}__{_safe(field)}__{model}__{view}"
            tasks.append({
                "dataset": dataset,
                "field": field,
                "group_fields": group_fields,
                "readout_columns": readout_columns,
                "example_column": example_column,
                "onehot_fields": onehot_fields,
                "snapshot": content_snapshot,
                "clinic_dir": str(Path(banks[0]) / "embeddings/pt"),
                "run_name": run_name,
                "output_dir": str(args.out / "runs" / run_name / model),
                # This job list is the research-pool view; it explicitly
                # declares management fields instead of silently dropping them.
                "allow_management_fields": True,
                "model": model,
                "view": view,
                "encoding": model_encoding,
                "n_folds": 5,
                "status": "ready" if not missing else "pending_bank",
                "bank_paths": ";".join(banks),
                "missing_banks": ";".join(missing),
            })

    # Scalar single-field arms: every non-group field in the stats has a task.
    for field, info in (snapshot.get("fields") or {}).items():
        if str(info.get("field_kind", "")) in {"group", "group_column"}:
            continue
        if field not in (snapshot.get("nodes") or {}):
            continue
        add_task(str(field), "", 0, json.dumps([str(field)], ensure_ascii=False), "")
    # Single-column readout arms: every new readout column gets its own task.
    for column in sorted(group_of):
        add_task(column, "", 1, json.dumps([column], ensure_ascii=False), column)
    # Group arms: the logical group remains a joint add/remove unit.
    for group in groups:
        group_rows = [field for field, owner in group_of.items() if owner == group]
        add_task(group, group, len(group_rows), "", group_rows[0] if group_rows else "")
    plan_dir = args.out / "plan"
    plan_dir.mkdir(parents=True, exist_ok=True)
    with (plan_dir / "job_plan.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(tasks[0]) if tasks else [
            "dataset", "field", "group_fields"], lineterminator="\n")
        writer.writeheader()
        writer.writerows(tasks)
    print(json.dumps({
        "status": "complete", "dataset": dataset,
        "stats_fields": len(rows),
        "readout_columns": len(group_of),
        "groups": groups,
        "job_tasks": len(tasks),
        "example_stats_row": next((row for row in rows if row["field"] in group_of), None),
        "example_job": tasks[0] if tasks else None,
    }, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
