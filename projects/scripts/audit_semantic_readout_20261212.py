#!/usr/bin/env python3
"""Audit patient-level semantic readout effects on all 32 content snapshots.

No training.  For each dataset, fit the readout on fold-0 training patients and
transform the complete fixed patient support; report design-level column
counts and per-family effect/error denominators (patients x columns), plus the
must-cover patient examples.
"""
from __future__ import annotations

import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT / "src", ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from field_graph.patient_readout import (  # noqa: E402
    fit_semantic_readout,
    patient_readout_content,
    semantic_readout_rows,
)

SNAPSHOTS = ROOT / "results/main_pipeline_32cancers_20261211/snapshots/research_content_fix2"
OUT = ROOT / "results/main_pipeline_reconnect_20261212"
EXAMPLES = {
    "TCGA-HNSC": ["TCGA-BA-4076", "TCGA-BA-A6DJ", "TCGA-CV-7247"],
    "TCGA-UCEC": ["TCGA-D1-A0ZP"],
    "TCGA-LIHC": ["TCGA-2Y-A9GS"],
    "TCGA_LIHC": ["TCGA-2Y-A9GS"],
    "TCGA-LAML": ["TCGA-AB-2810", "TCGA-AB-2803", "TCGA-AB-2866"],
    "TCGA-BRCA": ["TCGA-AR-A2LR"],
    "TCGA-BLCA": ["TCGA-DK-AA74", "TCGA-GC-A3WC", "TCGA-BA-4075", "TCGA-4Z-AA7M"],
    "TCGA-CESC": ["TCGA-2W-A8YY"],
    "TCGA-SARC": ["TCGA-DX-A23U"],
}

GROUP_ORDER = [
    "pathology_detail", "treatment_event", "molecular_marker", "molecular_lab",
    "oca_record", "family_pedigree", "family_summary", "exposure",
]


def main() -> int:
    rows = []
    example_rows = []
    for snap_path in sorted(SNAPSHOTS.glob("*/snapshot.json")):
        snapshot = json.loads(snap_path.read_text(encoding="utf-8"))
        dataset = str(snapshot.get("dataset"))
        patients = [str(pid) for pid in snapshot.get("patients", [])]
        train = [str(pid) for pid in snapshot["folds"][0]["train"]]
        encoder = fit_semantic_readout(snapshot, train, categories=("D", "P", "M"))
        transformed = semantic_readout_rows(encoder, snapshot, patients)
        columns = encoder["columns"]
        by_group: dict[str, list[dict]] = defaultdict(list)
        for column in columns:
            by_group[column["group"]].append(column)
        # patient-level support and flag counts per group
        group_support = Counter()
        group_multi = Counter()
        group_conflict = Counter()
        group_unavailable = Counter()
        group_missing_key = Counter()
        for idx, column in enumerate(columns):
            if any(transformed["rows"][row_index, idx, 0] == 1.0 for row_index in range(len(patients))):
                group_support[column["group"]] += 1
            if "@unspecified" in column["id"] or "@site=unspecified" in column["id"]:
                group_missing_key[column["group"]] += 1
        report: dict = {}
        # re-run with report to get patient-level flags per column
        transformed = semantic_readout_rows(encoder, snapshot, patients, report=report)
        for cid, payload in report.items():
            group = next(column["group"] for column in columns if column["id"] == cid)
            group_multi[group] += len(payload.get("multi_value_patients") or [])
            group_conflict[group] += len(payload.get("numeric_conflict_patients") or [])
            group_unavailable[group] += len(payload.get("unavailable_patients") or [])
        ts = transformed["diagnostics"].get("treatment_selection") or {}
        for group in GROUP_ORDER:
            group_columns = by_group.get(group, [])
            rows.append({
                "dataset": dataset,
                "group": group,
                "patients": len(patients),
                "train_patients": len(train),
                "columns": len(group_columns),
                "columns_with_support": group_support.get(group, 0),
                "columns_missing_key_bucket": group_missing_key.get(group, 0),
                "multi_value_patient_columns": group_multi.get(group, 0),
                "numeric_conflict_patient_columns": group_conflict.get(group, 0),
                "unavailable_patient_columns": group_unavailable.get(group, 0),
                "unseen_value_occurrences": (transformed["diagnostics"].get("unseen_values") or {}).get(group, 0),
                "treatment_multi_event_selected": ts.get("multi_event_selected", 0) if group == "treatment_event" else 0,
                "treatment_multi_event_unresolved": ts.get("multi_event_unresolved", 0) if group == "treatment_event" else 0,
            })
        wanted = EXAMPLES.get(dataset, [])
        content = {pid: patient_readout_content(encoder, snapshot, pid) for pid in wanted}
        for pid in wanted:
            for item in content[pid]:
                if item["R"] == "missing" and item["V"] is None and not item.get("unavailable_reason"):
                    continue
                example_rows.append({
                    "dataset": dataset,
                    "patient": pid,
                    "group": item["group"],
                    "column": item["id"],
                    "R": item["R"],
                    "V": json.dumps(item["V"], ensure_ascii=False),
                    "multi_value": item["multi_value"],
                    "numeric_conflict": json.dumps(item["numeric_conflict"], ensure_ascii=False),
                    "unavailable_reason": item.get("unavailable_reason") or "",
                    "unavailable_values": json.dumps(item.get("unavailable_values"), ensure_ascii=False),
                })
        print(dataset, "columns", len(columns), "patients", len(patients), flush=True)
    (OUT / "P2_语义处理效果_20261212.csv").write_text(
        _csv_text([
            "dataset", "group", "patients", "train_patients", "columns",
            "columns_with_support", "columns_missing_key_bucket",
            "multi_value_patient_columns", "numeric_conflict_patient_columns",
            "unavailable_patient_columns", "unseen_value_occurrences",
            "treatment_multi_event_selected", "treatment_multi_event_unresolved",
        ], rows), encoding="utf-8-sig")
    (OUT / "补充材料").mkdir(exist_ok=True)
    (OUT / "补充材料/P2_患者读出实例_20261212.csv").write_text(
        _csv_text(["dataset", "patient", "group", "column", "R", "V",
                   "multi_value", "numeric_conflict", "unavailable_reason",
                   "unavailable_values"], example_rows),
        encoding="utf-8-sig")
    print("wrote", OUT / "P2_语义处理效果_20261212.csv", "rows", len(rows),
          "examples", len(example_rows))
    return 0


def _csv_text(columns, rows) -> str:
    import io
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=list(columns), extrasaction="ignore",
                            lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({column: row.get(column, "") for column in columns})
    return buffer.getvalue()


if __name__ == "__main__":
    raise SystemExit(main())
