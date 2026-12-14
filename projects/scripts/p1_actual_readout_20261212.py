#!/usr/bin/env python3
"""Replace P1 candidate patient inputs with actual semantic readout values.

The readout encoder columns come from the accepted fold-0 ordinary bank, so
the values are the actual model-input vocabulary for that fold.  Patients in
the test fold are shown with that train vocabulary; unseen test objects are
reported by the bank/readout diagnostics and are not invented here.
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT / "src", ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from field_graph.patient_readout import patient_readout_content  # noqa: E402

SNAPSHOTS = ROOT / "results/main_pipeline_32cancers_20261211/snapshots/research_content_fix2"
BANKS = ROOT / "results/main_pipeline_reconnect_20261212/banks_no_parent"
P1 = ROOT / "results/main_pipeline_reconnect_20261212/P1_患者对照表.csv"
OUT = ROOT / "results/main_pipeline_reconnect_20261212/P2_患者处理前后_20261212.csv"

GROUP_MAP = {
    "pathology_detail": {"pathology_detail"},
    "molecular_lab": {"molecular_lab"},
    "molecular_marker": {"molecular_marker"},
    "treatment_event": {"treatment_event"},
    "oca_record": {"oca_record"},
    "family_pedigree": {"family_pedigree"},
    "family_summary": {"family_summary"},
    "exposure": {"exposure"},
}
DIRECT_FIELDS = {
    "H1": ["diagnoses[].classification_of_tumor"],
    "H2": ["diagnoses[].ajcc_pathologic_stage"],
}


def snapshot_for(dataset: str):
    for path in SNAPSHOTS.glob("*/snapshot.json"):
        snapshot = json.loads(path.read_text(encoding="utf-8"))
        if snapshot.get("dataset") == dataset:
            return snapshot
    raise FileNotFoundError(dataset)


def bank_encoder(dataset: str) -> dict:
    candidates = [dataset, dataset.replace("_", "-"), dataset.replace("-", "_")]
    for candidate in candidates:
        path = BANKS / candidate / "fold0/groups_readout/readout_index.json"
        if path.is_file():
            index = json.loads(path.read_text(encoding="utf-8"))
            return {"columns": index["columns"], "width": index["width"]}
    raise FileNotFoundError(f"readout bank missing for {dataset}")


def main() -> int:
    rows = list(csv.DictReader(P1.open(encoding="utf-8-sig", newline="")))
    out_rows = []
    for row in rows:
        dataset = str(row["dataset"])
        patient = str(row["patient"])
        family = str(row["family"])
        snapshot = snapshot_for(dataset)
        actual = []
        note = ""
        if family in GROUP_MAP:
            encoder = bank_encoder(dataset)
            items = patient_readout_content(encoder, snapshot, patient)
            for item in items:
                if item["group"] not in GROUP_MAP[family]:
                    continue
                if item["R"] == "missing" and item["V"] is None:
                    continue
                actual.append({
                    "column": item["id"], "R": item["R"], "V": item["V"],
                    "multi_value": item["multi_value"],
                    "numeric_conflict": item["numeric_conflict"],
                })
        elif family in DIRECT_FIELDS:
            for field in DIRECT_FIELDS[family]:
                node = (snapshot.get("nodes") or {}).get(field)
                if node:
                    actual.append({
                        "field": field,
                        "R": node["R"].get(patient),
                        "V": node.get("V", {}).get(patient),
                    })
        elif family.startswith("diagnoses/object"):
            object_rows = (snapshot.get("object_rows") or {}).get(patient, [])
            actual.append({
                "object_rows": len(object_rows),
                "selected": sum(1 for item in object_rows if item.get("selected") == 1),
                "direct_nodes_present": sorted(
                    key for key in (snapshot.get("nodes") or {})
                    if key.startswith("diagnoses[].days_to_")
                )[:5],
            })
            note = "T0 content excludes future diagnosis objects; scalar E remains gated"
        elif family.startswith("follow_ups(imaging)"):
            actual.append({
                "pending_C_fields": list(snapshot.get("pending_C_fields") or []),
                "note": "imaging finding/result/type remain pending and are not in input",
            })
            note = "影像 A/B 未裁定，未进入本轮输入"
        out_rows.append({
            **row,
            "candidate_patient_input": "",
            "actual_readout": json.dumps(actual, ensure_ascii=False),
            "actual_source": "fold0 bank readout columns + current content" if family in GROUP_MAP else "current content nodes",
            "actual_note": note,
        })
    with OUT.open("w", encoding="utf-8-sig", newline="") as handle:
        columns = list(out_rows[0].keys())
        writer = csv.DictWriter(handle, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(out_rows)
    print(json.dumps({"status": "complete", "out": str(OUT), "rows": len(out_rows),
                      "with_actual": sum(1 for row in out_rows if row["actual_readout"] != "[]")},
                     ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
