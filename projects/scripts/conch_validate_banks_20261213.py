#!/usr/bin/env python3
"""Validate the 32-cancer x 5-fold CONCH prompt banks.

Checks per bank: prompt schema/row layout, scalar+readout field identity and
source/category, patient support against the ordinary bank, pt shapes/finite
values, R-row presence, V-missing zero rows/masks, and a sampled R state
comparison against the ordinary fold matrix.  Updates the batch main table's
``load_status`` column.  It does not modify any bank and does not train.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
for _path in (ROOT / "src", ROOT):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from field_graph.data import load_snapshot  # noqa: E402
from field_graph.patient_readout import R_STATES, patient_readout_content  # noqa: E402
from discovery.inventory_bank import physical_rows  # noqa: E402

R_STATE_RE = re.compile(r"\bis (observed|placeholder|missing|no_valid_value)\.$")


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _sample(items: list[Any], count: int) -> list[Any]:
    if len(items) <= count:
        return list(items)
    step = max(1, len(items) // count)
    return list(items[::step])[:count]


def _validate_bank(bank_dir: Path, ordinary_root: Path, snapshot_root: Path,
                   sample_patients: int, sample_columns: int) -> dict[str, Any]:
    folder = bank_dir.name
    dataset = bank_dir.parent.name
    view = "r_only" if folder.endswith("_r3") else "full"
    fold = int(folder.split("_")[0].replace("fold", ""))
    errors: list[str] = []
    index_path = bank_dir / "field_index.json"
    if not index_path.is_file():
        return {"dataset": dataset, "fold": fold, "view": view,
                "load_status": "failed", "error": "field_index missing"}
    index = _load_json(index_path)
    ordinary_dir = ordinary_root / dataset / folder
    ordinary_index = _load_json(ordinary_dir / "field_index.json")
    readout_index_path = ordinary_dir / "groups_readout" / "readout_index.json"
    readout_index = _load_json(readout_index_path)
    snapshot = load_snapshot(snapshot_root / dataset / "snapshot.json")

    fields = [str(field) for field in index.get("fields") or []]
    scalar_fields = [str(field) for field in index.get("scalar_fields") or []]
    column_ids = [str(field) for field in index.get("readout_columns") or []]
    patients = [str(pid) for pid in index.get("patients") or []]
    if fields != scalar_fields + column_ids:
        errors.append("fields order is not scalar_fields + readout_columns")
    if index.get("encoding") != "prompt":
        errors.append(f"encoding is {index.get('encoding')!r}, not prompt")
    if index.get("embed_dim") != 512:
        errors.append(f"embed_dim is {index.get('embed_dim')!r}, not 512")
    if int(index.get("rows_per_field") or 0) != (1 if view == "r_only" else 2):
        errors.append("rows_per_field disagrees with view")
    layout = index.get("row_layout") or {}
    expected_kind = "field_rows" if view == "r_only" else "field_channel_rows"
    if layout.get("kind") != expected_kind:
        errors.append(f"row_layout kind {layout.get('kind')!r} != {expected_kind!r}")
    if int(index.get("n_rows") or 0) != (int(index.get("n_fields") or 0) *
                                         (1 if view == "r_only" else 2)):
        errors.append("n_rows disagrees with n_fields/view")
    if not index.get("subset_idx"):
        errors.append("subset_idx is empty")
    if not (index.get("inventory") or {}).get("inventory_dir"):
        errors.append("inventory provenance missing")
    ordinary_patients = {str(pid) for pid in ordinary_index.get("patients") or []}
    if set(patients) != ordinary_patients:
        errors.append(f"patient support differs from ordinary bank "
                      f"(prompt {len(patients)}, ordinary {len(ordinary_patients)})")
    ordinary_formal = {str(field) for field in
                       (ordinary_index.get("formal_view_fields")
                        or ordinary_index.get("fields") or [])}
    missing_scalar = [field for field in scalar_fields if field not in ordinary_formal]
    if missing_scalar:
        errors.append(f"scalar fields not in ordinary formal view: {missing_scalar[:10]}")
    meta = index.get("semantic_readout") or {}
    meta_columns = [str(field) for field in (meta.get("columns") or [])]
    if meta_columns != column_ids:
        errors.append("semantic_readout columns differ from readout_columns")
    categories = {str(field): str(value) for field, value in (meta.get("categories") or {}).items()}
    sources = {str(field): str(value) for field, value in (meta.get("sources") or {}).items()}
    actual = {str(column["id"]): column for column in readout_index.get("columns") or []}
    missing_columns = [field for field in column_ids if field not in actual]
    if missing_columns:
        errors.append(f"readout columns absent from ordinary readout index: {missing_columns[:10]}")
    bad_categories = [field for field in column_ids
                      if str(actual.get(field, {}).get("component_category")) not in {"D", "P"}]
    if bad_categories:
        errors.append(f"readout columns outside D/P: {bad_categories[:10]}")
    category_mismatch = [field for field in column_ids
                         if categories.get(field)
                         != str(actual.get(field, {}).get("component_category"))]
    if category_mismatch:
        errors.append(f"readout categories disagree: {category_mismatch[:10]}")
    source_mismatch = [field for field in column_ids
                       if sources.get(field) != str(actual.get(field, {}).get("source_field") or "")]
    if source_mismatch:
        errors.append(f"readout sources disagree: {source_mismatch[:10]}")
    field_categories = {str(field): str(value)
                        for field, value in (index.get("field_categories") or {}).items()}
    bad_field_categories = [field for field in fields
                            if field_categories.get(field) not in {"D", "P"}]
    if bad_field_categories:
        errors.append(f"field_categories outside D/P: {bad_field_categories[:10]}")
    pt_dir = bank_dir / "embeddings" / "pt"
    missing_pt = [pid for pid in patients if not (pt_dir / f"{pid}.pt").is_file()]
    if missing_pt:
        errors.append(f"missing pt files: {missing_pt[:10]}")
    sentences_path = bank_dir / "metadata" / "sentences.json"
    sentences = _load_json(sentences_path).get("sentences") if sentences_path.is_file() else {}

    ordinary_rows = np.load(ordinary_dir / "groups_readout" / "patient_rows.npz",
                            allow_pickle=True)
    ordinary_r_width = int(readout_index.get("r_width") or 3)
    ordinary_column_ids = [str(value) for value in ordinary_rows["column_ids"]]
    ordinary_patient_ids = [str(value) for value in ordinary_rows["patients"]]
    ordinary_matrix = np.asarray(ordinary_rows["rows"])
    ordinary_patient_index = {pid: i for i, pid in enumerate(ordinary_patient_ids)}
    ordinary_column_index = {cid: i for i, cid in enumerate(ordinary_column_ids)}
    n_rows = int(index.get("n_rows") or 0)
    sample_pids = _sample(patients, sample_patients)
    sample_cids = _sample(column_ids, sample_columns)
    for pid in sample_pids:
        path = pt_dir / f"{pid}.pt"
        if not path.is_file():
            continue
        payload = torch.load(path, map_location="cpu", weights_only=False)
        matrix = payload.get("matrix")
        mask = payload.get("mask")
        if matrix is None or tuple(matrix.shape) != (n_rows, 512):
            errors.append(f"{pid}: matrix shape {None if matrix is None else tuple(matrix.shape)} != {(n_rows, 512)}")
            continue
        if not bool(torch.isfinite(matrix).all()):
            errors.append(f"{pid}: non-finite matrix")
        if mask is None or int(torch.as_tensor(mask).numel()) != n_rows:
            errors.append(f"{pid}: mask length mismatch")
            continue
        mask = torch.as_tensor(mask).bool().reshape(-1)
        if not bool(mask[0::2].all()):
            errors.append(f"{pid}: R rows have mask=False")
        if view != "r_only":
            v_mask = payload.get("v_mask")
            if v_mask is None or not bool(torch.equal(torch.as_tensor(v_mask).bool(),
                                                      mask[1::2])):
                errors.append(f"{pid}: v_mask disagrees with V rows")
        for column_id in sample_cids:
            rows = physical_rows(index, [column_id])
            if not rows:
                continue
            r_row = rows[0]
            sentence = (sentences.get(f"{column_id}:R") or {}).get(pid, "")
            match = R_STATE_RE.search(str(sentence))
            if not match:
                errors.append(f"{pid}:{column_id}: R sentence has no model R state token")
                continue
            state_name = match.group(1)
            if column_id not in ordinary_column_index or pid not in ordinary_patient_index:
                errors.append(f"{pid}:{column_id}: absent from ordinary fold matrix")
                continue
            ordinary_state = ordinary_matrix[ordinary_patient_index[pid],
                                              ordinary_column_index[column_id]]
            if ordinary_r_width <= 1:
                expected = 1.0 if state_name == "observed" else 0.0
                actual = float(ordinary_state[0])
                if actual != expected:
                    errors.append(f"{pid}:{column_id}: R state disagrees with ordinary")
            else:
                if state_name == "no_valid_value":
                    errors.append(f"{pid}:{column_id}: two-state R on three-state ordinary bank")
                    continue
                expected = R_STATES.index(state_name)
                state_row = ordinary_state[:3]
                if int(np.argmax(state_row)) != expected or float(state_row[expected]) != 1.0:
                    errors.append(f"{pid}:{column_id}: R state disagrees with ordinary")
            if view != "r_only":
                v_rows = rows[1:]
                has_v = bool((sentences.get(f"{column_id}:V") or {}).get(pid))
                for v_row in v_rows:
                    all_zero = bool(torch.all(matrix[v_row] == 0))
                    if has_v and not bool(mask[v_row]):
                        errors.append(f"{pid}:{column_id}: V sentence exists but mask=False")
                    if not has_v and (not all_zero or bool(mask[v_row])):
                        errors.append(f"{pid}:{column_id}: missing V is not zero/masked")
    return {
        "dataset": dataset, "fold": fold, "view": view,
        "n_fields": len(fields), "n_scalar_fields": len(scalar_fields),
        "n_readout_columns": len(column_ids), "n_patients": len(patients),
        "n_rows": n_rows, "embed_dim": index.get("embed_dim"),
        "load_status": "loaded" if not errors else "failed",
        "error": " | ".join(errors[:6]),
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bank-root", type=Path,
                        default=ROOT / "results" / "conch_banks_20261213")
    parser.add_argument("--ordinary-root", type=Path,
                        default=ROOT / "results" / "main_pipeline_reconnect_20261212" / "banks_no_parent")
    parser.add_argument("--snapshot-root", type=Path,
                        default=ROOT / "results" / "main_pipeline_32cancers_20261211" / "snapshots" / "research_content_fix2")
    parser.add_argument("--datasets", default=None)
    parser.add_argument("--sample-patients", type=int, default=8)
    parser.add_argument("--sample-columns", type=int, default=8)
    parser.add_argument("--table", type=Path, default=None)
    args = parser.parse_args(argv)
    bank_root = Path(args.bank_root)
    datasets = ([value.strip() for value in args.datasets.split(",") if value.strip()]
                if args.datasets else sorted(path.name for path in bank_root.iterdir()
                                             if path.is_dir() and path.name.startswith("TCGA")))
    rows: list[dict[str, Any]] = []
    for dataset in datasets:
        for bank_dir in sorted((bank_root / dataset).glob("fold*")):
            if not bank_dir.is_dir():
                continue
            try:
                rows.append(_validate_bank(
                    bank_dir, Path(args.ordinary_root), Path(args.snapshot_root),
                    args.sample_patients, args.sample_columns))
            except Exception as exc:  # pragma: no cover - diagnostic
                folder = bank_dir.name
                rows.append({
                    "dataset": dataset,
                    "fold": int(folder.split("_")[0].replace("fold", "")),
                    "view": "r_only" if folder.endswith("_r3") else "full",
                    "load_status": "failed", "error": repr(exc),
                })
            print(json.dumps(rows[-1], ensure_ascii=False), flush=True)
    summary = {
        "schema": "field_graph.conch_bank_validation.v1",
        "n_banks": len(rows),
        "loaded": sum(1 for row in rows if row["load_status"] == "loaded"),
        "failed": sum(1 for row in rows if row["load_status"] != "loaded"),
        "rows": rows,
    }
    (bank_root / "validation_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    table_path = Path(args.table) if args.table else bank_root / "Main_CONCH编码准备与五折接通.csv"
    if table_path.is_file():
        with table_path.open("r", encoding="utf-8-sig", newline="") as handle:
            table_rows = list(csv.DictReader(handle))
        fieldnames = list(table_rows[0]) if table_rows else []
        status = {(row["dataset"], int(row["fold"]), row["view"]): row
                  for row in rows if row.get("fold") is not None}
        for row in table_rows:
            key = (row.get("dataset"), int(row.get("fold", -1)), row.get("view"))
            if key in status:
                row["load_status"] = status[key]["load_status"]
                if status[key].get("error"):
                    row["error"] = status[key]["error"]
        with table_path.open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
            writer.writeheader()
            writer.writerows(table_rows)
    print(json.dumps({"validation": str(bank_root / "validation_summary.json"),
                      "loaded": summary["loaded"], "failed": summary["failed"]},
                     ensure_ascii=False))
    return 0 if summary["failed"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
