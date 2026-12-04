#!/usr/bin/env python3
"""Build inventory-driven Field Banks with the R/V encoding protocol.

``prompt`` mode
  One CONCH sentence per logical field and channel.  Every field has an R row
  (record state) and a V row (real value).  A missing V is a zero row with
  ``mask=False``.  The bank ``field_index.json`` writes the physical row map.

``onehot`` mode
  One row per logical field, with an R block, a V block and a gate column.
  The encoder is fitted on the explicitly supplied training patients only;
  test-only categories map to ``__OTHER__`` and never extend the vocabulary.

Both modes require a snapshot built from the accepted inventory and the
matching policy version.  There is no fallback to the old kept_fields bank.

Usage (projects/ root):
  python scripts/build_inventory_field_bank.py prompt \
    --snapshots-dir results/field_pool_snapshots_20261202_RSTATE/research \
    --datasets TCGA-SKCM --fields diagnoses[].clark_level,diagnoses[].prior_treatment \
    --allow-partial

  python scripts/build_inventory_field_bank.py onehot \
    --snapshots-dir results/field_pool_snapshots_20261202_RSTATE/research \
    --datasets TCGA-SKCM --fit-fold 0
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

ROOT = Path(__file__).resolve().parents[1]
for _path in (ROOT / "src", ROOT):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from common.field_policy import POOL_POLICY_VERSION  # noqa: E402
from common.paths import dataset_inventory_field_bank_dir, require_landmark_tag  # noqa: E402
from discovery.inventory_bank import (  # noqa: E402
    ENCODING_PROTOCOL_VERSION,
    ONEHOT_FAMILY,
    PROMPT_FAMILY,
    SCHEMA,
    assert_onehot_layout,
    assert_onehot_r_layout,
    assert_prompt_layout,
    assert_prompt_r_layout,
    onehot_r_layout,
    onehot_r_rows_from_encoder,
    onehot_rows_from_encoder,
    onehot_rv_layout,
    prompt_patient_matrix,
    prompt_r_patient_matrix,
    prompt_r_layout,
    prompt_rv_layout,
    select_fields,
)
from field_graph.data import load_snapshot  # noqa: E402


def _write_json(path: Path, payload: Any, *, overwrite: bool = False) -> None:
    text = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
    if path.exists() and not overwrite:
        if path.read_text(encoding="utf-8") == text:
            return
        raise FileExistsError(f"refusing to overwrite different existing output: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _write_csv(path: Path, columns: Sequence[str], rows: Sequence[dict[str, Any]], *,
               overwrite: bool = False) -> None:
    import io

    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=list(columns), extrasaction="ignore", lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({column: row.get(column, "") for column in columns})
    text = buffer.getvalue()
    if path.exists() and not overwrite:
        if path.read_text(encoding="utf-8-sig") == text:
            return
        raise FileExistsError(f"refusing to overwrite different existing output: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8-sig")


def _snapshot_for(dataset: str, args) -> dict[str, Any]:
    path = Path(args.snapshot) if args.snapshot else Path(args.snapshots_dir) / dataset / "snapshot.json"
    if not path.is_file():
        raise FileNotFoundError(f"snapshot missing: {path}")
    snapshot = load_snapshot(path)
    snapshot["_loaded_from"] = str(path)
    return snapshot


def _fields(snapshot: dict[str, Any], raw_fields: str | None, *, allow_partial: bool) -> list[str]:
    return select_fields(
        [str(field) for field in snapshot.get("fields", {})],
        raw_fields,
        allow_partial=allow_partial,
    )


def _inventory_metadata(snapshot: dict[str, Any], fields: Sequence[str]) -> dict[str, Any]:
    provenance = snapshot.get("provenance") or {}
    return {
        "inventory_dir": provenance.get("inventory_dir", ""),
        "inventory_pool": provenance.get("inventory_pool", ""),
        "inventory_policy_version": provenance.get("inventory_policy_version", ""),
        "inventory_fields": [str(field) for field in fields],
    }


def _load_fit_ids(snapshot: dict[str, Any], args) -> list[str]:
    patients = [str(pid) for pid in snapshot.get("patients", [])]
    if args.fit_fold is not None:
        fold = list(snapshot.get("folds") or [])[int(args.fit_fold)]
        fit_ids = [str(pid) for pid in fold["train"]]
    elif args.fit_patients:
        path = Path(args.fit_patients)
        if not path.is_file():
            raise FileNotFoundError(f"fit patient file missing: {path}")
        if path.suffix.lower() == ".csv":
            with path.open("r", encoding="utf-8-sig", newline="") as handle:
                reader = csv.DictReader(handle)
                column = next((name for name in ("case_id", "patient_id", "submitter_id")
                               if name in (reader.fieldnames or [])), None)
                if column is None:
                    raise ValueError(f"fit patient CSV lacks case_id/patient_id column: {path}")
                fit_ids = [str(row[column]).strip() for row in reader if str(row.get(column, "")).strip()]
        else:
            fit_ids = [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    elif args.fit_all_patients:
        fit_ids = patients
    else:
        raise ValueError(
            "one-hot banks require --fit-fold, --fit-patients, or an explicit "
            "--fit-all-patients diagnostic run; refusing a full-cohort default"
        )
    unknown = sorted(set(fit_ids) - set(patients))
    if unknown:
        raise ValueError(f"fit patients absent from snapshot: {unknown[:20]}")
    if not fit_ids:
        raise ValueError("fit patient list is empty")
    return list(dict.fromkeys(fit_ids))


def _prompt_command(args) -> int:
    snapshot = _snapshot_for(args.dataset, args)
    fields = _fields(snapshot, args.fields, allow_partial=args.allow_partial)
    from field_graph.prediction import encode_snapshot_features, encoding_manifest

    encoded = encode_snapshot_features(
        snapshot, checkpoint=args.ckpt, batch_size=args.batch_size, fields=fields,
        r_only=args.r_only, r_projection=args.r_projection,
    )
    features = encoded.get("features") or {}
    patients = [str(pid) for pid in encoded.get("patients", [])]
    if not patients:
        raise ValueError("snapshot has no patients")
    bank_version = "r3" if args.r_only else ENCODING_PROTOCOL_VERSION
    out_dir = Path(args.out) if args.out else dataset_inventory_field_bank_dir(
        snapshot["dataset"], "prompt", args.expected_policy_version,
        snapshot.get("pool", "research"), args.landmark_tag,
        bank_version=bank_version, fit_tag="nofit",
    )
    index_path = out_dir / "field_index.json"
    if index_path.exists() and not args.overwrite:
        raise FileExistsError(f"bank index exists; pass --overwrite to rebuild: {index_path}")

    import torch

    pt_dir = out_dir / "embeddings" / "pt"
    pt_dir.mkdir(parents=True, exist_ok=True)
    dims = set()
    n_rows = len(fields) if args.r_only else 2 * len(fields)
    for pid in patients:
        if args.r_only:
            matrix, mask = prompt_r_patient_matrix(features, fields, pid)
        else:
            matrix, mask = prompt_patient_matrix(features, fields, pid)
        dims.add(int(matrix.shape[1]))
        payload = {
            "matrix": torch.from_numpy(matrix),
            "mask": torch.from_numpy(mask),
            "patient_id": pid,
        }
        if not args.r_only:
            payload["v_mask"] = torch.from_numpy(mask[1::2].copy())
        torch.save(payload, pt_dir / f"{pid}.pt")
    if len(dims) != 1:
        raise ValueError(f"inconsistent prompt embedding dimensions: {sorted(dims)}")
    embed_dim = dims.pop()
    row_layout = prompt_r_layout(fields) if args.r_only else prompt_rv_layout(fields)
    feature_provenance = {
        key: value for key, value in (encoded.get("feature_provenance") or {}).items()
        if "sha256" not in str(key).lower()
    }
    ckpt_path = Path(str(feature_provenance.get("checkpoint") or args.ckpt or ""))
    index = {
        "schema": SCHEMA,
        "encoding_protocol_version": "r3" if args.r_only else ENCODING_PROTOCOL_VERSION,
        "dataset": snapshot["dataset"],
        "snapshot_path": snapshot.get("_loaded_from", ""),
        "encoding": "prompt",
        "encoding_family": "prompt_r3" if args.r_only else PROMPT_FAMILY,
        "fields": fields,
        "n_fields": len(fields),
        "field_subset": fields != [str(field) for field in snapshot.get("fields", {})],
        "subset_idx": (
            [[str(item) for item in snapshot.get("fields", {})].index(field)
             for field in fields]
        ) if fields != [str(field) for field in snapshot.get("fields", {})] else [],
        "n_snapshot_fields": len(snapshot.get("fields", {})),
        "logical_field_count": len(fields),
        "rows_per_field": 1 if args.r_only else 2,
        "n_rows": n_rows,
        "row_layout": row_layout,
        "v_mask_rule": ("R-only: no V rows; no V slot" if args.r_only
                        else "V row mask=1 only when a real V value exists; missing V is a zero row"),
        "embed_dim": embed_dim,
        "encoder": "CONCH",
        "ckpt": str(ckpt_path),
        "patients": patients,
        "n_patients": len(patients),
        "fit_context": {"kind": "none"},
        "feature_provenance": feature_provenance,
        "inventory": _inventory_metadata(snapshot, fields),
        "built_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    if args.r_only:
        assert_prompt_r_layout(index)
    else:
        assert_prompt_layout(index)
    _write_json(index_path, index, overwrite=args.overwrite)
    manifest = encoding_manifest(snapshot, fields=fields)
    _write_csv(
        out_dir / "metadata" / "encoding_manifest.csv",
        ["dataset", "pool", "field", "category", "alias_of", "template", "convert",
         "unit", "template_source", "n_R_patients", "n_V_patients", "r_only"],
        manifest,
        overwrite=args.overwrite,
    )
    print(json.dumps({
        "status": "complete", "encoding": "prompt_r3" if args.r_only else PROMPT_FAMILY,
        "out": str(out_dir),
        "patients": len(patients), "n_fields": len(fields), "n_rows": n_rows,
        "embed_dim": embed_dim,
    }, ensure_ascii=False))
    return 0


def _onehot_command(args) -> int:
    snapshot = _snapshot_for(args.dataset, args)
    fields = _fields(snapshot, args.fields, allow_partial=args.allow_partial)
    fit_ids = _load_fit_ids(snapshot, args)
    from field_graph.prediction import assert_field_identity, fit_onehot_encoder

    encoder = fit_onehot_encoder(
        snapshot, fit_ids, fields=fields, rare_threshold=args.rare_threshold,
        r_only=args.r_only, r_projection=args.r_projection,
    )
    assert_field_identity(snapshot, encoder, fields=fields)
    layout = onehot_r_layout(encoder) if args.r_only else onehot_rv_layout(encoder)
    patients = [str(pid) for pid in snapshot.get("patients", [])]
    rows, gates = (onehot_r_rows_from_encoder(encoder, layout, snapshot, patients)
                   if args.r_only else onehot_rows_from_encoder(encoder, layout, snapshot, patients))
    if args.fit_fold is not None:
        fit_tag = f"fold{int(args.fit_fold)}"
        fit_context = {"kind": "fold", "fold": int(args.fit_fold)}
    elif args.fit_all_patients:
        fit_tag = "all-diagnostic"
        fit_context = {"kind": "all_patients_diagnostic"}
    else:
        fit_context = {"kind": "patients_file", "path": str(args.fit_patients)}
        stem = Path(args.fit_patients).stem if args.fit_patients else "patients"
        fit_tag = "fit-" + "".join(ch if ch.isalnum() or ch in "-_." else "_" for ch in stem)
    bank_version = "r3" if args.r_only else ENCODING_PROTOCOL_VERSION
    out_dir = Path(args.out) if args.out else dataset_inventory_field_bank_dir(
        snapshot["dataset"], "onehot", args.expected_policy_version,
        snapshot.get("pool", "research"), args.landmark_tag,
        bank_version=bank_version, fit_tag=fit_tag,
    )
    index_path = out_dir / "field_index.json"
    if index_path.exists() and not args.overwrite:
        raise FileExistsError(f"bank index exists; pass --overwrite to rebuild: {index_path}")

    import torch

    pt_dir = out_dir / "embeddings" / "pt"
    pt_dir.mkdir(parents=True, exist_ok=True)
    for patient_index, pid in enumerate(patients):
        payload = {
            "matrix": torch.from_numpy(rows[patient_index]),
            "patient_id": pid,
        }
        if not args.r_only:
            payload["v_mask"] = torch.from_numpy(gates[patient_index])
        torch.save(payload, pt_dir / f"{pid}.pt")
    fit_scope = "all_patients_diagnostic" if args.fit_all_patients else "train_only"
    fit_payload = {
        "strategy": fit_scope,
        "fit_context": fit_context,
        "fit_patients": fit_ids,
        "n_fit_patients": len(fit_ids),
        "rare_threshold": int(args.rare_threshold),
        "encoder": encoder,
    }
    index = {
        "schema": SCHEMA,
        "encoding_protocol_version": "r3" if args.r_only else ENCODING_PROTOCOL_VERSION,
        "dataset": snapshot["dataset"],
        "snapshot_path": snapshot.get("_loaded_from", ""),
        "encoding": "onehot",
        "encoding_family": "onehot_r3" if args.r_only else ONEHOT_FAMILY,
        "fields": fields,
        "n_fields": len(fields),
        "field_subset": fields != [str(field) for field in snapshot.get("fields", {})],
        "subset_idx": (
            [[str(item) for item in snapshot.get("fields", {})].index(field)
             for field in fields]
        ) if fields != [str(field) for field in snapshot.get("fields", {})] else [],
        "n_snapshot_fields": len(snapshot.get("fields", {})),
        "logical_field_count": len(fields),
        "rows_per_field": 1,
        "n_rows": len(fields),
        "width": int(layout["width"]),
        "column_layout": layout,
        "v_mask_rule": ("R-only: no V block; no V gate" if args.r_only
                        else "gate column=1 only when a real V value exists; missing V keeps the V block zero"),
        "vocab_scope": fit_scope,
        "rare_threshold": int(args.rare_threshold),
        "fit_context": fit_context,
        "n_fit_patients": len(fit_ids),
        "patients": patients,
        "n_patients": len(patients),
        "inventory": _inventory_metadata(snapshot, fields),
        "built_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    if args.r_only:
        assert_onehot_r_layout(index)
    else:
        assert_onehot_layout(index)
    _write_json(index_path, index, overwrite=args.overwrite)
    _write_json(out_dir / "metadata" / "encoder.json", fit_payload, overwrite=args.overwrite)
    print(json.dumps({
        "status": "complete", "encoding": "onehot_r3" if args.r_only else ONEHOT_FAMILY,
        "out": str(out_dir),
        "patients": len(patients), "n_fields": len(fields), "width": int(layout["width"]),
        "fit_patients": len(fit_ids),
    }, ensure_ascii=False))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    for mode in ("prompt", "onehot"):
        item = sub.add_parser(mode)
        item.add_argument("--dataset", required=True)
        item.add_argument("--snapshots-dir", type=Path, required=True)
        item.add_argument("--snapshot", type=Path, default=None)
        item.add_argument("--out", type=Path, default=None)
        item.add_argument("--landmark-tag", default="landmark_0")
        item.add_argument("--expected-policy-version", default=POOL_POLICY_VERSION)
        item.add_argument("--fields", default=None,
                          help="comma-separated logical field subset (requires --allow-partial)")
        item.add_argument("--allow-partial", action="store_true")
        item.add_argument("--overwrite", action="store_true")
        item.add_argument("--r-only", action="store_true",
                          help="build the explicit three-state R-only view; no V rows/blocks")
        item.add_argument("--r-projection", choices=("three_state",), default="three_state",
                          help="R-only projection (default: observed/placeholder/missing)")
        if mode == "prompt":
            item.add_argument("--ckpt", default=None)
            item.add_argument("--batch-size", type=int, default=64)
        else:
            item.add_argument("--fit-fold", type=int, default=None,
                              help="use snapshot.folds[N].train as fit patients")
            item.add_argument("--fit-patients", default=None,
                              help="text (one ID per line) or CSV with case_id/patient_id")
            item.add_argument("--fit-all-patients", action="store_true",
                              help="explicit diagnostic only: fit on the whole snapshot")
            item.add_argument("--rare-threshold", type=int, default=5)
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    require_landmark_tag(args.landmark_tag)
    if args.mode == "prompt":
        return _prompt_command(args)
    return _onehot_command(args)


if __name__ == "__main__":
    raise SystemExit(main())
