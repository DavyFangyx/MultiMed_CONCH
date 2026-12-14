#!/usr/bin/env python3
"""Build inventory-driven Field Banks with the R/V encoding protocol.

``prompt`` mode
  One CONCH sentence per logical field and channel.  Every field has an R row
  (record state) and a V row (real value).  A missing V is a zero row with
  ``mask=False``.  The bank ``field_index.json`` writes the physical row map.

``onehot`` mode
  Legacy field-identity one-hot entry.  For the current main pipeline this
  entry is used as an alias of the ordinary assets (``--alias-ordinary-dir``)
  so both entries share rare1 one-hot, train-only z-score and three-state R
  content; the historical rare5/min-max path remains explicitly legacy.

``ordinary`` mode
  Type-wise encoding with a double-state record-status channel.  The model R
  block is one-dimensional binary (real/valid value=1; placeholder/missing=0
  with V zero).  ``ordinary_rv``/``ordinary_r3`` remain internal family aliases
  for compatibility; the index writes ``encoding=type_wise`` and a binary
  ``r_block``.

All modes require a snapshot built from the accepted inventory and the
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
    if not getattr(args, "snapshot", None) and not getattr(args, "snapshots_dir", None):
        raise ValueError("one of --snapshot or --snapshots-dir is required")
    path = Path(args.snapshot) if args.snapshot else Path(args.snapshots_dir) / dataset / "snapshot.json"
    if not path.is_file():
        raise FileNotFoundError(f"snapshot missing: {path}")
    snapshot = load_snapshot(path)
    snapshot["_loaded_from"] = str(path)
    return snapshot


def _fields(snapshot: dict[str, Any], raw_fields: str | None, *, allow_partial: bool) -> list[str]:
    fields = [
        str(field) for field, info in snapshot.get("fields", {}).items()
        if str((info or {}).get("field_kind", "")).strip() != "group"
        and str((info or {}).get("encoding_scope", "")).strip() not in {"grouped_context", "pending_C"}
    ]
    return select_fields(fields, raw_fields, allow_partial=allow_partial)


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


def _conch_prompt_command(args) -> int:
    """Build a standard prompt bank from the same-source scalar + readout view.

    The ordinary fold bank supplies the per-fold scalar field list, patients
    and inventory provenance; the readout index supplies the exact column IDs
    and their source/component categories.  Scalar V templates come from the
    existing FIELD_BANK/spec resolution (never from a column-ID auto sentence);
    readout columns use the approved component templates.  All sentences are
    encoded once with the official fixed 128 CONCH layout.
    """
    import torch
    from field_graph.conch_readout import (
        assemble_prompt_features, build_column_prompt_view,
        build_column_prompt_view_from_states, build_scalar_prompt_view,
        collect_view_sentences, load_conch_readout_templates,
    )
    from field_graph.prediction import (
        _resolve_field_template, encode_prompt_sentences, encoding_manifest,
    )

    snapshot = _snapshot_for(args.dataset, args)
    readout_path = Path(args.readout_index)
    if not readout_path.is_file():
        raise FileNotFoundError(f"readout index missing: {readout_path}")
    readout = json.loads(readout_path.read_text(encoding="utf-8"))
    bank_path = (Path(args.bank_index) if args.bank_index
                 else readout_path.parent.parent / "field_index.json")
    if not bank_path.is_file():
        raise FileNotFoundError(f"ordinary bank index missing: {bank_path}")
    bank = json.loads(bank_path.read_text(encoding="utf-8"))
    templates = load_conch_readout_templates(args.conch_templates)

    patients = [str(pid) for pid in (bank.get("patients") or snapshot.get("patients") or [])]
    if not patients:
        raise ValueError("no patients in the ordinary bank or snapshot")
    if args.patients:
        wanted = [line.strip() for line in Path(args.patients).read_text(encoding="utf-8").splitlines()
                  if line.strip()]
        unknown = sorted(set(wanted) - set(patients))
        if unknown:
            raise ValueError(f"requested patients absent from the ordinary bank: {unknown[:20]}")
        patients = wanted
    if args.scalar_pool == "formal":
        scalar_fields = bank.get("formal_view_fields") or bank.get("fields") or []
    elif args.scalar_pool == "research":
        scalar_fields = bank.get("research_view_fields") or bank.get("fields") or []
    else:
        scalar_fields = bank.get("fields") or []
    scalar_fields = [str(field) for field in scalar_fields]
    if getattr(args, "fields", None):
        requested = [value.strip() for value in str(args.fields).split(",") if value.strip()]
        column_like = [value for value in requested if "::" in value]
        if column_like:
            raise ValueError("request readout columns with --readout-columns, not --fields")
        unknown = [value for value in requested if value not in scalar_fields]
        if unknown:
            raise ValueError(f"requested scalar fields absent from the bank pool: {unknown[:20]}")
        if not args.allow_partial and set(requested) != set(scalar_fields):
            raise ValueError("requested scalar subset requires --allow-partial")
        wanted_set = set(requested)
        scalar_fields = [field for field in scalar_fields if field in wanted_set]
    absent_scalars = [field for field in scalar_fields if field not in (snapshot.get("nodes") or {})]
    if absent_scalars:
        raise ValueError(f"scalar fields absent from snapshot nodes: {absent_scalars[:20]}")
    categories = {value.strip() for value in str(args.readout_categories).split(",") if value.strip()}
    columns = [column for column in (readout.get("columns") or [])
               if str(column.get("component_category")) in categories]
    if args.readout_columns:
        wanted_ids = [value.strip() for value in str(args.readout_columns).split(",") if value.strip()]
        by_id = {str(column["id"]): column for column in (readout.get("columns") or [])}
        unknown = [value for value in wanted_ids if value not in by_id]
        if unknown:
            raise ValueError(f"requested readout columns absent from the index: {unknown}")
        outside = [value for value in wanted_ids
                   if str(by_id[value].get("component_category")) not in categories]
        if outside:
            raise ValueError(f"requested readout columns outside categories {sorted(categories)}: {outside}")
        columns = [by_id[value] for value in wanted_ids]
    if not columns:
        raise ValueError("no readout columns selected")
    column_ids = [str(column["id"]) for column in columns]

    from discovery.field_bank import load_field_bank_template
    from discovery.field_bank_spec import field_label
    cfg = load_field_bank_template(snapshot["dataset"], landmark_tag="landmark_0")

    def resolve_scalar(field: str):
        template, convert, source, _spec = _resolve_field_template(field, cfg)
        if "{value}" in template:
            v_template = template
        elif "{}" in template:
            v_template = template.replace("{}", "{value}", 1)
        else:
            raise ValueError(f"scalar template for {field!r} has no value placeholder: {template!r}")
        return {
            "speech": field_label(field),
            "r_template": "The record status of the {speech} is {state}.",
            "v_template": v_template,
            "convert": convert,
            "template_source": source,
        }

    scalar_view = build_scalar_prompt_view(
        snapshot, patients, templates, fields=scalar_fields,
        template_resolver=resolve_scalar)
    if args.state_cache:
        import pickle
        with Path(args.state_cache).open("rb") as handle:
            states = pickle.load(handle)
        column_view = build_column_prompt_view_from_states(
            states, columns, patients, templates, dataset=snapshot["dataset"])
    else:
        column_view = build_column_prompt_view(
            snapshot, readout, patients, templates, columns=column_ids)
    views = [scalar_view, column_view]
    sentences = collect_view_sentences(views, r_only=args.r_only)
    if args.sentence_cache:
        import numpy as np
        cache_path = Path(args.sentence_cache)
        if cache_path.is_dir():
            sentence_list = json.loads(
                (cache_path / "sentences.json").read_text(encoding="utf-8"))
            sentence_index = {str(sentence): index
                              for index, sentence in enumerate(sentence_list)}
            missing = sorted(sentence for sentence in sentences
                             if sentence not in sentence_index)
            if missing:
                raise ValueError(
                    f"sentence cache misses {len(missing)} sentences: {missing[:3]}")
            meta = (json.loads((cache_path / "meta.json").read_text(encoding="utf-8"))
                    if (cache_path / "meta.json").is_file() else {})
            lengths = (json.loads((cache_path / "lengths.json").read_text(encoding="utf-8"))
                       if (cache_path / "lengths.json").is_file() else {})
            vectors = np.load(cache_path / "vectors.npy", mmap_mode="r")
            by_sentence = {
                sentence: np.asarray(vectors[sentence_index[sentence]], dtype=float).tolist()
                for sentence in sentences
            }
            lengths = {sentence: int(lengths[sentence]) for sentence in sentences
                       if sentence in lengths}
            ckpt = str(meta.get("checkpoint") or args.ckpt or "")
            resolved_device = str(meta.get("device") or args.device)
        elif cache_path.suffix == ".npz":
            payload = np.load(cache_path, allow_pickle=True)
            by_sentence = {str(sentence): np.asarray(vector, dtype=float).tolist()
                           for sentence, vector in zip(payload["sentences"], payload["vectors"])}
            missing = sorted(sentence for sentence in sentences
                             if sentence not in by_sentence)
            if missing:
                raise ValueError(
                    f"sentence cache misses {len(missing)} sentences: {missing[:3]}")
            lengths = ({str(sentence): int(number)
                        for sentence, number in zip(payload["sentences"], payload["lengths"])}
                       if "lengths" in payload else {})
            ckpt = (str(payload["checkpoint"].item() if hasattr(payload["checkpoint"], "item")
                        else payload["checkpoint"])
                    if "checkpoint" in payload else str(args.ckpt or ""))
            resolved_device = (str(payload["device"].item() if hasattr(payload["device"], "item")
                                   else payload["device"])
                               if "device" in payload else str(args.device))
            lengths = {sentence: lengths[sentence] for sentence in sentences
                       if sentence in lengths}
        else:
            raise ValueError(f"unsupported sentence cache: {cache_path}")
    else:
        by_sentence, lengths, ckpt, resolved_device = encode_prompt_sentences(
            sentences, checkpoint=args.ckpt, batch_size=args.batch_size, device=args.device)
    features = assemble_prompt_features(views, by_sentence, r_only=args.r_only)
    fields = scalar_fields + column_ids
    n_rows = len(fields) if args.r_only else 2 * len(fields)

    bank_version = "r3" if args.r_only else ENCODING_PROTOCOL_VERSION
    out_dir = Path(args.out) if args.out else dataset_inventory_field_bank_dir(
        snapshot["dataset"], "prompt", args.expected_policy_version,
        snapshot.get("pool", "research"), args.landmark_tag,
        bank_version=bank_version, fit_tag="nofit",
    )
    index_path = out_dir / "field_index.json"
    if index_path.exists() and not args.overwrite:
        raise FileExistsError(f"bank index exists; pass --overwrite to rebuild: {index_path}")
    pt_dir = out_dir / "embeddings" / "pt"
    pt_dir.mkdir(parents=True, exist_ok=True)
    dims = set()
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

    from common.field_policy import enforce_field_policy
    if str(args.scalar_pool) == "formal":
        scalar_categories = enforce_field_policy(
            scalar_fields, mode="formal", allow_management=False)
    else:
        scalar_categories = enforce_field_policy(
            scalar_fields, mode="research_diagnostic", allow_management=True)
    column_categories = {str(column["id"]): str(column.get("component_category"))
                         for column in columns}
    column_sources = {str(column["id"]): str(column.get("source_field") or "")
                      for column in columns}
    inventory = dict(bank.get("inventory") or {})
    inventory["inventory_fields"] = list(scalar_fields)
    inventory["source_bank_index"] = str(bank_path)
    snapshot_fields = [str(field) for field in snapshot.get("fields", {})]
    subset_idx = [snapshot_fields.index(field) for field in scalar_fields if field in snapshot_fields]
    if not subset_idx:
        subset_idx = list(range(max(1, len(scalar_fields))))
    index = {
        "schema": SCHEMA,
        "encoding_protocol_version": "r3" if args.r_only else ENCODING_PROTOCOL_VERSION,
        "dataset": snapshot["dataset"],
        "snapshot_path": snapshot.get("_loaded_from", ""),
        "encoding": "prompt",
        "encoding_family": "prompt_r3" if args.r_only else PROMPT_FAMILY,
        "fields": fields,
        "n_fields": len(fields),
        "field_subset": True,
        "subset_idx": subset_idx,
        "n_snapshot_fields": len(snapshot.get("fields", {})),
        "logical_field_count": len(fields),
        "rows_per_field": 1 if args.r_only else 2,
        "n_rows": n_rows,
        "row_layout": row_layout,
        "v_mask_rule": ("R-only: no V rows; no V slot" if args.r_only
                        else "V row mask=1 only when a real V value exists; missing V is a zero row"),
        "embed_dim": embed_dim,
        "encoder": "CONCH",
        "ckpt": str(ckpt),
        "patients": patients,
        "n_patients": len(patients),
        "fit_context": {"kind": "none"},
        "scalar_fields": list(scalar_fields),
        "readout_columns": column_ids,
        "readout_categories": sorted(categories),
        "scalar_pool": str(args.scalar_pool),
        "semantic_readout": {
            "index": str(readout_path),
            "columns": column_ids,
            "categories": column_categories,
            "sources": column_sources,
        },
        "field_categories": {**scalar_categories, **column_categories},
        "feature_provenance": {
            "encoder": "CONCH",
            "real_conch": True,
            "checkpoint": str(ckpt),
            "device": str(resolved_device),
            "token_limit": 127,
            "encoding_layout": "fixed-128 (127 tokens + CLS, embed_cls=True)",
            "n_sentences": len(by_sentence),
            "max_tokens": max(lengths.values()) if lengths else 0,
            "template_path": str(templates.get("path", "")),
            "readout_index": str(readout_path),
            "scalar_fields": len(scalar_fields),
            "readout_columns": len(column_ids),
            "r_only": bool(args.r_only),
        },
        "inventory": inventory,
        "built_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    if args.r_only:
        assert_prompt_r_layout(index)
    else:
        assert_prompt_layout(index)
    _write_json(index_path, index, overwrite=args.overwrite)
    (out_dir / "metadata").mkdir(parents=True, exist_ok=True)
    metadata_sentences = {**scalar_view["sentences"], **column_view["sentences"]}
    if args.r_only:
        metadata_sentences = {node: values for node, values in metadata_sentences.items()
                              if str(node).endswith(":R")}
    (out_dir / "metadata" / "sentences.json").write_text(
        json.dumps({
            "dataset": snapshot["dataset"],
            "patients": patients,
            "sentences": metadata_sentences,
        }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    scalar_manifest = encoding_manifest(snapshot, fields=scalar_fields)
    if args.r_only:
        for row in scalar_manifest:
            row["r_only"] = True
            row["n_V_patients"] = 0
    column_manifest = []
    for column in columns:
        row = (templates.get("rows") or {}).get(
            (str(column.get("group")), str(column.get("component"))))
        if row is None:
            raise ValueError(f"no template row for readout column {column['id']!r}")
        records = [record for record in column_view["records"]
                   if str(record["column_id"]) == str(column["id"])]
        column_manifest.append({
            "dataset": snapshot["dataset"],
            "pool": str(args.scalar_pool),
            "field": str(column["id"]),
            "category": str(column.get("component_category")),
            "alias_of": "",
            "template": str(row["v_template"]),
            "convert": "",
            "unit": str((column.get("key") or {}).get("unit") or ""),
            "template_source": "conch_component",
            "n_R_patients": sum(1 for record in records if record["R"] == "observed"),
            "n_V_patients": 0 if args.r_only else sum(
                1 for record in records if record["V_sentence"]),
            "r_only": bool(args.r_only),
        })
    _write_csv(
        out_dir / "metadata" / "encoding_manifest.csv",
        ["dataset", "pool", "field", "category", "alias_of", "template", "convert",
         "unit", "template_source", "n_R_patients", "n_V_patients", "r_only"],
        scalar_manifest + column_manifest,
        overwrite=args.overwrite,
    )
    print(json.dumps({
        "status": "complete",
        "encoding": "prompt_r3" if args.r_only else PROMPT_FAMILY,
        "out": str(out_dir),
        "patients": len(patients),
        "n_fields": len(fields),
        "n_scalar_fields": len(scalar_fields),
        "n_readout_columns": len(column_ids),
        "n_rows": n_rows,
        "embed_dim": embed_dim,
    }, ensure_ascii=False))
    return 0


def _prompt_command(args) -> int:
    if getattr(args, "readout_index", None):
        return _conch_prompt_command(args)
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


def _onehot_alias_command(args) -> int:
    """Write a onehot entry alias pointing at the already-built ordinary assets.

    The user ruling for this round is onehot/ordinary share rare1 one-hot and
    train-only z-scoring.  The alias inherits the source ordinary bank's R
    content (type-wise binary for new banks; legacy three-state for old banks).
    No second matrix copy is written; this index is the explicit entry alias.
    """
    ordinary_dir = Path(args.alias_ordinary_dir)
    index_path = ordinary_dir / "field_index.json"
    if not index_path.is_file():
        raise FileNotFoundError(f"ordinary index missing: {index_path}")
    payload = json.loads(index_path.read_text(encoding="utf-8"))
    fit_context = payload.get("fit_context") or {}
    if fit_context.get("kind") == "fold":
        fit_tag = f"fold{int(fit_context.get('fold'))}"
    elif fit_context.get("kind") == "all_patients_diagnostic":
        fit_tag = "all-diagnostic"
    else:
        fit_tag = "fit-alias"
    out_dir = Path(args.out) if args.out else dataset_inventory_field_bank_dir(
        payload["dataset"], "onehot", args.expected_policy_version,
        payload.get("inventory", {}).get("inventory_pool", "research"),
        args.landmark_tag,
        bank_version="r3" if args.r_only else ENCODING_PROTOCOL_VERSION,
        fit_tag=fit_tag,
    )
    source_index = json.loads(index_path.read_text(encoding="utf-8"))
    source_r_only = str(source_index.get("encoding_family", "")).endswith("_r3")
    alias = dict(payload)
    alias.update({
        "encoding": "onehot",
        "encoding_family": "onehot_alias",
        "alias_r_only": source_r_only,
        "source_encoding_family": source_index.get("encoding_family", ""),
        "view": "r_only" if source_r_only else "full",
        "alias_of": str(ordinary_dir),
        "alias_mode": "shared_ordinary_assets",
        "alias_reason": "onehot and ordinary share the approved rare1 one-hot and "
                         "train-only z-score; the alias inherits the source ordinary "
                         "bank's R content (type-wise binary for new banks)",
        "group_index": payload.get("group_index") or str(ordinary_dir / "groups" / "group_index.json"),
        "groups": payload.get("groups") or {},
    })
    _write_json(out_dir / "field_index.json", alias, overwrite=args.overwrite)
    _write_json(out_dir / "metadata" / "onehot_alias.json", {
        "alias_of": str(ordinary_dir),
        "encoding_family": "onehot_alias",
        "alias_r_only": source_r_only,
        "source_encoding_family": source_index.get("encoding_family", ""),
        "note": alias["alias_reason"],
        "fields": payload.get("fields", []),
        "groups": list((payload.get("groups") or {}).keys()),
        "patients": payload.get("patients", []),
    }, overwrite=args.overwrite)
    print(json.dumps({"status": "complete", "encoding": "onehot_alias",
                      "out": str(out_dir), "alias_of": str(ordinary_dir),
                      "patients": len(payload.get("patients", [])),
                      "n_fields": len(payload.get("fields", [])),
                      "n_groups": len(payload.get("groups", {})),
                      "copied_matrices": False}, ensure_ascii=False))
    return 0


def _onehot_command(args) -> int:
    if getattr(args, "alias_ordinary_dir", None):
        return _onehot_alias_command(args)
    snapshot = _snapshot_for(args.dataset, args)
    if snapshot.get("groups"):
        raise ValueError(
            "legacy onehot cannot consume grouped snapshots; use "
            "--alias-ordinary-dir pointing at the ordinary bank"
        )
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
        "n_scalar_fields": len(fields),
        "n_group_fields": sum(1 for value in group_index.values() if value.get("in_formal_dp_pool")),
        "n_registered_groups": len(group_index),
        "logical_field_count": len(fields) + sum(1 for value in group_index.values() if value.get("in_formal_dp_pool")),
        "groups": group_index,
        "group_index": str(out_dir / "groups" / "group_index.json"),
        "grouped_source_fields": list((snapshot.get("provenance") or {}).get("grouped_source_fields") or []),
        "pending_C_fields": list((snapshot.get("provenance") or {}).get("pending_C_fields") or []),
        "formal_view_fields": [f for f in fields if str((snapshot.get("fields", {}).get(f) or {}).get("category", "")).upper() in {"D", "P"}],
        "research_view_fields": [f for f in fields if str((snapshot.get("fields", {}).get(f) or {}).get("category", "")).upper() in {"D", "P", "M"}],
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


def _write_group_assets(out_dir: Path, snapshot: dict[str, Any], fit_ids: list[str],
                       fit_context: dict[str, Any]) -> dict[str, Any]:
    """Fit/write grouped molecular object-row assets for one dataset/fold."""
    from field_graph.molecular_groups import fit_group_encoding

    groups_dir = out_dir / "groups"
    groups_dir.mkdir(parents=True, exist_ok=True)
    group_index = {}
    for group, spec in snapshot.get("groups", {}).items():
        asset = fit_group_encoding(snapshot, fit_ids, group, spec_override=spec)
        gdir = groups_dir / group
        gdir.mkdir(parents=True, exist_ok=True)
        import numpy as np
        np.savez_compressed(
            gdir / "object_rows.npz",
            Z=asset["Z"], R=asset["R"],
            selected_mask=asset["selected_mask"],
            row_patient=np.asarray(asset["row_patient"], dtype=object),
            row_record=np.asarray(asset["row_record"], dtype=object),
        )
        _write_csv(
            gdir / "component_layout.csv",
            ["group", "component", "v_type", "v_width", "offset_r", "offset_v",
             "offset_gate", "block_width", "categories"],
            [{**block, "categories": "|".join(block.get("categories", []))}
             for block in asset["encoder"]["layout"]],
            overwrite=True,
        )
        _write_csv(
            gdir / "object_row_metadata.csv",
            ["row_index", "dataset", "patient", "group", "branch", "object_key",
             "record_id", "selected", "selection_rule", "components", "source"],
            [{**row, "components": json.dumps(row["components"], ensure_ascii=False),
              "source": json.dumps(row["source"], ensure_ascii=False)}
             for row in asset["metadata"]],
            overwrite=True,
        )
        payload = {
            "schema": "field_graph.molecular_group.v1",
            "dataset": snapshot["dataset"],
            "group": group,
            "spec": spec,
            "components": asset["encoder"]["components"],
            "layout": asset["encoder"]["layout"],
            "categories": asset["encoder"]["categories"],
            "numeric_contexts": asset["encoder"]["numeric_contexts"],
            "rare_threshold": asset["encoder"]["rare_threshold"],
            "fit_context": fit_context,
            "fit_selected_patients": asset["encoder"]["train_selected_ids"],
            "n_train_selected_rows": asset["encoder"]["n_train_selected_rows"],
            "selected_policy": asset["encoder"]["selected_policy"],
            "patients": asset["patient_ranges"],
            "matrix_file": str(gdir / "object_rows.npz"),
            "mask_key": "selected_mask",
            "checks": asset["checks"],
        }
        _write_json(gdir / "group_index.json", payload, overwrite=True)
        group_index[group] = {
            "group": group,
            "spec": spec,
            "in_formal_dp_pool": bool(spec.get("in_formal_dp_pool")),
            "in_research_pool": bool(spec.get("in_research_pool")),
            "index": str(gdir / "group_index.json"),
            "matrix_file": str(gdir / "object_rows.npz"),
            "n_rows": asset["checks"]["n_rows"],
            "n_selected_rows": asset["checks"]["n_selected_rows"],
            "patients": asset["patient_ranges"],
            "checks": asset["checks"],
        }
    _write_json(groups_dir / "group_index.json", {"dataset": snapshot["dataset"], "groups": group_index}, overwrite=True)
    return group_index


def _write_readout_assets(out_dir: Path, snapshot: dict[str, Any], fit_ids: list[str],
                          fit_context: dict[str, Any], patients: list[str],
                          groups: Sequence[str] | None, *, r_only: bool = False,
                          schema_ids: list[str] | None = None) -> dict[str, Any]:
    """Fit and write patient-level semantic readout columns (no gate column)."""
    import numpy as np

    from field_graph.patient_readout import (
        fit_semantic_readout, readout_layout, semantic_readout_rows,
    )

    encoder = fit_semantic_readout(snapshot, fit_ids, groups=groups,
                                   categories=("D", "P", "M"),
                                   schema_ids=schema_ids)
    report: dict[str, Any] = {}
    transformed = semantic_readout_rows(encoder, snapshot, patients, report=report,
                                        r_only=r_only)
    readout_width = int(transformed["width"])
    readout_dir = out_dir / "groups_readout"
    readout_dir.mkdir(parents=True, exist_ok=True)
    matrix_path = readout_dir / "patient_rows.npz"
    np.savez_compressed(
        matrix_path,
        rows=transformed["rows"],
        column_ids=np.asarray([column["id"] for column in encoder["columns"]], dtype=object),
        patients=np.asarray(patients, dtype=object),
    )
    index = {
        "schema": "field_graph.semantic_readout.v1",
        "dataset": snapshot.get("dataset"),
        "encoding": "semantic_readout",
        "groups": list(encoder["groups"]),
        "pending_groups": list(encoder["pending_groups"]),
        "columns": encoder["columns"],
        "n_columns": encoder["n_columns"],
        "width": readout_width,
        "full_width": encoder["width"],
        "r_only": bool(r_only),
        "r_width": encoder["r_width"],
        "layout": readout_layout(encoder, r_only=r_only),
        "matrix_file": str(matrix_path),
        "patients": patients,
        "fit_context": fit_context,
        "fit_patients": fit_ids,
        "n_fit_patients": len(fit_ids),
        "fit_patient_n": len(fit_ids),
        "n_train_patients": int(encoder.get("n_train_patients", len(fit_ids))),
        "schema_patients": encoder.get("schema_patients", fit_ids),
        "n_schema_patients": int(encoder.get("n_schema_patients", len(fit_ids))),
        "schema_patient_n": int(encoder.get("n_schema_patients", len(fit_ids))),
        "vocab_scope": encoder.get("vocab_scope", "train_only"),
        "selection": "selected==1 object rows only; one row per patient; group is a joint add/remove wrapper",
        "gate": "none (Full=[R|V])",
        "diagnostics": {
            key: dict(value) for key, value in transformed["diagnostics"].items()
        },
        "multi_value_cases": report,
    }
    _write_json(readout_dir / "readout_index.json", index, overwrite=True)
    _write_csv(
        readout_dir / "columns.csv",
        ["id", "group", "component", "key", "value_type", "component_category",
         "array_field", "v_width", "categories", "n_train_rows"],
        [{**column, "key": json.dumps(column["key"], ensure_ascii=False),
          "categories": "|".join(column.get("categories") or [])}
         for column in encoder["columns"]],
        overwrite=True,
    )
    return {
        "index": str(readout_dir / "readout_index.json"),
        "matrix_file": str(matrix_path),
        "n_columns": int(encoder["n_columns"]),
        "width": int(encoder["width"]),
        "groups": list(encoder["groups"]),
        "pending_groups": list(encoder["pending_groups"]),
        "diagnostics": {key: dict(value) for key, value in transformed["diagnostics"].items()},
    }


def _ordinary_command(args) -> int:
    """Type-wise encoding bank: z-scored numeric / unordered one-hot /
    thermometer cumulative / binary single columns + shared binary R channel."""
    snapshot = _snapshot_for(args.dataset, args)
    fields = _fields(snapshot, args.fields, allow_partial=args.allow_partial)
    fit_ids = _load_fit_ids(snapshot, args)
    from field_graph.ordinary_encoding import (
        fit_ordinary_encoder, ordinary_layout, ordinary_rows_from_encoder,
    )
    from field_graph.field_encoding_config import config_rows

    encoder = fit_ordinary_encoder(
        snapshot, fit_ids, schema_ids=list(snapshot.get("patients", [])),
        fields=fields, rare_threshold=int(args.rare_threshold),
        r_only=args.r_only,
    )
    layout = ordinary_layout(encoder)
    patients = [str(pid) for pid in snapshot.get("patients", [])]
    unseen_report: dict = {}
    rows = ordinary_rows_from_encoder(
        encoder, layout, snapshot, patients, report=unseen_report,
    )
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
    bank_version = "r2" if args.r_only else "type-wise-r2"
    out_dir = Path(args.out) if args.out else dataset_inventory_field_bank_dir(
        snapshot["dataset"], "ordinary", args.expected_policy_version,
        snapshot.get("pool", "research"), args.landmark_tag,
        bank_version=bank_version, fit_tag=fit_tag,
    )
    index_path = out_dir / "field_index.json"
    if index_path.exists() and not args.overwrite:
        raise FileExistsError(f"bank index exists; pass --overwrite to rebuild: {index_path}")

    import torch
    group_index = _write_group_assets(out_dir, snapshot, fit_ids, fit_context)
    readout_groups = None
    if getattr(args, "readout_groups", None):
        readout_groups = [value.strip() for value in args.readout_groups.split(",") if value.strip()]
    readout_meta = None
    if not getattr(args, "no_readout", False):
        readout_meta = _write_readout_assets(
            out_dir, snapshot, fit_ids, fit_context, patients, readout_groups,
            r_only=bool(args.r_only), schema_ids=list(snapshot.get("patients", [])),
        )

    pt_dir = out_dir / "embeddings" / "pt"
    pt_dir.mkdir(parents=True, exist_ok=True)
    for patient_index, pid in enumerate(patients):
        payload = {
            "matrix": torch.from_numpy(rows[patient_index]),
            "patient_id": pid,
        }
        torch.save(payload, pt_dir / f"{pid}.pt")
    fit_scope = "all_patients_diagnostic" if args.fit_all_patients else "train_only"
    from discovery.inventory_bank import (
        fit_fingerprint, patients_sha256, r_content_sha256, rv_content_sha256,
    )
    index = {
        "schema": SCHEMA,
        "encoding_protocol_version": "r3" if args.r_only else ENCODING_PROTOCOL_VERSION,
        "dataset": snapshot["dataset"],
        "snapshot_path": snapshot.get("_loaded_from", ""),
        "encoding": "type_wise",
        "encoder_sha256": fit_fingerprint(json.dumps(encoder, ensure_ascii=False, sort_keys=True)),
        "content_sha256": (r_content_sha256(snapshot, fields, patients)
                           if args.r_only else rv_content_sha256(snapshot, fields, patients)),
        "fit_patients_sha256": patients_sha256(fit_ids),
        "encoding_family": "ordinary_r3" if args.r_only else "ordinary_rv",
        "fields": fields,
        "n_fields": len(fields),
        "field_subset": fields != [str(field) for field in snapshot.get("fields", {})],
        "subset_idx": (
            [[str(item) for item in snapshot.get("fields", {})].index(field)
             for field in fields]
        ) if fields != [str(field) for field in snapshot.get("fields", {})] else [],
        "n_snapshot_fields": len(snapshot.get("fields", {})),
        "n_scalar_fields": len(fields),
        "n_group_fields": sum(1 for value in group_index.values() if value.get("in_formal_dp_pool")),
        "n_registered_groups": len(group_index),
        "logical_field_count": len(fields) + sum(1 for value in group_index.values() if value.get("in_formal_dp_pool")),
        "groups": group_index,
        "group_index": str(out_dir / "groups" / "group_index.json"),
        "semantic_readout": readout_meta,
        "row_layout": ({
            "kind": "scalar_plus_semantic_readout",
            "scalar_rows": len(fields),
            "readout_columns": int(readout_meta["n_columns"]) if readout_meta else 0,
            "total_model_rows": len(fields) + (int(readout_meta["n_columns"]) if readout_meta else 0),
        } if readout_meta else {"kind": "scalar_only", "scalar_rows": len(fields)}),
        "grouped_source_fields": list((snapshot.get("provenance") or {}).get("grouped_source_fields") or []),
        "pending_C_fields": list((snapshot.get("provenance") or {}).get("pending_C_fields") or []),
        "formal_view_fields": [f for f in fields if str((snapshot.get("fields", {}).get(f) or {}).get("category", "")).upper() in {"D", "P"}],
        "research_view_fields": [f for f in fields if str((snapshot.get("fields", {}).get(f) or {}).get("category", "")).upper() in {"D", "P", "M"}],
        "rows_per_field": 1,
        "n_rows": len(fields),
        "n_scalar_rows": len(fields),
        "n_readout_columns": int(readout_meta["n_columns"]) if readout_meta else 0,
        "n_model_rows": len(fields) + (int(readout_meta["n_columns"]) if readout_meta else 0),
        "width": int(layout["width"]),
        "column_layout": layout,
        "v_mask_rule": ("R-only: no V block; no V gate" if args.r_only
                        else "none: Full=[R|V]; no independent gate input column; "
                             "V validity follows the shared binary R channel"),
        "r_block": "binary observed=1; placeholder/missing=0, shared by Full and R-only",
        "vocab_scope": encoder.get("vocab_scope", fit_scope),
        "n_train_patients": int(encoder.get("n_train_patients", len(fit_ids))),
        "n_schema_patients": int(encoder.get("n_schema_patients", len(fit_ids))),
        "schema_patient_n": int(encoder.get("n_schema_patients", len(fit_ids))),
        "rare_threshold": int(args.rare_threshold),
        "unseen_test_categories": unseen_report,
        "fit_context": fit_context,
        "n_fit_patients": len(fit_ids),
        "fit_patient_n": len(fit_ids),
        "patients": patients,
        "n_patients": len(patients),
        "inventory": _inventory_metadata(snapshot, fields),
        "built_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    _write_json(index_path, index, overwrite=args.overwrite)
    _write_json(out_dir / "metadata" / "encoder.json", {
        "strategy": fit_scope, "fit_context": fit_context,
        "fit_patients": fit_ids, "n_fit_patients": len(fit_ids),
        "rare_threshold": int(args.rare_threshold),
        "encoder": encoder,
    }, overwrite=args.overwrite)
    _write_csv(out_dir / "metadata" / "encoding_config.csv",
               ["field", "kind", "levels", "evidence", "scope", "pending"],
               config_rows(), overwrite=args.overwrite)
    unsupported = [{"field": str(block["field"]), "status": str(block["status"]),
                    "unsupported": block.get("unsupported", [])}
                   for block in encoder["fields"] if block.get("status") != "ok"]
    print(json.dumps({
        "status": "complete",
        "encoding": "type_wise_r_only" if args.r_only else "type_wise",
        "out": str(out_dir),
        "patients": len(patients), "n_fields": len(fields),
        "width": int(layout["width"]),
        "fit_patients": len(fit_ids),
        "rare_threshold": int(args.rare_threshold),
        "unsupported_fields": unsupported,
        "unseen_test_categories": unseen_report,
    }, ensure_ascii=False))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    for mode in ("prompt", "onehot", "ordinary"):
        item = sub.add_parser(mode)
        item.add_argument("--dataset", required=True)
        item.add_argument("--snapshots-dir", type=Path, default=None)
        item.add_argument("--snapshot", type=Path, default=None)
        item.add_argument("--out", type=Path, default=None)
        item.add_argument("--landmark-tag", default="landmark_0")
        item.add_argument("--expected-policy-version", default=POOL_POLICY_VERSION)
        item.add_argument("--fields", default=None,
                          help="comma-separated logical field subset (requires --allow-partial)")
        item.add_argument("--allow-partial", action="store_true")
        item.add_argument("--overwrite", action="store_true")
        if mode == "ordinary":
            r_help = ("build the binary R-only view (real/valid=1; "
                      "placeholder/missing=0); no V blocks")
            projection_help = ("ignored for ordinary: its R-only projection is "
                               "always binary_validity")
        else:
            r_help = "build the explicit three-state R-only view; no V rows/blocks"
            projection_help = "R-only projection (default: observed/placeholder/missing)"
        item.add_argument("--r-only", action="store_true", help=r_help)
        item.add_argument("--r-projection", choices=("three_state",), default="three_state",
                          help=projection_help)
        if mode == "prompt":
            item.add_argument("--ckpt", default=None)
            item.add_argument("--batch-size", type=int, default=64)
            item.add_argument("--readout-index", type=Path, default=None,
                              help="same-source readout_index.json for the CONCH column bank")
            item.add_argument("--bank-index", type=Path, default=None,
                              help="ordinary fold field_index.json (default: readout index parent.parent)")
            item.add_argument("--conch-templates", type=Path,
                              default=ROOT / "templates" / "conch" / "conch_readout_templates.json")
            item.add_argument("--device", default="cpu",
                              help="CONCH device; use cuda:0 under CUDA_VISIBLE_DEVICES=<5/6/7>")
            item.add_argument("--patients", type=Path, default=None,
                              help="optional one-patient-per-line subset for a bank smoke")
            item.add_argument("--scalar-pool", choices=("formal", "research", "all"),
                              default="formal")
            item.add_argument("--readout-categories", default="D,P")
            item.add_argument("--readout-columns", default=None,
                              help="comma-separated exact column IDs; default all in categories")
            item.add_argument("--state-cache", type=Path, default=None,
                              help="pickled per-patient readout state cache for batch builds")
            item.add_argument("--sentence-cache", type=Path, default=None,
                              help="directory (sentences.json/vectors.npy) or .npz of shared sentence vectors")
        else:
            item.add_argument("--fit-fold", type=int, default=None,
                              help="use snapshot.folds[N].train as fit patients")
            item.add_argument("--fit-patients", default=None,
                              help="text (one ID per line) or CSV with case_id/patient_id")
            item.add_argument("--fit-all-patients", action="store_true",
                              help="explicit diagnostic only: fit on the whole snapshot")
            item.add_argument("--rare-threshold", type=int, default=None,
                              help="onehot default 5; ordinary default 1 (user ruling: no category merge)")
            item.add_argument("--no-readout", action="store_true",
                              help="ordinary only: do not fit/write semantic readout group columns")
            item.add_argument("--readout-groups", default=None,
                              help="ordinary only: comma-separated readout groups (default: all non-pending)")
            if mode == "onehot":
                item.add_argument("--alias-ordinary-dir", type=Path, default=None,
                                  help="write onehot entry alias pointing at already-built ordinary assets")
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    require_landmark_tag(args.landmark_tag)
    if args.mode == "prompt":
        return _prompt_command(args)
    if args.mode == "ordinary":
        if args.rare_threshold is None:
            args.rare_threshold = 1
        return _ordinary_command(args)
    if args.rare_threshold is None:
        args.rare_threshold = 5
    return _onehot_command(args)


if __name__ == "__main__":
    raise SystemExit(main())
