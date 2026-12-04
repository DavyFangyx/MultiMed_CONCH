"""Inventory-driven Field Bank layout for the R/V encoding protocol.

Two physical layouts share one logical field list:

* ``prompt_rv``: every logical field owns two rows, ``R`` then ``V``.  The R
  row is always encoded; the V row is encoded only when a real value exists.
  A missing V is a zero row with ``mask=False``.
* ``onehot_rv``: every logical field owns one row.  The row contains an R
  block, a V block and an explicit gate column.  Missing V keeps the V block
  all-zero and gate 0.

Search budgets, selected-field counts and whole-field deletion are counted in
logical fields, never in physical rows.  Consumers must use ``field_row_map``
/ ``field_column_map`` from the bank index rather than assuming one row per
field.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np


SCHEMA = "field_bank.inventory.v2"
ENCODING_PROTOCOL_VERSION = "rv2"
PROMPT_FAMILY = "prompt_rv"
ONEHOT_FAMILY = "onehot_rv"


def logical_fields(snapshot: Mapping[str, Any]) -> list[str]:
    fields = snapshot.get("fields")
    if isinstance(fields, Mapping):
        return [str(field) for field in fields]
    if isinstance(fields, list):
        return [str(field) for field in fields]
    raise ValueError("snapshot.fields must be an object or list")


def select_fields(
    snapshot_fields: Sequence[str],
    raw_fields: str | None,
    *,
    allow_partial: bool = False,
) -> list[str]:
    """Select logical fields in canonical snapshot order.

    A custom request order never becomes the bank order: index, encoder,
    layout and matrix must all follow the accepted snapshot order.
    """
    fields = [str(field) for field in snapshot_fields]
    if not raw_fields:
        return fields
    wanted = {field.strip() for field in str(raw_fields).split(",") if field.strip()}
    missing = sorted(wanted - set(fields))
    if missing:
        raise ValueError(f"requested fields absent from snapshot: {missing}")
    if not allow_partial:
        raise ValueError("--allow-partial is required when encoding a field subset")
    return [field for field in fields if field in wanted]


def patients_sha256(patients: Sequence[str]) -> str:
    ordered = sorted({str(pid) for pid in patients})
    return hashlib.sha256("\n".join(ordered).encode("utf-8")).hexdigest()


def _file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def rv_content_sha256(
    snapshot: Mapping[str, Any],
    fields: Sequence[str],
    patients: Sequence[str],
) -> str:
    """Hash the actual R/V inputs used for encoding (all encoded patients).

    This binds test-only value changes even when the fitted encoder is
    unchanged: a changed V or R state changes the bank identity.
    """
    payload = []
    for pid in [str(patient) for patient in patients]:
        for field in [str(field) for field in fields]:
            node = snapshot["nodes"][field]
            payload.append([
                pid,
                field,
                str(node["R"][pid]),
                node.get("V", {}).get(pid),
            ])
    text = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def r_content_sha256(
    snapshot: Mapping[str, Any],
    fields: Sequence[str],
    patients: Sequence[str],
    *,
    projection: str = "three_state",
) -> str:
    """Hash the R-only inputs actually used by the comparison view.

    V values are deliberately excluded.  With ``projection='three_state'`` the
    original placeholder words are projected to ``placeholder``; changing only
    V, or changing a placeholder word within that class, does not change the
    R-only view identity.
    """
    from common.field_policy import r_three_state_token

    if projection not in {"three_state", "raw"}:
        raise ValueError(f"unsupported R-only projection: {projection!r}")
    payload = []
    for pid in [str(patient) for patient in patients]:
        for field in [str(field) for field in fields]:
            state = str(snapshot["nodes"][field]["R"][pid])
            if projection == "three_state":
                state = r_three_state_token(state)
            payload.append([pid, field, state])
    text = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def verify_snapshot_manifest(
    snapshot_path: str | Path,
    snapshot: Mapping[str, Any],
    manifest: Mapping[str, Any],
) -> dict[str, Any]:
    """Bind one snapshot file to the accepted ``snapshot_fingerprints.json``."""
    path = Path(snapshot_path)
    dataset = str(snapshot.get("dataset", ""))
    pool = str(snapshot.get("pool") or (snapshot.get("provenance") or {}).get("inventory_pool", ""))
    entry = ((manifest.get("pools") or {}).get(pool) or {}).get(dataset)
    if not entry:
        raise ValueError(f"accepted snapshot manifest has no entry for {pool}/{dataset}")
    actual = _file_sha256(path)
    if actual != entry.get("snapshot_sha256"):
        raise ValueError(
            f"snapshot file hash disagrees with accepted manifest for {pool}/{dataset}: "
            f"{actual} vs {entry.get('snapshot_sha256')}"
        )
    fields = [str(field) for field in snapshot.get("fields", {})]
    dataset_text = "\n".join(f"{dataset}\t{field}" for field in fields) + ("\n" if fields else "")
    if hashlib.sha256(dataset_text.encode("utf-8")).hexdigest() != entry.get("field_order_sha256"):
        raise ValueError(f"snapshot field order disagrees with accepted manifest for {pool}/{dataset}")
    provenance = snapshot.get("provenance") or {}
    if provenance.get("inventory_pool_order_sha256") != entry.get("inventory_pool_order_sha256"):
        raise ValueError(f"snapshot inventory pool order disagrees with accepted manifest for {pool}/{dataset}")
    return entry


def verify_source_snapshot(
    snapshot: Mapping[str, Any],
    *,
    expected_policy_version: str,
) -> dict[str, Any]:
    """Full source verification before any encoding.

    This reruns the snapshot preflight (R/V gate, fields, labels, folds),
    checks the accepted-inventory field identity/order hashes, and re-reads the
    accepted pool CSV through ``field_graph.data``.  A version string alone is
    not sufficient evidence.
    """
    from field_graph.data import _inventory_pool_rows, preflight

    report = preflight(dict(snapshot))
    if not report.get("ok"):
        errors = "; ".join(item.get("message", "") for item in report.get("errors", []))
        raise ValueError(f"source snapshot preflight failed: {errors}")
    provenance = snapshot.get("provenance") or {}
    policy_version = str(provenance.get("inventory_policy_version", ""))
    if policy_version != expected_policy_version:
        raise ValueError(
            f"snapshot policy {policy_version!r} != expected {expected_policy_version!r}"
        )
    dataset = str(snapshot.get("dataset", ""))
    fields = [str(field) for field in snapshot.get("fields", {})]
    inventory_fields = [str(field) for field in provenance.get("inventory_fields") or []]
    if inventory_fields != fields:
        raise ValueError(
            "snapshot fields do not follow accepted inventory order: "
            f"{len(inventory_fields)} inventory vs {len(fields)} snapshot"
        )
    dataset_text = "\n".join(f"{dataset}\t{field}" for field in fields) + ("\n" if fields else "")
    if hashlib.sha256(dataset_text.encode("utf-8")).hexdigest() != provenance.get("inventory_dataset_order_sha256"):
        raise ValueError("snapshot field order hash disagrees with accepted inventory")
    pool = str(provenance.get("inventory_pool", ""))
    inventory_dir = str(provenance.get("inventory_dir", ""))
    if not inventory_dir:
        raise ValueError("snapshot lacks accepted inventory directory")
    inventory_path = Path(inventory_dir)
    if not inventory_path.is_absolute():
        inventory_path = Path(__file__).resolve().parents[2] / inventory_path
    rows, metadata = _inventory_pool_rows(inventory_path, dataset, pool)
    pool_fields = [str(row["field_path"]) for row in rows]
    if pool_fields != fields:
        raise ValueError("snapshot fields disagree with the accepted inventory pool rows")
    if metadata.get("inventory_pool_order_sha256") != provenance.get("inventory_pool_order_sha256"):
        raise ValueError("snapshot pool order hash disagrees with accepted inventory fingerprints")
    for name in (
        "inventory_pool_sha256",
        "inventory_registry_sha256",
        "inventory_fingerprints_sha256",
    ):
        expected = provenance.get(name)
        actual = metadata.get(name)
        if expected and actual and expected != actual:
            raise ValueError(f"snapshot {name} disagrees with accepted inventory files")

    source = provenance.get("source_fingerprints") or {}
    if source:
        for key in ("classification_csv", "label_csv"):
            expected = source.get(key)
            path = provenance.get("classification_path" if key == "classification_csv" else "label_path")
            if expected and path:
                if not Path(path).is_file() or _file_sha256(path) != expected:
                    raise ValueError(f"source {key} hash mismatch: {path}")
        for key in ("raw_json", "split_csv"):
            for path, expected in (source.get(key) or {}).items():
                if not Path(path).is_file() or _file_sha256(path) != expected:
                    raise ValueError(f"source {key} hash mismatch: {path}")
    return {
        "preflight": report,
        "inventory_metadata": metadata,
        "policy_version": policy_version,
        "pool": pool,
    }


def prompt_rv_layout(fields: Sequence[str]) -> dict[str, Any]:
    """Physical rows for prompt banks: field0:R, field0:V, field1:R, ..."""
    fields = [str(field) for field in fields]
    row_field_index: list[int] = []
    row_channel: list[str] = []
    field_rows: dict[str, list[int]] = {}
    for index, field in enumerate(fields):
        r_row = len(row_field_index)
        row_field_index.extend([index, index])
        row_channel.extend(["R", "V"])
        field_rows[field] = [r_row, r_row + 1]
    return {
        "kind": "field_channel_rows",
        "channels": ["R", "V"],
        "rows_per_field": 2,
        "n_rows": 2 * len(fields),
        "row_field_index": row_field_index,
        "row_channel": row_channel,
        "field_rows": field_rows,
    }


def assert_prompt_layout(index: Mapping[str, Any]) -> None:
    fields = [str(field) for field in index.get("fields") or []]
    layout = index.get("row_layout") or {}
    if layout.get("kind") != "field_channel_rows":
        raise ValueError("prompt bank row_layout.kind must be field_channel_rows")
    if int(layout.get("rows_per_field", 0)) != 2:
        raise ValueError("prompt bank rows_per_field must be 2")
    row_field = [int(value) for value in layout.get("row_field_index") or []]
    row_channel = [str(value) for value in layout.get("row_channel") or []]
    if len(row_field) != 2 * len(fields) or len(row_channel) != 2 * len(fields):
        raise ValueError("prompt bank row layout length disagrees with fields")
    expected_field: list[int] = []
    expected_channel: list[str] = []
    for index_field in range(len(fields)):
        expected_field.extend([index_field, index_field])
        expected_channel.extend(["R", "V"])
    if row_field != expected_field or row_channel != expected_channel:
        raise ValueError("prompt bank row layout is not the canonical R/V order")
    if int(index.get("n_fields", -1)) != len(fields):
        raise ValueError("prompt bank n_fields disagrees with fields")


def prompt_r_layout(fields: Sequence[str]) -> dict[str, Any]:
    """Physical rows for the three-state R-only prompt bank: one R row/field."""
    fields = [str(field) for field in fields]
    return {
        "kind": "field_rows",
        "channels": ["R"],
        "rows_per_field": 1,
        "n_rows": len(fields),
        "row_field_index": list(range(len(fields))),
        "row_channel": ["R"] * len(fields),
        "field_rows": {field: [index] for index, field in enumerate(fields)},
    }


def assert_prompt_r_layout(index: Mapping[str, Any]) -> None:
    fields = [str(field) for field in index.get("fields") or []]
    layout = index.get("row_layout") or {}
    if layout.get("kind") != "field_rows":
        raise ValueError("R-only prompt bank row_layout.kind must be field_rows")
    if int(layout.get("rows_per_field", 0)) != 1:
        raise ValueError("R-only prompt bank rows_per_field must be 1")
    row_field = [int(value) for value in layout.get("row_field_index") or []]
    row_channel = [str(value) for value in layout.get("row_channel") or []]
    if row_field != list(range(len(fields))) or row_channel != ["R"] * len(fields):
        raise ValueError("R-only prompt bank row layout is not canonical field order")
    if int(index.get("n_fields", -1)) != len(fields):
        raise ValueError("R-only prompt bank n_fields disagrees with fields")


def prompt_r_patient_matrix(
    features: Mapping[str, Mapping[str, Sequence[float]]],
    fields: Sequence[str],
    patient_id: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Assemble one patient's ``[p, dim]`` three-state R-only prompt rows."""
    fields = [str(field) for field in fields]
    pid = str(patient_id)
    vectors: list[list[float]] = []
    dim: int | None = None
    for field in fields:
        node = f"{field}:R"
        values = features.get(node) or {}
        vector = values.get(pid)
        if vector is None:
            raise ValueError(f"R-only node {node!r} is missing patient {pid!r}")
        row = [float(value) for value in vector]
        if dim is None:
            dim = len(row)
        elif len(row) != dim:
            raise ValueError(f"R-only feature dimension mismatch for {node!r}: {len(row)} vs {dim}")
        vectors.append(row)
    width = int(dim or 0)
    matrix = np.asarray(vectors if vectors else [[0.0] * width], dtype=np.float32)
    if matrix.shape != (len(fields), width):
        raise ValueError(f"R-only prompt patient matrix shape mismatch: {matrix.shape}")
    return matrix, np.ones(len(fields), dtype=bool)


def physical_rows(index: Mapping[str, Any], wanted: Sequence[str] | None = None) -> list[int]:
    """Physical row indices for logical fields under either bank layout."""
    layout = index.get("row_layout") or {}
    if layout.get("kind") == "field_channel_rows":
        return field_row_map(index, wanted)
    fields = [str(field) for field in index.get("fields") or []]
    wanted_fields = fields if wanted is None else [str(field) for field in wanted]
    missing = [field for field in wanted_fields if field not in fields]
    if missing:
        raise ValueError(f"requested logical fields absent from bank: {missing}")
    return [fields.index(field) for field in wanted_fields]


def bank_fingerprint(index: Mapping[str, Any]) -> str:
    """Content identity for a bank index (fields, layout, inventory, fit scope).

    Old banks keep their historical fields-only fingerprint so existing confs
    remain valid; inventory-driven banks include the row/column layout and
    encoding identity.
    """
    fields = [str(field) for field in index.get("fields") or []]
    if not index.get("encoding_family") and not index.get("schema"):
        # Exact legacy serialization: existing confs must keep matching.
        blob = json.dumps(fields, ensure_ascii=False, sort_keys=True)
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]
    feature_provenance = index.get("feature_provenance") or {}
    payload = {
        "schema": index.get("schema", ""),
        "encoding_protocol_version": index.get("encoding_protocol_version", ""),
        "encoding": index.get("encoding", ""),
        "encoding_family": index.get("encoding_family", ""),
        "snapshot_path": index.get("snapshot_path", ""),
        "fields": fields,
        "field_subset": bool(index.get("field_subset", False)),
        "n_snapshot_fields": index.get("n_snapshot_fields", ""),
        "row_layout": index.get("row_layout", {}),
        "column_layout": index.get("column_layout", {}),
        "inventory": index.get("inventory", {}),
        "embed_dim": index.get("embed_dim", ""),
        "width": index.get("width", ""),
        "ckpt": index.get("ckpt", ""),
        "ckpt_sha256": index.get("ckpt_sha256", ""),
        "prompt_sha256": index.get("prompt_sha256", ""),
        "prompt_provenance": {
            "prompt_sha256": feature_provenance.get("prompt_sha256", ""),
            "n_sentences": feature_provenance.get("n_sentences", ""),
            "template_sources": feature_provenance.get("template_sources", {}),
            "generated_templates": feature_provenance.get("generated_templates", []),
            "checkpoint": feature_provenance.get("checkpoint", ""),
        },
        "patients_sha256": index.get("patients_sha256", ""),
        "content_sha256": index.get("content_sha256", ""),
        "n_patients": index.get("n_patients", ""),
        "fit_patients_sha256": index.get("fit_patients_sha256", ""),
        "fit_context": index.get("fit_context", {}),
        "encoder_sha256": index.get("encoder_sha256", ""),
        "vocab_scope": index.get("vocab_scope", ""),
        "rare_threshold": index.get("rare_threshold", ""),
        "v_mask_rule": index.get("v_mask_rule", ""),
    }
    return fit_fingerprint(payload)


def field_row_map(index: Mapping[str, Any], wanted: Sequence[str] | None = None) -> list[int]:
    """Physical row indices for logical fields (both channels, field order)."""
    fields = [str(field) for field in index.get("fields") or []]
    layout = index.get("row_layout") or {}
    if layout.get("kind") == "field_rows":
        assert_prompt_r_layout(index)
        wanted_fields = fields if wanted is None else [str(field) for field in wanted]
        missing = [field for field in wanted_fields if field not in fields]
        if missing:
            raise ValueError(f"requested logical fields absent from bank: {missing}")
        return [fields.index(field) for field in wanted_fields]
    if layout.get("kind") != "field_channel_rows":
        raise ValueError("field_row_map requires a prompt bank index")
    assert_prompt_layout(index)
    wanted_fields = fields if wanted is None else [str(field) for field in wanted]
    missing = [field for field in wanted_fields if field not in fields]
    if missing:
        raise ValueError(f"requested logical fields absent from bank: {missing}")
    row_field = [int(value) for value in layout["row_field_index"]]
    rows: list[int] = []
    for field in wanted_fields:
        logical = fields.index(field)
        rows.extend(row for row, owner in enumerate(row_field) if owner == logical)
    return rows


def prompt_patient_matrix(
    features: Mapping[str, Mapping[str, Sequence[float]]],
    fields: Sequence[str],
    patient_id: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Assemble one patient's ``[2p, dim]`` R/V rows and per-row mask."""
    fields = [str(field) for field in fields]
    pid = str(patient_id)
    vectors: list[list[float]] = []
    mask: list[bool] = []
    dim: int | None = None
    for field in fields:
        for channel in ("R", "V"):
            node = f"{field}:{channel}"
            values = features.get(node) or {}
            vector = values.get(pid)
            if channel == "R" and vector is None:
                raise ValueError(f"R node {node!r} is missing patient {pid!r}")
            if vector is None:
                vectors.append([])
                mask.append(False)
                continue
            row = [float(value) for value in vector]
            if dim is None:
                dim = len(row)
            elif len(row) != dim:
                raise ValueError(f"feature dimension mismatch for {node!r}: {len(row)} vs {dim}")
            vectors.append(row)
            mask.append(True)
    width = int(dim or 0)
    matrix = np.asarray([row if row else [0.0] * width for row in vectors], dtype=np.float32)
    if matrix.shape != (2 * len(fields), width):
        raise ValueError(f"prompt patient matrix shape mismatch: {matrix.shape}")
    return matrix, np.asarray(mask, dtype=bool)


def onehot_rv_layout(encoder: Mapping[str, Any]) -> dict[str, Any]:
    """Per-field row layout from ``prediction.fit_onehot_encoder`` blocks."""
    fields: dict[str, dict[str, Any]] = {}
    width = 0
    for block in encoder.get("fields") or []:
        field = str(block["field"])
        r_categories = [str(value) for value in block.get("r_categories") or []]
        r_width = len(r_categories)
        v_type = str(block.get("v_type", "none"))
        if v_type == "continuous":
            v_width = 1
        elif v_type == "nominal":
            v_width = len(block.get("v_categories") or [])
        elif v_type == "none":
            v_width = 0
        else:
            raise ValueError(f"unsupported one-hot V type for {field}: {v_type!r}")
        is_gate = r_width + v_width
        width = max(width, is_gate + 1)
        fields[field] = {
            "r_offset": 0,
            "r_width": r_width,
            "v_offset": r_width,
            "v_width": v_width,
            "gate_column": is_gate,
            "r_categories": r_categories,
            "v_type": v_type,
            "v_categories": [str(value) for value in block.get("v_categories") or []],
            "global_r_offset": int(block["r_offset"]),
            "global_v_offset": int(block["v_column"] if v_type == "continuous" else block.get("v_offset", 0)),
            "global_v_width": v_width,
        }
    return {
        "kind": "per_field_blocks",
        "width": int(width),
        "rows_per_field": 1,
        "fields": fields,
    }


def onehot_r_layout(encoder: Mapping[str, Any]) -> dict[str, Any]:
    """Per-field R-only one-hot layout (three-state R block, no V columns)."""
    fields: dict[str, dict[str, Any]] = {}
    width = 0
    for block in encoder.get("fields") or []:
        field = str(block["field"])
        r_categories = [str(value) for value in block.get("r_categories") or []]
        r_width = len(r_categories)
        width = max(width, r_width)
        fields[field] = {
            "r_offset": 0,
            "r_width": r_width,
            "v_offset": r_width,
            "v_width": 0,
            "gate_column": None,
            "r_categories": r_categories,
            "v_type": "none",
            "v_categories": [],
            "global_r_offset": int(block["r_offset"]),
            "global_v_offset": None,
            "global_v_width": 0,
        }
    return {
        "kind": "per_field_r_blocks",
        "width": int(width),
        "rows_per_field": 1,
        "fields": fields,
    }


def assert_onehot_r_layout(index: Mapping[str, Any]) -> None:
    fields = [str(field) for field in index.get("fields") or []]
    layout = index.get("column_layout") or {}
    if layout.get("kind") != "per_field_r_blocks":
        raise ValueError("R-only onehot bank column_layout.kind must be per_field_r_blocks")
    if int(layout.get("rows_per_field", 0)) != 1:
        raise ValueError("R-only onehot bank rows_per_field must be 1")
    if sorted(layout.get("fields") or {}) != sorted(fields):
        raise ValueError("R-only onehot bank column_layout fields disagree with index fields")
    width = int(layout.get("width", 0))
    for field, spec in (layout.get("fields") or {}).items():
        if int(spec["r_width"]) <= 0 or int(spec["r_width"]) > width:
            raise ValueError(f"R-only r block width out of range for {field}")


def onehot_r_rows_from_encoder(
    encoder: Mapping[str, Any],
    layout: Mapping[str, Any],
    snapshot: Mapping[str, Any],
    patient_ids: Sequence[str],
) -> tuple[np.ndarray, np.ndarray]:
    """Transform patients into R-only one-hot rows (no V block, no gate)."""
    from field_graph.prediction import transform_onehot

    ids = [str(pid) for pid in patient_ids]
    global_matrix = transform_onehot(encoder, snapshot, ids)
    field_specs = layout["fields"]
    fields = [str(field) for field in encoder.get("fields") or []]
    width = int(layout["width"])
    rows = np.zeros((len(ids), len(fields), width), dtype=np.float32)
    gates = np.zeros((len(ids), len(fields)), dtype=bool)
    for block_index, block in enumerate(encoder.get("fields") or []):
        field = str(block["field"])
        spec = field_specs[field]
        r_width = int(spec["r_width"])
        global_offset = int(spec["global_r_offset"])
        rows[:, block_index, :r_width] = global_matrix[:, global_offset:global_offset + r_width]
    return rows, gates


def assert_onehot_layout(index: Mapping[str, Any]) -> None:
    fields = [str(field) for field in index.get("fields") or []]
    layout = index.get("column_layout") or {}
    if layout.get("kind") != "per_field_blocks":
        raise ValueError("onehot bank column_layout.kind must be per_field_blocks")
    if int(layout.get("rows_per_field", 0)) != 1:
        raise ValueError("onehot bank rows_per_field must be 1")
    if sorted(layout.get("fields") or {}) != sorted(fields):
        raise ValueError("onehot bank column_layout fields disagree with index fields")
    width = int(layout.get("width", 0))
    for field, spec in (layout.get("fields") or {}).items():
        if int(spec["gate_column"]) >= width:
            raise ValueError(f"onehot gate column out of range for {field}")


def field_column_map(index: Mapping[str, Any], wanted: Sequence[str] | None = None) -> dict[str, dict[str, Any]]:
    fields = [str(field) for field in index.get("fields") or []]
    assert_onehot_layout(index)
    wanted_fields = fields if wanted is None else [str(field) for field in wanted]
    missing = [field for field in wanted_fields if field not in fields]
    if missing:
        raise ValueError(f"requested logical fields absent from bank: {missing}")
    layout = index["column_layout"]["fields"]
    return {field: dict(layout[field]) for field in wanted_fields}


def onehot_rows_from_encoder(
    encoder: Mapping[str, Any],
    layout: Mapping[str, Any],
    snapshot: Mapping[str, Any],
    patient_ids: Sequence[str],
) -> tuple[np.ndarray, np.ndarray]:
    """Transform patients and reshape the global one-hot matrix into field rows."""
    from field_graph.prediction import transform_onehot

    ids = [str(pid) for pid in patient_ids]
    global_matrix = transform_onehot(encoder, snapshot, ids)
    field_specs = layout["fields"]
    fields = [str(field) for field in encoder.get("fields") or []]
    width = int(layout["width"])
    rows = np.zeros((len(ids), len(fields), width), dtype=np.float32)
    gates = np.zeros((len(ids), len(fields)), dtype=bool)
    for block_index, block in enumerate(encoder.get("fields") or []):
        field = str(block["field"])
        spec = field_specs[field]
        r_width = int(spec["r_width"])
        rows[:, block_index, int(spec["r_offset"]):int(spec["r_offset"]) + r_width] = global_matrix[
            :, int(spec["global_r_offset"]):int(spec["global_r_offset"]) + r_width
        ]
        v_width = int(spec["v_width"])
        if v_width:
            global_offset = int(spec["global_v_offset"])
            rows[:, block_index, int(spec["v_offset"]):int(spec["v_offset"]) + v_width] = global_matrix[
                :, global_offset:global_offset + v_width
            ]
        node = snapshot["nodes"][field]
        observed = np.asarray([pid in node.get("V", {}) for pid in ids], dtype=bool)
        gates[:, block_index] = observed
        # The gate is part of the physical matrix, not only a side mask.
        rows[:, block_index, int(spec["gate_column"])] = observed.astype(np.float32)
    return rows, gates


def fit_fingerprint(payload: Any) -> str:
    import json

    text = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


__all__ = [
    "ENCODING_PROTOCOL_VERSION",
    "ONEHOT_FAMILY",
    "PROMPT_FAMILY",
    "SCHEMA",
    "assert_onehot_layout",
    "assert_onehot_r_layout",
    "assert_prompt_layout",
    "assert_prompt_r_layout",
    "bank_fingerprint",
    "field_column_map",
    "field_row_map",
    "fit_fingerprint",
    "logical_fields",
    "onehot_r_layout",
    "onehot_r_rows_from_encoder",
    "onehot_rows_from_encoder",
    "onehot_rv_layout",
    "patients_sha256",
    "physical_rows",
    "prompt_patient_matrix",
    "prompt_r_patient_matrix",
    "prompt_r_layout",
    "prompt_rv_layout",
    "r_content_sha256",
    "rv_content_sha256",
    "select_fields",
    "verify_snapshot_manifest",
    "verify_source_snapshot",
]
