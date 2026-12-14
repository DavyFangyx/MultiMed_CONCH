"""Type-wise encoding with a double-state record-status channel:
z-scored numeric, unordered one-hot (rare
threshold configurable), externally-fixed thermometer cumulative columns, and
true binary single columns, with one shared binary R channel for Full and
R-only.

Fit happens on the outer-fold training patients only; transform never
extends the vocabulary or the numeric statistics.  A legal category unseen in
training keeps its V block at zero (R stays observed) and is reported;
``__OTHER__`` exists only when the rare threshold actually merged training
categories, so no column is activated that training never used.  Full is
``[R|V]`` with no independent gate column; V validity is read from the shared
binary R channel (observed=1; placeholder/missing=0).  Conflicting multi-level aggregates are reported and
refuse to be silently coded; a field without an official type or explicit
override is ``pending`` and is not silently one-hot encoded.

User ruling (2026-12-08): discrete fields default to plain one-hot with
rare=1; continuous fields keep their raw value under train-fold mean/std
z-scoring (ddof=0, missing mean-filled -> 0).  The thermometer cumulative
encoding exists as an isolated non-default reference
(``allow_thermometer=True``) and is never auto-selected: 这种编码方式确实存在，
但它并不是目前生存分析中最主流、最常见的有序变量编码方式。  Ordered field
types keep the name ``ordinal``; ``thermometer`` is only the encoding name.
"""
from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np

from field_graph.field_encoding_config import (
    BINARY_FIELDS,
    legal_real_tokens_for,
    ordinal_spec,
    placeholder_tokens_for,
    resolve_field_kind,
)
from field_graph.shared_rv_view import part_state, shared_r_state, split_parts

R_STATES = ["observed", "no_valid_value"]
R_WIDTH = 1
V_OFFSET = R_WIDTH


def _numeric_value(parts: Sequence[str]):
    from common.types import to_numeric
    numbers = []
    for part in parts:
        number = to_numeric(part)
        if number is None:
            return None
        numbers.append(float(number))
    if not numbers:
        return None
    if len({str(n) for n in numbers}) > 1:
        return "conflict"
    return numbers[0]


def fit_ordinary_encoder(snapshot: Mapping[str, Any], train_ids: Sequence[str], *,
                         schema_ids: Sequence[str] | None = None,
                         fields: Sequence[str] | None = None,
                         rare_threshold: int = 1,
                         r_only: bool = False,
                         allow_thermometer: bool = False,
                         official_meta: dict[str, dict[str, str]] | None = None) -> dict[str, Any]:
    if official_meta is None:
        from discovery.field_bank_spec import load_official_field_meta
        official_meta = load_official_field_meta()
    patients = [str(pid) for pid in snapshot.get("patients", [])]
    train = [str(pid) for pid in train_ids]
    schema = (list(patients) if schema_ids is None else [str(pid) for pid in schema_ids])
    full_cohort = set(schema) == set(patients)
    unknown = sorted((set(train) | set(schema)) - set(patients))
    if unknown:
        raise ValueError(f"ordinary fit/schema patients absent from snapshot: {unknown[:20]}")
    selected = set(str(field) for field in fields) if fields is not None else None
    blocks: list[dict[str, Any]] = []
    for field, node in snapshot.get("nodes", {}).items():
        if selected is not None and field not in selected:
            continue
        kind = resolve_field_kind(field, official_meta, allow_thermometer=allow_thermometer)
        extra_placeholder = placeholder_tokens_for(field)
        legal_tokens = legal_real_tokens_for(field)
        block: dict[str, Any] = {
            "field": field,
            "kind": kind,
            "v_type": "none",
            "v_offset": V_OFFSET,
            "v_width": 0,
            "status": "ok",
            "unsupported": [],
        }
        if kind == "pending":
            # No official type and no explicit override: report instead of
            # silently falling back to one-hot. The R block stays available.
            block["status"] = "pending_official_type"
            block["unsupported"].append(
                "no official GDC type and no explicit override; V block not encoded")
            blocks.append(block)
            continue
        if r_only:
            # R-only view: only the shared binary R channel; no V fitting.
            blocks.append(block)
            continue
        v = node.get("V", {})
        train_v = [(pid, v[pid]) for pid in train if pid in v]
        vocab_v = [(pid, v[pid]) for pid in schema if pid in v]
        # ---------------- numeric ----------------
        if kind == "numeric":
            values = []
            for pid, value in train_v:
                parts = split_parts(value)
                real, placeholder, _ = part_state(parts, extra_placeholder, legal_tokens)
                if not real:
                    continue
                number = _numeric_value(real)
                if number == "conflict":
                    block["unsupported"].append(f"patient={pid} conflicting numeric aggregate {value!r}")
                elif number is None:
                    block["unsupported"].append(f"patient={pid} non-numeric value {value!r}")
                else:
                    values.append(float(number))
            if not values:
                block["status"] = "unsupported_no_train_values"
                block["v_type"] = "none"
            else:
                mean = float(np.mean(values))
                std = float(np.std(values))
                block["v_type"] = "numeric"
                block["v_width"] = 1
                block["numeric"] = {"mean": mean, "std": std,
                                    "zero_variance": bool(std == 0.0),
                                    "n_train_values": len(values)}
                if std == 0.0:
                    block["numeric"]["scale"] = 1.0
                else:
                    block["numeric"]["scale"] = std
        # ---------------- set (official array[enum]) ----------------
        elif kind == "set":
            counts: dict[str, int] = {}
            for pid, value in vocab_v:
                real, _, _ = part_state(split_parts(value), extra_placeholder, legal_tokens)
                for member in sorted(set(real)):
                    counts[member] = counts.get(member, 0) + 1
            kept = sorted(member for member, count in counts.items()
                          if count >= rare_threshold)
            merged = {member: count for member, count in counts.items()
                      if count < rare_threshold}
            categories = [*kept]
            if merged:
                categories.append("__OTHER__")
            if not categories:
                block["status"] = "unsupported_no_train_values"
                block["v_type"] = "none"
            else:
                block["v_type"] = "set"
                block["v_width"] = len(categories)
                block["v_categories"] = categories
                block["v_map"] = {category: index for index, category in enumerate(categories)}
                block["has_other_column"] = "__OTHER__" in block["v_map"]
            block["rare_threshold"] = int(rare_threshold)
            block["merged_members"] = merged
            block["merged_patient_count"] = sum(merged.values())
            block["train_member_count"] = len(counts)
        # ---------------- unordered ----------------
        elif kind == "unordered":
            counts: dict[str, int] = {}
            binary_reference = BINARY_FIELDS.get(field)
            allowed_binary = (
                {binary_reference["zero"].strip().lower(),
                 binary_reference["one"].strip().lower()}
                if binary_reference else None
            )
            for pid, value in vocab_v:
                real, _, _ = part_state(split_parts(value), extra_placeholder, legal_tokens)
                if not real:
                    continue
                category = "|".join(real)
                counts[category] = counts.get(category, 0) + 1
                if allowed_binary is not None:
                    illegal = [part for part in real
                               if part.strip().lower() not in allowed_binary]
                    if illegal:
                        block["unsupported"].append(
                            f"patient={pid} illegal binary value(s) {illegal} in {value!r}")
            if binary_reference is not None:
                # Multi-record field: direction table kept only to flag values
                # outside No/Yes; the layout is still category one-hot.
                block["binary_reference"] = dict(binary_reference)
            kept = sorted(category for category, count in counts.items()
                          if count >= rare_threshold)
            merged = {category: count for category, count in counts.items()
                      if count < rare_threshold}
            # __OTHER__ only when some training category was actually merged:
            # with rare=1 no column is created that training never activates.
            categories = [*kept]
            if merged:
                categories.append("__OTHER__")
            if not categories:
                block["status"] = "unsupported_no_train_values"
                block["v_type"] = "none"
            else:
                block["v_type"] = "unordered"
                block["v_width"] = len(categories)
                block["v_categories"] = categories
                block["v_map"] = {category: index for index, category in enumerate(categories)}
                block["has_other_column"] = "__OTHER__" in block["v_map"]
            block["rare_threshold"] = int(rare_threshold)
            block["merged_categories"] = merged
            block["merged_patient_count"] = sum(merged.values())
            block["train_category_count"] = len(counts)
        # ---------------- thermometer ----------------
        elif kind == "thermometer":
            dataset = str(snapshot.get("dataset") or "")
            spec = ordinal_spec(field, dataset)
            levels = [str(level) for level in spec["levels"]]
            level_index = {level.lower(): i for i, level in enumerate(levels)}
            block["ordinal_dataset"] = dataset
            for pid, value in train_v:
                real, _, _ = part_state(split_parts(value), extra_placeholder, legal_tokens)
                if not real:
                    continue
                distinct = sorted(set(real))
                if len(distinct) > 1:
                    block["unsupported"].append(
                        f"patient={pid} conflicting ordinal aggregate {value!r}")
                    continue
                if distinct[0].lower() not in level_index:
                    block["unsupported"].append(
                        f"patient={pid} unknown ordinal level {distinct[0]!r} "
                        f"(pending: {', '.join(spec.get('pending') or ['none'])})")
            k = len(levels)
            block["v_type"] = "thermometer"
            block["v_width"] = max(k - 1, 0)
            block["ordinal_levels"] = levels
            block["ordinal_level_index"] = level_index
            block["ordinal_evidence"] = spec["evidence"]
            block["ordinal_scope"] = spec["scope"]
        # ---------------- binary ----------------
        elif kind == "binary":
            spec = BINARY_FIELDS[field]
            zero, one = spec["zero"], spec["one"]
            zero_lower, one_lower = zero.lower(), one.lower()
            for pid, value in train_v:
                real, _, _ = part_state(split_parts(value), extra_placeholder, legal_tokens)
                if not real:
                    continue
                distinct = sorted(set(real))
                if len(distinct) > 1:
                    block["unsupported"].append(
                        f"patient={pid} conflicting binary aggregate {value!r}")
                    continue
                if distinct[0].lower() not in (zero_lower, one_lower):
                    block["unsupported"].append(
                        f"patient={pid} unknown binary level {distinct[0]!r}")
            block["v_type"] = "binary"
            block["v_width"] = 1
            block["binary"] = {"zero": zero, "one": one}
        if block["unsupported"]:
            block["status"] = "unsupported_values"
        blocks.append(block)
    return {
        "encoding": "type_wise",
        "r_only": bool(r_only),
        "r_states": list(R_STATES),
        "r_width": R_WIDTH,
        "fields": blocks,
        "n_fields": len(blocks),
        "rare_threshold": int(rare_threshold),
        "train_patients": train,
        "schema_patients": schema,
        "n_train_patients": len(train),
        "n_schema_patients": len(schema),
        "schema_patient_n": len(schema),
        "vocab_scope": "full_cohort" if full_cohort else "train_only",
    }


def ordinary_layout(encoder: Mapping[str, Any]) -> dict[str, Any]:
    if int(encoder.get("r_width", 0)) != R_WIDTH:
        raise ValueError("type-wise encoding requires binary R; refit the old three-state encoder")
    width = R_WIDTH
    fields = {}
    for block in encoder.get("fields") or []:
        v_width = int(block.get("v_width") or 0)
        if not encoder.get("r_only"):
            width = max(width, V_OFFSET + v_width)
        fields[str(block["field"])] = {
            "r_offset": 0,
            "r_width": R_WIDTH,
            "v_offset": V_OFFSET,
            "v_width": v_width,
            "kind": str(block.get("kind") or ""),
        }
    return {
        "kind": "per_field_r_blocks" if encoder.get("r_only") else "per_field_blocks",
        "width": int(width),
        "rows_per_field": 1,
        "fields": fields,
    }


def _r_vector(field: str, node: Mapping[str, Any], pid: str) -> tuple[int, np.ndarray]:
    token = shared_r_state(field, node["R"][pid], node.get("V", {}).get(pid))
    observed = int(token == "observed")
    return observed, np.asarray([observed], dtype=np.float32)


def _encode_value(block: Mapping[str, Any], parts: Sequence[str],
                  real: Sequence[str], placeholder: bool,
                  unseen: set[str] | None = None) -> np.ndarray:
    v_width = int(block.get("v_width") or 0)
    vector = np.zeros(v_width, dtype=np.float32)
    if not real:
        return vector
    v_type = block.get("v_type")
    if v_type == "numeric":
        number = _numeric_value(list(real))
        if number is None or number == "conflict":
            raise ValueError(f"numeric V conflict/non-numeric for {block['field']}: {real!r}")
        stats = block["numeric"]
        vector[0] = float((float(number) - stats["mean"]) / stats["scale"])
    elif v_type == "set":
        for member in sorted(set(real)):
            index = block["v_map"].get(member)
            if index is None:
                index = block["v_map"].get("__OTHER__")
                if index is None:
                    if unseen is not None:
                        unseen.add(member)
                    continue
            vector[index] = 1.0
    elif v_type == "unordered":
        category = "|".join(real)
        index = block["v_map"].get(category)
        if index is None:
            index = block["v_map"].get("__OTHER__")
            if index is None:
                # Legal label never seen in training: keep the V block zero
                # (do not create a column training never learned) and report
                # it; the R block remains valid.
                if unseen is not None:
                    unseen.add(category)
                return vector
        vector[index] = 1.0
    elif v_type in ("thermometer", "ordinal"):
        # Legacy artifacts wrote v_type="ordinal"; both names use the same
        # k-1 cumulative path.  New encoders write "thermometer".
        distinct = sorted(set(real))
        if len(distinct) > 1:
            raise ValueError(f"thermometer conflict for {block['field']}: {real!r}")
        level = distinct[0]
        index = block["ordinal_level_index"].get(level.lower())
        if index is None:
            raise ValueError(f"unknown ordinal level for {block['field']}: {level!r}")
        # thresholds at levels 2..K -> columns 0..K-2 set when index >= col+1
        for column in range(v_width):
            if index >= column + 1:
                vector[column] = 1.0
    elif v_type == "binary":
        distinct = sorted(set(real))
        if len(distinct) > 1:
            raise ValueError(f"binary conflict for {block['field']}: {real!r}")
        level = distinct[0].lower()
        if level == str(block["binary"]["zero"]).lower():
            vector[0] = 0.0
        elif level == str(block["binary"]["one"]).lower():
            vector[0] = 1.0
        else:
            raise ValueError(f"unknown binary level for {block['field']}: {level!r}")
    return vector


def ordinary_rows_from_encoder(encoder: Mapping[str, Any], layout: Mapping[str, Any],
                               snapshot: Mapping[str, Any],
                               patient_ids: Sequence[str],
                               report: dict[str, Any] | None = None,
                               ) -> np.ndarray:
    """Transform patients into ``[R | V]`` field rows.

    There is no independent gate input column: the V block is non-zero only
    when a real value exists. R=1 records an observed value; placeholder and
    missing both have R=0 and an all-zero V block.
    """
    ids = [str(pid) for pid in patient_ids]
    if int(encoder.get("r_width", 0)) != R_WIDTH:
        raise ValueError("type-wise encoding requires binary R; refit the old three-state encoder")
    width = int(layout["width"])
    fields_order = [str(block["field"]) for block in encoder["fields"]]
    rows = np.zeros((len(ids), len(fields_order), width), dtype=np.float32)
    for block_index, block in enumerate(encoder["fields"]):
        field = str(block["field"])
        node = snapshot["nodes"][field]
        v_offset = V_OFFSET
        v_width = int(block.get("v_width") or 0)
        extra_placeholder = placeholder_tokens_for(field)
        legal_tokens = legal_real_tokens_for(field)
        unseen_categories: set[str] = set()
        unseen_rows = 0
        for row, pid in enumerate(ids):
            observed, r_vector = _r_vector(field, node, pid)
            rows[row, block_index, 0:R_WIDTH] = r_vector
            if encoder.get("r_only") or not observed:
                continue
            value = node.get("V", {}).get(pid)
            if value is None:
                continue
            parts = split_parts(value)
            real, placeholder, _ = part_state(parts, extra_placeholder, legal_tokens)
            if not real or block.get("v_type") in (None, "none"):
                # V inactive (placeholder/missing/unsupported/no-train-stats):
                # the R block keeps its own state; no value is fabricated.
                continue
            before = len(unseen_categories)
            vector = _encode_value(block, parts, real, placeholder,
                                   unseen=unseen_categories)
            if len(unseen_categories) > before:
                unseen_rows += 1
            rows[row, block_index, v_offset:v_offset + v_width] = vector
        if report is not None and unseen_categories:
            report[field] = {
                "unseen_categories": sorted(unseen_categories),
                "unseen_rows": unseen_rows,
            }
    return rows


__all__ = [
    "R_STATES", "R_WIDTH", "V_OFFSET", "fit_ordinary_encoder",
    "ordinary_layout", "ordinary_rows_from_encoder",
]
