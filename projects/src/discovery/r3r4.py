"""R3/R4 coverage and concentration statistics plus a no-queue job plan.

This module is deliberately read-only for the given snapshots.  It does not
fit a model, write a queue, or touch the frozen field pools.  The R-only
comparison is a separate encoding view:

* full field: the R/V field encoding;
* R-only: an explicit three-state projection (observed/placeholder/missing)
  without the V value or V slot.

The statistics always use the fixed patient cohort in the snapshot.  Coverage
is not an intersection with patients that happen to have a V value.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import statistics
from collections import Counter
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from common.field_policy import r_three_state_token
from common.types import to_numeric
from field_graph.shared_rv_view import project_r, v_view

THREE_STATES = ("observed", "placeholder", "missing")
STATS_SCHEMA = "r3r4.field_stats.v1"
PLAN_SCHEMA = "r3r4.job_plan.v1"
MODEL_VIEWS = (
    ("mlp_clinic_flatten", "full", "prompt"),
    ("snn_clinic_flatten", "full", "prompt"),
    ("clinic_cox", "full", "onehot"),
    ("mlp_clinic_flatten", "r_only", "prompt_r3"),
    ("snn_clinic_flatten", "r_only", "prompt_r3"),
    ("clinic_cox", "r_only", "onehot_r3"),
)


def _canonical(value: Any) -> str:
    if isinstance(value, (list, tuple, dict)):
        return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return str(value)


def _event(labels: Mapping[str, Any], pid: str) -> int:
    label = labels.get(pid)
    if not isinstance(label, Mapping):
        raise ValueError(f"label missing for patient {pid!r}")
    value = label.get("event")
    if value not in (0, 1, False, True):
        raise ValueError(f"event for {pid!r} must be 0/1")
    return int(value)


def _numeric_summary(values: Sequence[Any]) -> dict[str, Any] | None:
    numbers = [to_numeric(value) for value in values]
    if not values or any(number is None for number in numbers):
        return None
    numeric = [float(number) for number in numbers]
    return {
        "numeric_count": len(numeric),
        "numeric_min": min(numeric),
        "numeric_p25": float(statistics.quantiles(numeric, n=4)[0]) if len(numeric) > 1 else numeric[0],
        "numeric_median": float(statistics.median(numeric)),
        "numeric_p75": float(statistics.quantiles(numeric, n=4)[-1]) if len(numeric) > 1 else numeric[0],
        "numeric_max": max(numeric),
        "numeric_mean": float(statistics.fmean(numeric)),
        "numeric_std": float(statistics.pstdev(numeric)) if len(numeric) > 1 else 0.0,
    }


def compute_field_stats(
    snapshot: Mapping[str, Any],
    *,
    fields: Sequence[str] | None = None,
    expected_fields: Sequence[str] | None = None,
) -> list[dict[str, Any]]:
    """Compute R3/R4 statistics for every registered field in a snapshot.

    The snapshot keeps the accepted pool and fixed cohort.  A field present in
    the inventory but absent from the snapshot is an input error, never a
    silently skipped row.  Conversely, a snapshot field is always retained,
    including constant and V-empty fields.
    """
    patients = [str(pid) for pid in snapshot.get("patients") or []]
    if not patients:
        raise ValueError("snapshot.patients is required")
    if len(set(patients)) != len(patients):
        raise ValueError("snapshot.patients contains duplicate IDs")
    nodes = snapshot.get("nodes")
    if not isinstance(nodes, Mapping):
        raise ValueError("snapshot.nodes must be a mapping")
    labels = snapshot.get("labels")
    if not isinstance(labels, Mapping):
        raise ValueError("snapshot.labels must be a mapping")
    missing_labels = sorted(set(patients) - set(labels))
    if missing_labels:
        raise ValueError(f"labels lack patients: {missing_labels[:20]}")
    if expected_fields is not None:
        missing = sorted(set(str(field) for field in expected_fields) - set(nodes))
        if missing:
            raise ValueError(
                f"registered fields absent from snapshot (no silent drop): {missing[:20]}"
            )
    selected = [str(field) for field in (fields if fields is not None else snapshot.get("fields", nodes))]
    unknown = sorted(set(selected) - set(nodes))
    if unknown:
        raise ValueError(f"requested fields absent from snapshot: {unknown[:20]}")
    fields_meta = snapshot.get("fields") or {}
    # Legal V and V-aware shared R views, computed once per snapshot.  These
    # are used only for the formal D scalar descriptive statistics; readout
    # columns, P/M rows and raw R token frequencies keep their existing
    # authorised definitions.  The UCS TSS M row is deliberately excluded by
    # the category check (its legitimate center code ``NA`` is a missingness
    # vocabulary collision, not a stage placeholder).
    shared_r_views = project_r(snapshot, selected)
    legal_v_views = v_view(snapshot, selected)

    def _value_profile(values: Sequence[Any]) -> dict[str, Any]:
        canonical = [_canonical(value) for value in values]
        counts = Counter(canonical)
        unique = len(counts)
        if not counts:
            return {"canonical": canonical, "counts": counts, "unique": 0,
                    "mode": "", "mode_count": None, "mode_tie": False,
                    "mode_ratio": None, "minority": None, "tie_values": []}
        mode_count = max(counts.values())
        modes = sorted(value for value, count in counts.items() if count == mode_count)
        mode = modes[0]
        mode_tie = len(modes) > 1
        return {"canonical": canonical, "counts": counts, "unique": unique,
                "mode": mode, "mode_count": mode_count, "mode_tie": mode_tie,
                "mode_ratio": mode_count / len(canonical),
                "minority": len(canonical) - mode_count,
                "tie_values": modes[1:] if mode_tie else []}

    total_events = sum(_event(labels, pid) for pid in patients)
    rows: list[dict[str, Any]] = []

    for field in selected:
        node = nodes[field]
        if not isinstance(node, Mapping):
            raise ValueError(f"node for {field!r} must be a mapping")
        r_map = node.get("R")
        if not isinstance(r_map, Mapping):
            raise ValueError(f"node for {field!r} lacks R mapping")
        missing_r = sorted(set(patients) - set(str(pid) for pid in r_map))
        if missing_r:
            raise ValueError(f"field {field!r} lacks R state for patients: {missing_r[:20]}")
        v_map = node.get("V") or {}
        if not isinstance(v_map, Mapping):
            raise ValueError(f"node for {field!r} has non-mapping V")
        unknown_v = sorted(set(str(pid) for pid in v_map) - set(patients))
        if unknown_v:
            raise ValueError(f"field {field!r} has V values for unknown patients: {unknown_v[:20]}")

        raw_states = [str(r_map[pid]) for pid in patients]
        raw_counts = Counter(raw_states)
        category = str((fields_meta.get(field) or {}).get("category", "")).upper()
        use_shared = category == "D" and "::" not in field
        raw_observed_patients = [pid for pid in patients if pid in v_map]
        raw_values = [v_map[pid] for pid in raw_observed_patients]
        raw_profile = _value_profile(raw_values)
        raw_three_counts = Counter(r_three_state_token(state) for state in raw_states)
        if use_shared:
            shared_observed_patients = [pid for pid in patients
                                        if pid in legal_v_views.get(field, {})]
            shared_values = [legal_v_views[field][pid] for pid in shared_observed_patients]
            shared_profile = _value_profile(shared_values)
            shared_three_counts = Counter(shared_r_views[field][pid] for pid in patients)
            # Only the 84 confirmed D statistic rows should change.  Fields
            # whose legal-V values differ only in separator rendering keep the
            # existing row; the main plan/field pool is not touched.
            effective_shared = (
                len(shared_observed_patients) != len(raw_observed_patients)
                or shared_profile["unique"] != raw_profile["unique"]
                or shared_profile["mode_ratio"] != raw_profile["mode_ratio"]
                or shared_three_counts != raw_three_counts
            )
        else:
            effective_shared = False
        if effective_shared:
            observed_patients = shared_observed_patients
            observed_values = shared_values
            profile = shared_profile
        else:
            observed_patients = raw_observed_patients
            observed_values = raw_values
            profile = raw_profile
        # The R three-state description is always the V-aware shared view for
        # D scalars, even when the legal-V values only change rendering.
        three_counts = shared_three_counts if use_shared else raw_three_counts
        canonical_values = profile["canonical"]
        value_counts = profile["counts"]
        unique_count = profile["unique"]
        mode = profile["mode"]
        mode_count = profile["mode_count"]
        mode_tie = profile["mode_tie"]
        mode_ratio = profile["mode_ratio"]
        minority_support = profile["minority"]
        modes = [mode] + profile["tie_values"] if mode else []
        minority_patients = [
            pid for pid, value in zip(observed_patients, canonical_values) if value != mode
        ] if mode else []
        minority_events = (sum(_event(labels, pid) for pid in minority_patients)
                           if mode else None)
        observed_events = sum(_event(labels, pid) for pid in observed_patients)
        v_variable = unique_count > 1
        raw_v_variable = raw_profile["unique"] > 1
        r_variable_raw = len(raw_counts) > 1
        r_variable_three = len(three_counts) > 1
        # Admission remains the original raw-R / raw-V rule.  Shared/legal
        # values only correct descriptive statistics; they must not re-rule
        # the frozen job plan or field pool.
        full_eligible = bool(r_variable_raw or raw_v_variable)
        r_only_eligible = bool(r_variable_three)

        if not full_eligible:
            # Keep the historical block-reason wording so the 84-row fix does
            # not churn unrelated descriptive text.
            full_block_reason = ("no V and raw R constant"
                                 if not raw_observed_patients else
                                 "V and raw R constant")
        else:
            full_block_reason = ""
        if not r_only_eligible:
            r_only_block_reason = ("three-state projection constant (raw R varies)"
                                   if r_variable_raw else "raw R constant")
        else:
            r_only_block_reason = ""

        numeric = _numeric_summary(observed_values)
        row = {
            "schema": STATS_SCHEMA,
            "dataset": snapshot.get("dataset", ""),
            "pool": snapshot.get("pool", ""),
            "field": field,
            "category": (fields_meta.get(field) or {}).get("category", ""),
            "role": (fields_meta.get(field) or {}).get("role", ""),
            "support_flag": (fields_meta.get(field) or {}).get("support_flag", ""),
            "research_diagnostic": str((fields_meta.get(field) or {}).get("category", "")).upper() == "M",
            "source": "snapshot",
            "snapshot_member": True,
            "n_patients": len(patients),
            "total_events": total_events,
            "v_observed": len(observed_patients),
            "coverage": len(observed_patients) / len(patients),
            "v_unique_count": unique_count,
            "v_mode": mode,
            "v_mode_count": mode_count,
            "v_mode_ratio": mode_ratio,
            "v_mode_tie": mode_tie,
            "v_mode_tie_values": modes[1:] if mode_tie else [],
            "minority_support": minority_support,
            "minority_events": minority_events,
            "observed_events": observed_events,
            "r_state_frequency": dict(sorted(raw_counts.items())),
            "r_state_count": len(raw_counts),
            "r_three_state_frequency": dict(sorted(three_counts.items())),
            "r_three_state_count": len(three_counts),
            "r_variable_raw": r_variable_raw,
            "r_variable_three": r_variable_three,
            "v_variable": v_variable,
            "v_constant": bool(observed_values) and not v_variable,
            "full_eligible": full_eligible,
            "r_only_eligible": r_only_eligible,
            "full_block_reason": full_block_reason,
            "r_only_block_reason": r_only_block_reason,
            "r_projection": "observed/placeholder/missing",
            "numeric_all": numeric is not None,
            "example_values": canonical_values[:5],
            "missing_definition": "R state not observed (placeholder or missing); V only real values",
        }
        if numeric:
            row.update(numeric)
        else:
            row.update({
                "numeric_count": None, "numeric_min": None, "numeric_p25": None,
                "numeric_median": None, "numeric_p75": None, "numeric_max": None,
                "numeric_mean": None, "numeric_std": None,
            })
        rows.append(row)
    return rows


def _write_text(path: Path, text: str) -> None:
    if path.exists():
        if path.read_text(encoding="utf-8") == text:
            return
        raise FileExistsError(f"refusing to overwrite different existing output: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def write_json(path: Path, payload: Any) -> None:
    _write_text(path, json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    columns = list(dict.fromkeys(key for row in rows for key in row))
    if not columns:
        _write_text(path, "")
        return
    import io

    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=columns, extrasaction="ignore", lineterminator="\n")
    writer.writeheader()
    for row in rows:
        clean = {
            key: json.dumps(value, ensure_ascii=False, sort_keys=True)
            if isinstance(value, (list, dict)) else ("" if value is None else value)
            for key, value in row.items()
        }
        writer.writerow(clean)
    _write_text(path, buffer.getvalue())


def registry_constant_stats(inventory_dir: str | Path, dataset: str, *,
                            pool: str = "research") -> list[dict[str, Any]]:
    """Include registered constant fields that the accepted snapshot omits.

    These rows are registry-only evidence.  They are never trainable and never
    receive fabricated V/mode/event values.  The accepted snapshot manifest is
    not modified.
    """
    path = Path(inventory_dir) / "field_registry.csv"
    if not path.is_file():
        raise FileNotFoundError(f"accepted inventory registry missing: {path}")
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        for raw in csv.DictReader(handle):
            if str(raw.get("dataset", "")) != dataset:
                continue
            if str(raw.get("research_exclusion_reason", "")) != "no_value_or_state_variation":
                continue
            category = str(raw.get("category", "")).upper()
            if pool == "formal" and category not in {"D", "P"}:
                continue
            if pool == "research" and category not in {"D", "P", "M"}:
                continue
            field = str(raw.get("field_path", ""))
            if not field:
                continue
            try:
                frequency = json.loads(raw.get("r_state_frequency") or "{}")
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid r_state_frequency for {dataset}/{field}") from exc
            frequency = {str(key): int(value) for key, value in frequency.items()}
            three: Counter[str] = Counter()
            for key, count in frequency.items():
                three[r_three_state_token(key)] += int(count)
            v_available = str(raw.get("v_available", "")).lower() == "true"
            v_observed = int(float(raw.get("observed_patients") or 0)) if v_available else 0
            v_unique = int(float(raw.get("value_unique_count") or 0)) if v_available else 0
            n_patients = int(float(raw.get("split_patients") or 0))
            rows.append({
                "schema": STATS_SCHEMA,
                "dataset": dataset,
                "pool": pool,
                "field": field,
                "category": str(raw.get("category", "")),
                "role": str(raw.get("role", "")),
                "support_flag": str(raw.get("support_flag", "")),
                "research_diagnostic": str(raw.get("category", "")).upper() == "M",
                "source": "inventory_registry",
                "snapshot_member": False,
                "registry_exclusion_reason": "no_value_or_state_variation",
                "n_patients": n_patients,
                "total_events": None,
                "v_observed": v_observed,
                "coverage": (v_observed / n_patients) if n_patients else 0.0,
                "v_unique_count": v_unique,
                "v_mode": "",
                "v_mode_count": None,
                "v_mode_ratio": None,
                "v_mode_tie": False,
                "v_mode_tie_values": [],
                "minority_support": None,
                "minority_events": None,
                "observed_events": None,
                "r_state_frequency": dict(sorted(frequency.items())),
                "r_state_count": len(frequency),
                "r_three_state_frequency": dict(sorted(three.items())),
                "r_three_state_count": len(three),
                "r_variable_raw": len(frequency) > 1,
                "r_variable_three": len(three) > 1,
                "v_variable": v_unique > 1,
                "v_constant": bool(v_available and v_unique == 1),
                "full_eligible": False,
                "r_only_eligible": False,
                "full_block_reason": "registry_excluded:no_value_or_state_variation",
                "r_only_block_reason": "registry_excluded:no_value_or_state_variation",
                "r_projection": "observed/placeholder/missing",
                "numeric_all": False,
                "example_values": [],
                "missing_definition": "R state not observed (placeholder or missing); V only real values",
                "numeric_count": None, "numeric_min": None, "numeric_p25": None,
                "numeric_median": None, "numeric_p75": None, "numeric_max": None,
                "numeric_mean": None, "numeric_std": None,
                "note": "registry-only constant field; no accepted snapshot node; no training",
            })
    return rows


def summarize_field_stats(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    return {
        "schema": STATS_SCHEMA,
        "datasets": len({row["dataset"] for row in rows}),
        "fields": len(rows),
        "full_eligible": sum(bool(row["full_eligible"]) for row in rows),
        "r_only_eligible": sum(bool(row["r_only_eligible"]) for row in rows),
        "both_eligible": sum(bool(row["full_eligible"] and row["r_only_eligible"]) for row in rows),
        "full_blocked": sum(not bool(row["full_eligible"]) for row in rows),
        "r_only_blocked": sum(not bool(row["r_only_eligible"]) for row in rows),
        "v_empty": sum(row["v_observed"] == 0 for row in rows),
        "v_constant": sum(bool(row.get("v_constant")) for row in rows),
        "mode_ties": sum(bool(row.get("v_mode_tie")) for row in rows),
        "r_three_state_constant_after_projection": sum(
            bool(row["r_variable_raw"]) and not bool(row["r_variable_three"]) for row in rows
        ),
        "registry_only": sum(not bool(row.get("snapshot_member", True)) for row in rows),
        "snapshot_fields": sum(bool(row.get("snapshot_member", True)) for row in rows),
        "management_rows": sum(str(row.get("category", "")).upper() == "M" for row in rows),
    }


def _bank_path(dataset: str, view: str, model: str, pool: str, fold: int | None,
               encoding: str | None = None) -> Path:
    from common.paths import dataset_inventory_field_bank_dir

    if encoding is None:
        encoding = "onehot" if model == "clinic_cox" else "prompt"
    base_encoding = encoding[:-len("_r3")] if str(encoding).endswith("_r3") else encoding
    if view == "r_only":
        version = "r3"
        fit_tag = "nofit" if encoding == "prompt" else f"fold{fold}"
    else:
        version = "rv2"
        fit_tag = "nofit" if encoding == "prompt" else f"fold{fold}"
    return dataset_inventory_field_bank_dir(
        dataset, base_encoding, "field-pool-inventory-2026-12-02-rstate", pool,
        "landmark_0", bank_version=version, fit_tag=fit_tag,
    )


def _inspect_bank(path: Path, *, view: str, model: str, fold: int | None,
                  pool: str, field: str, patients_sha256: str) -> tuple[str, str]:
    """Legacy bank inspect helper retained for old tests; not used by the plan.

    The current ``build_job_plan`` does not require hashes, receipts or this
    fail-closed identity check.  Actual training still validates the loaded
    fields, shapes, patients and layout before use.
    """
    index_path = path / "field_index.json"
    if not index_path.is_file():
        return "pending_bank", "field_index.json missing"
    try:
        index = json.loads(index_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return "invalid_bank", f"field_index unreadable: {exc}"
    if not isinstance(index, dict) or not index:
        return "invalid_bank", "empty or non-object field_index"
    required = ("schema", "encoding_protocol_version", "encoding", "encoding_family",
                "fields", "n_fields", "patients", "patients_sha256", "content_sha256",
                "inventory")
    missing_keys = [key for key in required if not index.get(key)]
    if missing_keys:
        return "invalid_bank", f"missing identity keys: {missing_keys}"
    if str(index.get("schema")) != "field_bank.inventory.v2":
        return "invalid_bank", f"unexpected schema: {index.get('schema')!r}"
    fields = [str(item) for item in index.get("fields") or []]
    if field not in fields:
        return "invalid_bank", f"field absent from bank fields ({len(fields)} fields)"
    if int(index.get("n_fields", -1)) != len(fields):
        return "invalid_bank", "n_fields disagrees with fields"
    patients = [str(pid) for pid in index.get("patients") or []]
    if not patients or len(set(patients)) != len(patients):
        return "invalid_bank", "patients list is empty or contains duplicates"
    if index.get("n_patients") is not None and int(index["n_patients"]) != len(patients):
        return "invalid_bank", "n_patients disagrees with patients"
    if not patients_sha256:
        return "invalid_bank", "caller did not supply fixed-cohort patients_sha256"
    if str(index.get("patients_sha256")) != patients_sha256:
        return "invalid_bank", "patients_sha256 differs from fixed cohort"
    import hashlib
    expected_patients_sha = hashlib.sha256("\n".join(sorted(set(patients))).encode("utf-8")).hexdigest()
    if str(index.get("patients_sha256")) != expected_patients_sha:
        return "invalid_bank", "bank patients_sha256 does not match its patient list"
    inventory = index.get("inventory") or {}
    inventory_missing = [key for key in ("inventory_dir", "inventory_pool", "inventory_policy_version")
                         if not inventory.get(key)]
    if inventory_missing:
        return "invalid_bank", f"inventory provenance missing: {inventory_missing}"
    if str(inventory.get("inventory_pool")) != pool:
        return "invalid_bank", f"inventory_pool {inventory.get('inventory_pool')!r} != {pool!r}"
    ordinary = str(index.get("encoding_family", "")).startswith("ordinary_")
    if not ordinary and not str(index.get("content_sha256") or ""):
        return "invalid_bank", "content_sha256 missing"
    provenance = index.get("feature_provenance") or {}
    if not ordinary and not str(index.get("ckpt_sha256") or index.get("encoder_sha256") or ""):
        return "invalid_bank", "encoder/checkpoint hash missing"
    if (view == "full" and model != "clinic_cox"
            or view == "r_only" and model != "clinic_cox") and not ordinary:
        if not isinstance(provenance, dict) or not (provenance.get("checkpoint") or provenance.get("encoder")):
            return "invalid_bank", "prompt feature source/encoder provenance missing"
        if not str(index.get("prompt_sha256") or provenance.get("prompt_sha256") or ""):
            return "invalid_bank", "prompt/source hash missing"
    elif not ordinary and not str(index.get("encoder_sha256") or ""):
        return "invalid_bank", "onehot encoder hash missing"
    expected_family = (
        "prompt_rv" if view == "full" and model != "clinic_cox"
        else "onehot_rv" if view == "full"
        else "prompt_r3" if model != "clinic_cox"
        else "onehot_r3"
    )
    actual_family = str(index.get("encoding_family", ""))
    if ordinary:
        allowed = {"ordinary_rv", "ordinary_r3"}
    elif model == "clinic_cox":
        allowed = {"onehot_rv", "onehot_r3"}
    else:
        allowed = {"prompt_rv", "prompt_r3"}
    if actual_family not in allowed:
        return "invalid_bank", f"encoding_family {actual_family!r} not in {sorted(allowed)!r}"
    if view == "full" and model != "clinic_cox":
        layout = index.get("row_layout") or {}
        if layout.get("kind") != "field_channel_rows" or int(index.get("rows_per_field", 0)) != 2:
            return "invalid_bank", "full prompt layout is not two-row field_channel_rows"
        row_field = [int(value) for value in layout.get("row_field_index") or []]
        row_channel = [str(value) for value in layout.get("row_channel") or []]
        if len(row_field) != 2 * len(fields) or len(row_channel) != 2 * len(fields):
            return "invalid_bank", "full prompt row layout length mismatch"
        if row_channel[::2] != ["R"] * len(fields) or row_channel[1::2] != ["V"] * len(fields):
            return "invalid_bank", "full prompt row channels are not R/V"
    elif view == "r_only" and model != "clinic_cox":
        layout = index.get("row_layout") or {}
        if layout.get("kind") != "field_rows" or int(index.get("rows_per_field", 0)) != 1:
            return "invalid_bank", "R-only prompt layout is not one-row field_rows"
        if [int(value) for value in layout.get("row_field_index") or []] != list(range(len(fields))):
            return "invalid_bank", "R-only prompt row layout is not field order"
        if any(str(value) != "R" for value in layout.get("row_channel") or []):
            return "invalid_bank", "R-only prompt contains a non-R row"
    else:
        layout = index.get("column_layout") or {}
        expected_layout = "per_field_blocks" if view == "full" else "per_field_r_blocks"
        if layout.get("kind") != expected_layout or int(layout.get("rows_per_field", 0)) != 1:
            return "invalid_bank", f"onehot layout is not {expected_layout}"
        if sorted(layout.get("fields") or {}) != sorted(fields):
            return "invalid_bank", "onehot layout fields disagree with index fields"
        fit_context = index.get("fit_context") or {}
        if fit_context.get("kind") != "fold" or int(fit_context.get("fold", -1)) != int(fold):
            return "invalid_bank", f"fit_context is not fold {fold}"
        if not str(index.get("fit_patients_sha256") or ""):
            return "invalid_bank", "fit_patients_sha256 missing"
    pt_dir = path / "embeddings" / "pt"
    missing_files = [pid for pid in patients if not (pt_dir / f"{pid}.pt").is_file()]
    if missing_files:
        return "invalid_bank", f"missing patient embeddings: {missing_files[:10]}"
    try:
        from discovery.candidate_pool import validate_inventory_bank
        validate_inventory_bank(index)
    except (OSError, ValueError, KeyError) as exc:
        return "invalid_bank", f"accepted pool/source validation failed: {exc}"
    return "ready", "bank identity/layout/patients/files/source verified"


def _task_identity(dataset: str, field: str, model: str, view: str, encoding: str,
                   pool: str, patients_sha256: str, bank_paths: Sequence[Path],
                   *, scope: Mapping[str, Any] | None = None) -> tuple[str, dict[str, Any]]:
    """Legacy task fingerprint helper; no current R3/R4 command calls it."""
    import hashlib
    banks = []
    expanded = list(bank_paths) if len(bank_paths) == 5 else [bank_paths[0]] * 5
    for index, path in enumerate(expanded):
        index_path = path / "field_index.json"
        entry = {"fold": index, "path": str(path), "field_index_sha256": ""}
        if index_path.is_file():
            entry["field_index_sha256"] = hashlib.sha256(index_path.read_bytes()).hexdigest()
        banks.append(entry)
    folds = (scope or {}).get("folds") or [
        {"fold": index, "train_sha256": "", "test_sha256": "", "split_sha256": ""}
        for index in range(5)
    ]
    payload = {
        "dataset": dataset, "field": field, "model": model, "view": view,
        "encoding": encoding, "pool": pool, "fields": [field],
        "patients_sha256": str((scope or {}).get("patients_sha256") or patients_sha256),
        "folds": folds, "banks": banks,
        "split_sha256": str((scope or {}).get("split_sha256") or ""),
        "label_sha256": str((scope or {}).get("label_sha256") or ""),
        "protocol": str((scope or {}).get("protocol") or "5foldcv/seed0/landmark_0/epochs12"),
        "checkpoint_rule": str((scope or {}).get("checkpoint_rule") or "best_val_epoch_12"),
    }
    text = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16], payload


def build_job_plan(
    rows: Sequence[Mapping[str, Any]],
    *,
    out_root: Path,
    pool: str,
    models: Sequence[tuple[str, str, str]] = MODEL_VIEWS,
    scope: Mapping[str, Mapping[str, Any]] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Build a plain field×model×view×fold plan (no identity/receipt gate)."""
    task_rows: list[dict[str, Any]] = []
    fold_rows: list[dict[str, Any]] = []
    for row in rows:
        dataset = str(row["dataset"])
        field = str(row["field"])
        for model, view, encoding in models:
            eligible = bool(row["full_eligible"] if view == "full" else row["r_only_eligible"])
            reason = row["full_block_reason"] if view == "full" else row["r_only_block_reason"]
            is_onehot = encoding in {"onehot", "onehot_r3", "ordinary", "ordinary_r3"}
            bank_paths = (
                [_bank_path(dataset, view, model, pool, fold, encoding=encoding)
                 for fold in range(5)]
                if is_onehot else [_bank_path(dataset, view, model, pool, None,
                                              encoding=encoding)] * 5
            )
            missing = [str(path) for path in bank_paths if not (path / "field_index.json").is_file()]
            if not eligible:
                status = "not_estimable"
            elif missing:
                status = "pending_bank"
            else:
                status = "ready"
            task = {
                "dataset": dataset,
                "field": field,
                "source": str(row.get("source", "")),
                "model": model,
                "view": view,
                "encoding": encoding,
                "status": status,
                "reason": reason if not eligible else ("required bank missing" if missing else "ready"),
                "n_folds": 5,
                "bank_paths": [str(path) for path in bank_paths],
                "missing_banks": missing,
                "output_dir": str(out_root / dataset / _safe(field) / model / view),
                "resource": "gpu:0/1/2 (one task at a time)" if model != "clinic_cox" else "cpu",
                "trainable": status == "ready",
            }
            task_rows.append(task)
            for fold in range(5):
                fold_rows.append({
                    "dataset": dataset,
                    "field": field,
                    "model": model,
                    "view": view,
                    "encoding": encoding,
                    "fold": fold,
                    "status": status,
                    "reason": task["reason"],
                    "bank": str(bank_paths[fold]),
                    "output_dir": str(out_root / dataset / _safe(field) / model / view / f"fold{fold}"),
                })
    return task_rows, fold_rows


def _safe(value: str) -> str:
    return "".join(ch if ch.isalnum() or ch in "-_." else "_" for ch in value)


def write_stats_bundle(
    out: Path,
    rows: Sequence[Mapping[str, Any]],
    *,
    source: Mapping[str, Any],
) -> dict[str, Any]:
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "field_stats.csv", rows)
    registry_only = [row for row in rows if not bool(row.get("snapshot_member", True))]
    write_csv(out / "registry_only.csv", registry_only)
    by_dataset: dict[str, list[Mapping[str, Any]]] = {}
    for row in rows:
        by_dataset.setdefault(str(row["dataset"]), []).append(row)
    for dataset, dataset_rows in sorted(by_dataset.items()):
        write_csv(out / "by_dataset" / f"{_safe(dataset)}.csv", dataset_rows)
    summary = summarize_field_stats(rows)
    summary.update({
        "source": dict(source),
        "outputs": {
            "field_stats.csv": "all fields, including V-empty and constant fields",
            "registry_only.csv": "registered constant fields omitted by accepted snapshots",
            "by_dataset/": "per-dataset copies",
        },
        "no_model": True,
        "no_queue": True,
    })
    write_json(out / "summary.json", summary)
    return summary


def write_plan_bundle(
    out: Path,
    task_rows: Sequence[Mapping[str, Any]],
    fold_rows: Sequence[Mapping[str, Any]],
    *,
    stats_path: Path,
    pool: str,
) -> dict[str, Any]:
    write_csv(out / "job_plan.csv", task_rows)
    write_csv(out / "job_plan_folds.csv", fold_rows)
    counts: dict[str, int] = {}
    for row in task_rows:
        counts[str(row["status"])] = counts.get(str(row["status"]), 0) + 1
    fold_counts: dict[str, int] = {}
    for row in fold_rows:
        fold_counts[str(row["status"])] = fold_counts.get(str(row["status"]), 0) + 1
    summary = {
        "schema": PLAN_SCHEMA,
        "pool": pool,
        "stats": str(stats_path),
        "tasks": len(task_rows),
        "fold_jobs": len(fold_rows),
        "status_counts": dict(sorted(counts.items())),
        "fold_status_counts": dict(sorted(fold_counts.items())),
        "trainable_tasks": counts.get("ready", 0),
        "not_estimable_placeholders": counts.get("not_estimable", 0),
        "trainable_fold_jobs": fold_counts.get("ready", 0),
        "queue_written": False,
        "note": "dry-run plan only; no enqueue, no training",
        "outputs": ["job_plan.csv", "job_plan_folds.csv"],
    }
    write_json(out / "summary.json", summary)
    return summary


def patient_nll(logits: Any, times: Sequence[float], events: Sequence[bool],
                edges: Sequence[float]) -> list[float]:
    """Standard patient-level discrete survival NLL used by v(R→O)."""
    from field_graph.prediction import discrete_survival_nll

    values = discrete_survival_nll(
        np.asarray(logits, dtype=float), np.asarray(times, dtype=float),
        np.asarray(events, dtype=bool), np.asarray(edges, dtype=float),
    )
    return [float(value) for value in values]


def no_covariate_baseline_logits(train_times: Sequence[float], train_events: Sequence[bool],
                                 *, n_bins: int = 4) -> tuple[list[float], list[list[float]]]:
    """Training-fold no-covariate discrete hazard baseline and its time grid."""
    from field_graph.prediction import _baseline_logits, _time_grid

    times = np.asarray(train_times, dtype=float)
    events = np.asarray(train_events, dtype=bool)
    edges = _time_grid(times, int(n_bins))
    logits = _baseline_logits(times, events, edges)
    return [float(value) if math.isfinite(float(value)) else None for value in edges], [
        [float(value) for value in logits] for _ in range(1)
    ][0]


def availability_v(model_nll: Sequence[float], baseline_nll: Sequence[float]) -> float | None:
    """v(R→O) = 1 - mean L(model) / mean L(no-covariate baseline)."""
    if len(model_nll) != len(baseline_nll):
        raise ValueError("model and baseline NLL lengths differ")
    if not model_nll:
        return None
    model_mean = float(sum(float(value) for value in model_nll) / len(model_nll))
    baseline_mean = float(sum(float(value) for value in baseline_nll) / len(baseline_nll))
    if not math.isfinite(model_mean) or not math.isfinite(baseline_mean) or baseline_mean == 0.0:
        return None
    return 1.0 - model_mean / baseline_mean


__all__ = [
    "MODEL_VIEWS",
    "PLAN_SCHEMA",
    "STATS_SCHEMA",
    "availability_v",
    "build_job_plan",
    "compute_field_stats",
    "no_covariate_baseline_logits",
    "patient_nll",
    "registry_constant_stats",
    "summarize_field_stats",
    "write_csv",
    "write_json",
    "write_plan_bundle",
    "write_stats_bundle",
]
