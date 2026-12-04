"""Single authoritative field classification, pool policy and usage contract.

The module is deliberately dependency-light (standard library + the existing
missingness vocabulary) so discovery, field_graph, selection, manual_pipeline
and Clinic_Analyzer can import the same implementation without pulling in
torch, pandas or plotting code.

Three objects are kept separate:

* the **registered set** of locally present paths and their structural roles;
* the **base legal pools** (formal D/P, research D/P/M);
* the **run policy** (an explicit experiment-two rule arm or a frozen
  experiment-three strategy) that acts on a base pool for given training
  patients.

Only this module decides categories, roles and R/V admission.  Consumers must
not re-implement the mapping or silently fall back to ``kept_fields.json``.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, MutableMapping, Sequence


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CLASSIFICATION_PATH = (
    PROJECT_ROOT / "ClinicDatasets" / "field_classification" / "csv"
    / "gdc_portal_field_classification.csv"
)
DEFAULT_FILTER_RULES_PATH = PROJECT_ROOT / "templates" / "field_filter_rules.json"

# Explicit policy version.  Any semantic change to classification, admission or
# the R-state rule must change this token so old inventory/snapshot directories
# are not mistaken for the new rules.
POOL_POLICY_VERSION = "field-pool-inventory-2026-12-02-rstate"

FORMAL_CATEGORIES = frozenset({"D", "P"})
RESEARCH_CATEGORIES = frozenset({"D", "P", "M"})
ALL_CATEGORIES = frozenset({"D", "P", "M", "O"})
ALIGNMENT_SUBCATEGORIES = frozenset({"标识符", "关联链接"})
AUDIT_SUBCATEGORIES = frozenset({"系统元数据"})

# Derived fields that are not in the GDC classification table but whose use is
# declared explicitly.  They are management references, never formal features.
AUXILIARY_FIELDS: dict[str, dict[str, str]] = {
    "field_signal_03_tss_code": {
        "category": "M",
        "source": "patient_id TCGA barcode second segment",
        "derivation": "explicit_tss_barcode_rule",
    },
}

_MISSING = {
    "",
    "null",
    "none",
    "missing",
    "not reported",
    "unknown",
    "not applicable",
    "not available",
    "not evaluated",
    "not otherwise specified",
    "indeterminate",
    "cannot be assessed",
    "unspecified",
    "na",
    "n/a",
    "--",
}
_OBSERVED_STATES = {"observed", "valid", "present", "has_value", "real", "value", "1", "true"}

_ENTITY_MAP = {
    "diagnoses": "diagnosis",
    "exposures": "exposure",
    "family_histories": "family_history",
    "follow_ups": "follow_up",
    "treatments": "treatment",
    "pathology_details": "pathology_detail",
    "molecular_tests": "molecular_test",
    "other_clinical_attributes": "other_clinical_attribute",
    "demographic": "demographic",
    "case": "case",
    "project": "project",
}

POOL_POLICY = {
    "version": POOL_POLICY_VERSION,
    "formal_model_categories": sorted(FORMAL_CATEGORIES),
    "research_categories": sorted(RESEARCH_CATEGORIES),
    "outcome_category_excluded": "O",
    "alignment_subcategories": sorted(ALIGNMENT_SUBCATEGORIES),
    "audit_subcategories": sorted(AUDIT_SUBCATEGORIES),
    "time_anchor_rule": "days_to_* except days_to_birth; index_date",
    "management_reference_rule": "M fields outside identifier/link/audit blocks that are usable at landmark 0",
    "alias_rule": "R5 aliases are registered but not removed; formal and research pools both keep locally present aliases",
    "formal_admission": "D/P with V or full-R variation, usable at landmark 0; aliases are not excluded",
    "research_admission": "D/P/M with V or full-R variation, usable at landmark 0",
    "value_state_rule": "V uses only real values from landmark-qualified slots; R uses observed/each original placeholder token/missing from the same slots; untrimmed values are audit only; R and V availability are judged separately, so post-landmark V does not remove pre-landmark R variation",
    "r_state_rule": "R variation is judged on the complete per-patient R state frequency table (observed, each original placeholder token, missing), never on only the observed/placeholder/missing totals; R-admitted support_n is the minimum frequency over distinct R states",
    "not_estimable_rule": "no value and no R-state variation are reported as not estimable, never filled",
    "landmark": 0,
    "label_event_threshold": 100,
}


def _norm(value: Any) -> str:
    return " ".join(str(value).strip().lower().split())


def _leaf(path: str) -> str:
    return str(path).replace("[]", "").split(".")[-1]


def mapping_entity(stripped: str) -> str:
    """Map a raw JSON path to the GDC clinical entity used by the table."""
    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))
    from ClinicDatasets.gdc_field_tables import mapping_entity as _mapping_entity

    return _mapping_entity(stripped)


# ---------------------------------------------------------------------------
# Registration: classification, roles, aliases
# ---------------------------------------------------------------------------

def load_classification(
    path: str | Path | None = None,
) -> tuple[dict[str, dict[str, str]], list[dict[str, str]]]:
    """Read the authoritative GDC classification table.

    Returns ``(mapping, rows)`` where the mapping key is ``entity.field``.
    """
    source = Path(path) if path is not None else DEFAULT_CLASSIFICATION_PATH
    rows: list[dict[str, str]] = []
    mapping: dict[str, dict[str, str]] = {}
    with source.open("r", encoding="utf-8-sig", newline="") as handle:
        for raw in csv.DictReader(handle):
            entity = str(raw.get("entity", "")).strip()
            field_name = str(raw.get("field", "")).strip()
            category = str(raw.get("category", "")).strip().upper()
            if not entity or not field_name:
                continue
            if category not in ALL_CATEGORIES:
                raise ValueError(f"invalid authoritative category {category!r} for {entity}.{field_name}")
            key = f"{entity}.{field_name}"
            if key in mapping:
                raise ValueError(f"duplicate authoritative classification row: {key}")
            record = {
                "entity": entity,
                "field": field_name,
                "category": category,
                "subcategory": str(raw.get("subcategory", "")).strip(),
                "definition": str(raw.get("definition", "")).strip(),
                "note": str(raw.get("note", "")).strip(),
            }
            mapping[key] = record
            rows.append(record)
    if not rows:
        raise ValueError(f"classification table is empty: {source}")
    return mapping, rows


def authoritative_categories(path: str | Path | None = None) -> dict[str, str]:
    """Read the authoritative classification as ``entity.field -> category``."""
    mapping, _ = load_classification(path)
    return {key: record["category"] for key, record in mapping.items()}


def classification_candidates(field_id: str, info: Mapping[str, Any] | None = None) -> list[str]:
    """Candidate ``entity.field`` keys for a raw path (same order as before)."""
    info = dict(info or {})
    raw = str(field_id).strip()
    candidates = [raw, raw.replace("[]", "")]
    if "." not in raw.replace("[]", ""):
        candidates.append(f"case.{raw.replace('[]', '')}")
    entity = info.get("entity")
    field_name = info.get("field")
    if entity is not None and field_name is not None:
        candidates.extend([f"{entity}.{field_name}", f"{str(entity).rstrip('s')}.{field_name}"])
    if "." in raw:
        parts = [part.replace("[]", "") for part in raw.split(".")]
        field_name = parts[-1]
        entity = _ENTITY_MAP.get(parts[0], parts[0])
        for part in parts[1:-1]:
            if part in _ENTITY_MAP:
                entity = _ENTITY_MAP[part]
        candidates.append(f"{entity}.{field_name}")
    return list(dict.fromkeys(candidates))


def category_for(
    field_id: str,
    classification: Mapping[str, Mapping[str, str]] | Mapping[str, str],
    info: Mapping[str, Any] | None = None,
) -> str | None:
    """Resolve one field's category; auxiliary declarations are explicit."""
    for key in classification_candidates(field_id, info):
        record = classification.get(key)
        if record is None:
            continue
        if isinstance(record, Mapping):
            return str(record.get("category") or "").upper() or None
        return str(record).upper() or None
    if str(field_id) in AUXILIARY_FIELDS:
        return AUXILIARY_FIELDS[str(field_id)]["category"]
    return None


def container_paths(paths: Sequence[str]) -> set[str]:
    """Paths that are containers of another scanned path, not scalar fields."""
    ordered = sorted(set(str(path) for path in paths))
    containers: set[str] = set()
    for path in ordered:
        if any(
            other != path and (other.startswith(path + ".") or other.startswith(path + "[]"))
            for other in ordered
        ):
            containers.add(path)
    return containers


def is_time_anchor_path(path: str) -> bool:
    """Slot-time fields used by the landmark mask; days_to_birth is an age value."""
    leaf = _leaf(path).lower()
    if leaf == "days_to_birth":
        return False
    if leaf.startswith("days_to_"):
        return True
    return leaf == "index_date"


def alias_groups(rules: Mapping[str, Any]) -> list[dict[str, Any]]:
    groups: list[dict[str, Any]] = []
    for group in (rules.get("R5_alias") or {}).get("groups") or []:
        canonical = str(group.get("canonical") or "").strip()
        aliases = [str(item).strip() for item in (group.get("aliases") or []) if str(item).strip()]
        if not canonical or not aliases:
            continue
        groups.append({
            "canonical": canonical,
            "aliases": aliases,
            "note": str(group.get("note") or "").strip(),
        })
    return groups


def alias_lookup(groups: Sequence[Mapping[str, Any]]) -> dict[str, str]:
    lookup: dict[str, str] = {}
    for group in groups:
        canonical = str(group["canonical"])
        for alias in group["aliases"]:
            lookup[str(alias)] = canonical
    return lookup


def match_alias(path: str, lookup: Mapping[str, str]) -> str | None:
    if path in lookup:
        return lookup[path]
    leaf = _leaf(path)
    for alias, canonical in lookup.items():
        if "." not in alias and alias == leaf:
            return canonical
    return None


def classify_field_path(
    path: str,
    all_paths: Sequence[str],
    classification: Mapping[str, Mapping[str, str]],
    aliases: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Map one raw path to the authoritative entity/field and a structural role."""
    containers = container_paths(all_paths)
    aliases = aliases or {}
    stripped = str(path).replace("[]", "")
    entity = mapping_entity(stripped)
    leaf = stripped.split(".")[-1]
    key = f"{entity}.{leaf}"
    row = classification.get(key)
    category = row["category"] if row else None
    subcategory = row["subcategory"] if row else ""
    alias_of = match_alias(path, aliases)
    role = "field"
    category_source = "classification_table"
    note = ""

    if path in containers:
        role = "container"
        category = None
        subcategory = ""
        category_source = "structural_container"
        key = ""
    elif row is not None and subcategory in ALIGNMENT_SUBCATEGORIES:
        role = "alignment"
        category_source = "classification_subcategory"
    elif row is not None and subcategory in AUDIT_SUBCATEGORIES:
        role = "audit_metadata"
        category_source = "classification_subcategory"
    elif row is None and (leaf == "id" or leaf.endswith("_id")):
        id_key = f"{entity}.id"
        id_row = classification.get(id_key)
        if id_row is not None:
            row = id_row
            category = id_row["category"]
            subcategory = id_row["subcategory"]
            key = id_key
            role = "alignment"
            category_source = "raw_record_id_to_entity_id"
        else:
            role = "alignment"
            category = None
            subcategory = ""
            key = ""
            category_source = "raw_record_id_without_classification"
            note = "raw record/association id; classification table has no exact entity.id row"
            if stripped == "project.project_id":
                note = (
                    "raw nested project.project_id; authoritative table has case.project_id; "
                    "alignment only, no category guessed"
                )
    elif row is None:
        role = "unmapped"
        category = None
        subcategory = ""
        category_source = "not_in_classification"
        note = "path is not in the authoritative entity+field classification; no category guessed"

    return {
        "field_path": str(path),
        "classification_entity": entity,
        "classification_field": leaf,
        "classification_key": key,
        "category": category or "",
        "subcategory": subcategory,
        "role": role,
        "category_source": category_source,
        "alias_of": alias_of or "",
        "note": note,
    }


# ---------------------------------------------------------------------------
# R/V states
# ---------------------------------------------------------------------------

def iter_leaf_tokens(value: Any) -> Iterable[Any]:
    """Yield leaf tokens so list-internal placeholders are not treated as values."""
    if isinstance(value, (list, tuple)):
        for item in value:
            yield from iter_leaf_tokens(item)
        return
    if isinstance(value, dict):
        if not value:
            yield None
        else:
            yield json.dumps(value, ensure_ascii=False, sort_keys=True)
        return
    yield value


def classify_raw_values(values: Sequence[Any]) -> dict[str, Any]:
    """Three-state classification over one patient's qualifying raw values.

    Placeholders inside lists are recognized recursively.  If real values and
    placeholders coexist, the real values are kept for V and the original
    composition is retained for audit.
    """
    from common.missingness import classify_raw_value

    valid: list[Any] = []
    sentinel = 0
    null = 0
    composition: list[str] = []
    sentinel_tokens: list[str] = []
    for value in values:
        for token in iter_leaf_tokens(value):
            state = classify_raw_value(token)
            if state == "valid":
                valid.append(token)
            elif state == "sentinel":
                sentinel += 1
                sentinel_tokens.append(str(token))
            else:
                null += 1
            if len(composition) < 5:
                composition.append(str(token))
    if valid:
        state = "observed"
    elif sentinel > 0:
        state = "placeholder"
    else:
        state = "missing"
    return {
        "state": state,
        "valid_values": valid,
        "valid_count": len(valid),
        "sentinel_count": sentinel,
        "null_count": null,
        "mixed_real_placeholder": bool(valid and sentinel),
        "composition_example": "|".join(composition),
        "composition_tokens": [str(token) for token in _iter_leaf_tokens_all(values)],
        "sentinel_tokens": sentinel_tokens,
    }


def _iter_leaf_tokens_all(values: Sequence[Any]) -> Iterable[Any]:
    for value in values:
        yield from iter_leaf_tokens(value)


def r_state_token(classified: Mapping[str, Any]) -> str:
    """Canonical per-patient R state: observed, original placeholder token(s), or missing.

    Distinct placeholder words are never collapsed: ``Unknown`` and
    ``Not Reported`` remain different states.  A patient with mixed real and
    placeholder values is ``observed``; the composition stays in the audit
    columns.
    """
    state = str(classified.get("state") or "")
    if state == "observed":
        return "observed"
    if state == "placeholder":
        tokens = sorted({str(token) for token in (classified.get("sentinel_tokens") or []) if str(token).strip()})
        return "|".join(tokens) if tokens else "not reported"
    return "missing"


def r_three_state_token(value: Any) -> str:
    """Project one raw R token to the R4/R3 comparison view.

    The accepted snapshot keeps the complete R state (observed, each original
    placeholder word, or missing).  The R-only experiment uses a separate,
    explicit three-state view: ``observed`` / ``placeholder`` / ``missing``.
    This function never changes the stored R token or the full R frequency.
    """
    if is_observed_state(value):
        return "observed"
    raw = str(value).strip()
    parts = [part.strip().lower() for part in raw.split("|") if part.strip()]
    if not parts or all(part in {"", "missing", "null", "none", "nan"} for part in parts):
        return "missing"
    return "placeholder"


def _three_state_counts(observed: int, placeholder: int, missing: int) -> dict[str, int]:
    """Legacy three-state view used only for backward-compatible callers."""
    counts: dict[str, int] = {}
    if int(observed) > 0:
        counts["observed"] = int(observed)
    if int(placeholder) > 0:
        counts["placeholder"] = int(placeholder)
    if int(missing) > 0:
        counts["missing"] = int(missing)
    return counts


def summarize_r_states(
    states: Iterable[str] | Mapping[str, int],
) -> dict[str, Any]:
    """Complete R state frequency table and the derived variation/support facts."""
    if isinstance(states, Mapping):
        frequency = {str(key): int(value) for key, value in states.items() if int(value) > 0}
    else:
        frequency = dict(Counter(str(state) for state in states))
    n_states = len(frequency)
    return {
        "frequency": dict(sorted(frequency.items())),
        "n_states": n_states,
        "r_variable": n_states > 1,
        "support_n": min(frequency.values()) if frequency else 0,
    }


def r_temporal_status(
    observed: int = 0,
    placeholder: int = 0,
    missing: int = 0,
    *,
    r_state_frequency: Mapping[str, int] | None = None,
) -> str:
    """R availability from the same landmark-qualified slots as V."""
    summary = summarize_r_states(
        r_state_frequency if r_state_frequency is not None
        else _three_state_counts(observed, placeholder, missing)
    )
    return "variable_pre_landmark" if summary["r_variable"] else "constant_pre_landmark"


def v_temporal_status(family: str | None, observed: int, masked: int) -> str:
    """V availability at landmark; post-diagnosis real values are masked."""
    if family is None:
        return "static" if observed > 0 else "no_values"
    if observed > 0 and masked > 0:
        return "pre_landmark_partial"
    if observed > 0:
        return "pre_landmark"
    if masked > 0:
        return "post_landmark_only"
    return "no_values"


def support_basis(
    observed: int,
    placeholder: int,
    missing: int,
    unique_count: int,
    *,
    r_state_frequency: Mapping[str, int] | None = None,
) -> tuple[str, int]:
    """Support is measured on the channel actually admitted: V, else minority R state."""
    if int(unique_count) > 1 and observed > 0:
        return "V", int(observed)
    summary = summarize_r_states(
        r_state_frequency if r_state_frequency is not None
        else _three_state_counts(observed, placeholder, missing)
    )
    if summary["r_variable"]:
        return "R", int(summary["support_n"])
    return "", 0


def pool_decision(
    *,
    category: str | None,
    subcategory: str = "",
    role: str = "field",
    temporal: str = "static",
    observed: int = 0,
    placeholder: int = 0,
    missing: int = 0,
    unique_count: int = 0,
    alias_of: str | None = None,
    time_anchor: bool = False,
    r_state_frequency: Mapping[str, int] | None = None,
) -> dict[str, Any]:
    """Decide formal/research pool membership from the policy in POOL_POLICY."""
    summary = summarize_r_states(
        r_state_frequency if r_state_frequency is not None
        else _three_state_counts(observed, placeholder, missing)
    )
    r_variable = bool(summary["r_variable"])
    v_variable = int(unique_count) > 1
    varies = r_variable or v_variable
    in_formal = False
    in_research = False
    current_use: list[str] = []
    formal_reason = ""
    research_reason = ""
    admission_basis = ""

    if role == "container":
        current_use = ["container_only"]
        research_reason = "container_not_a_field"
    elif role == "alignment":
        current_use = ["alignment_only"]
        research_reason = "alignment_only"
    elif role == "audit_metadata":
        current_use = ["audit_only"]
        research_reason = "system_metadata_audit_only"
    elif role == "unmapped":
        current_use = ["unmapped_classification"]
        research_reason = "classification_unmapped"
    elif category == "O":
        current_use = ["outcome_excluded"]
        research_reason = "category_O"
    elif time_anchor:
        current_use = ["time_anchor_only"]
        research_reason = "time_anchor_not_a_feature"
    elif not varies:
        if temporal == "post_landmark_only":
            current_use = ["excluded_post_landmark"]
            research_reason = "v_post_landmark_only_no_r_variation"
        else:
            current_use = ["not_estimable"]
            research_reason = "no_value_or_state_variation"
    elif category in FORMAL_CATEGORIES:
        # R5 only records alias relations; aliases are not removed from the
        # formal pool.  R-state variation also admits a field: a constant V
        # with varying observed/placeholder/missing can still carry signal.
        in_formal = True
        in_research = True
        current_use = ["formal_model", "research_graph"]
        admission_basis = "V_and_R" if v_variable and r_variable else "V" if v_variable else "R"
    elif category == "M":
        in_research = True
        current_use = ["management_reference", "research_graph"]
        formal_reason = "category_M"
    else:
        current_use = ["unmapped_classification"]
        research_reason = "classification_unmapped"

    if not in_formal and not formal_reason:
        if category in {"D", "P", "M"} and in_research:
            formal_reason = f"category_{category}" if category == "M" else "not_admitted_to_formal"
    return {
        "in_formal_dp_pool": in_formal,
        "in_research_pool": in_research,
        "current_use": current_use,
        "formal_exclusion_reason": formal_reason,
        "research_exclusion_reason": research_reason,
        "formal_admission_basis": admission_basis,
        "r_variable": r_variable,
        "v_variable": v_variable,
        "r_state_count": int(summary["n_states"]),
        "r_state_support_n": int(summary["support_n"]),
    }


# ---------------------------------------------------------------------------
# Usage guards
# ---------------------------------------------------------------------------

def categorize_fields(
    fields: Sequence[str],
    classification: Mapping[str, Mapping[str, str]] | Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Resolve categories only (descriptive use).

    Model-entry guards must use :func:`enforce_field_policy`, which also
    rejects alignment/audit/time-anchor roles.  Unclassified fields are
    rejected here, never guessed; the auxiliary TSS field is explicitly M.
    """
    authority = classification if classification is not None else authoritative_categories()
    categories: dict[str, str] = {}
    for field_id in fields:
        category = category_for(field_id, authority)
        if category is None:
            raise ValueError(f"field is absent from authoritative classification: {field_id}")
        categories[str(field_id)] = category
    return categories


def _classification_records(
    classification: Mapping[str, Mapping[str, str]] | Mapping[str, str] | None,
) -> Mapping[str, Mapping[str, str]]:
    """Return full classification records (with subcategory) for role checks."""
    if classification is not None:
        values = list(classification.values())
        if values and all(isinstance(value, Mapping) and "subcategory" in value for value in values):
            return classification  # type: ignore[return-value]
    return load_classification()[0]


def resolve_field_usage(
    field_id: str,
    records: Mapping[str, Mapping[str, str]],
    *,
    all_paths: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Resolve category and structural role for one actual model input."""
    paths = list(all_paths) if all_paths is not None else [field_id]
    if field_id not in paths:
        paths.append(field_id)
    mapped = classify_field_path(field_id, paths, records)
    category = mapped["category"] or None
    role = str(mapped["role"])
    if category is None and field_id in AUXILIARY_FIELDS:
        # Declared auxiliary fields (e.g. the TSS barcode reference) are
        # management fields even though the GDC table does not list them.
        category = AUXILIARY_FIELDS[field_id]["category"]
        if role == "unmapped":
            role = "field"
    if role == "field" and is_time_anchor_path(field_id):
        role = "time_anchor"
    return {
        "field_path": field_id,
        "category": category or "",
        "subcategory": mapped["subcategory"],
        "role": role,
        "time_anchor": role == "time_anchor",
        "classification_key": mapped["classification_key"],
    }


def validate_field_usage(
    usage: Mapping[str, Mapping[str, Any]],
    *,
    mode: str = "formal",
    allow_management: bool = False,
) -> None:
    """Check resolved roles and categories against a declared use mode.

    Alignment/identifier, audit-metadata, time-anchor, container and unmapped
    roles are never model inputs, even when their category is D/P/M.  M
    management references additionally require an explicit declaration.
    """
    if mode == "formal":
        allowed = FORMAL_CATEGORIES
    elif mode == "research_diagnostic":
        allowed = RESEARCH_CATEGORIES
    else:
        raise ValueError(f"unknown field-use mode: {mode!r}")

    bad_roles = {
        str(field_id): str(info.get("role", ""))
        for field_id, info in usage.items()
        if str(info.get("role", "")) != "field"
    }
    if bad_roles:
        raise ValueError(
            f"{mode} training rejects non-field roles "
            f"(alignment/audit/time-anchor/container/unmapped): {bad_roles}"
        )
    bad = {
        str(field_id): str(info.get("category", "")).upper()
        for field_id, info in usage.items()
        if str(info.get("category", "")).upper() not in allowed
    }
    if bad:
        raise ValueError(f"{mode} training rejects non-{'/'.join(sorted(allowed))} fields: {bad}")
    if mode == "research_diagnostic" and not allow_management:
        management = {
            str(field_id): str(info.get("category", "")).upper()
            for field_id, info in usage.items()
            if str(info.get("category", "")).upper() == "M"
        }
        if management:
            raise ValueError(
                f"research diagnostic received M fields without explicit declaration: {sorted(management)}"
            )


def validate_categories(
    categories: Mapping[str, str],
    *,
    mode: str = "formal",
    allow_management: bool = False,
) -> None:
    """Category-only compatibility wrapper; role checks need ``validate_field_usage``."""
    if mode == "formal":
        allowed = FORMAL_CATEGORIES
    elif mode == "research_diagnostic":
        allowed = RESEARCH_CATEGORIES
    else:
        raise ValueError(f"unknown field-use mode: {mode!r}")
    bad = {
        str(field_id): str(category).upper()
        for field_id, category in categories.items()
        if str(category).upper() not in allowed
    }
    if bad:
        raise ValueError(f"{mode} training rejects non-{'/'.join(sorted(allowed))} fields: {bad}")
    if mode == "research_diagnostic" and not allow_management:
        management = {str(field_id): category for field_id, category in categories.items()
                      if str(category).upper() == "M"}
        if management:
            raise ValueError(
                f"research diagnostic received M fields without explicit declaration: {sorted(management)}"
            )


def enforce_field_policy(
    fields: Sequence[str],
    *,
    mode: str = "formal",
    allow_management: bool = False,
    classification: Mapping[str, Mapping[str, str]] | Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Resolve categories/roles and enforce D/P (formal) or declared D/P/M (research).

    Roles are checked first: identifiers/links, audit metadata and time anchors
    are rejected even when the category is M and management fields are allowed.
    """
    records = _classification_records(classification)
    paths = [str(field) for field in fields]
    usage = {field: resolve_field_usage(field, records, all_paths=paths) for field in paths}
    validate_field_usage(usage, mode=mode, allow_management=allow_management)
    return {field: str(info["category"]).upper() for field, info in usage.items()}


def is_observed_state(value: Any) -> bool:
    """Interpret an R-state without changing the original token."""
    if isinstance(value, bool):
        return value
    if value is None:
        return False
    token = _norm(value)
    if "|" in token:
        parts = [part.strip() for part in token.split("|") if part.strip()]
        if not parts:
            return False
        return any(part not in _MISSING and part not in {"sentinel", "null", "missing"} for part in parts)
    if token in _MISSING or token in {"sentinel", "null", "missing"}:
        return False
    if token in _OBSERVED_STATES:
        return True
    # A snapshot may retain the raw observed value in R.  Explicit sentinel
    # words are unavailable; every other non-empty token is an observed state.
    return bool(token)


# ---------------------------------------------------------------------------
# Run policies: base B, experiment-two arms, frozen experiment-three strategy
# ---------------------------------------------------------------------------

def _as_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    return _norm(value) in {"1", "true", "yes", "y"}


def _canonical_json(payload: Any) -> str:
    return json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


@dataclass(frozen=True)
class StrategySpec:
    """Declared field-processing strategy.

    ``status`` is ``pending`` for experiment-two research arms and ``frozen``
    only after a user ruling.  Experiment-three enqueue must refuse anything
    that is not frozen.
    """

    strategy_id: str
    base_pool: str = "formal"
    include_management: bool = False
    rules: tuple[dict[str, Any], ...] = field(default_factory=tuple)
    status: str = "pending"
    version: str = "1"

    def __post_init__(self) -> None:
        if self.base_pool not in {"formal", "research"}:
            raise ValueError(f"unsupported base_pool: {self.base_pool!r}")
        if self.status not in {"pending", "frozen"}:
            raise ValueError(f"unsupported strategy status: {self.status!r}")
        if not str(self.strategy_id).strip():
            raise ValueError("strategy_id is required")

    def to_dict(self) -> dict[str, Any]:
        return {
            "strategy_id": self.strategy_id,
            "base_pool": self.base_pool,
            "include_management": bool(self.include_management),
            "rules": list(self.rules),
            "status": self.status,
            "version": self.version,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "StrategySpec":
        return cls(
            strategy_id=str(payload["strategy_id"]),
            base_pool=str(payload.get("base_pool", "formal")),
            include_management=bool(payload.get("include_management", False)),
            rules=tuple(dict(rule) for rule in (payload.get("rules") or [])),
            status=str(payload.get("status", "pending")),
            version=str(payload.get("version", "1")),
        )

    def identity(self) -> dict[str, Any]:
        return self.to_dict()

    def fingerprint(self) -> str:
        return hashlib.sha256(_canonical_json(self.identity()).encode("utf-8")).hexdigest()[:16]


def require_frozen_strategy(spec: StrategySpec | Mapping[str, Any]) -> StrategySpec:
    """Experiment-three entry guard: only a user-frozen strategy may enqueue.

    Adapting/projection code may inspect pending strategies; formal enqueue or
    run must call this first and fail rather than silently using base B.
    """
    value = spec if isinstance(spec, StrategySpec) else StrategySpec.from_dict(spec)
    if value.status != "frozen":
        raise ValueError(
            f"strategy {value.strategy_id!r} is {value.status!r}; "
            "experiment-three enqueue requires a frozen strategy"
        )
    return value


_STAT_RULES = frozenset({"R3_coverage", "R4_degenerate"})


def _metric(
    values: Mapping[str, Any],
    names: Sequence[str],
    field_id: str,
    rule: str,
) -> Any:
    for name in names:
        if name in values and values[name] is not None and str(values[name]).strip() != "":
            return values[name]
    raise ValueError(
        f"strategy rule {rule} requires {'/'.join(names)} for {field_id}; "
        "missing from the supplied training stats"
    )


def _finite_float(value: Any, label: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} must be numeric: {value!r}") from exc
    if not math.isfinite(number):
        raise ValueError(f"{label} must be finite, got {value!r}")
    return number


def _bounded_value(number: float, label: str, minimum: float | None, maximum: float | None) -> float:
    if minimum is not None and number < minimum:
        raise ValueError(f"{label} must be >= {minimum}, got {number!r}")
    if maximum is not None and number > maximum:
        raise ValueError(f"{label} must be <= {maximum}, got {number!r}")
    return number


def _float_metric(
    values: Mapping[str, Any],
    names: Sequence[str],
    field_id: str,
    rule: str,
    *,
    minimum: float | None = None,
    maximum: float | None = None,
) -> float:
    value = _metric(values, names, field_id, rule)
    label = f"strategy rule {rule} requires {'/'.join(names)} for {field_id}"
    return _bounded_value(_finite_float(value, label), label, minimum, maximum)


def _int_metric(
    values: Mapping[str, Any],
    names: Sequence[str],
    field_id: str,
    rule: str,
    *,
    minimum: int | None = None,
) -> int:
    value = _metric(values, names, field_id, rule)
    label = f"strategy rule {rule} requires integer {'/'.join(names)} for {field_id}"
    number = _finite_float(value, label)
    if not number.is_integer():
        raise ValueError(f"{label}: {value!r}")
    integer = int(number)
    if minimum is not None and integer < minimum:
        raise ValueError(f"{label} must be >= {minimum}, got {integer!r}")
    return integer


def _threshold(
    value: Any,
    label: str,
    *,
    minimum: float | None = None,
    maximum: float | None = None,
) -> float:
    return _bounded_value(_finite_float(value, label), label, minimum, maximum)


def _min_unique_threshold(value: Any, label: str) -> int:
    number = _finite_float(value, label)
    if not number.is_integer():
        raise ValueError(f"{label} must be an integer, got {value!r}")
    integer = int(number)
    if integer < 0:
        raise ValueError(f"{label} must be >= 0, got {integer!r}")
    return integer


def _bool_metric(values: Mapping[str, Any], name: str, field_id: str, rule: str) -> bool:
    if name not in values or values[name] is None or str(values[name]).strip() == "":
        raise ValueError(
            f"strategy rule {rule} requires {name} for {field_id}; "
            "missing from the supplied training stats"
        )
    token = _norm(values[name])
    if token in {"1", "true", "yes", "y"}:
        return True
    if token in {"0", "false", "no", "n"}:
        return False
    raise ValueError(
        f"strategy rule {rule} requires boolean {name} for {field_id}: {values[name]!r}"
    )


def apply_strategy(
    spec: StrategySpec | Mapping[str, Any],
    rows: Sequence[Mapping[str, Any]],
    *,
    stats: Mapping[str, Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Apply a declared strategy to an ordered field registry.

    ``rows`` is the inventory registry (one row per field, in pool order).
    ``stats`` may override coverage/unique/mode with training-patient values.
    Once supplied, it must be complete for every candidate field and every
    metric required by the declared rules; there is no fallback to registry
    (full-cohort) statistics and no fabricated default.  The caller is
    responsible for fitting the stats on training patients only.

    The result keeps logical field order.  No field is ever added: rules can
    only remove from the declared base pool.  R5 only removes an alias when the
    declared canonical actually survives the other rules; otherwise the group
    is left intact and reported in ``r5_skipped_groups``.
    """
    spec = spec if isinstance(spec, StrategySpec) else StrategySpec.from_dict(spec)
    candidate_rows: list[Mapping[str, Any]] = []
    declared_management: list[str] = []
    for row in rows:
        field_id = str(row.get("field_path") or row.get("field") or "")
        if not field_id or str(row.get("role", "field")) != "field":
            continue
        category = str(row.get("category", "")).upper()
        if category == "O":
            continue
        if spec.base_pool == "formal":
            in_pool = _as_bool(row.get("in_formal_dp_pool"))
            if not in_pool and spec.include_management and category == "M":
                in_pool = _as_bool(row.get("in_research_pool"))
                if in_pool:
                    declared_management.append(field_id)
        else:
            in_pool = _as_bool(row.get("in_research_pool"))
        if not in_pool:
            continue
        if spec.base_pool == "formal" and not spec.include_management and category not in FORMAL_CATEGORIES:
            continue
        if spec.base_pool == "research" and category not in RESEARCH_CATEGORIES:
            continue
        candidate_rows.append(row)

    candidate_ids = [str(row.get("field_path") or row.get("field") or "") for row in candidate_rows]
    stats_provided = stats is not None
    if stats_provided and any(str(rule.get("rule") or rule.get("name") or "") in _STAT_RULES
                              for rule in spec.rules):
        missing = [field_id for field_id in candidate_ids if field_id not in stats]
        if missing:
            raise ValueError(
                f"strategy {spec.strategy_id!r} has training stats missing "
                f"{len(missing)} candidate fields: {missing[:10]}"
            )

    excluded: dict[str, str] = {}
    kept: list[str] = []
    for row in candidate_rows:
        field_id = str(row.get("field_path") or row.get("field") or "")
        values = stats[field_id] if stats_provided else row  # type: ignore[index]
        reason = _strategy_exclusion(spec, field_id, values)
        if reason:
            excluded[field_id] = reason
        else:
            kept.append(field_id)

    # R5 is a representative check, not an independent field filter: an alias
    # may only be removed when its declared canonical is still in the output.
    survivor_set = set(kept)
    r5_skipped: list[dict[str, Any]] = []
    for rule in spec.rules:
        if str(rule.get("rule") or rule.get("name") or "") != "R5_alias":
            continue
        for group in rule.get("groups") or []:
            canonical = str(group.get("canonical") or "")
            aliases = [str(alias) for alias in (group.get("aliases") or [])]
            if canonical not in survivor_set:
                r5_skipped.append({
                    "canonical": canonical,
                    "reason": "canonical_not_in_output_pool",
                    "kept_aliases": [alias for alias in aliases if alias in survivor_set],
                })
                continue
            for alias in aliases:
                if alias == canonical or alias not in survivor_set:
                    continue
                excluded[alias] = f"R5_alias:{canonical}"
                survivor_set.remove(alias)
    kept = [field_id for field_id in kept if field_id in survivor_set]

    return {
        "strategy_id": spec.strategy_id,
        "strategy_status": spec.status,
        "strategy_version": spec.version,
        "strategy_fingerprint": spec.fingerprint(),
        "strategy_identity": spec.identity(),
        "base_pool": spec.base_pool,
        "include_management": bool(spec.include_management),
        "declared_management": declared_management,
        "fields": kept,
        "excluded": dict(sorted(excluded.items())),
        "r5_skipped_groups": r5_skipped,
    }


def _strategy_exclusion(
    spec: StrategySpec,
    field_id: str,
    row: Mapping[str, Any],
) -> str:
    for rule in spec.rules:
        name = str(rule.get("rule") or rule.get("name") or "")
        if name in {"R1_admin", "R1_management"}:
            # R1 is represented by include_management (B vs B+M); this marker
            # never removes a D/P field that the base pool admitted.
            continue
        if name == "R5_alias":
            continue  # handled after all field-level rules
        if name == "R3_coverage":
            threshold = _threshold(
                rule.get("threshold", 0.30), "R3_coverage threshold",
                minimum=0.0, maximum=1.0,
            )
            channel = str(rule.get("channel", "V")).upper()
            names = ("r_coverage", "coverage_r") if channel == "R" else ("coverage",)
            value = _float_metric(
                row, names, field_id, name, minimum=0.0, maximum=1.0,
            )
            if value < threshold:
                return f"R3_coverage<{threshold:g}"
            continue
        if name == "R4_degenerate":
            min_unique = _min_unique_threshold(
                rule.get("min_unique", 2), "R4_degenerate min_unique",
            )
            max_mode = _threshold(
                rule.get("max_mode_share", 0.95), "R4_degenerate max_mode_share",
                minimum=0.0, maximum=1.0,
            )
            exempt = {str(item) for item in (rule.get("exempt") or [])}
            keep_r = bool(rule.get("keep_r_variation", False))
            if field_id in exempt:
                continue
            unique_count = _int_metric(
                row, ("unique_count", "value_unique_count"), field_id, name, minimum=0,
            )
            mode_share = _float_metric(
                row, ("mode_share",), field_id, name, minimum=0.0, maximum=1.0,
            )
            r_variable = _bool_metric(row, "r_variable", field_id, name) if keep_r else False
            if unique_count < min_unique and not (keep_r and r_variable):
                return f"R4_degenerate:n_unique={unique_count}"
            if mode_share > max_mode and not (keep_r and r_variable):
                return f"R4_degenerate:mode_share={mode_share:.6f}"
            continue
        raise ValueError(f"unknown strategy rule: {name!r}")
    return ""


__all__ = [
    "ALL_CATEGORIES",
    "AUXILIARY_FIELDS",
    "DEFAULT_CLASSIFICATION_PATH",
    "DEFAULT_FILTER_RULES_PATH",
    "FORMAL_CATEGORIES",
    "POOL_POLICY",
    "POOL_POLICY_VERSION",
    "RESEARCH_CATEGORIES",
    "StrategySpec",
    "alias_groups",
    "alias_lookup",
    "apply_strategy",
    "authoritative_categories",
    "categorize_fields",
    "category_for",
    "classification_candidates",
    "classify_field_path",
    "classify_raw_values",
    "container_paths",
    "enforce_field_policy",
    "is_observed_state",
    "is_time_anchor_path",
    "load_classification",
    "mapping_entity",
    "match_alias",
    "pool_decision",
    "r_state_token",
    "r_three_state_token",
    "r_temporal_status",
    "require_frozen_strategy",
    "resolve_field_usage",
    "summarize_r_states",
    "support_basis",
    "validate_categories",
    "validate_field_usage",
    "v_temporal_status",
]
