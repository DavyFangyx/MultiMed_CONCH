"""Family-history object groups for the main pipeline.

The user ruling of 2026-12-11 splits ``family_histories[]`` into two logical
groups:

* ``family_pedigree`` (A): every source record with a valid
  ``relationship_type`` is one object row.  The object identity is the pair
  ``relationship_type × relationship_primary_diagnosis``; the attributes of
  that source record stay bound on its own row and are never filled from
  another record.
* ``family_summary`` (B): every remaining source record (no valid
  ``relationship_type``) is one cancer-entry row.  The generic diagnosis
  ``Cancer`` is a legal observed category; a missing/placeholder cancer is
  kept as missing/placeholder and is never replaced by a guessed cancer.

Family histories carry no time anchor, so the D landmark gate does not apply
and the raw case is used.  Records are never merged, even when two records
repeat the same relationship/cancer pair.  IDs, timestamps, ``state`` and
other audit metadata are source context only and are never prediction
components.
"""
from __future__ import annotations

import json
from typing import Any, Mapping, Sequence

from common.missingness import classify_raw_value
from common.types import to_numeric
from discovery.field_bank_spec import _is_numeric_type, load_official_field_meta
from field_graph.molecular_groups import group_patient_variation, group_support_flag

PEDIGREE_GROUP = "family_pedigree"
SUMMARY_GROUP = "family_summary"
GROUPS = (PEDIGREE_GROUP, SUMMARY_GROUP)

PEDIGREE_COMPONENTS = [
    "relationship_type",
    "relationship_primary_diagnosis",
    "relationship_age_at_diagnosis",
    "relative_with_cancer_history",
]
SUMMARY_COMPONENTS = [
    "relationship_primary_diagnosis",
    "relative_with_cancer_history",
    "relatives_with_cancer_history_count",
]

# Source attributes kept for audit/context only (never encoded components).
SOURCE_FIELDS = [
    "relationship_type",
    "relationship_primary_diagnosis",
    "relationship_age_at_diagnosis",
    "relationship_sex_at_birth",
    "relative_with_cancer_history",
    "relatives_with_cancer_history_count",
]

_FAMILY_PREFIX = "family_histories[]."
_META = load_official_field_meta()


def _official_component_type(component: str) -> str:
    meta = _META.get(f"{_FAMILY_PREFIX}{component}") or {}
    return "numeric" if _is_numeric_type(str(meta.get("type", ""))) else "categorical"


COMPONENT_TYPES = {
    component: _official_component_type(component)
    for component in sorted(set(PEDIGREE_COMPONENTS) | set(SUMMARY_COMPONENTS))
}

SPECS: dict[str, dict[str, Any]] = {
    PEDIGREE_GROUP: {
        "category": "D",
        "role": "field",
        "current_use": "formal_model+research_graph",
        "components": list(PEDIGREE_COMPONENTS),
        "component_types": {c: COMPONENT_TYPES[c] for c in PEDIGREE_COMPONENTS},
        "source_fields": ["family_histories[]", *SOURCE_FIELDS],
        "object_definition": (
            "relationship_type x relationship_primary_diagnosis; one row per "
            "source family_history record with a valid relationship_type"
        ),
        "selection_rule": "per_source_record_no_time",
        "time_anchor": None,
    },
    SUMMARY_GROUP: {
        "category": "D",
        "role": "field",
        "current_use": "formal_model+research_graph",
        "components": list(SUMMARY_COMPONENTS),
        "component_types": {c: COMPONENT_TYPES[c] for c in SUMMARY_COMPONENTS},
        "source_fields": ["family_histories[]", *SOURCE_FIELDS],
        "object_definition": (
            "cancer entry; one row per source family_history record without a "
            "valid relationship_type; generic 'Cancer' is a legal category"
        ),
        "selection_rule": "per_source_record_no_time",
        "time_anchor": None,
    },
}


def _is_blank(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, str) and not value.strip():
        return True
    return False


def _state(value: Any, numeric: bool) -> dict[str, Any]:
    """F three-state view using the shared missingness vocabulary.

    No/yes/0 are observed; Unknown/Not Reported and any other shared sentinel
    (including the literal string "None") are placeholders; JSON null, blank
    and absent attributes are missing.  Only observed carries a real V;
    placeholder tokens stay available for description.
    """
    if _is_blank(value):
        return {"R": "missing", "V": None}
    kind = classify_raw_value(value)
    if kind == "valid":
        if numeric:
            number = to_numeric(value)
            if number is None:
                return {"R": "observed", "V": None, "nonnumeric": str(value).strip()}
            return {"R": "observed", "V": float(number)}
        return {"R": "observed", "V": str(value).strip()}
    if kind == "sentinel":
        return {"R": "placeholder", "V": None, "placeholder_token": str(value).strip()}
    return {"R": "missing", "V": None}


def _observed_text(value: Any) -> str:
    if _is_blank(value) or classify_raw_value(value) != "valid":
        return ""
    return str(value).strip()


def _object_key(group: str, record: Mapping[str, Any]) -> str:
    relationship = _observed_text(record.get("relationship_type"))
    diagnosis = _observed_text(record.get("relationship_primary_diagnosis"))
    if group == PEDIGREE_GROUP:
        # relationship_type is valid by construction; a missing/placeholder
        # cancer does not fabricate a second key part.
        return f"{relationship}|{diagnosis}" if diagnosis else relationship
    # Summary object identity is the cancer entry; no valid cancer means no
    # invented identity ("Cancer" is never inferred).
    return diagnosis


def build_patient_family_groups(case: Mapping[str, Any], landmark: Mapping[str, Any],
                                patient: str, dataset: str) -> list[dict[str, Any]]:
    """Build A/B object rows for one patient.

    ``landmark`` is accepted for interface symmetry but ignored: family
    histories are an untimed entity, so the raw case is used.
    """
    if not isinstance(case, Mapping):
        return []
    rows: list[dict[str, Any]] = []
    for record in case.get("family_histories") or []:
        if not isinstance(record, Mapping):
            continue
        relationship = record.get("relationship_type")
        # Shared vocabulary: JSON null/blank -> "null" and the literal string
        # "None" -> sentinel, so only a real relationship value opens group A.
        is_pedigree = classify_raw_value(relationship) == "valid"
        group = PEDIGREE_GROUP if is_pedigree else SUMMARY_GROUP
        branch = "pedigree" if is_pedigree else "summary"
        spec = SPECS[group]
        components = {
            component: _state(record.get(component), spec["component_types"][component] == "numeric")
            for component in spec["components"]
        }
        rows.append({
            "group": group,
            "dataset": dataset,
            "patient": patient,
            "branch": branch,
            "object_key": _object_key(group, record),
            "record_id": record.get("submitter_id") or record.get("family_history_id"),
            "family_history_id": record.get("family_history_id"),
            "components": components,
            "selected": 1,
            "selection_rule": spec["selection_rule"],
            "source": {key: record.get(key) for key in SOURCE_FIELDS},
        })
    return rows


def inventory_group_rows(cases: Mapping[str, Mapping[str, Any]], split_ids: Sequence[str],
                         dataset: str) -> list[dict[str, Any]]:
    """Register both family groups as G rows from the actual raw records.

    Family histories are untimed, so no landmark resolution is needed.  Each
    group is registered even when it has no object rows; groups without
    usable object rows are ``not_estimable`` and stay out of the formal and
    research pools.
    """
    patients = [str(pid) for pid in split_ids]
    by_group: dict[str, list[dict[str, Any]]] = {group: [] for group in SPECS}
    for pid in patients:
        case = cases.get(pid)
        if not isinstance(case, Mapping):
            continue
        for row in build_patient_family_groups(case, None, pid, dataset):
            by_group[row["group"]].append(row)

    out: list[dict[str, Any]] = []
    for group, spec in SPECS.items():
        rows = by_group[group]
        variation = group_patient_variation(rows, patients, spec["components"])
        estimable = variation["estimable"]
        example = ";".join(
            sorted({str(row["object_key"]) for row in rows if str(row["object_key"])})[:5]
        )
        subcategory = "家族史亲属谱系" if group == PEDIGREE_GROUP else "家族史癌种汇总"
        note = (
            "registered pedigree group; one row per source family_history record "
            "with valid relationship_type; relationship/cancer pairing preserved"
            if group == PEDIGREE_GROUP else
            "registered summary group; one row per source family_history record "
            "without valid relationship_type; generic Cancer is a legal category"
        )
        out.append({
            "dataset": dataset,
            "field_path": group,
            "classification_entity": "group",
            "classification_field": group,
            "classification_key": "",
            "category": spec["category"],
            "subcategory": subcategory,
            "role": spec["role"],
            "category_source": "group_registration",
            "alias_of": "",
            "note": note,
            "old_filter_status": "",
            "old_exclusion_rule": "",
            "old_exclusion_trigger": "",
            "timed_family": "",
            "temporal_status": "",
            "r_temporal_status": "",
            "r_state_frequency": json.dumps(
                {k: v for k, v in {"observed": variation["observed"],
                                   "missing": variation["missing"]}.items() if v},
                sort_keys=True,
            ),
            "r_state_count": len(variation["r_states"]),
            "v_available": bool(estimable),
            "r_available": variation["observed"] > 0,
            "v_post_landmark_only": False,
            "split_patients": len(patients),
            "observed_patients": variation["observed"],
            "placeholder_patients": 0,
            "missing_patients": variation["missing"],
            "masked_patients": 0,
            "raw_observed_patients": variation["observed"],
            "raw_placeholder_patients": 0,
            "raw_missing_patients": variation["missing"],
            "mixed_real_placeholder_patients": 0,
            "coverage": (variation["observed"] / len(patients)) if patients else 0.0,
            "support_basis": "object_rows",
            "support_n": variation["observed"],
            "support_flag": (
                group_support_flag(variation["observed"], len(patients))
                if estimable else "not_estimable"
            ),
            "value_unique_count": variation["unique_count"],
            "example_values": example,
            "raw_composition_example": "",
            "in_formal_dp_pool": bool(estimable),
            "in_research_pool": bool(estimable),
            "current_use": spec["current_use"] if estimable else "registered_not_estimable",
            "formal_admission_basis": "object_rows" if estimable else "",
            "formal_exclusion_reason": "" if estimable else "no_usable_object_rows_or_no_variation",
            "research_exclusion_reason": "" if estimable else "no_usable_object_rows_or_no_variation",
            "r_variable": variation["r_variable"],
            "v_variable": variation["v_variable"],
            "group_registration": True,
            "field_kind": "group",
        })
    return out
