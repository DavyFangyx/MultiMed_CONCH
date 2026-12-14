"""Other-clinical-attribute object group for the main pipeline.

One object row is emitted per D-qualified ``follow_ups[].other_clinical_attributes[]``
source record.  The object identity is the user's 2026-12-11 ruling:
**stable semantic attribute group x timepoint_category**.

The semantic group is routed from the observed attribute keys, not from the
arbitrary key-set signature, so a record that carries only one member of a
group is still the same clinical object as a record carrying its siblings
(e.g. ``{risk_factors}`` and ``{risk_factors, comorbidities}`` are both the
``risk`` group).  Stable groups:

* ``vitals``    -- weight / height / bmi
* ``risk``      -- risk_factors / comorbidities / risk_factor_* /
                   viral_hepatitis_serology_tests
* ``pregnancy`` -- number_of_pregnancies / pregnancy_outcome /
                   pregnant_at_diagnosis / fertility_history /
                   hormonal_contraceptive_use / menopause_status
* ``pft``       -- fev1_* / dlco_ref_predictive_percent
* ``other``     -- every remaining clinical attribute

A record whose keys span more than one group is routed to the group with the
most observed attributes; exact ties follow the fixed order above (vitals,
risk, pregnancy, pft, other).  The full observed group set is retained on the
row as ``semantic_groups`` for description/audit.  This is routing only: every
attribute present in the source record stays on that same row (same-record
pairing, e.g. number_of_pregnancies + pregnancy_outcome), and same
group/timepoint records are separate rows and are never folded together.

Records with only identifiers/timepoint/state/audit keys are kept as
source/context rows (``metadata_only=True``, ``prediction_eligible=False``,
``components={}``) instead of being turned into a fake prediction object.

The D gate is the existing one: callers pass a landmark built by
``discovery.landmark.resolve_landmark`` and this module consumes only the
records returned by ``passing_family_objects``.  No date is re-derived here.

F semantics follow the shared three-state rule: real values including ``No``
and numeric ``0`` are ``observed``; ``Unknown`` / ``Not Reported`` and other
source placeholder tokens are ``placeholder`` (``menopause_status=Unknown``
therefore stays a placeholder on a real object row, never a no-record).
JSON null, blank and absent values are ``missing``; the literal string
``None`` is a source placeholder token like ``Unknown`` / ``Not Reported``,
never a real value and never ``No``.  An array[enum] keeps its observed legal
set; placeholder items are reported separately and are never turned into
values.  No attribute is filled from another row and no value is averaged.

O-class outcome attributes, time anchors (``days_to_*``) and identifiers /
audit metadata are source context only: they stay in ``source``/``context``
and are never prediction components.  Component source categories are
inherited from the authoritative GDC classification table.
"""
from __future__ import annotations

import json
from collections import Counter
from typing import Any, Mapping, Sequence

from common.field_policy import authoritative_categories
from common.missingness import classify_raw_value
from common.types import to_numeric
from discovery.field_bank_spec import _is_numeric_type, load_official_field_meta
from discovery.landmark import passing_family_objects
from field_graph.molecular_groups import group_patient_variation, group_support_flag

GROUP = "oca_record"
FAMILY = "follow_ups_other_clinical_attributes"
SOURCE_PREFIX = "follow_ups[].other_clinical_attributes[]"
_PROMPT_PREFIX = SOURCE_PREFIX + "."
_BMI_PATH = f"{_PROMPT_PREFIX}bmi"

# Identifiers / audit metadata: never clinical attributes, never components.
METADATA_ATTRIBUTES = frozenset({
    "batch_id",
    "created_datetime",
    "id",
    "other_clinical_attribute_id",
    "project_id",
    "state",
    "submitter_id",
    "timepoint_category",
    "type",
    "updated_datetime",
})
# Time anchors are context only (the pipeline's days_to_* rule).
TIME_ANCHOR_ATTRIBUTES = frozenset({
    "days_to_comorbidity",
    "days_to_other_clinical_attribute",
    "days_to_risk_factor",
})
SEMANTIC_GROUP_ORDER = ("vitals", "risk", "pregnancy", "pft", "other")
VITALS_ATTRIBUTES = frozenset({"weight", "height", "bmi"})
RISK_ATTRIBUTES = frozenset({
    "risk_factors", "comorbidities", "viral_hepatitis_serology_tests",
})
PREGNANCY_ATTRIBUTES = frozenset({
    "number_of_pregnancies", "pregnancy_outcome", "pregnant_at_diagnosis",
    "fertility_history", "hormonal_contraceptive_use", "menopause_status",
})
PFT_ATTRIBUTES = frozenset({"dlco_ref_predictive_percent"})

_META = load_official_field_meta()
_ALL_ATTRIBUTES = sorted({
    key[len(_PROMPT_PREFIX):]
    for key in _META
    if key.startswith(_PROMPT_PREFIX)
})


def _is_time_anchor(key: Any) -> bool:
    return str(key).startswith("days_to_")


def _is_metadata_key(key: Any) -> bool:
    return str(key) in METADATA_ATTRIBUTES or _is_time_anchor(key)


_OFFICIAL_CATEGORIES = authoritative_categories()

# O-class clinical attributes stay source context, never prediction inputs.
# The set inherits the authoritative source classification (no hardcoded list).
O_CONTEXT_ATTRIBUTES = frozenset(
    attribute for attribute in _ALL_ATTRIBUTES
    if not _is_metadata_key(attribute)
    and _OFFICIAL_CATEGORIES.get(f"other_clinical_attribute.{attribute}") == "O"
)

# Prediction-relevant clinical attributes of the OCA entity: everything except
# metadata/time anchors and O-class context.  Component order is deterministic.
SOURCE_COMPONENTS = [
    attribute for attribute in _ALL_ATTRIBUTES
    if not _is_metadata_key(attribute) and attribute not in O_CONTEXT_ATTRIBUTES
]

COMPONENT_TYPES: dict[str, str] = {"semantic_group": "categorical"}
_ARRAY_COMPONENTS_BUILD: set[str] = set()
for _attribute in SOURCE_COMPONENTS:
    _type_text = str((_META.get(f"{_PROMPT_PREFIX}{_attribute}") or {}).get("type", ""))
    if "array" in _type_text.lower():
        _ARRAY_COMPONENTS_BUILD.add(_attribute)
    COMPONENT_TYPES[_attribute] = (
        "numeric" if _is_numeric_type(_type_text) else "categorical"
    )
ARRAY_COMPONENTS = frozenset(_ARRAY_COMPONENTS_BUILD)

COMPONENTS = ["semantic_group", *SOURCE_COMPONENTS]

COMPONENT_CATEGORIES = {
    attribute: _OFFICIAL_CATEGORIES.get(f"other_clinical_attribute.{attribute}", "")
    for attribute in SOURCE_COMPONENTS
}


def attribute_semantic_group(attribute: str) -> str:
    """Stable attribute -> semantic group mapping (never key-set based)."""
    key = str(attribute)
    if key in VITALS_ATTRIBUTES:
        return "vitals"
    if key in RISK_ATTRIBUTES or key.startswith("risk_factor_"):
        return "risk"
    if key in PREGNANCY_ATTRIBUTES:
        return "pregnancy"
    if key in PFT_ATTRIBUTES or key.startswith("fev1_"):
        return "pft"
    return "other"


ATTRIBUTE_SEMANTIC_GROUPS = {
    attribute: attribute_semantic_group(attribute) for attribute in SOURCE_COMPONENTS
}

SPEC = {
    "category": "D",
    "role": "field",
    "current_use": "formal_model+research_graph",
    "in_formal_dp_pool": True,
    "in_research_pool": True,
    "components": list(COMPONENTS),
    "component_types": dict(COMPONENT_TYPES),
    "array_components": sorted(ARRAY_COMPONENTS),
    "source_fields": [f"{_PROMPT_PREFIX}{attribute}" for attribute in SOURCE_COMPONENTS],
    "context_categories": {
        "semantic_group": "M",
        **{attribute: category for attribute, category in COMPONENT_CATEGORIES.items() if category},
    },
    "object_key_fields": ["semantic_group", "timepoint_category"],
    "object_definition": (
        "stable semantic attribute group x timepoint_category; one row per "
        "source other_clinical_attributes record"
    ),
    "semantic_groups": {
        "vitals": sorted(VITALS_ATTRIBUTES),
        "risk": sorted(RISK_ATTRIBUTES) + ["risk_factor_*"],
        "pregnancy": sorted(PREGNANCY_ATTRIBUTES),
        "pft": sorted(PFT_ATTRIBUTES) + ["fev1_*"],
        "other": "remaining clinical attributes",
    },
    "attribute_semantic_groups": dict(ATTRIBUTE_SEMANTIC_GROUPS),
    "excluded_components": {
        **{attribute: "outcome_O_context" for attribute in sorted(O_CONTEXT_ATTRIBUTES)},
        **{attribute: "time_anchor_context" for attribute in sorted(TIME_ANCHOR_ATTRIBUTES)},
        **{attribute: "identifier_or_metadata_context" for attribute in sorted(METADATA_ATTRIBUTES)},
    },
    "metadata_only_rule": (
        "records with only identifier/timepoint/state/audit keys stay as "
        "source/context rows, not prediction objects"
    ),
    "pairing_rule": (
        "all attributes of one source record stay bound on its own row; "
        "same group/timepoint records are never folded and no value is "
        "back-filled or averaged across rows"
    ),
    "selection_rule": "per_source_record",
    "temporal_status": "timed_follow_ups_other_clinical_attributes",
}
SPECS: dict[str, dict[str, Any]] = {GROUP: SPEC}


def _is_blank(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, str) and not value.strip():
        return True
    return False


def _scalar_state(value: Any, numeric: bool) -> dict[str, Any]:
    """F three-state view for one scalar attribute of one source record."""
    if _is_blank(value):
        # JSON null, blank and absent values are missing (not a placeholder);
        # they never prove the clinical event did not happen.  The literal
        # string "None" is a source placeholder token, handled by the shared
        # classifier below, not a missing value.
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
        return {
            "R": "placeholder", "V": None,
            "placeholder_token": str(value).strip(),
        }
    return {"R": "missing", "V": None}


def _array_state(value: Any) -> dict[str, Any]:
    """F three-state view for one array[enum] attribute of one source record.

    The observed legal set is stored as the pipeline's accepted ``" | "``
    representation (sorted, de-duplicated); ``source`` keeps the original
    array.  Placeholder items are reported separately and never become values.
    JSON null items are missing and are dropped; the literal string ``None``
    is a placeholder token, not a value and not missing.
    """
    if _is_blank(value):
        return {"R": "missing", "V": None, "set_valued": True}
    if isinstance(value, str):
        parts: list[Any] = (
            [part.strip() for part in value.split("|")] if "|" in value else [value]
        )
    elif isinstance(value, (list, tuple)):
        parts = list(value)
    else:
        parts = [value]
    real: list[str] = []
    placeholders: list[str] = []
    for part in parts:
        if _is_blank(part):
            continue
        kind = classify_raw_value(part)
        if kind == "valid":
            text = str(part).strip()
            if text and text not in real:
                real.append(text)
        elif kind == "sentinel":
            text = str(part).strip()
            if text and text not in placeholders:
                placeholders.append(text)
    if real:
        state: dict[str, Any] = {
            "R": "observed", "V": " | ".join(sorted(real)), "set_valued": True,
        }
        if placeholders:
            state["placeholder_parts"] = sorted(placeholders)
        return state
    if placeholders:
        return {
            "R": "placeholder", "V": None, "set_valued": True,
            "placeholder_token": " | ".join(sorted(placeholders)),
        }
    return {"R": "missing", "V": None, "set_valued": True}


def _component_state(record: Mapping[str, Any], component: str) -> dict[str, Any]:
    value = record.get(component)
    if component in ARRAY_COMPONENTS or isinstance(value, (list, tuple)):
        return _array_state(value)
    return _scalar_state(value, COMPONENT_TYPES.get(component) == "numeric")


def _semantic_group_for_keys(attribute_keys: Sequence[str]) -> tuple[str | None, list[str]]:
    """Route one record from its observed attribute keys.

    Primary group = most observed attributes; exact ties follow
    ``SEMANTIC_GROUP_ORDER``.  This is routing context only, never an object
    merge: the record remains exactly one row.
    """
    groups = [attribute_semantic_group(key) for key in attribute_keys]
    if not groups:
        return None, []
    counts = Counter(groups)
    primary = min(
        counts,
        key=lambda name: (-counts[name], SEMANTIC_GROUP_ORDER.index(name)),
    )
    return primary, sorted(counts)


def _timepoint_key(record: Mapping[str, Any]) -> str:
    raw = record.get("timepoint_category")
    text = str(raw).strip() if raw is not None else ""
    return text or "timepoint_missing"


def _object_key(semantic_group: str, record: Mapping[str, Any]) -> str:
    return f"{semantic_group}|{_timepoint_key(record)}"


def _attribute_keys(record: Mapping[str, Any]) -> list[str]:
    """All non-metadata, non-time-anchor source attributes (O included)."""
    return sorted(
        str(key) for key in record
        if not _is_metadata_key(key)
    )


def _follow_paths(case: Mapping[str, Any]) -> dict[int, tuple[int, int]]:
    paths: dict[int, tuple[int, int]] = {}
    for follow_index, follow_up in enumerate(case.get("follow_ups") or []):
        if not isinstance(follow_up, Mapping):
            continue
        for oca_index, record in enumerate(follow_up.get("other_clinical_attributes") or []):
            if isinstance(record, Mapping):
                paths[id(record)] = (follow_index, oca_index)
    return paths


def build_patient_oca_groups(case: Mapping[str, Any], landmark: Mapping[str, Any],
                             patient: str, dataset: str) -> list[dict[str, Any]]:
    """Build one object row per D-qualified OCA source record for one patient.

    ``landmark`` must be the existing landmark state (``resolve_landmark``);
    this function does not re-derive OCA times and does not select between
    records: every D-qualified source record keeps its own row.
    """
    if not isinstance(case, Mapping):
        return []
    if not isinstance(landmark, Mapping):
        raise ValueError("oca_record is a timed family; a resolved landmark is required")
    family, _remainder, objects = passing_family_objects(_BMI_PATH, landmark)
    if family != FAMILY:
        raise ValueError(f"unexpected other-clinical-attributes family: {family!r}")
    follow_paths = _follow_paths(case)
    rows: list[dict[str, Any]] = []
    for record in objects:
        if not isinstance(record, Mapping):
            continue
        attribute_keys = _attribute_keys(record)
        component_keys = [
            key for key in attribute_keys if key not in O_CONTEXT_ATTRIBUTES
        ]
        semantic_group, semantic_groups = _semantic_group_for_keys(attribute_keys)
        record_id = record.get("submitter_id") or record.get("other_clinical_attribute_id")
        follow_index, oca_index = follow_paths.get(id(record), (-1, -1))
        context = {
            field: record.get(field)
            for field in sorted(METADATA_ATTRIBUTES | TIME_ANCHOR_ATTRIBUTES | O_CONTEXT_ATTRIBUTES)
            if field in record
        }
        metadata_only = not attribute_keys
        if metadata_only:
            row = {
                "group": GROUP,
                "dataset": dataset,
                "patient": patient,
                "branch": None,
                "semantic_group": None,
                "semantic_groups": [],
                "object_key": None,
                "record_id": record_id,
                "other_clinical_attribute_id": record.get("other_clinical_attribute_id"),
                "submitter_id": record.get("submitter_id"),
                "follow_up_index": follow_index,
                "oca_index": oca_index,
                "timepoint_category": record.get("timepoint_category"),
                "days_to_test": None,
                "days_to_comorbidity": record.get("days_to_comorbidity"),
                "days_to_risk_factor": record.get("days_to_risk_factor"),
                "components": {},
                "unlisted_components": [],
                "selected": 1,
                "selection_rule": "metadata_source_row",
                "prediction_eligible": False,
                "metadata_only": True,
                "context_only": True,
                "temporal_status": SPEC["temporal_status"],
                "source": {str(key): record.get(key) for key in record},
                "context": context,
            }
            rows.append(row)
            continue

        components: dict[str, dict[str, Any]] = {
            "semantic_group": {"R": "observed", "V": semantic_group, "derived": True},
        }
        unlisted: list[str] = []
        for component in SOURCE_COMPONENTS:
            components[component] = _component_state(record, component)
        # Never drop a source clinical attribute just because it is not in the
        # registered component list (schema drift); it stays on the same row.
        for component in component_keys:
            if component not in components:
                components[component] = _component_state(record, component)
                unlisted.append(component)
        prediction_eligible = bool(component_keys)
        row = {
            "group": GROUP,
            "dataset": dataset,
            "patient": patient,
            "branch": semantic_group,
            "semantic_group": semantic_group,
            "semantic_groups": semantic_groups,
            "object_key": _object_key(semantic_group, record),
            "record_id": record_id,
            "other_clinical_attribute_id": record.get("other_clinical_attribute_id"),
            "submitter_id": record.get("submitter_id"),
            "follow_up_index": follow_index,
            "oca_index": oca_index,
            "timepoint_category": record.get("timepoint_category"),
            "days_to_test": None,
            "days_to_comorbidity": record.get("days_to_comorbidity"),
            "days_to_risk_factor": record.get("days_to_risk_factor"),
            "components": components,
            "unlisted_components": unlisted,
            "selected": 1,
            "selection_rule": "per_source_record",
            "prediction_eligible": prediction_eligible,
            "metadata_only": False,
            "context_only": not prediction_eligible,
            "temporal_status": SPEC["temporal_status"],
            "source": {str(key): record.get(key) for key in record},
            "context": context,
        }
        rows.append(row)
    return rows


def inventory_group_rows(cases: Mapping[str, Mapping[str, Any]], split_ids: Sequence[str],
                         dataset: str) -> list[dict[str, Any]]:
    """Register ``oca_record`` as one G row from actual D-qualified objects.

    Support and variation use prediction-eligible object rows only: metadata-
    only source rows are audit context and do not make a patient observed.
    Patient-level R/V variation follows the established grouped-field rule
    (``group_patient_variation``); a group with no usable rows or no variation
    is registered as ``not_estimable`` and stays out of the pools.
    """
    from discovery.landmark import resolve_landmark

    patients = [str(pid) for pid in split_ids]
    rows: list[dict[str, Any]] = []
    for pid in patients:
        case = cases.get(pid)
        if not isinstance(case, Mapping):
            continue
        landmark = resolve_landmark(case, True, landmark_time=0, dataset_name=dataset)
        rows.extend(build_patient_oca_groups(case, landmark, pid, dataset))
    eligible = [row for row in rows if row.get("prediction_eligible")]
    variation = group_patient_variation(eligible, patients, COMPONENTS)
    spec = SPECS[GROUP]
    estimable = variation["estimable"]
    in_formal = bool(estimable and spec["category"] in {"D", "P"})
    in_research = bool(estimable and spec["category"] in {"D", "P", "M"})
    example = ";".join(sorted({str(row["object_key"]) for row in eligible})[:5])
    metadata_rows = sum(1 for row in rows if row.get("metadata_only"))
    return [{
        "dataset": dataset,
        "field_path": GROUP,
        "classification_entity": "group",
        "classification_field": GROUP,
        "classification_key": "",
        "category": spec["category"],
        "subcategory": "其他临床属性对象行",
        "role": spec["role"],
        "category_source": "group_registration",
        "alias_of": "",
        "note": (
            "registered stable-semantic-group OCA rows (vitals/risk/pregnancy/pft/other); "
            "one row per source record, same-record pairing preserved; "
            f"metadata-only source rows={metadata_rows} (not prediction objects)"
        ),
        "old_filter_status": "",
        "old_exclusion_rule": "",
        "old_exclusion_trigger": "",
        "timed_family": FAMILY,
        "temporal_status": spec["temporal_status"],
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
        "in_formal_dp_pool": in_formal,
        "in_research_pool": in_research,
        "current_use": spec["current_use"] if estimable else "registered_not_estimable",
        "formal_admission_basis": "object_rows" if in_formal else "",
        "formal_exclusion_reason": "" if in_formal else "no_usable_object_rows_or_no_variation",
        "research_exclusion_reason": "" if in_research else "no_usable_object_rows_or_no_variation",
        "r_variable": variation["r_variable"],
        "v_variable": variation["v_variable"],
        "group_registration": True,
        "field_kind": "group",
    }]
