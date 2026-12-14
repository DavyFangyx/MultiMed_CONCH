"""Per-event treatment object groups for the main pipeline.

One object row = one treatment event.  The object key is the user's
2026-12-11 ruling: **parent diagnosis identity x treatment_type x
days_to_treatment_start**.  Records sharing that key are split transcriptions
of one event (M1): ``therapeutic_agents`` and ``treatment_anatomic_sites`` are
legal sets and are unioned (multi-drug regimen, multiple radiation fields);
``route_of_administration`` is an array[enum] and is unioned the same way.
Other attributes (cycles, intent, dose, fractions, end, outcome, ...) are
object content, never key attributes.  Different parent/type/start never
merge; ``days_to_treatment_end`` and ``number_of_cycles`` are not used as key
attributes.

The D gate is the existing one: callers pass a landmark built by
``discovery.landmark.resolve_landmark`` and this module consumes only the
records returned by ``passing_family_objects``.  Start is never treated as a
completion time and is never fabricated.  A record whose start is missing or
unparseable keeps ``days_to_treatment_start=None`` and its own object context
(``object_key`` marks ``start_missing``); it is not assigned day 0 and is not
merged with a known same-day event.  ``treatment_or_therapy=no`` records are
already excluded from the D slots; the builder keeps a defensive check so such
a record can never become an object.

O-class outcome fields (``treatment_outcome`` etc.), time anchors
(``days_to_treatment_*``) and identifiers/metadata are **source/context only**:
they are retained per record in ``source``/``context`` but are not prediction
components.  The composite ``object_key`` string is an identity/audit value,
not a one-hot category; components are encoded separately.

Source component categories follow the shared GDC classification: treatment
content is P, ``treatment_type``/dose units are M, and O fields stay O context.
"""
from __future__ import annotations

import json
from typing import Any, Iterator, Mapping, Sequence

from common.missingness import classify_raw_value
from common.types import to_numeric
from discovery.field_bank_spec import _is_numeric_type, load_official_field_meta
from discovery.landmark import passing_family_objects
from field_graph.molecular_groups import group_patient_variation, group_support_flag

GROUP = "treatment_event"

# Array/multi-select content: legal values are unioned within one object.
SET_COMPONENTS = (
    "therapeutic_agents",
    "treatment_anatomic_sites",
    "route_of_administration",
)

# Scalar content attributes.  treatment_type is the object identity component
# (M source category); the composite object_key is never encoded as a category.
SCALAR_COMPONENTS = (
    "treatment_type",
    "number_of_cycles",
    "treatment_intent_type",
    "prescribed_dose",
    "prescribed_dose_units",
    "treatment_dose",
    "treatment_dose_max",
    "treatment_dose_units",
    "number_of_fractions",
    "treatment_or_therapy",
    "treatment_type_administered",
    "chemo_concurrent_to_radiation",
    "margin_status",
    "margin_distance",
    "margins_involved_site",
    "regimen_or_line_of_therapy",
    "pretreatment",
    "course_number",
    "treatment_frequency",
    "treatment_duration",
    "therapeutic_levels_achieved",
    "therapeutic_target_level",
    "drug_category",
    "radiosensitizing_agent",
    "embolic_agent",
    "lesions_treated_number",
    "reason_treatment_not_given",
    "clinical_trial_indicator",
)
COMPONENTS = SET_COMPONENTS + SCALAR_COMPONENTS

# O-class outcome / timepoint fields: source context, never prediction inputs.
O_COMPONENTS = (
    "timepoint_category",
    "initial_disease_status",
    "residual_disease",
    "treatment_effect",
    "treatment_effect_indicator",
    "treatment_outcome",
    "treatment_outcome_duration",
    "reason_treatment_ended",
)
TIME_ANCHORS = ("days_to_treatment_start", "days_to_treatment_end")
IDENTIFIER_FIELDS = (
    "treatment_id", "submitter_id", "id", "state", "batch_id", "project_id",
    "type", "created_datetime", "updated_datetime", "diagnoses",
)
REFERENCE_FIELDS = ("protocol_identifier",)
SOURCE_ONLY_FIELDS = O_COMPONENTS + TIME_ANCHORS + IDENTIFIER_FIELDS + REFERENCE_FIELDS

_META = load_official_field_meta()
COMPONENT_TYPES: dict[str, str] = {}
for _component in COMPONENTS:
    if _component in SET_COMPONENTS:
        COMPONENT_TYPES[_component] = "categorical"
    else:
        _type_text = str(
            (_META.get(f"diagnoses[].treatments[].{_component}") or {}).get("type", "")
        )
        COMPONENT_TYPES[_component] = "numeric" if _is_numeric_type(_type_text) else "categorical"

SPECS: dict[str, dict[str, Any]] = {
    GROUP: {
        "category": "P",
        "role": "field",
        "current_use": "formal_model+research_graph",
        "in_formal_dp_pool": True,
        "in_research_pool": True,
        "components": list(COMPONENTS),
        "component_types": dict(COMPONENT_TYPES),
        "set_components": list(SET_COMPONENTS),
        "unit_components": ["prescribed_dose_units", "treatment_dose_units"],
        "object_key_fields": [
            "parent_diagnosis", "treatment_type", "days_to_treatment_start",
        ],
        "source_fields": [
            "diagnoses[].treatments[]",
            "parent diagnosis diagnosis_id/submitter_id/days_to_diagnosis",
        ],
        "context_categories": {
            "treatment_type": "M",
            "prescribed_dose_units": "M",
            "treatment_dose_units": "M",
        },
        "excluded_components": {
            **{field: "outcome_O_context" for field in O_COMPONENTS},
            **{field: "time_anchor_context" for field in TIME_ANCHORS},
            **{field: "identifier_or_metadata_context" for field in IDENTIFIER_FIELDS},
            "protocol_identifier": "management_reference_context",
        },
        "notes": [
            "object key = parent diagnosis x treatment_type x days_to_treatment_start",
            "same-key records merge as one event; agents/sites/route are legal-set unions",
            "end/cycles/route never participate in the object key",
            "missing start stays None and its own context; no day-0 fabrication",
            "treatment_or_therapy=no records are excluded by D slot collection",
            "O/time-anchor/ID attributes stay in source/context, not components",
            "set components carry tuple-valued legal sets; multi-hot expansion is not implemented here",
            "differing scalar content keeps source_values with conflict=True; never average it",
        ],
    }
}
SPEC = SPECS[GROUP]


def _norm_text(value: Any) -> str:
    return str(value).strip()


def _valid_text(value: Any) -> str | None:
    return _norm_text(value) if classify_raw_value(value) == "valid" else None


def _looks_like_treatment(obj: Mapping[str, Any]) -> bool:
    for key in obj:
        name = str(key).lower()
        if name.startswith("treatment") or name.startswith("days_to_treatment"):
            return True
        if name == "therapeutic_agents":
            return True
    return False


def _iter_diagnosis_treatments(diagnosis: Mapping[str, Any]) -> Iterator[Mapping[str, Any]]:
    """Mirror the D slot iterator (``treatments`` then the legacy ``c`` alias)."""
    treatments = diagnosis.get("treatments")
    if isinstance(treatments, list):
        for item in treatments:
            if isinstance(item, Mapping):
                yield item
        return
    alternate = diagnosis.get("c")
    if isinstance(alternate, list):
        for item in alternate:
            if isinstance(item, Mapping) and _looks_like_treatment(item):
                yield item


def _parent_map(case: Mapping[str, Any]) -> dict[int, tuple[Mapping[str, Any], int]]:
    """Map each treatment object id to its parent diagnosis and index."""
    mapping: dict[int, tuple[Mapping[str, Any], int]] = {}
    for index, diagnosis in enumerate(case.get("diagnoses") or []):
        if not isinstance(diagnosis, Mapping):
            continue
        for treatment in _iter_diagnosis_treatments(diagnosis):
            mapping[id(treatment)] = (diagnosis, index)
    return mapping


def _parent_key(diagnosis: Mapping[str, Any], index: int) -> str:
    return str(
        diagnosis.get("diagnosis_id")
        or diagnosis.get("submitter_id")
        or f"diagnosis_index_{index}"
    )


def _type_key(record: Mapping[str, Any]) -> str | None:
    """Real treatment type, or None for missing/placeholder types (no guessing)."""
    return _valid_text(record.get("treatment_type"))


def _start_value(record: Mapping[str, Any]) -> float | None:
    """Numeric start day for the object key; never fabricated from context."""
    raw = record.get("days_to_treatment_start")
    if classify_raw_value(raw) != "valid":
        return None
    number = to_numeric(raw)
    return float(number) if number is not None else None


def _format_day(value: float) -> str:
    return str(int(value)) if float(value).is_integer() else f"{float(value):g}"


def _object_key(parent_key: str, type_key: str | None, start: float | None) -> str:
    start_text = "start_missing" if start is None else f"start={_format_day(start)}"
    return f"{parent_key}|{type_key or 'type_missing'}|{start_text}"


def _set_state(records: Sequence[Mapping[str, Any]], component: str) -> dict[str, Any]:
    """Union legal set values; placeholder tokens stay visible, never become values."""
    legal: list[str] = []
    placeholders: list[str] = []
    for record in records:
        raw = record.get(component)
        items = raw if isinstance(raw, list) else [raw]
        for item in items:
            kind = classify_raw_value(item)
            if kind == "valid":
                text = _norm_text(item)
                if text and text not in legal:
                    legal.append(text)
            elif kind == "sentinel":
                token = _norm_text(item)
                if token and token not in placeholders:
                    placeholders.append(token)
    if legal:
        state: dict[str, Any] = {
            "R": "observed", "V": tuple(sorted(legal)), "set_valued": True,
        }
        if placeholders:
            state["placeholder_tokens"] = sorted(placeholders)
        return state
    if placeholders:
        return {
            "R": "placeholder", "V": None, "set_valued": True,
            "placeholder_tokens": sorted(placeholders),
        }
    return {"R": "missing", "V": None, "set_valued": True}


def _scalar_state(records: Sequence[Mapping[str, Any]], component: str,
                  numeric: bool) -> dict[str, Any]:
    """Merge one scalar attribute; differing values are kept, never averaged."""
    observed: list[Any] = []
    placeholders: list[str] = []
    nonnumeric: list[str] = []
    for record in records:
        raw = record.get(component)
        kind = classify_raw_value(raw)
        if kind == "valid":
            if numeric:
                number = to_numeric(raw)
                if number is None:
                    text = _norm_text(raw)
                    if text and text not in nonnumeric:
                        nonnumeric.append(text)
                    value: Any = text
                else:
                    value = float(number)
            else:
                value = _norm_text(raw)
            if value not in observed:
                observed.append(value)
        elif kind == "sentinel":
            token = _norm_text(raw)
            if token and token not in placeholders:
                placeholders.append(token)
    if observed:
        conflict = len(observed) > 1
        state: dict[str, Any] = {
            "R": "observed",
            "V": tuple(observed) if conflict else observed[0],
            "conflict": conflict,
        }
        if conflict:
            state["source_values"] = list(observed)
        if placeholders:
            state["placeholder_tokens"] = list(placeholders)
        if nonnumeric:
            state["nonnumeric_values"] = list(nonnumeric)
        return state
    if placeholders:
        return {"R": "placeholder", "V": None, "placeholder_tokens": list(placeholders)}
    return {"R": "missing", "V": None}


def _end_summary(records: Sequence[Mapping[str, Any]]) -> float | tuple[float, ...] | None:
    values: list[float] = []
    for record in records:
        raw = record.get("days_to_treatment_end")
        if classify_raw_value(raw) != "valid":
            continue
        number = to_numeric(raw)
        if number is not None and float(number) not in values:
            values.append(float(number))
    if not values:
        return None
    return values[0] if len(values) == 1 else tuple(sorted(values))


def _parent_context(diagnosis: Mapping[str, Any], index: int) -> dict[str, Any]:
    return {
        "diagnosis_index": index,
        "diagnosis_id": diagnosis.get("diagnosis_id"),
        "submitter_id": diagnosis.get("submitter_id"),
        "days_to_diagnosis": diagnosis.get("days_to_diagnosis"),
        "diagnosis_is_primary_disease": diagnosis.get("diagnosis_is_primary_disease"),
        "classification_of_tumor": diagnosis.get("classification_of_tumor"),
        "prior_malignancy": diagnosis.get("prior_malignancy"),
        "prior_treatment": diagnosis.get("prior_treatment"),
    }


def _group_objects(objects: Sequence[Any],
                   parent_map: Mapping[int, tuple[Mapping[str, Any], int]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[int, str, str | None, float | None], dict[str, Any]] = {}
    for record in objects:
        if not isinstance(record, Mapping):
            continue
        # Defensive only: the D slot collection already drops negative records.
        if _norm_text(record.get("treatment_or_therapy")).lower() == "no":
            continue
        diagnosis, parent_index = parent_map.get(id(record), ({}, -1))
        parent_key = _parent_key(diagnosis, parent_index)
        type_key = _type_key(record)
        start = _start_value(record)
        key = (parent_index, parent_key, type_key, start)
        entry = grouped.get(key)
        if entry is None:
            entry = {
                "parent": diagnosis,
                "parent_index": parent_index,
                "parent_key": parent_key,
                "type_key": type_key,
                "start": start,
                "records": [],
            }
            grouped[key] = entry
        entry["records"].append(record)

    def sort_key(item):
        (parent_index, parent_key, type_key, start), _entry = item
        return (parent_index, parent_key, type_key or "", start is None,
                start if start is not None else 0.0)

    return [entry for _key, entry in sorted(grouped.items(), key=sort_key)]


def build_patient_treatment_groups(case: Mapping[str, Any], landmark: Mapping[str, Any],
                                   patient: str, dataset: str) -> list[dict[str, Any]]:
    """Build one object row per D-qualified treatment event for one patient.

    ``landmark`` must be the existing landmark state (``resolve_landmark``);
    this function does not re-derive treatment times.  Every D-qualified
    record lands in exactly one object group.
    """
    family, _remainder, objects = passing_family_objects(
        "diagnoses[].treatments[].treatment_type", landmark
    )
    if family != "diagnoses_treatments":
        raise ValueError(f"unexpected treatment family: {family!r}")
    parent_map = _parent_map(case)
    rows: list[dict[str, Any]] = []
    for entry in _group_objects(objects, parent_map):
        records = entry["records"]
        components: dict[str, dict[str, Any]] = {}
        for component in COMPONENTS:
            if component in SET_COMPONENTS:
                components[component] = _set_state(records, component)
            else:
                components[component] = _scalar_state(
                    records, component, COMPONENT_TYPES[component] == "numeric"
                )
        context = {
            field: [record.get(field) for record in records]
            for field in SOURCE_ONLY_FIELDS
        }
        rows.append({
            "group": GROUP,
            "dataset": dataset,
            "patient": patient,
            "branch": GROUP,
            "object_key": _object_key(entry["parent_key"], entry["type_key"], entry["start"]),
            "parent_diagnosis_id": entry["parent"].get("diagnosis_id"),
            "parent_submitter_id": entry["parent"].get("submitter_id"),
            "parent_diagnosis_index": entry["parent_index"],
            "treatment_type": entry["type_key"],
            "days_to_treatment_start": entry["start"],
            "start_is_missing": entry["start"] is None,
            "days_to_treatment_end": _end_summary(records),
            "components": components,
            "selected": 1,
            "selection_rule": (
                "same_parent_type_start_object" if len(records) > 1 else "single_record_object"
            ),
            "source": {
                "record_ids": [
                    record.get("treatment_id") or record.get("submitter_id")
                    for record in records
                ],
                "records": [dict(record) for record in records],
                "parent": _parent_context(entry["parent"], entry["parent_index"]),
            },
            "context": context,
        })
    return rows


def inventory_group_rows(cases: Mapping[str, Mapping[str, Any]], split_ids: Sequence[str],
                         dataset: str) -> list[dict[str, Any]]:
    """Register ``treatment_event`` as a G row using actual D-qualified objects.

    Group variation is patient-level R/V content (``group_patient_variation``),
    not object cardinality.  A group with no usable rows or no R/V variation is
    registered as ``not_estimable`` and stays out of the formal/research pools.
    """
    from discovery.landmark import resolve_landmark

    patients = [str(pid) for pid in split_ids]
    rows: list[dict[str, Any]] = []
    for pid in patients:
        case = cases.get(pid)
        if not isinstance(case, Mapping):
            continue
        landmark = resolve_landmark(case, True, landmark_time=0, dataset_name=dataset)
        rows.extend(build_patient_treatment_groups(case, landmark, pid, dataset))
    selected = [row for row in rows if row.get("selected") == 1]
    variation = group_patient_variation(selected, patients, COMPONENTS)
    spec = SPECS[GROUP]
    estimable = variation["estimable"]
    in_formal = bool(estimable and spec["category"] in {"D", "P"})
    in_research = bool(estimable and spec["category"] in {"D", "P", "M"})
    example = ";".join(sorted({str(row["object_key"]) for row in selected})[:5])
    return [{
        "dataset": dataset,
        "field_path": GROUP,
        "classification_entity": "group",
        "classification_field": GROUP,
        "classification_key": "",
        "category": spec["category"],
        "subcategory": "治疗事件对象行",
        "role": spec["role"],
        "category_source": "group_registration",
        "alias_of": "",
        "note": (
            "registered per-event treatment group (parent x type x start); "
            "O/time-anchor/ID attributes stay source context"
        ),
        "old_filter_status": "",
        "old_exclusion_rule": "",
        "old_exclusion_trigger": "",
        "timed_family": "diagnoses_treatments",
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
