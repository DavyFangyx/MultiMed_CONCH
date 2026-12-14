"""Exposure-domain object group for the main pipeline.

One object row is emitted per source ``exposures[]`` record.  The exposure
domain (Tobacco / Alcohol / Smokeless / Occupation / Chemical / Asbestos /
Radiation, else a conservative ``other``) is *derived routing context* and is
kept inside the row as the ``exposure_domain`` component; it is not an
external object identifier and never merges records.  Alcohol records without
``exposure_type`` are routed by their populated alcohol attribute block; the
source ``exposure_type`` is never synthesized or rewritten.  All attributes
of one row come from that same source record, so status, pack-years,
occupation and chemical arrays stay paired.  A missing attribute stays missing on its row and
is never back-filled from another record.

Exposures are an untimed family (no clinical time entity), so no date is
derived, no ``days_to_*`` value is fabricated and no landmark gate is applied.

F semantics follow the shared three-state rule: real values, including ``No``
and numeric ``0``, are ``observed``; ``Unknown`` / ``Not Reported`` and other
source placeholder tokens are ``placeholder``; null / blank / absent
attributes are ``missing``.  The molecular unit placeholder ``not report`` is
not applied here: exposure components have no unit component and no value is
rewritten to that token.
"""
from __future__ import annotations

import json
from typing import Any, Mapping, Sequence

from common.missingness import classify_raw_value
from common.types import to_numeric
from discovery.field_bank_spec import _is_numeric_type, load_official_field_meta
from field_graph.molecular_groups import group_patient_variation, group_support_flag

GROUP = "exposure"

# Requested components in the order fixed by the C definition.  Only those
# that actually exist in the GDC exposure entity are kept below.
REQUESTED_SOURCE_COMPONENTS = [
    "exposure_type",
    "exposure_source",
    "type_of_smoke_exposure",
    "tobacco_smoking_status",
    "tobacco_smoking_onset_year",
    "tobacco_smoking_quit_year",
    "pack_years_smoked",
    "cigarettes_per_day",
    "alcohol_history",
    "alcohol_days_per_week",
    "alcohol_intensity",
    "alcohol_drinks_per_day",
    "occupation_type",
    "occupation_duration_years",
    "chemical_exposure_type",
    "asbestos_exposure_type",
    "age_at_onset",
    "age_at_last_exposure",
    "exposure_duration_years",
    "use_per_day",
    "type_of_tobacco_used",
    "smoking_frequency",
    "environmental_tobacco_smoke_exposure",
    "time_between_waking_and_first_smoke",
]
# Array[enum] components: the source value is a list; V stores the defined set
# with " | " (the pipeline's accepted set representation), source keeps the
# original array.
ARRAY_COMPONENTS = frozenset({"occupation_type", "chemical_exposure_type"})
DERIVED_COMPONENTS = ["exposure_domain"]

_META = load_official_field_meta()
SOURCE_COMPONENTS = [
    component for component in REQUESTED_SOURCE_COMPONENTS
    if f"exposures[].{component}" in _META
]
COMPONENTS = DERIVED_COMPONENTS + SOURCE_COMPONENTS

COMPONENT_TYPES: dict[str, str] = {"exposure_domain": "categorical"}
for _component in SOURCE_COMPONENTS:
    _type_text = str((_META.get(f"exposures[].{_component}") or {}).get("type", ""))
    COMPONENT_TYPES[_component] = "numeric" if _is_numeric_type(_type_text) else "categorical"

# field_multirecord_objects.md §3.2: object = exposure domain.  The source
# exposure_type enum carries Tobacco/Alcohol/Smokeless as well as low-support
# Asbestos/Radiation domains; those are kept as their own domains rather than
# silently merged.  Unrecognized exposure_type values fall to ``other``.
_EXPOSURE_TYPE_DOMAINS = {
    "tobacco": "Tobacco",
    "alcohol": "Alcohol",
    "smokeless": "Smokeless",
    "smokeless tobacco": "Smokeless",
    "asbestos": "Asbestos",
    "radiation": "Radiation",
    "chemical": "Chemical",
}
# Root correction (2026-12-11): alcohol has no exposure_type value in the raw
# data, so records whose existing alcohol attribute block is populated must
# route to the Alcohol domain even without exposure_type.  The block presence
# is a routing fact only: exposure_type is never synthesized or rewritten, and
# No/Unknown keep their normal F states (observed / placeholder).
ALCOHOL_DOMAIN_FIELDS = (
    "alcohol_history",
    "alcohol_days_per_week",
    "alcohol_drinks_per_day",
    "alcohol_intensity",
    "alcohol_frequency",
    "alcohol_type",
)
TOBACCO_DOMAIN_FIELDS = (
    "tobacco_smoking_status", "tobacco_smoking_onset_year", "tobacco_smoking_quit_year",
    "pack_years_smoked", "cigarettes_per_day", "type_of_tobacco_used",
    "smoking_frequency", "time_between_waking_and_first_smoke",
    "type_of_smoke_exposure", "environmental_tobacco_smoke_exposure",
)
DOMAIN_TOBACCO = "Tobacco"
DOMAIN_ALCOHOL = "Alcohol"
DOMAIN_OCCUPATION = "Occupation"
DOMAIN_CHEMICAL = "Chemical"
DOMAIN_OTHER = "other"

SPEC = {
    "category": "D",
    "role": "field",
    "current_use": "formal_model+research_graph",
    "components": COMPONENTS,
    "component_types": COMPONENT_TYPES,
    "source_fields": [f"exposures[].{component}" for component in SOURCE_COMPONENTS],
    # Source components are all D in the authoritative classification; the
    # derived exposure_domain is routing context, not a registered source
    # field, so it is documented separately instead of being given a D/P/M/O
    # source category.
    "context_categories": {component: "D" for component in SOURCE_COMPONENTS},
    "derived_components": {"exposure_domain": "routing_context"},
    "object_rule": "exposure_domain",
    "temporal_status": "untimed_no_time_entity",
    "selection_rule": "per_source_record",
}
SPECS: dict[str, dict[str, Any]] = {GROUP: SPEC}


def _clean_text(value: Any) -> str:
    return str(value).strip()


def _is_valid(value: Any) -> bool:
    return classify_raw_value(value) == "valid"


def _has_valid_array_item(value: Any) -> bool:
    if isinstance(value, (list, tuple)):
        return any(classify_raw_value(item) == "valid" for item in value)
    return _is_valid(value)


def _has_nonnull_array_item(value: Any) -> bool:
    """True for a non-empty array item, including explicit placeholders.

    JSON null items and null/blank arrays do not establish identity; a
    literal Unknown/Not Reported item does, while its component state remains
    placeholder.
    """
    if isinstance(value, (list, tuple)):
        return any(classify_raw_value(item) != "null" for item in value)
    return classify_raw_value(value) != "null"


def _has_tobacco_block(record: Mapping[str, Any]) -> bool:
    return any(classify_raw_value(record.get(field)) != "null" for field in TOBACCO_DOMAIN_FIELDS)


def _has_alcohol_block(record: Mapping[str, Any]) -> bool:
    """True when an alcohol attribute is actually populated on the record.

    Placeholder words (``Unknown`` / ``Not Reported``) still belong to the
    alcohol block; null/blank values do not.  This only routes the domain and
    does not change the component's F state.
    """
    for field in ALCOHOL_DOMAIN_FIELDS:
        value = record.get(field)
        if value is None:
            continue
        if isinstance(value, (list, tuple)):
            if any(classify_raw_value(item) != "null" for item in value):
                return True
        elif classify_raw_value(value) != "null":
            return True
    return False


def _derive_exposure_domain(record: Mapping[str, Any]) -> str:
    """Route one source record to its exposure domain.

    ``exposure_type`` takes precedence.  Records without it are identified by
    a populated alcohol attribute block, then ``occupation_type[]`` and
    ``chemical_exposure_type[]`` (the attribute blocks that carry no
    ``exposure_type``).  Anything without a recognized identity is the
    conservative ``other`` domain.  ``exposure_type`` itself is never
    synthesized or rewritten.
    """
    exposure_type = record.get("exposure_type")
    if _is_valid(exposure_type):
        token = " ".join(_clean_text(exposure_type).lower().split())
        return _EXPOSURE_TYPE_DOMAINS.get(token, DOMAIN_OTHER)
    if _has_alcohol_block(record):
        return DOMAIN_ALCOHOL
    if _has_nonnull_array_item(record.get("occupation_type")):
        return DOMAIN_OCCUPATION
    if _has_nonnull_array_item(record.get("chemical_exposure_type")):
        return DOMAIN_CHEMICAL
    if _has_tobacco_block(record):
        return DOMAIN_TOBACCO
    return DOMAIN_OTHER


def _domain_candidates(record: Mapping[str, Any]) -> list[str]:
    """Readable primary/secondary domain candidates; routing context only."""
    out = []
    exposure_type = record.get("exposure_type")
    if _is_valid(exposure_type):
        token = " ".join(_clean_text(exposure_type).lower().split())
        d = _EXPOSURE_TYPE_DOMAINS.get(token, DOMAIN_OTHER)
        if d not in out:
            out.append(d)
    if _has_alcohol_block(record) and DOMAIN_ALCOHOL not in out:
        out.append(DOMAIN_ALCOHOL)
    if _has_nonnull_array_item(record.get("occupation_type")) and DOMAIN_OCCUPATION not in out:
        out.append(DOMAIN_OCCUPATION)
    if _has_nonnull_array_item(record.get("chemical_exposure_type")) and DOMAIN_CHEMICAL not in out:
        out.append(DOMAIN_CHEMICAL)
    if _has_tobacco_block(record) and DOMAIN_TOBACCO not in out:
        out.append(DOMAIN_TOBACCO)
    return out or [DOMAIN_OTHER]


def _scalar_state(value: Any, numeric: bool) -> dict[str, Any]:
    if value is None:
        return {"R": "missing", "V": None}
    kind = classify_raw_value(value)
    if kind == "valid":
        if numeric:
            number = to_numeric(value)
            if number is None:
                # Valid raw token on a numeric field: keep the observation
                # state and the original text for audit; no value is invented.
                return {"R": "observed", "V": None, "nonnumeric": _clean_text(value)}
            return {"R": "observed", "V": float(number)}
        return {"R": "observed", "V": _clean_text(value)}
    if kind == "sentinel":
        return {"R": "placeholder", "V": None,
                "placeholder_token": _clean_text(value)}
    return {"R": "missing", "V": None}


def _array_state(value: Any) -> dict[str, Any]:
    """Three-state state for an array[enum] component of one record."""
    if value is None:
        return {"R": "missing", "V": None}
    if isinstance(value, str):
        parts: list[Any] = [part.strip() for part in value.split("|")] if "|" in value else [value]
    elif isinstance(value, (list, tuple)):
        parts = list(value)
    else:
        parts = [value]
    real: list[str] = []
    placeholders: list[str] = []
    for part in parts:
        if part is None:
            continue
        kind = classify_raw_value(part)
        if kind == "valid":
            real.append(_clean_text(part))
        elif kind == "sentinel":
            placeholders.append(_clean_text(part))
    if real:
        state = {"R": "observed", "V": " | ".join(sorted(set(real)))}
        if placeholders:
            # Mixed real + placeholder parts: the observed R keeps the real
            # set; placeholder words remain visible for audit only.
            state["placeholder_parts"] = sorted(set(placeholders))
        return state
    if placeholders:
        return {"R": "placeholder", "V": None,
                "placeholder_token": " | ".join(sorted(set(placeholders)))}
    return {"R": "missing", "V": None}


def _component_state(record: Mapping[str, Any], component: str) -> dict[str, Any]:
    value = record.get(component)
    if component in ARRAY_COMPONENTS:
        return _array_state(value)
    return _scalar_state(value, COMPONENT_TYPES.get(component) == "numeric")


def build_patient_exposure_groups(case: Mapping[str, Any], landmark: Mapping[str, Any] | None,
                                  patient: str, dataset: str) -> list[dict[str, Any]]:
    """Build one object row per source exposure record for one patient.

    ``landmark`` is accepted for pipeline symmetry; exposures are an untimed
    family, so it never gates or reorders records and no clinical date is
    derived.  Same-domain records stay separate rows.
    """
    records = case.get("exposures")
    if not isinstance(records, list):
        records = []
    rows: list[dict[str, Any]] = []
    for index, record in enumerate(records):
        if not isinstance(record, Mapping):
            continue
        domain = _derive_exposure_domain(record)
        components: dict[str, dict[str, Any]] = {
            "exposure_domain": {"R": "observed", "V": domain, "derived": True},
        }
        for component in SOURCE_COMPONENTS:
            components[component] = _component_state(record, component)
        record_id = record.get("exposure_id") or record.get("submitter_id")
        if record_id is None:
            record_id = f"{patient}_exposure{index}"
        rows.append({
            "group": GROUP,
            "dataset": dataset,
            "patient": patient,
            "branch": domain,
            "object_key": str(record_id),
            "record_id": record_id,
            "exposure_id": record.get("exposure_id"),
            "submitter_id": record.get("submitter_id"),
            "record_index": index,
            # Exposures have no time entity: no date is fabricated.
            "timepoint_category": None,
            "days_to_test": None,
            "components": components,
            "selected": 1,
            "selection_rule": "per_source_record",
            "temporal_status": "untimed_no_time_entity",
            "context": {"domain_candidates": _domain_candidates(record)},
            "source": {component: record.get(component) for component in SOURCE_COMPONENTS},
        })
    return rows


def inventory_group_rows(cases: Mapping[str, Mapping[str, Any]], split_ids: Sequence[str],
                         dataset: str) -> list[dict[str, Any]]:
    """Register the exposure group as one G row from actual source records.

    Patient support is object-row presence over the split; R/V variation is
    the established patient-level grouped-field rule (``group_patient_variation``).
    """
    from discovery.landmark import resolve_landmark

    patients = [str(pid) for pid in split_ids]
    rows: list[dict[str, Any]] = []
    for pid in patients:
        case = cases.get(pid)
        if not isinstance(case, Mapping):
            continue
        landmark = resolve_landmark(case, True, landmark_time=0, dataset_name=dataset)
        rows.extend(build_patient_exposure_groups(case, landmark, pid, dataset))
    variation = group_patient_variation(rows, patients, COMPONENTS)
    estimable = variation["estimable"]
    example = ";".join(sorted({str(row["branch"]) for row in rows})[:5])
    return [{
        "dataset": dataset, "field_path": GROUP, "classification_entity": "group",
        "classification_field": GROUP, "classification_key": "", "category": "D",
        "subcategory": "暴露域对象行", "role": "field", "category_source": "group_registration",
        "alias_of": "",
        "note": ("registered exposure-domain group; one row per source exposure record; "
                 "same-record attributes stay paired and are never back-filled"),
        "old_filter_status": "", "old_exclusion_rule": "", "old_exclusion_trigger": "",
        "timed_family": "", "temporal_status": "untimed_no_time_entity", "r_temporal_status": "",
        "r_state_frequency": json.dumps({k: v for k, v in {"observed": variation["observed"], "missing": variation["missing"]}.items() if v}, sort_keys=True),
        "r_state_count": len(variation["r_states"]),
        "v_available": bool(estimable), "r_available": variation["observed"] > 0,
        "v_post_landmark_only": False, "split_patients": len(patients),
        "observed_patients": variation["observed"], "placeholder_patients": 0,
        "missing_patients": variation["missing"], "masked_patients": 0,
        "raw_observed_patients": variation["observed"], "raw_placeholder_patients": 0,
        "raw_missing_patients": variation["missing"], "mixed_real_placeholder_patients": 0,
        "coverage": (variation["observed"] / len(patients)) if patients else 0.0,
        "support_basis": "object_rows", "support_n": variation["observed"],
        "support_flag": group_support_flag(variation["observed"], len(patients)) if estimable else "not_estimable",
        "value_unique_count": variation["unique_count"], "example_values": example,
        "raw_composition_example": "", "in_formal_dp_pool": bool(estimable),
        "in_research_pool": bool(estimable),
        "current_use": "formal_model+research_graph" if estimable else "registered_not_estimable",
        "formal_admission_basis": "object_rows" if estimable else "",
        "formal_exclusion_reason": "" if estimable else "no_usable_object_rows_or_no_variation",
        "research_exclusion_reason": "" if estimable else "no_usable_object_rows_or_no_variation",
        "r_variable": variation["r_variable"], "v_variable": variation["v_variable"],
        "group_registration": True, "field_kind": "group",
    }]
