"""Patient-level semantic readout columns for object groups.

The user-approved main representation reads object content into one row per
patient: every readout column carries its own binary R channel and V block
(``[R|V]``, no independent gate column).  Object rows are never survival
samples; the group remains a logical wrapper so a whole group can be added or
removed together.

Column identity is a *clinical semantic key* (site, measured object, laboratory
test with unit, relative relationship with cancer, exposure domain, semantic
group with timepoint), never an arbitrary row number.  Values are kept on the
same key: a patient's multiple object rows contribute to the same column only
when they share that key.  Multiple distinct values in one column are not
averaged and no "nearest" is picked; the R block stays observed and the case is
reported for adjudication.  Set-valued components are encoded as member
multi-hot.

Treatment events are intentionally not emitted by default: the user's
multi-event rule is still being adjudicated.  ``TREATMENT_PENDING`` documents
that exclusion; the object content is unchanged and can still be read through
``record_groups.patient_group_content``.
"""
from __future__ import annotations

import collections
import re
from typing import Any, Iterable, Mapping, Sequence
from urllib.parse import quote

from common.field_policy import authoritative_categories
from field_graph.molecular_groups import GROUP_SPECS as MOLECULAR_SPECS
from field_graph.pathology_group import (
    COMPONENTS as PATHOLOGY_COMPONENTS,
    COMPONENT_TYPES as PATHOLOGY_COMPONENT_TYPES,
    DETAIL_COMPONENTS,
    GROUP as PATHOLOGY_GROUP,
    PARENT_COMPONENTS,
)
from field_graph.family_group import (
    PEDIGREE_COMPONENTS, PEDIGREE_GROUP, SUMMARY_COMPONENTS, SUMMARY_GROUP,
)
from field_graph.exposure_group import (
    ALCOHOL_DOMAIN_FIELDS, ARRAY_COMPONENTS as EXPOSURE_ARRAY_COMPONENTS,
    COMPONENT_TYPES as EXPOSURE_COMPONENT_TYPES,
    GROUP as EXPOSURE_GROUP, SOURCE_COMPONENTS as EXPOSURE_SOURCE_COMPONENTS,
    TOBACCO_DOMAIN_FIELDS,
)
from field_graph.oca_group import (
    ARRAY_COMPONENTS as OCA_ARRAY_COMPONENTS,
    COMPONENT_TYPES as OCA_COMPONENT_TYPES,
    GROUP as OCA_GROUP, SOURCE_COMPONENTS as OCA_SOURCE_COMPONENTS,
)
from field_graph.treatment_group import (
    COMPONENT_TYPES as TREATMENT_COMPONENT_TYPES,
    GROUP as TREATMENT_GROUP,
    SCALAR_COMPONENTS as TREATMENT_SCALAR_COMPONENTS,
    SET_COMPONENTS as TREATMENT_SET_COMPONENTS,
)

# Content/structure and CONCH sentences retain the raw three-state vocabulary;
# only the type-wise model channel below merges placeholder and missing.
R_STATES = ("observed", "placeholder", "missing")
R_WIDTH = 1
READOUT_GROUPS = (
    "molecular_marker", "molecular_lab", "pathology_detail",
    "family_pedigree", "family_summary", "exposure", "oca_record",
    TREATMENT_GROUP,
)
TREATMENT_PENDING = ""
DEFAULT_GROUPS = READOUT_GROUPS
_TREATMENT_UNIT_COMPONENTS = {
    "prescribed_dose": "prescribed_dose_units",
    "treatment_dose": "treatment_dose_units",
    "treatment_dose_max": "treatment_dose_units",
}

_CATEGORIES = authoritative_categories()
_PATHOLOGY_SITE_SCOPED = {
    "lymph_node_dissection_method": "lymph_node_dissection_site",
    "lymph_nodes_tested": "lymph_node_involved_site",
    "lymph_nodes_positive": "lymph_node_involved_site",
}
_PATHOLOGY_ARRAY_COLUMNS = ("lymph_node_dissection_site", "lymph_node_involved_site")
_PATHOLOGY_MEASUREMENT_CONTEXT = ("measurement_type", "measurement_unit")


def _classification_source(group: str, component: str) -> dict[str, Any]:
    """Original classification path/type for one readout coordinate.

    Each derived column carries the source GDC field it was read from, so the
    normal classification/type validation applies instead of a container
    bypass.  Only routing coordinates that have no single GDC source (exposure
    domain, OCA semantic group) are marked ``derived_coordinate``.
    """
    if group == "pathology_detail":
        return {"source_field": f"diagnoses[].pathology_details[].{component}",
                "entity": "pathology_detail", "field": component}
    if group in {"molecular_marker", "molecular_lab"}:
        lookup = {"result": "test_result", "value": "test_value"}.get(component, component)
        return {"source_field": f"follow_ups[].molecular_tests[].{lookup}",
                "entity": "molecular_test", "field": lookup}
    if group in {"family_pedigree", "family_summary"}:
        return {"source_field": f"family_histories[].{component}",
                "entity": "family_history", "field": component}
    if group == EXPOSURE_GROUP:
        if component == "exposure_domain":
            return {"source_field": "exposures[].exposure_type",
                    "entity": "exposure", "field": "exposure_type",
                    "derived_coordinate": True}
        return {"source_field": f"exposures[].{component}",
                "entity": "exposure", "field": component}
    if group == OCA_GROUP:
        if component == "semantic_group":
            return {"source_field": "follow_ups[].other_clinical_attributes[]",
                    "entity": "other_clinical_attribute", "field": "semantic_group",
                    "derived_coordinate": True}
        return {"source_field": f"follow_ups[].other_clinical_attributes[].{component}",
                "entity": "other_clinical_attribute", "field": component}
    if group == TREATMENT_GROUP:
        return {"source_field": f"diagnoses[].treatments[].{component}",
                "entity": "treatment", "field": component}
    raise ValueError(f"unknown readout group: {group}")


def _category_for(group: str, component: str) -> str:
    entity = {
        "molecular_marker": "molecular_test",
        "molecular_lab": "molecular_test",
        "pathology_detail": "pathology_detail",
        "family_pedigree": "family_history",
        "family_summary": "family_history",
        "exposure": "exposure",
        "oca_record": "other_clinical_attribute",
        "treatment_event": "treatment",
    }[group]
    lookup = {"result": "test_result", "value": "test_value"}.get(component, component)
    value = _CATEGORIES.get(f"{entity}.{lookup}")
    if value:
        return value
    if group == "molecular_marker":
        # object identity components (gene/site/antigen/method) are P/M context
        # and are not emitted as their own columns.
        return "P"
    return {"pathology_detail": "D", "family_pedigree": "D",
            "family_summary": "D", "exposure": "D", "oca_record": "D",
            "molecular_lab": "P"}.get(group, "D")


def _state(row: Mapping[str, Any], component: str) -> Mapping[str, Any]:
    return (row.get("components") or {}).get(component) or {"R": "missing", "V": None}


def _v(row: Mapping[str, Any], component: str) -> str | None:
    value = _state(row, component).get("V")
    return None if value is None else str(value)


def _split_members(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        return [str(item).strip() for item in value if str(item).strip()]
    return [part.strip() for part in str(value).split("|") if part.strip()]


def _unit_token(row: Mapping[str, Any], component: str) -> str | None:
    """Unit context for one numeric component, if the group has a unit."""
    if component in PATHOLOGY_COMPONENT_TYPES:
        unit_meta = _state(row, "measurement_unit")
        if unit_meta.get("R") == "missing" and _state(row, "measurement_type").get("R") == "missing":
            return None
        return str(unit_meta.get("V") or "not report")
    if "unit" in (row.get("components") or {}):
        return str(_state(row, "unit").get("V") or "not report")
    return None


def _descriptor(group: str, component: str, key: Mapping[str, str], value_type: str,
                *, array_field: bool = False, multi_valued: bool = False) -> dict[str, Any]:
    source = _classification_source(group, component)
    return {
        "group": group,
        "component": component,
        "key": {str(name): str(value) for name, value in key.items()},
        "value_type": value_type,
        "array_field": bool(array_field),
        "set_valued": value_type == "set" or bool(multi_valued),
        "component_category": _category_for(group, component),
        "source_field": source["source_field"],
        "classification_entity": source["entity"],
        "classification_field": source["field"],
        "derived_coordinate": bool(source.get("derived_coordinate")),
    }


def column_id(descriptor: Mapping[str, Any]) -> str:
    key = "".join(
        f"@{name}={quote(value, safe='')}"
        for name, value in sorted((descriptor.get("key") or {}).items())
    )
    suffix = "[]" if descriptor.get("array_field") else ""
    return f"{descriptor['group']}::{descriptor['component']}{suffix}{key}"


def _pathology_descriptors(row: Mapping[str, Any]) -> Iterable[dict[str, Any]]:
    components = row.get("components") or {}
    for site_component in _PATHOLOGY_ARRAY_COLUMNS:
        state = _state(row, site_component)
        if state.get("R") in {"observed", "placeholder"}:
            yield _descriptor(PATHOLOGY_GROUP, site_component, {},
                              "set", array_field=True)
    for component, site_component in _PATHOLOGY_SITE_SCOPED.items():
        state = _state(row, component)
        if state.get("R") not in {"observed", "placeholder"}:
            continue
        site = _v(row, site_component) or "unspecified"
        value_type = "numeric" if PATHOLOGY_COMPONENT_TYPES.get(component) == "numeric" else "categorical"
        yield _descriptor(PATHOLOGY_GROUP, component, {"site": site}, value_type)
    for component in DETAIL_COMPONENTS:
        if component in _PATHOLOGY_SITE_SCOPED or component in _PATHOLOGY_ARRAY_COLUMNS:
            continue
        if component in _PATHOLOGY_MEASUREMENT_CONTEXT:
            continue
        state = _state(row, component)
        if state.get("R") not in {"observed", "placeholder"}:
            continue
        numeric = PATHOLOGY_COMPONENT_TYPES.get(component) == "numeric"
        # User 2026-12-12 ruling: parent_site and parent_laterality are not
        # identity keys for the remaining pathology attributes.  Laterality is
        # provided by the diagnoses family; numeric attributes keep only the
        # measurement_type/unit context when present.
        key: dict[str, str] = {}
        if numeric:
            measurement_type = _v(row, "measurement_type")
            unit = _unit_token(row, component)
            if measurement_type or unit:
                key["measurement_type"] = measurement_type or "unspecified"
                key["unit"] = unit or "not report"
        yield _descriptor(PATHOLOGY_GROUP, component, key,
                          "numeric" if numeric else "categorical")


def _method_token(row: Mapping[str, Any]) -> str:
    state = _state(row, "method")
    if state.get("R") == "observed" and state.get("V") is not None:
        return str(state["V"])
    if state.get("R") == "placeholder":
        return "not report"
    return "unspecified"


def _molecular_descriptors(row: Mapping[str, Any]) -> Iterable[dict[str, Any]]:
    group = str(row.get("group"))
    object_key = str(row.get("object_key") or "")
    if not object_key:
        return
    method = _method_token(row)
    for component in ("result", "value"):
        state = _state(row, component)
        if state.get("R") not in {"observed", "placeholder"}:
            continue
        if component == "result":
            yield _descriptor(group, "result",
                              {"object": object_key, "method": method}, "categorical")
        else:
            value_type = "numeric" if isinstance(state.get("V"), (int, float)) else "categorical"
            unit = _unit_token(row, "value") if "unit" in (row.get("components") or {}) else "not report"
            yield _descriptor(group, "value",
                              {"object": object_key, "method": method,
                               "unit": unit or "not report"}, value_type)


def _family_descriptors(row: Mapping[str, Any]) -> Iterable[dict[str, Any]]:
    group = str(row.get("group"))
    components = row.get("components") or {}
    if group == PEDIGREE_GROUP:
        relationship = _v(row, "relationship_type") or "unspecified"
        cancer = _v(row, "relationship_primary_diagnosis") or "unspecified"
        yield _descriptor(group, "relationship_primary_diagnosis",
                          {"relationship": relationship}, "set")
        yield _descriptor(group, "relative_with_cancer_history",
                          {"relationship": relationship}, "categorical")
        state = _state(row, "relationship_age_at_diagnosis")
        if state.get("R") in {"observed", "placeholder"}:
            yield _descriptor(group, "relationship_age_at_diagnosis",
                              {"relationship": relationship, "cancer": cancer}, "numeric")
    else:
        cancer = _v(row, "relationship_primary_diagnosis") or "unspecified"
        for component in ("relative_with_cancer_history",
                          "relatives_with_cancer_history_count"):
            state = _state(row, component)
            if state.get("R") not in {"observed", "placeholder"}:
                continue
            value_type = "numeric" if component.endswith("_count") else "categorical"
            yield _descriptor(group, component, {"cancer": cancer}, value_type)


def _exposure_domain_for(component: str, row: Mapping[str, Any]) -> str:
    if component in ALCOHOL_DOMAIN_FIELDS:
        return "Alcohol"
    if component in TOBACCO_DOMAIN_FIELDS:
        return "Tobacco"
    if component.startswith("occupation_"):
        return "Occupation"
    if component.startswith("chemical_"):
        return "Chemical"
    if component.startswith("asbestos_"):
        return "Asbestos"
    if component in {"exposure_type", "exposure_source"}:
        return str(row.get("branch") or "other")
    return str(row.get("branch") or "other")


def _exposure_descriptors(row: Mapping[str, Any]) -> Iterable[dict[str, Any]]:
    yield _descriptor(EXPOSURE_GROUP, "exposure_domain", {}, "set", array_field=True)
    for component in EXPOSURE_SOURCE_COMPONENTS:
        state = _state(row, component)
        if state.get("R") not in {"observed", "placeholder"}:
            continue
        domain = _exposure_domain_for(component, row)
        if component in EXPOSURE_ARRAY_COMPONENTS:
            value_type = "set"
        elif EXPOSURE_COMPONENT_TYPES.get(component) == "numeric":
            value_type = "numeric"
        else:
            value_type = "categorical"
        yield _descriptor(EXPOSURE_GROUP, component, {"domain": domain}, value_type)


def _oca_descriptors(row: Mapping[str, Any]) -> Iterable[dict[str, Any]]:
    components = row.get("components") or {}
    semantic = _v(row, "semantic_group")
    if semantic is None:
        return
    # timepoint_category is a patient-internal distinction part: the current
    # user rule keeps it out of cross-patient column names.  Rows without a
    # clinical date follow the established pairing/set rule and are reported.
    yield _descriptor(OCA_GROUP, "semantic_group", {}, "set", array_field=True)
    for component in OCA_SOURCE_COMPONENTS:
        state = _state(row, component)
        if state.get("R") not in {"observed", "placeholder"}:
            continue
        key = {"semantic_group": semantic}
        if component == "number_of_pregnancies":
            outcome = _v(row, "pregnancy_outcome") or "unspecified"
            key["outcome"] = outcome
        if component in OCA_ARRAY_COMPONENTS or component == "pregnancy_outcome":
            value_type = "set"
        elif OCA_COMPONENT_TYPES.get(component) == "numeric":
            value_type = "numeric"
        else:
            value_type = "categorical"
        yield _descriptor(OCA_GROUP, component, key, value_type)


def _treatment_descriptors(row: Mapping[str, Any]) -> Iterable[dict[str, Any]]:
    treatment_type = _v(row, "treatment_type") or str(row.get("treatment_type") or "type_missing")
    for component in TREATMENT_SET_COMPONENTS:
        state = _state(row, component)
        if state.get("R") not in {"observed", "placeholder"}:
            continue
        yield _descriptor(TREATMENT_GROUP, component, {"type": treatment_type}, "set")
    for component in TREATMENT_SCALAR_COMPONENTS:
        if component == "treatment_type":
            continue
        state = _state(row, component)
        if state.get("R") not in {"observed", "placeholder"}:
            continue
        numeric = TREATMENT_COMPONENT_TYPES.get(component) == "numeric"
        key = {"type": treatment_type}
        if numeric:
            unit_component = _TREATMENT_UNIT_COMPONENTS.get(component)
            if unit_component:
                unit_state = _state(row, unit_component)
                if unit_state.get("R") != "missing" or state.get("R") == "observed":
                    key["unit"] = str(unit_state.get("V") or "not report")
        yield _descriptor(TREATMENT_GROUP, component, key,
                          "numeric" if numeric else "categorical")


def select_treatment_events(rows: Sequence[Mapping[str, Any]],
                            patient: str,
                            audit: dict[str, Any] | None = None) -> list[Mapping[str, Any]]:
    """Select one whole treatment event per patient x type identity.

    The identity part is ``treatment_type``; parent diagnosis and start day are
    patient-internal distinction parts, never column names.  When several D-
    qualified events share the type, the existing E time rule is applied to the
    whole event: pick the event whose start is closest to t0 (the largest
    non-positive day).  Missing-start events are not fabricated and are never
    mixed into a timed event.  If the choice is still ambiguous, no event is
    read for that identity and the case is reported; no attributes are
    back-filled from the other events.
    """
    by_type: dict[str, list[Mapping[str, Any]]] = collections.defaultdict(list)
    for row in rows:
        treatment_type = _v(row, "treatment_type") or str(row.get("treatment_type") or "type_missing")
        by_type[treatment_type].append(row)
    chosen: list[Mapping[str, Any]] = []
    for treatment_type, events in sorted(by_type.items()):
        if len(events) == 1:
            chosen.append(events[0])
            continue
        timed = [event for event in events
                 if isinstance(event.get("days_to_treatment_start"), (int, float))]
        if timed:
            closest = max(float(event["days_to_treatment_start"]) for event in timed)
            top = [event for event in timed
                   if float(event["days_to_treatment_start"]) == closest]
            if len(top) == 1:
                chosen.append(top[0])
                if audit is not None:
                    audit["multi_event_selected"] += 1
                continue
        if audit is not None:
            audit["multi_event_unresolved"] += 1
            audit["unresolved_cases"].append({
                "patient": patient,
                "treatment_type": treatment_type,
                "events": [
                    {"parent": event.get("parent_submitter_id"),
                     "start": event.get("days_to_treatment_start")}
                    for event in events
                ],
            })
    return chosen


def _readout_rows_for_patient(snapshot: Mapping[str, Any], patient: str,
                              audit: dict[str, Any] | None = None) -> list[Mapping[str, Any]]:
    selected = [row for row in (snapshot.get("object_rows") or {}).get(patient, [])
                if row.get("selected") == 1]
    treatment = [row for row in selected if row.get("group") == TREATMENT_GROUP]
    other = [row for row in selected if row.get("group") != TREATMENT_GROUP]
    return other + select_treatment_events(treatment, patient, audit)


def _descriptors(row: Mapping[str, Any]) -> Iterable[dict[str, Any]]:
    group = str(row.get("group"))
    if group in {"molecular_marker", "molecular_lab"}:
        yield from _molecular_descriptors(row)
    elif group == PATHOLOGY_GROUP:
        yield from _pathology_descriptors(row)
    elif group in {PEDIGREE_GROUP, SUMMARY_GROUP}:
        yield from _family_descriptors(row)
    elif group == EXPOSURE_GROUP:
        yield from _exposure_descriptors(row)
    elif group == OCA_GROUP:
        yield from _oca_descriptors(row)
    elif group == TREATMENT_GROUP:
        yield from _treatment_descriptors(row)


def _observed_members(state: Mapping[str, Any]) -> list[str]:
    if state.get("R") != "observed":
        return []
    return _split_members(state.get("V"))


def fit_semantic_readout(snapshot: Mapping[str, Any], train_ids: Sequence[str], *,
                         schema_ids: Sequence[str] | None = None,
                         groups: Sequence[str] | None = None,
                         categories: Sequence[str] = ("D", "P")):
    """Fit the patient-level semantic readout encoder.

    Column identities and categorical/member vocabularies are scanned over
    ``schema_ids``; numeric mean/std are fitted only on ``train_ids``.  By
    default ``schema_ids=None`` means the fixed full-cohort
    ``snapshot.patients``.  An explicit smaller schema list is only for
    diagnostics; the formal entry uses the full cohort.
    """
    import numpy as np

    patients = [str(pid) for pid in snapshot.get("patients", [])]
    train = [str(pid) for pid in train_ids]
    schema = (list(patients) if schema_ids is None else [str(pid) for pid in schema_ids])
    full_cohort = set(schema) == set(patients)
    unknown = sorted((set(train) | set(schema)) - set(patients))
    if unknown:
        raise ValueError(f"readout fit/schema patients absent from snapshot: {unknown[:20]}")
    wanted_groups = set(str(group) for group in (groups or DEFAULT_GROUPS))
    allowed = set(str(value) for value in categories)
    # First build, for each schema patient and column identity, the matching
    # selected rows.  Categorical/member vocabularies use the full schema;
    # numeric statistics use train patients only.  Object rows are never
    # overweighted as survival samples.
    matching: dict[str, dict[str, list[Mapping[str, Any]]]] = {}
    columns: dict[str, dict[str, Any]] = {}
    for pid in schema:
        per_patient: dict[str, list[Mapping[str, Any]]] = collections.defaultdict(list)
        for row in _readout_rows_for_patient(snapshot, pid):
            if row.get("group") not in wanted_groups:
                continue
            for descriptor in _descriptors(row):
                if str(descriptor["component_category"]) not in allowed:
                    continue
                cid = column_id(descriptor)
                per_patient[cid].append(row)
                if cid not in columns:
                    columns[cid] = {
                        "id": cid,
                        "group": descriptor["group"],
                        "component": descriptor["component"],
                        "key": dict(descriptor["key"]),
                        "value_type": descriptor["value_type"],
                        "array_field": bool(descriptor["array_field"]),
                        "set_valued": bool(descriptor["set_valued"]),
                        "component_category": str(descriptor["component_category"]),
                        "source_field": str(descriptor["source_field"]),
                        "classification_entity": str(descriptor["classification_entity"]),
                        "classification_field": str(descriptor["classification_field"]),
                        "derived_coordinate": bool(descriptor["derived_coordinate"]),
                        "categories": [],
                        "numeric": None,
                        "_values": set(),
                        "_numbers": [],
                        "n_train_patients": 0,
                        "n_schema_patients": 0,
                        "n_multi_value_patients": 0,
                        "n_numeric_conflict_patients": 0,
                    }
        matching[pid] = per_patient
    train_set = set(train)
    for column in columns.values():
        for pid in schema:
            state = _column_patient_state(column, matching[pid].get(column["id"], []))
            if state.get("unavailable_reason"):
                if state["unavailable_reason"] == "numeric_conflict":
                    column["n_numeric_conflict_patients"] += 1
                continue
            if state.get("R") != "observed":
                continue
            column["n_schema_patients"] += 1
            is_train = pid in train_set
            if is_train:
                column["n_train_patients"] += 1
            if column["value_type"] == "numeric":
                if is_train and isinstance(state.get("V"), (int, float)):
                    column["_numbers"].append(float(state["V"]))
            else:
                members = state.get("V") or []
                if len(members) > 1:
                    column["n_multi_value_patients"] += 1
                column["_values"].update(members)
    out_columns = []
    for cid in sorted(columns, key=lambda value: (
            READOUT_GROUPS.index(columns[value]["group"])
            if columns[value]["group"] in READOUT_GROUPS else 99,
            columns[value]["component"], value)):
        entry = columns[cid]
        if entry["value_type"] == "numeric":
            entry.pop("_values", None)
            numbers = np.asarray(entry.pop("_numbers"), dtype=float)
            if len(numbers):
                entry["v_width"] = 1
                entry["numeric"] = {
                    "mean": float(numbers.mean()),
                    "std": float(numbers.std()),
                    "scale": float(numbers.std()) or 1.0,
                    "n_train_values": int(len(numbers)),
                }
            else:
                entry["v_width"] = 0
                entry["numeric"] = None
        else:
            values = sorted(entry.pop("_values"))
            entry["categories"] = values
            entry["v_width"] = len(values)
        entry["offset_r"] = 0
        entry["offset_v"] = R_WIDTH
        entry["block_width"] = R_WIDTH + int(entry["v_width"])
        out_columns.append(entry)
    width = max([int(entry["block_width"]) for entry in out_columns] or [R_WIDTH])
    return {
        "encoding": "semantic_readout",
        "groups": sorted(wanted_groups),
        "categories": sorted(allowed),
        "columns": out_columns,
        "n_columns": len(out_columns),
        "width": int(width),
        "r_width": R_WIDTH,
        "train_patients": train,
        "schema_patients": schema,
        "n_train_patients": len(train),
        "n_schema_patients": len(schema),
        "schema_patient_n": len(schema),
        "vocab_scope": "full_cohort" if full_cohort else "train_only",
        "pending_groups": [],
        "selection": "selected==1 object rows only; treatment reads one whole event per patient x type",
    }


def _column_patient_state(column: Mapping[str, Any], rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Aggregate one patient's matching rows for one readout column."""
    component = column["component"]
    if column.get("group") == EXPOSURE_GROUP and component == "exposure_domain":
        # The domain-array context includes every attribute-derived domain on
        # the same source record, while the record's primary domain is branch.
        members: list[str] = []
        for row in rows:
            candidates = (row.get("context") or {}).get("domain_candidates") or []
            for domain in ([str(row.get("branch"))] if not candidates else candidates):
                if domain and domain not in members:
                    members.append(domain)
        if members:
            return {"R": "observed", "V": sorted(members), "multi_value": len(members) > 1}
        return {"R": "missing", "V": None}
    states = [_state(row, component) for row in rows]
    observed = [state for state in states if state.get("R") == "observed"]
    placeholders = [state for state in states if state.get("R") == "placeholder"]
    if not observed:
        if placeholders:
            return {"R": "placeholder", "V": None}
        return {"R": "missing", "V": None}
    if column["value_type"] == "numeric":
        numbers = []
        for state in observed:
            value = state.get("V")
            if isinstance(value, (int, float)):
                numbers.append(float(value))
        distinct = []
        for number in numbers:
            if number not in distinct:
                distinct.append(number)
        if len(distinct) > 1:
            # R stays observed (the content exists), but no unique V is exposed.
            # The explicit audit reason lets structure keep a V-unavailable map
            # instead of fabricating a value or globally relaxing the R/V gate.
            return {"R": "observed", "V": None,
                    "unavailable_reason": "numeric_conflict",
                    "numeric_conflict": distinct}
        return {"R": "observed", "V": distinct[0] if distinct else None,
                "nonnumeric": (not distinct)}
    members: list[str] = []
    for state in observed:
        for member in _observed_members(state):
            if member not in members:
                members.append(member)
    if len(members) > 1 and not column.get("set_valued"):
        # A scalar column with different values from different objects is not
        # a defined set; read it as unavailable rather than a silent multi-hot.
        return {"R": "missing", "V": None,
                "unavailable_reason": "categorical_multi_value",
                "values": sorted(members)}
    return {"R": "observed", "V": sorted(members), "multi_value": len(members) > 1}


def semantic_readout_rows(encoder: Mapping[str, Any], snapshot: Mapping[str, Any],
                          patient_ids: Sequence[str], *,
                          report: dict[str, Any] | None = None,
                          r_only: bool = False) -> dict[str, Any]:
    """Transform patients into fixed semantic-readout rows ``[R|V]``.

    ``r_only`` returns only the shared binary R channel. Observed is 1;
    placeholder and missing are both 0 with V zero in the Full view.
    """
    import numpy as np

    ids = [str(pid) for pid in patient_ids]
    if int(encoder.get("r_width", 0)) != R_WIDTH:
        raise ValueError("type-wise readout requires binary R; refit the old three-state encoder")
    columns = list(encoder.get("columns") or [])
    width = int(encoder.get("width") or R_WIDTH)
    rows = np.zeros((len(ids), len(columns), width), dtype=np.float32)
    diagnostics: dict[str, Any] = {"multi_value": collections.Counter(),
                                   "numeric_conflict": collections.Counter(),
                                   "unavailable": collections.Counter(),
                                   "unseen_values": collections.Counter()}
    treatment_audit: dict[str, Any] = collections.Counter()
    treatment_audit["unresolved_cases"] = []
    matching: dict[str, dict[str, list[Mapping[str, Any]]]] = {}
    for pid in ids:
        per_patient: dict[str, list[Mapping[str, Any]]] = collections.defaultdict(list)
        for row in _readout_rows_for_patient(snapshot, pid, treatment_audit):
            for descriptor in _descriptors(row):
                per_patient[column_id(descriptor)].append(row)
        matching[pid] = per_patient
    for col_index, column in enumerate(columns):
        cid = str(column["id"])
        for row_index, pid in enumerate(ids):
            state = _column_patient_state(column, matching[pid].get(cid, []))
            rows[row_index, col_index, 0] = float(state["R"] == "observed")
            if state.get("unavailable_reason"):
                diagnostics["unavailable"][column["group"]] += 1
                if state["unavailable_reason"] == "numeric_conflict":
                    diagnostics["numeric_conflict"][column["group"]] += 1
                if report is not None:
                    bucket = report.setdefault(cid, {})
                    bucket.setdefault("unavailable_patients", []).append(pid)
                    bucket.setdefault("unavailable_reason", state["unavailable_reason"])
                    if state.get("numeric_conflict"):
                        bucket.setdefault("numeric_conflict_patients", []).append(pid)
                continue
            if state["R"] != "observed" or column["value_type"] == "numeric" and state.get("V") is None:
                continue
            if column["value_type"] == "numeric":
                stats = column.get("numeric")
                if stats is None:
                    diagnostics["unseen_values"][column["group"]] += 1
                    continue
                rows[row_index, col_index, R_WIDTH] = (
                    float(state["V"]) - stats["mean"]) / stats["scale"]
            else:
                members = state.get("V") or []
                if len(members) > 1:
                    diagnostics["multi_value"][column["group"]] += 1
                    if report is not None:
                        report.setdefault(cid, {}).setdefault("multi_value_patients", []).append(pid)
                category_map = {value: index for index, value in enumerate(column.get("categories") or [])}
                unseen = [member for member in members if member not in category_map]
                if unseen:
                    diagnostics["unseen_values"][column["group"]] += len(unseen)
                    if report is not None:
                        report.setdefault(cid, {}).setdefault("unseen_values", []).extend(unseen)
                for member in members:
                    index = category_map.get(member)
                    if index is not None:
                        rows[row_index, col_index, R_WIDTH + index] = 1.0
    diagnostics["treatment_selection"] = {
        "multi_event_selected": int(treatment_audit.get("multi_event_selected", 0)),
        "multi_event_unresolved": int(treatment_audit.get("multi_event_unresolved", 0)),
        "unresolved_cases": list(treatment_audit.get("unresolved_cases", [])),
    }
    if r_only:
        rows = rows[:, :, :R_WIDTH]
        width = R_WIDTH
    return {
        "rows": rows,
        "patients": ids,
        "columns": columns,
        "width": width,
        "r_only": bool(r_only),
        "diagnostics": diagnostics,
    }


def readout_node_maps(encoder: Mapping[str, Any], snapshot: Mapping[str, Any],
                      patient_ids: Sequence[str]) -> dict[str, dict[str, dict[str, Any]]]:
    """R/V node maps for the structure/pairwise graph view.

    R uses the shared three-state token; V uses a raw token (set values joined by
    `` | ``, numeric value, or an explicit conflict token).  No z-scored model
    value is exposed here.
    """
    ids = [str(pid) for pid in patient_ids]
    matching: dict[str, dict[str, list[Mapping[str, Any]]]] = {}
    for pid in ids:
        per_patient: dict[str, list[Mapping[str, Any]]] = collections.defaultdict(list)
        for row in _readout_rows_for_patient(snapshot, pid):
            for descriptor in _descriptors(row):
                per_patient[column_id(descriptor)].append(row)
        matching[pid] = per_patient
    out: dict[str, dict[str, dict[str, Any]]] = {}
    for column in encoder.get("columns") or []:
        r_map: dict[str, str] = {}
        v_map: dict[str, Any] = {}
        v_unavailable: dict[str, str] = {}
        v_unavailable_values: dict[str, list[float]] = {}
        for pid in ids:
            state = _column_patient_state(column, matching[pid].get(column["id"], []))
            # The shared R vocabulary treats any unknown non-empty token as
            # observed; use the explicit placeholder token here so the
            # structure preflight's three-state projection stays correct.
            r_map[pid] = {"observed": "observed", "placeholder": "Not Reported",
                          "missing": "missing"}[str(state["R"])]
            if state["R"] != "observed":
                continue
            if column["value_type"] == "numeric":
                if state.get("unavailable_reason") == "numeric_conflict":
                    v_unavailable[pid] = "numeric_conflict"
                    v_unavailable_values[pid] = [float(value) for value in state["numeric_conflict"]]
                elif isinstance(state.get("V"), (int, float)):
                    v_map[pid] = float(state["V"])
            else:
                members = state.get("V") or []
                if members:
                    v_map[pid] = " | ".join(str(member) for member in members)
        node = {"R": r_map, "V": v_map}
        if v_unavailable:
            node["V_unavailable"] = v_unavailable
            node["V_unavailable_values"] = v_unavailable_values
        out[str(column["id"])] = node
    return out


def patient_readout_content(encoder: Mapping[str, Any], snapshot: Mapping[str, Any],
                            patient: str) -> list[dict[str, Any]]:
    """Read one patient's raw semantic readout states (no z-scored encoding).

    This is the review/audit view: each column shows its R state and raw V
    value(s), including multi-value/conflict flags and the column identity.
    """
    pid = str(patient)
    rows = _readout_rows_for_patient(snapshot, pid)
    matching: dict[str, list[Mapping[str, Any]]] = collections.defaultdict(list)
    for row in rows:
        for descriptor in _descriptors(row):
            matching[column_id(descriptor)].append(row)
    out = []
    for column in encoder.get("columns") or []:
        state = _column_patient_state(column, matching.get(column["id"], []))
        out.append({
            "id": column["id"],
            "group": column["group"],
            "component": column["component"],
            "key": dict(column["key"]),
            "value_type": column["value_type"],
            "R": state.get("R"),
            "V": state.get("V"),
            "multi_value": bool(state.get("multi_value")),
            "numeric_conflict": state.get("numeric_conflict"),
            "unavailable_reason": state.get("unavailable_reason"),
            "unavailable_values": state.get("values"),
        })
    return out


def readout_layout(encoder: Mapping[str, Any], *, r_only: bool = False) -> dict[str, Any]:
    if int(encoder.get("r_width", 0)) != R_WIDTH:
        raise ValueError("type-wise readout requires binary R; refit the old three-state encoder")
    fields = {}
    for column in encoder.get("columns") or []:
        fields[str(column["id"])] = {
            "group": column["group"],
            "component": column["component"],
            "key": dict(column["key"]),
            "value_type": column["value_type"],
            "component_category": column["component_category"],
            "r_offset": 0,
            "r_width": R_WIDTH,
            "v_offset": R_WIDTH,
            "v_width": 0 if r_only else int(column["v_width"]),
            "categories": [] if r_only else list(column.get("categories") or []),
        }
    return {
        "kind": "semantic_readout_r2" if r_only else "semantic_readout",
        "width": R_WIDTH if r_only else int(encoder.get("width") or R_WIDTH),
        "columns": fields,
        "n_columns": len(fields),
    }


__all__ = [
    "DEFAULT_GROUPS", "READOUT_GROUPS", "TREATMENT_PENDING", "R_STATES", "R_WIDTH",
    "column_id", "fit_semantic_readout", "patient_readout_content",
    "readout_layout", "readout_node_maps", "semantic_readout_rows",
    "select_treatment_events",
]
