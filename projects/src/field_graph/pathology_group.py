"""Per-detail pathology object group for the main pipeline.

Each D-qualified pathology_detail is one object row; all detail attributes and
the parent diagnosis context stay bound on that row.  Empty attributes are
missing on that row and are never filled from another detail.  O/audit/ID/time
anchor attributes are not prediction components.
"""
from __future__ import annotations

import collections
import json
from typing import Any, Mapping, Sequence

from common.missingness import classify_raw_value
from common.types import to_numeric
from discovery.field_bank_spec import _is_numeric_type, load_official_field_meta
from discovery.landmark import passing_family_objects
from field_graph.molecular_groups import group_patient_variation, group_support_flag

GROUP = "pathology_detail"
DETAIL_COMPONENTS = [
    "bone_marrow_malignant_cells", "breslow_thickness", "breslow_thickness_category",
    "circumferential_resection_margin", "consistent_pathology_review",
    "epithelioid_cell_percent_range", "extracapsular_extension",
    "extracapsular_extension_present", "extranodal_extension", "extraocular_nodule_size",
    "extrascleral_extension_present", "extrathyroid_extension", "greatest_tumor_dimension",
    "intratubular_germ_cell_neoplasia_present", "lymph_node_dissection_method",
    "lymph_node_dissection_site", "lymph_node_involved_site", "lymph_node_involvement",
    "lymph_nodes_positive", "lymph_nodes_removed", "lymph_nodes_tested",
    "lymphatic_invasion_present", "margin_status", "measurement_type", "measurement_unit",
    "micrometastasis_present", "necrosis_percent", "necrosis_present",
    "non_nodal_tumor_deposits", "percent_tumor_invasion", "perineural_invasion_present",
    "prcc_type", "sarcomatoid_percent", "sarcomatoid_present",
    "spindle_cell_percent_range", "tumor_basal_diameter", "tumor_burden",
    "tumor_depth_descriptor", "tumor_depth_measurement",
    "tumor_infiltrating_lymphocytes", "tumor_infiltrating_macrophages",
    "tumor_largest_dimension_diameter", "tumor_length_measurement",
    "tumor_level_prostate", "tumor_shape", "tumor_width_measurement",
    "vascular_invasion_present", "vascular_invasion_type", "zone_of_origin_prostate",
]
# Parent diagnosis attributes are source/context only.  They are retained on
# each detail row so the source binding is auditable, but since the 2026-12-12
# user ruling they are NOT identity keys for the ordinary pathology readout
# columns.  No branch below builds a readout key from them.
PARENT_COMPONENTS = [
    "parent_laterality", "parent_site_of_resection_or_biopsy",
    "parent_tissue_or_organ_of_origin", "parent_method_of_diagnosis",
]
COMPONENTS = PARENT_COMPONENTS + DETAIL_COMPONENTS
_META = load_official_field_meta()
COMPONENT_TYPES = {}
for component in COMPONENTS:
    if component.startswith("parent_"):
        COMPONENT_TYPES[component] = "categorical"
    else:
        type_text = str((_META.get(f"diagnoses[].pathology_details[].{component}") or {}).get("type", ""))
        COMPONENT_TYPES[component] = "numeric" if _is_numeric_type(type_text) else "categorical"

SPEC = {
    "category": "D",
    "role": "field",
    "current_use": "formal_model+research_graph",
    "components": COMPONENTS,
    "component_types": COMPONENT_TYPES,
    "unit_component": "measurement_unit",
    "source_fields": ["diagnoses[].pathology_details[]", "parent diagnosis laterality/site/method"],
    "context_categories": {
        "parent_laterality": "D", "parent_site_of_resection_or_biopsy": "P",
        "parent_tissue_or_organ_of_origin": "D", "parent_method_of_diagnosis": "P",
        "measurement_unit": "M",
    },
}


def _state(value: Any, numeric: bool) -> tuple[str, Any]:
    if value is None:
        return "missing", None
    kind = classify_raw_value(value)
    if kind == "valid":
        if numeric:
            number = to_numeric(value)
            return ("observed", float(number)) if number is not None else ("observed", None)
        return "observed", str(value).strip()
    if kind == "sentinel":
        return "placeholder", str(value).strip()
    return "missing", None


def build_patient_pathology_groups(case: Mapping[str, Any], landmark: Mapping[str, Any],
                                   patient: str, dataset: str) -> list[dict[str, Any]]:
    family, _remainder, objects = passing_family_objects(
        "diagnoses[].pathology_details[].lymph_nodes_tested", landmark
    )
    if family != "diagnoses_pathology_details":
        raise ValueError(f"unexpected pathology family: {family!r}")
    parent = {}
    for diagnosis in case.get("diagnoses") or []:
        for detail in diagnosis.get("pathology_details") or []:
            if isinstance(detail, dict):
                parent[id(detail)] = diagnosis
    rows = []
    for detail in objects:
        if not isinstance(detail, dict):
            continue
        diagnosis = parent.get(id(detail), {})
        components = {}
        for component in COMPONENTS:
            if component.startswith("parent_"):
                value = diagnosis.get(component[len("parent_"):])
                numeric = False
            else:
                value = detail.get(component)
                numeric = COMPONENT_TYPES[component] == "numeric"
            state, v = _state(value, numeric)
            components[component] = {"R": state, "V": v}
        rows.append({
            "group": GROUP, "dataset": dataset, "patient": patient,
            "branch": GROUP,
            "object_key": str(detail.get("pathology_detail_id") or detail.get("submitter_id") or ""),
            "record_id": detail.get("submitter_id") or detail.get("pathology_detail_id"),
            "pathology_detail_id": detail.get("pathology_detail_id"),
            "timepoint_category": detail.get("timepoint_category"),
            "days_to_test": None,
            "components": components,
            "selected": 1,
            "selection_rule": "per_detail_object",
            "source": {key: detail.get(key) for key in DETAIL_COMPONENTS},
        })
    return rows


def pathology_inventory_rows(cases: Mapping[str, Mapping[str, Any]], split_ids: Sequence[str],
                             dataset: str) -> list[dict[str, Any]]:
    from discovery.landmark import resolve_landmark

    patients = [str(pid) for pid in split_ids]
    rows = []
    for pid in patients:
        case = cases.get(pid)
        if not isinstance(case, Mapping):
            continue
        landmark = resolve_landmark(case, True, landmark_time=0, dataset_name=dataset)
        rows.extend(build_patient_pathology_groups(case, landmark, pid, dataset))
    variation = group_patient_variation(rows, patients, COMPONENTS)
    estimable = variation["estimable"]
    example = ";".join(sorted({str(row["object_key"]) for row in rows})[:5])
    return [{
        "dataset": dataset, "field_path": GROUP, "classification_entity": "group",
        "classification_field": GROUP, "classification_key": "", "category": "D",
        "subcategory": "病理对象行", "role": "field", "category_source": "group_registration",
        "alias_of": "", "note": "registered per-detail pathology group; source attributes are grouped_context",
        "old_filter_status": "", "old_exclusion_rule": "", "old_exclusion_trigger": "",
        "timed_family": "diagnoses_pathology_details", "temporal_status": "", "r_temporal_status": "",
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
