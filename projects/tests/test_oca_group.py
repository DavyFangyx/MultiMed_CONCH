"""Unit tests for the other-clinical-attribute (OCA) object group.

Covers the required behaviours: one row per D-qualified source record, stable
semantic groups routed by observed keys (not by key-set signature), same
group/timepoint records not folded, same-record pairing, F three-state
semantics (No/0 observed, Unknown/Not Reported placeholder, None/blank
missing), array handling, metadata-only rows not becoming prediction objects,
and the inventory/G registration row.
"""
from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from discovery.landmark import resolve_landmark  # noqa: E402
from field_graph.oca_group import (  # noqa: E402
    COMPONENT_TYPES,
    COMPONENTS,
    GROUP,
    SPECS,
    build_patient_oca_groups,
    inventory_group_rows,
)

REQUIRED_COMPONENTS = [
    "semantic_group", "weight", "height", "bmi", "risk_factors",
    "comorbidities", "viral_hepatitis_serology_tests",
    "number_of_pregnancies", "pregnancy_outcome", "pregnant_at_diagnosis",
    "fertility_history", "hormonal_contraceptive_use", "menopause_status",
    "dlco_ref_predictive_percent", "fev1_fvc_post_bronch_percent",
    "fev1_fvc_pre_bronch_percent", "fev1_ref_post_bronch_percent",
    "fev1_ref_pre_bronch_percent",
]


def _case(records, patient="TCGA-TT-0001"):
    return {
        "submitter_id": patient,
        "demographic": {"vital_status": "Alive"},
        "diagnoses": [],
        "follow_ups": [{
            "submitter_id": f"{patient}_follow_up",
            "other_clinical_attributes": records,
        }],
    }


def _landmark(case):
    return resolve_landmark(case, True, landmark_time=0, dataset_name="TCGA-TEST")


def _rows(records, patient="TCGA-TT-0001", dataset="TCGA-TEST"):
    case = _case(records, patient)
    return build_patient_oca_groups(case, _landmark(case), patient, dataset)


def _oca(rid, **extra):
    record = {"submitter_id": rid, "timepoint_category": "Initial Diagnosis"}
    record.update(extra)
    return record


def test_specs_expose_one_logical_group_with_stable_semantic_mapping():
    assert GROUP == "oca_record"
    assert set(SPECS) == {"oca_record"}
    spec = SPECS["oca_record"]
    assert spec["category"] == "D"
    assert spec["role"] == "field"
    assert spec["current_use"] == "formal_model+research_graph"
    assert spec["object_key_fields"] == ["semantic_group", "timepoint_category"]
    assert spec["components"][0] == "semantic_group"
    assert set(REQUIRED_COMPONENTS) <= set(COMPONENTS)
    # Every retained source component exists in the GDC OCA entity.
    assert set(spec["source_fields"]) == {
        f"follow_ups[].other_clinical_attributes[].{name}"
        for name in COMPONENTS if name != "semantic_group"
    }
    # Stable semantic mapping is by attribute identity.
    mapping = spec["attribute_semantic_groups"]
    for attribute in ("weight", "height", "bmi"):
        assert mapping[attribute] == "vitals"
    for attribute in (
        "risk_factors", "comorbidities", "risk_factor_treatment",
        "risk_factor_method_of_diagnosis", "viral_hepatitis_serology_tests",
    ):
        assert mapping[attribute] == "risk"
    for attribute in (
        "number_of_pregnancies", "pregnancy_outcome", "pregnant_at_diagnosis",
        "fertility_history", "hormonal_contraceptive_use", "menopause_status",
    ):
        assert mapping[attribute] == "pregnancy"
    for attribute in (
        "dlco_ref_predictive_percent", "fev1_fvc_pre_bronch_percent",
        "fev1_ref_post_bronch_percent",
    ):
        assert mapping[attribute] == "pft"
    assert mapping["eye_color"] == "other"
    # Numeric components follow the GDC type; enum counts stay categorical.
    for numeric in ("weight", "height", "bmi", "dlco_ref_predictive_percent"):
        assert COMPONENT_TYPES[numeric] == "numeric"
    for categorical in (
        "number_of_pregnancies", "pregnancy_outcome", "menopause_status",
        "risk_factors", "semantic_group",
    ):
        assert COMPONENT_TYPES[categorical] == "categorical"
    assert set(spec["array_components"]) == {
        "comorbidities", "risk_factors", "viral_hepatitis_serology_tests",
    }
    # Metadata/time anchors/O context never become prediction components.
    for excluded in (
        "timepoint_category", "submitter_id", "other_clinical_attribute_id",
        "state", "created_datetime", "updated_datetime",
        "days_to_comorbidity", "days_to_risk_factor",
        "hepatitis_sustained_virological_response",
    ):
        assert excluded not in COMPONENTS
    # Source categories are inherited from the authoritative classification.
    assert spec["context_categories"]["bmi"] == "D"
    assert spec["context_categories"]["hormonal_contraceptive_use"] == "P"


def test_vitals_record_keeps_all_values_on_one_row():
    rows = _rows([
        _oca("oca1", weight=70, height=170, bmi=24.2),
    ])
    assert len(rows) == 1
    row = rows[0]
    assert row["group"] == GROUP
    assert row["semantic_group"] == "vitals"
    assert row["semantic_groups"] == ["vitals"]
    assert row["branch"] == "vitals"
    assert row["object_key"] == "vitals|Initial Diagnosis"
    assert row["selected"] == 1
    assert row["selection_rule"] == "per_source_record"
    assert row["prediction_eligible"] is True
    assert row["metadata_only"] is False
    components = row["components"]
    assert components["semantic_group"] == {
        "R": "observed", "V": "vitals", "derived": True,
    }
    assert components["weight"] == {"R": "observed", "V": 70.0}
    assert components["height"] == {"R": "observed", "V": 170.0}
    assert components["bmi"] == {"R": "observed", "V": 24.2}
    # Absent attributes are missing on this row, not copied from elsewhere.
    assert components["risk_factors"] == {
        "R": "missing", "V": None, "set_valued": True,
    }
    # Original source values stay bound to the record.
    assert row["source"]["bmi"] == 24.2
    assert row["source"]["weight"] == 70


def test_risk_records_share_semantic_group_but_are_not_folded():
    rows = _rows([
        _oca("oca1", timepoint_category="Prior to Diagnosis",
             risk_factors=["Seizure"]),
        _oca("oca2", timepoint_category="Prior to Diagnosis",
             risk_factors=["Allergy, Nuts"], comorbidities=["Allergies"]),
    ])
    assert len(rows) == 2
    by_id = {row["record_id"]: row for row in rows}
    assert set(by_id) == {"oca1", "oca2"}
    # A missing attribute does not create a different clinical object.
    assert all(row["semantic_group"] == "risk" for row in rows)
    assert all(row["object_key"] == "risk|Prior to Diagnosis" for row in rows)
    # Same group/timepoint rows are never folded together.
    assert sum(len(row["source"]) > 0 for row in rows) == 2
    first = by_id["oca1"]["components"]
    second = by_id["oca2"]["components"]
    assert first["risk_factors"] == {
        "R": "observed", "V": "Seizure", "set_valued": True,
    }
    assert first["comorbidities"] == {
        "R": "missing", "V": None, "set_valued": True,
    }
    assert second["risk_factors"] == {
        "R": "observed", "V": "Allergy, Nuts", "set_valued": True,
    }
    assert second["comorbidities"] == {
        "R": "observed", "V": "Allergies", "set_valued": True,
    }
    # Arrays stay on their own record; no union across rows.
    assert by_id["oca1"]["source"]["risk_factors"] == ["Seizure"]
    assert by_id["oca2"]["source"]["comorbidities"] == ["Allergies"]


def test_pregnancy_count_and_outcome_pairing_is_preserved_per_record():
    rows = _rows([
        _oca("oca1", timepoint_category="Prior to Diagnosis",
             number_of_pregnancies="2", pregnancy_outcome="Live Birth"),
        _oca("oca2", timepoint_category="Prior to Diagnosis",
             number_of_pregnancies="0"),
    ])
    assert len(rows) == 2
    by_id = {row["record_id"]: row for row in rows}
    assert all(row["semantic_group"] == "pregnancy" for row in rows)
    paired = by_id["oca1"]["components"]
    assert paired["number_of_pregnancies"] == {"R": "observed", "V": "2"}
    assert paired["pregnancy_outcome"] == {"R": "observed", "V": "Live Birth"}
    # Numeric 0 is an observed value, not missing.
    zero = by_id["oca2"]["components"]
    assert zero["number_of_pregnancies"] == {"R": "observed", "V": "0"}
    # The missing outcome on oca2 is not back-filled from oca1.
    assert zero["pregnancy_outcome"] == {"R": "missing", "V": None}
    assert by_id["oca1"]["source"]["pregnancy_outcome"] == "Live Birth"
    # Source only carries keys that exist on the record; the absent outcome is
    # missing in components and is never copied from the paired record.
    assert "pregnancy_outcome" not in by_id["oca2"]["source"]


def test_f_three_state_keeps_menopause_unknown_as_placeholder():
    rows = _rows([
        _oca("oca1", menopause_status="Unknown"),
        _oca("oca2", menopause_status="Not Reported",
             hysterectomy_margins_involved="None", eye_color=None),
        _oca("oca3", menopause_status="", hormonal_contraceptive_use="Never Used"),
    ])
    by_id = {row["record_id"]: row for row in rows}
    # Unknown is a placeholder on a real object row, not a no-record.
    unknown = by_id["oca1"]
    assert unknown["semantic_group"] == "pregnancy"
    assert unknown["prediction_eligible"] is True
    assert unknown["metadata_only"] is False
    assert unknown["components"]["menopause_status"] == {
        "R": "placeholder", "V": None, "placeholder_token": "Unknown",
    }
    # Not Reported and the literal string "None" are placeholders; JSON null
    # is missing.
    second = by_id["oca2"]["components"]
    assert second["menopause_status"]["R"] == "placeholder"
    assert second["menopause_status"]["placeholder_token"] == "Not Reported"
    assert second["hysterectomy_margins_involved"] == {
        "R": "placeholder", "V": None, "placeholder_token": "None",
    }
    assert second["eye_color"] == {"R": "missing", "V": None}
    # Blank is missing; "Never Used" is an observed legal category.
    third = by_id["oca3"]["components"]
    assert third["menopause_status"] == {"R": "missing", "V": None}
    assert third["hormonal_contraceptive_use"] == {"R": "observed", "V": "Never Used"}


def test_array_components_keep_sets_and_report_none_placeholder_items():
    rows = _rows([
        _oca("oca1", risk_factors=["Hypertension", "None"],
             comorbidities=["Unknown"]),
        _oca("oca2", risk_factors=["GERD", "Hypertension", "GERD"]),
    ])
    by_id = {row["record_id"]: row for row in rows}
    first = by_id["oca1"]["components"]
    # Literal "None" is a placeholder item, not a member of the observed set.
    assert first["risk_factors"] == {
        "R": "observed", "V": "Hypertension", "set_valued": True,
        "placeholder_parts": ["None"],
    }
    # A placeholder-only array stays a placeholder, never a value.
    assert first["comorbidities"] == {
        "R": "placeholder", "V": None, "set_valued": True,
        "placeholder_token": "Unknown",
    }
    # Legal set representation is sorted/de-duplicated; source keeps the array.
    assert by_id["oca2"]["components"]["risk_factors"] == {
        "R": "observed", "V": "GERD | Hypertension", "set_valued": True,
    }
    assert by_id["oca2"]["source"]["risk_factors"] == ["GERD", "Hypertension", "GERD"]


def test_literal_none_array_is_placeholder_like_chol_risk_factors():
    # CHOL-like record: risk_factors is the literal string "None" inside a
    # one-element array.  Shared F makes it a placeholder token, not a real
    # value and not missing; the raw source array is preserved.
    rows = _rows([
        _oca("oca-chol", timepoint_category="Prior to Diagnosis",
             risk_factors=["None"]),
    ])
    assert len(rows) == 1
    row = rows[0]
    assert row["semantic_group"] == "risk"
    assert row["prediction_eligible"] is True
    assert row["metadata_only"] is False
    assert row["components"]["risk_factors"] == {
        "R": "placeholder", "V": None, "set_valued": True,
        "placeholder_token": "None",
    }
    assert row["source"]["risk_factors"] == ["None"]
    # Not observed/real, and not interpreted as "No".
    assert row["components"]["risk_factors"]["R"] != "observed"
    assert row["components"]["risk_factors"]["V"] is None


def test_mixed_record_routes_by_majority_and_keeps_every_attribute():
    rows = _rows([
        _oca("oca1", timepoint_category="Prior to Diagnosis",
             risk_factors=["Behcet's Disease"], risk_factor_treatment="Yes",
             immunosuppressive_treatment_type="Prednisone"),
    ])
    row = rows[0]
    # Two risk attributes vs one other attribute: risk is the primary group,
    # but the other attribute is not dropped from the same source row.
    assert row["semantic_group"] == "risk"
    assert row["semantic_groups"] == ["other", "risk"]
    assert row["components"]["risk_factors"]["R"] == "observed"
    assert row["components"]["risk_factor_treatment"]["R"] == "observed"
    assert row["components"]["immunosuppressive_treatment_type"] == {
        "R": "observed", "V": "Prednisone",
    }


def test_metadata_only_row_is_source_context_not_a_prediction_object():
    rows = _rows([
        {
            "submitter_id": "meta1",
            "other_clinical_attribute_id": "id-meta1",
            "timepoint_category": "Initial Diagnosis",
            "state": "released",
            "created_datetime": "2025-01-01T00:00:00",
            "updated_datetime": "2025-01-02T00:00:00",
        },
        _oca("real1", bmi=25.0),
    ])
    assert len(rows) == 2
    by_id = {row["record_id"]: row for row in rows}
    meta = by_id["meta1"]
    assert meta["metadata_only"] is True
    assert meta["prediction_eligible"] is False
    assert meta["semantic_group"] is None
    assert meta["semantic_groups"] == []
    assert meta["object_key"] is None
    assert meta["components"] == {}
    assert meta["selected"] == 1
    assert meta["selection_rule"] == "metadata_source_row"
    # The source/audit record is preserved.
    assert meta["source"]["state"] == "released"
    assert meta["source"]["other_clinical_attribute_id"] == "id-meta1"
    assert meta["context"]["state"] == "released"
    real = by_id["real1"]
    assert real["metadata_only"] is False
    assert real["prediction_eligible"] is True


def test_d_gate_drops_unlocated_oca_records():
    rows = _rows([
        _oca("unlocated", timepoint_category="Not Reported", bmi=20.0),
        _oca("baseline", timepoint_category="Initial Diagnosis", bmi=22.0),
    ])
    assert [row["record_id"] for row in rows] == ["baseline"]


def test_inventory_group_row_uses_prediction_eligible_object_rows():
    cases = {
        "P1": _case([_oca("oca-p1", bmi=24.0, weight=70)], "P1"),
        "P2": _case([
            _oca("oca-p2", timepoint_category="Prior to Diagnosis",
                 risk_factors=["Hypertension"]),
        ], "P2"),
        "P3": _case([{
            "submitter_id": "oca-p3-meta",
            "timepoint_category": "Initial Diagnosis",
            "state": "released",
        }], "P3"),
    }
    rows = inventory_group_rows(cases, ["P1", "P2", "P3"], "TCGA-TEST")
    assert len(rows) == 1
    row = rows[0]
    assert row["field_path"] == GROUP
    assert row["classification_entity"] == "group"
    assert row["classification_field"] == GROUP
    assert row["category"] == "D"
    assert row["role"] == "field"
    assert row["group_registration"] is True
    assert row["field_kind"] == "group"
    assert row["timed_family"] == "follow_ups_other_clinical_attributes"
    assert row["support_basis"] == "object_rows"
    assert row["split_patients"] == 3
    # Metadata-only records do not make P3 an observed patient.
    assert row["observed_patients"] == 2
    assert row["missing_patients"] == 1
    assert row["support_n"] == 2
    assert row["support_flag"] == "low"
    assert row["v_available"] is True
    assert row["r_available"] is True
    assert row["in_formal_dp_pool"] is True
    assert row["in_research_pool"] is True
    assert row["current_use"] == "formal_model+research_graph"
    assert row["r_variable"] is True
    assert row["v_variable"] is True
    assert "vitals|Initial Diagnosis" in row["example_values"]
    assert "risk|Prior to Diagnosis" in row["example_values"]
    assert "metadata-only source rows=1" in row["note"]
