from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from field_graph.inventory import (  # noqa: E402
    _alias_rows,
    _availability,
    _landmark_raw_values,
    _pool_fingerprint,
    _r_temporal_status,
    _v_temporal_status,
    alias_groups,
    classify_field_path,
    classify_raw_values,
    container_paths,
    is_time_anchor_path,
    pool_decision,
)


def _classification() -> dict[str, dict[str, str]]:
    def row(entity: str, field: str, category: str, subcategory: str = "") -> dict[str, str]:
        return {"entity": entity, "field": field, "category": category, "subcategory": subcategory}

    return {
        "case.primary_site": row("case", "primary_site", "D", "组织病理"),
        "case.submitter_id": row("case", "submitter_id", "M", "标识符"),
        "case.state": row("case", "state", "M", "系统元数据"),
        "diagnosis.age_at_diagnosis": row("diagnosis", "age_at_diagnosis", "D", "人口学"),
        "diagnosis.year_of_diagnosis": row("diagnosis", "year_of_diagnosis", "M", "时间锚与流程"),
        "diagnosis.days_to_diagnosis": row("diagnosis", "days_to_diagnosis", "M", "时间锚与流程"),
        "demographic.sex_at_birth": row("demographic", "sex_at_birth", "D", "人口学"),
        "demographic.age_at_index": row("demographic", "age_at_index", "D", "人口学"),
        "demographic.days_to_birth": row("demographic", "days_to_birth", "D", "人口学"),
        "treatment.id": row("treatment", "id", "M", "标识符"),
        "treatment.drug_category": row("treatment", "drug_category", "P", ""),
    }


def test_container_paths_detects_nested_containers() -> None:
    paths = [
        "diagnoses[].treatments",
        "diagnoses[].treatments[].drug_category",
        "follow_ups[].molecular_tests",
        "follow_ups[].molecular_tests[].gene_symbol",
        "primary_site",
    ]
    assert container_paths(paths) == {
        "diagnoses[].treatments",
        "follow_ups[].molecular_tests",
    }


def test_time_anchor_rule_keeps_days_to_birth_as_value() -> None:
    assert is_time_anchor_path("demographic.days_to_birth") is False
    assert is_time_anchor_path("diagnoses[].days_to_diagnosis") is True
    assert is_time_anchor_path("diagnoses[].treatments[].days_to_treatment_start") is True
    assert is_time_anchor_path("diagnoses[].year_of_diagnosis") is False
    assert is_time_anchor_path("case.index_date") is True


def test_classify_path_roles_and_alias() -> None:
    classification = _classification()
    paths = [
        "primary_site",
        "diagnoses[].treatments",
        "diagnoses[].treatments[].treatment_id",
        "diagnoses[].age_at_diagnosis",
        "case.state",
    ]
    aliases = {"diagnoses[].age_at_diagnosis": "demographic.age_at_index"}

    primary = classify_field_path("primary_site", paths, classification)
    assert primary["role"] == "field"
    assert primary["category"] == "D"
    assert primary["classification_key"] == "case.primary_site"

    container = classify_field_path("diagnoses[].treatments", paths, classification)
    assert container["role"] == "container"

    record_id = classify_field_path("diagnoses[].treatments[].treatment_id", paths, classification)
    assert record_id["role"] == "alignment"
    assert record_id["category"] == "M"
    assert record_id["classification_key"] == "treatment.id"

    alias = classify_field_path("diagnoses[].age_at_diagnosis", paths, classification, aliases)
    assert alias["category"] == "D"
    assert alias["alias_of"] == "demographic.age_at_index"

    state = classify_field_path("case.state", paths, classification)
    assert state["role"] == "audit_metadata"


def test_pool_decision_formal_research_and_exclusion() -> None:
    formal = pool_decision(category="D", observed=10, missing=0, unique_count=3)
    assert formal["in_formal_dp_pool"] is True
    assert formal["in_research_pool"] is True
    assert formal["current_use"] == ["formal_model", "research_graph"]

    management = pool_decision(category="M", observed=10, missing=0, unique_count=3)
    assert management["in_formal_dp_pool"] is False
    assert management["in_research_pool"] is True
    assert management["current_use"] == ["management_reference", "research_graph"]

    outcome = pool_decision(category="O", observed=10, missing=0, unique_count=3)
    assert outcome["in_formal_dp_pool"] is False
    assert outcome["in_research_pool"] is False
    assert outcome["current_use"] == ["outcome_excluded"]

    alias = pool_decision(category="D", observed=10, missing=0, unique_count=3,
                          alias_of="demographic.age_at_index")
    assert alias["in_formal_dp_pool"] is True
    assert alias["in_research_pool"] is True
    assert alias["current_use"] == ["formal_model", "research_graph"]
    assert alias["formal_admission_basis"] == "V"

    missingness_only = pool_decision(category="D", observed=5, missing=5, unique_count=1)
    assert missingness_only["in_formal_dp_pool"] is True
    assert missingness_only["in_research_pool"] is True
    assert missingness_only["current_use"] == ["formal_model", "research_graph"]
    assert missingness_only["formal_admission_basis"] == "R"

    constant = pool_decision(category="D", observed=10, missing=0, unique_count=1)
    assert constant["in_formal_dp_pool"] is False
    assert constant["in_research_pool"] is False
    assert constant["current_use"] == ["not_estimable"]

    placeholder_only = pool_decision(category="D", observed=0, placeholder=5, missing=5, unique_count=0)
    assert placeholder_only["in_formal_dp_pool"] is True
    assert placeholder_only["in_research_pool"] is True
    assert placeholder_only["formal_admission_basis"] == "R"

    post_landmark = pool_decision(category="P", observed=0, missing=0, unique_count=0,
                                  temporal="post_landmark_only")
    assert post_landmark["in_research_pool"] is False
    assert post_landmark["current_use"] == ["excluded_post_landmark"]

    # SKCM clark_level pattern: V is only post-diagnosis, but R varies before
    # the landmark (one placeholder vs missing).  R keeps the field usable.
    r_only_post_v = pool_decision(category="D", observed=0, placeholder=1, missing=455,
                                  unique_count=0, temporal="post_landmark_only")
    assert r_only_post_v["in_formal_dp_pool"] is True
    assert r_only_post_v["in_research_pool"] is True
    assert r_only_post_v["formal_admission_basis"] == "R"
    assert r_only_post_v["v_variable"] is False
    assert r_only_post_v["r_variable"] is True

    anchor = pool_decision(category="P", observed=10, missing=0, unique_count=3, time_anchor=True)
    assert anchor["in_research_pool"] is False
    assert anchor["current_use"] == ["time_anchor_only"]

    alignment = pool_decision(category="M", role="alignment", observed=10, unique_count=10)
    assert alignment["current_use"] == ["alignment_only"]

    audit = pool_decision(category="M", role="audit_metadata", observed=10, unique_count=1)
    assert audit["current_use"] == ["audit_only"]

    container = pool_decision(category=None, role="container")
    assert container["current_use"] == ["container_only"]


def test_alias_rows_do_not_fabricate_missing_gender() -> None:
    rules = {
        "R5_alias": {
            "groups": [
                {
                    "canonical": "demographic.age_at_index",
                    "aliases": ["diagnoses[].age_at_diagnosis"],
                    "note": "age",
                },
                {
                    "canonical": "sex_at_birth",
                    "aliases": ["gender"],
                    "note": "gender",
                },
            ]
        }
    }
    groups = alias_groups(rules)
    paths = [
        "demographic.age_at_index",
        "diagnoses[].age_at_diagnosis",
        "demographic.sex_at_birth",
    ]
    rows, alias_of = _alias_rows("TCGA-TEST", paths, groups, _classification())
    age = next(row for row in rows if row["alias"] == "diagnoses[].age_at_diagnosis")
    gender = next(row for row in rows if row["alias"] == "gender")
    assert age["alias_local"] is True
    assert gender["alias_local"] is False
    assert gender["canonical_local"] is True
    assert alias_of["diagnoses[].age_at_diagnosis"] == "demographic.age_at_index"
    assert "gender" not in alias_of


def test_placeholder_inside_list_is_not_a_real_value() -> None:
    only_placeholder = classify_raw_values([["Unknown"]])
    assert only_placeholder["state"] == "placeholder"
    assert only_placeholder["valid_values"] == []
    assert only_placeholder["sentinel_count"] == 1

    mixed = classify_raw_values([["Liver", "Unknown"]])
    assert mixed["state"] == "observed"
    assert mixed["valid_values"] == ["Liver"]
    assert mixed["sentinel_count"] == 1
    assert mixed["mixed_real_placeholder"] is True
    assert "Liver" in mixed["composition_example"]


def test_r_and_v_temporal_status_are_separate() -> None:
    assert _v_temporal_status("diagnoses", observed=0, masked=455) == "post_landmark_only"
    assert _r_temporal_status(observed=0, placeholder=1, missing=455) == "variable_pre_landmark"
    assert _r_temporal_status(observed=0, placeholder=0, missing=456) == "constant_pre_landmark"
    assert _v_temporal_status("diagnoses", observed=10, masked=0) == "pre_landmark"
    assert _v_temporal_status("diagnoses", observed=10, masked=5) == "pre_landmark_partial"


def test_landmark_qualified_slots_define_r_state() -> None:
    diagnosis = {"diagnosis_id": "d1", "days_to_diagnosis": 0,
                 "molecular_analysis_method": "Not Reported"}
    case = {"diagnoses": [diagnosis]}
    field = "diagnoses[].molecular_analysis_method"

    failing_slot = {
        "last_time": 0.0,
        "slots": {"diagnoses": [{"record_status": "point", "record_hi": 100.0, "obj": diagnosis}]},
    }
    assert _landmark_raw_values(case, field, failing_slot, 0.0) == []
    assert classify_raw_values(_landmark_raw_values(case, field, failing_slot, 0.0))["state"] == "missing"

    passing_slot = {
        "last_time": 0.0,
        "slots": {"diagnoses": [{"record_status": "point", "record_hi": 0.0, "obj": diagnosis}]},
    }
    qualified = _landmark_raw_values(case, field, passing_slot, 0.0)
    assert qualified == ["Not Reported"]
    assert classify_raw_values(qualified)["state"] == "placeholder"


def test_pool_fingerprint_records_order() -> None:
    rows = [
        {"dataset": "D1", "field_path": "b", "in_formal_dp_pool": True},
        {"dataset": "D1", "field_path": "a", "in_formal_dp_pool": False},
        {"dataset": "D1", "field_path": "c", "in_formal_dp_pool": True},
    ]
    fingerprint = _pool_fingerprint(rows, lambda row: row["in_formal_dp_pool"])
    assert fingerprint["n"] == 2
    assert fingerprint["fields"] == ["D1\tb", "D1\tc"]
    expected = __import__("hashlib").sha256("D1\tb\nD1\tc\n".encode("utf-8")).hexdigest()
    assert fingerprint["order_sha256"] == expected


def _diag_slot(obj, record_hi=0.0):
    return {"record_status": "point", "record_hi": record_hi, "obj": obj}


def _landmark(diagnoses, slots, last_time=0.0):
    return {"last_time": last_time, "slots": {"diagnoses": slots}}


def test_nearest_diagnosis_uses_raw_days_not_record_hi():
    # DK-AA74 shape: both slots normalize to record_hi=0, but raw days are -8 / 0.
    prior = {"submitter_id": "d_prior", "days_to_diagnosis": -8,
             "diagnosis_is_primary_disease": False,
             "classification_of_tumor": "Prior primary",
             "ajcc_pathologic_stage": "Stage 0is"}
    current = {"submitter_id": "d0", "days_to_diagnosis": 0,
               "diagnosis_is_primary_disease": True,
               "classification_of_tumor": "primary",
               "ajcc_pathologic_stage": "Stage III"}
    case = {"diagnoses": [prior, current]}
    lm = _landmark(case["diagnoses"], [_diag_slot(prior), _diag_slot(current)], 0.0)
    assert _landmark_raw_values(case, "diagnoses[].ajcc_pathologic_stage", lm, 0.0) == ["Stage III"]


def test_nearest_diagnosis_t365_uses_later_record():
    day0 = {"submitter_id": "d0", "days_to_diagnosis": 0,
            "diagnosis_is_primary_disease": True,
            "classification_of_tumor": "primary", "ajcc_pathologic_stage": "Stage IV"}
    day59 = {"submitter_id": "d59", "days_to_diagnosis": 59,
             "diagnosis_is_primary_disease": False,
             "classification_of_tumor": "Synchronous primary",
             "ajcc_pathologic_stage": "Stage II"}
    case = {"diagnoses": [day0, day59]}
    lm = _landmark(case["diagnoses"], [_diag_slot(day0, 0.0), _diag_slot(day59, 59.0)], 365.0)
    assert _landmark_raw_values(case, "diagnoses[].ajcc_pathologic_stage", lm, 365.0) == ["Stage II"]


def test_same_day_prefers_research_primary_flag():
    primary = {"submitter_id": "d_primary", "days_to_diagnosis": 0,
               "diagnosis_is_primary_disease": True,
               "classification_of_tumor": "primary", "ajcc_pathologic_m": "MX"}
    sync = {"submitter_id": "d_sync", "days_to_diagnosis": 0,
            "diagnosis_is_primary_disease": False,
            "classification_of_tumor": "Synchronous primary", "ajcc_pathologic_m": "M0"}
    case = {"diagnoses": [primary, sync]}
    lm = _landmark(case["diagnoses"], [_diag_slot(primary), _diag_slot(sync)], 0.0)
    assert _landmark_raw_values(case, "diagnoses[].ajcc_pathologic_m", lm, 0.0) == ["MX"]


def test_same_day_meaningful_laterality_is_joined():
    left = {"submitter_id": "d_left", "days_to_diagnosis": -364,
            "diagnosis_is_primary_disease": False,
            "classification_of_tumor": "Prior primary", "laterality": "Left"}
    right = {"submitter_id": "d_right", "days_to_diagnosis": -364,
             "diagnosis_is_primary_disease": False,
             "classification_of_tumor": "Prior primary", "laterality": "Right"}
    case = {"diagnoses": [left, right]}
    lm = _landmark(case["diagnoses"], [_diag_slot(left), _diag_slot(right)], 0.0)
    assert _landmark_raw_values(case, "diagnoses[].laterality", lm, 0.0) == ["Left", "Right"]


def test_same_day_prefers_real_over_not_reported():
    placeholder = {"submitter_id": "d_ph", "days_to_diagnosis": 0,
                   "diagnosis_is_primary_disease": False,
                   "classification_of_tumor": "not reported", "prior_treatment": "No"}
    real = {"submitter_id": "d_real", "days_to_diagnosis": 0,
            "diagnosis_is_primary_disease": False,
            "classification_of_tumor": "recurrence", "prior_treatment": "Yes"}
    case = {"diagnoses": [placeholder, real]}
    lm = _landmark(case["diagnoses"], [_diag_slot(placeholder), _diag_slot(real)], 0.0)
    assert _landmark_raw_values(case, "diagnoses[].prior_treatment", lm, 0.0) == ["Yes"]


def test_same_day_tissue_origin_joins_both_meaningful_values():
    metastasis = {"submitter_id": "d_met", "days_to_diagnosis": 0,
                  "diagnosis_is_primary_disease": False,
                  "classification_of_tumor": "metastasis",
                  "tissue_or_organ_of_origin": "Lymph node, NOS"}
    primary = {"submitter_id": "d_primary", "days_to_diagnosis": 0,
               "diagnosis_is_primary_disease": False,
               "classification_of_tumor": "not reported",
               "tissue_or_organ_of_origin": "Skin, NOS"}
    case = {"diagnoses": [metastasis, primary]}
    lm = _landmark(case["diagnoses"], [_diag_slot(metastasis), _diag_slot(primary)], 0.0)
    assert _landmark_raw_values(case, "diagnoses[].tissue_or_organ_of_origin", lm, 0.0) == [
        "Lymph node, NOS", "Skin, NOS",
    ]


def test_nearest_placeholder_and_null_are_not_backtracked():
    from field_graph.inventory import classify_raw_values

    placeholder = {"submitter_id": "d_ph", "days_to_diagnosis": 0,
                   "diagnosis_is_primary_disease": True,
                   "classification_of_tumor": "not reported"}
    older_real = {"submitter_id": "d_old", "days_to_diagnosis": -2,
                  "diagnosis_is_primary_disease": False,
                  "classification_of_tumor": "primary"}
    case = {"diagnoses": [placeholder, older_real]}
    lm = _landmark(case["diagnoses"],
                   [_diag_slot(placeholder), _diag_slot(older_real)], 0.0)
    values = _landmark_raw_values(case, "diagnoses[].classification_of_tumor", lm, 0.0)
    assert values == ["not reported"]
    assert classify_raw_values(values)["state"] == "placeholder"

    null_value = {"submitter_id": "d_null", "days_to_diagnosis": 0,
                  "diagnosis_is_primary_disease": True, "icd_10_code": None}
    older_code = {"submitter_id": "d_code", "days_to_diagnosis": -2,
                  "diagnosis_is_primary_disease": False, "icd_10_code": "C44.7"}
    case2 = {"diagnoses": [null_value, older_code]}
    lm2 = _landmark(case2["diagnoses"],
                    [_diag_slot(null_value), _diag_slot(older_code)], 0.0)
    values2 = _landmark_raw_values(case2, "diagnoses[].icd_10_code", lm2, 0.0)
    assert values2 == [None]
    assert classify_raw_values(values2)["state"] == "missing"


def test_same_record_array_multi_select_is_preserved():
    selected = {"submitter_id": "d0", "days_to_diagnosis": 0,
                "diagnosis_is_primary_disease": True,
                "sites_of_involvement": ["Skin", "Lung"]}
    case = {"diagnoses": [selected]}
    lm = _landmark(case["diagnoses"], [_diag_slot(selected)], 0.0)
    assert _landmark_raw_values(case, "diagnoses[].sites_of_involvement", lm, 0.0) == [["Skin", "Lung"]]


def test_no_candidate_record_returns_missing():
    diagnosis = {"submitter_id": "d0", "days_to_diagnosis": 0,
                 "diagnosis_is_primary_disease": True, "morphology": "8070/3"}
    case = {"diagnoses": [diagnosis]}
    lm = _landmark(case["diagnoses"], [_diag_slot(diagnosis)], 0.0)
    assert _landmark_raw_values(case, "diagnoses[].laterality", lm, 0.0) == []


def test_pathology_selection_uses_parent_diagnosis_day():
    prior = {"submitter_id": "d_prior", "days_to_diagnosis": -8,
             "diagnosis_is_primary_disease": False,
             "pathology_details": [{"submitter_id": "p_prior", "margin_status": "Involved"}]}
    current = {"submitter_id": "d0", "days_to_diagnosis": 0,
               "diagnosis_is_primary_disease": True,
               "pathology_details": [{"submitter_id": "p_current", "margin_status": "Uninvolved"}]}
    case = {"diagnoses": [prior, current]}
    lm = {
        "last_time": 0.0,
        "slots": {
            "diagnoses": [_diag_slot(prior), _diag_slot(current)],
            "diagnoses_pathology_details": [
                {"record_status": "point", "record_hi": 0.0,
                 "obj": prior["pathology_details"][0]},
                {"record_status": "point", "record_hi": 0.0,
                 "obj": current["pathology_details"][0]},
            ],
        },
    }
    assert _landmark_raw_values(case, "diagnoses[].pathology_details[].margin_status",
                                lm, 0.0) == ["Uninvolved"]


def test_same_parent_same_day_pathology_keeps_earliest_detail():
    current = {"submitter_id": "d0", "days_to_diagnosis": 0,
               "diagnosis_is_primary_disease": True,
               "pathology_details": [
                   {"submitter_id": "p_detail2", "margin_status": "Involved"},
                   {"submitter_id": "p_detail3", "margin_status": "Uninvolved"},
               ]}
    case = {"diagnoses": [current]}
    lm = {
        "last_time": 0.0,
        "slots": {
            "diagnoses": [_diag_slot(current)],
            "diagnoses_pathology_details": [
                {"record_status": "point", "record_hi": 0.0, "obj": current["pathology_details"][0]},
                {"record_status": "point", "record_hi": 0.0, "obj": current["pathology_details"][1]},
            ],
        },
    }
    assert _landmark_raw_values(case, "diagnoses[].pathology_details[].margin_status", lm, 0.0) == [
        "Involved",
    ]


def test_follow_up_selection_uses_days_to_follow_up():
    early = {"submitter_id": "fu_early", "days_to_follow_up": 80,
             "ecog_performance_status": "0"}
    late = {"submitter_id": "fu_late", "days_to_follow_up": 200,
            "ecog_performance_status": "3"}
    case = {"follow_ups": [early, late]}
    lm = {
        "last_time": 200.0,
        "slots": {"follow_ups": [
            {"record_status": "point", "record_hi": 80.0, "obj": early},
            {"record_status": "point", "record_hi": 200.0, "obj": late},
        ]},
    }
    assert _landmark_raw_values(case, "follow_ups[].ecog_performance_status", lm, 200.0) == ["3"]


def test_off_no_mask_keeps_legacy_primary_selection():
    prior = {"submitter_id": "d_prior", "days_to_diagnosis": -8,
             "diagnosis_is_primary_disease": False,
             "classification_of_tumor": "Prior primary",
             "ajcc_pathologic_stage": "Stage 0is"}
    current = {"submitter_id": "d0", "days_to_diagnosis": 0,
               "diagnosis_is_primary_disease": True,
               "classification_of_tumor": "primary",
               "ajcc_pathologic_stage": "Stage III"}
    case = {"diagnoses": [prior, current]}
    assert _landmark_raw_values(case, "diagnoses[].ajcc_pathologic_stage", None, 0.0) == ["Stage 0is"]
    assert _landmark_raw_values(case, "diagnoses[].ajcc_pathologic_stage",
                                {"no_mask": True}, 0.0) == ["Stage 0is"]
    lm = _landmark(case["diagnoses"], [_diag_slot(prior), _diag_slot(current)], 0.0)
    assert _landmark_raw_values(case, "diagnoses[].ajcc_pathologic_stage", lm, 0.0) == ["Stage III"]


def test_treatment_m1_same_plan_split_rows_are_merged():
    diag = {"submitter_id": "d0", "days_to_diagnosis": 0,
            "diagnosis_is_primary_disease": True,
            "treatments": [
                {"submitter_id": "treatment4", "days_to_treatment_start": -77,
                 "number_of_cycles": 4, "treatment_type": "Pharmaceutical Therapy, NOS",
                 "therapeutic_agents": "Etoposide"},
                {"submitter_id": "treatment5", "days_to_treatment_start": -77,
                 "number_of_cycles": 4, "treatment_type": "Pharmaceutical Therapy, NOS",
                 "therapeutic_agents": "Cisplatin"},
            ]}
    case = {"diagnoses": [diag]}
    lm = {
        "last_time": 0.0,
        "slots": {
            "diagnoses": [_diag_slot(diag)],
            "diagnoses_treatments": [
                {"record_status": "point", "record_hi": 0.0, "obj": diag["treatments"][0]},
                {"record_status": "point", "record_hi": 0.0, "obj": diag["treatments"][1]},
            ],
        },
    }
    assert _landmark_raw_values(case, "diagnoses[].treatments[].therapeutic_agents", lm, 0.0) == [
        "Etoposide", "Cisplatin",
    ]


def test_treatment_multi_modality_same_day_keeps_earliest():
    diag = {"submitter_id": "d0", "days_to_diagnosis": 0,
            "diagnosis_is_primary_disease": True,
            "treatments": [
                {"submitter_id": "treatment4", "days_to_treatment_start": -2533,
                 "treatment_type": "Pharmaceutical Therapy, NOS",
                 "therapeutic_agents": "BCG Solution"},
                {"submitter_id": "treatment6", "days_to_treatment_start": -2533,
                 "treatment_type": "Surgery, NOS"},
            ]}
    case = {"diagnoses": [diag]}
    lm = {
        "last_time": 0.0,
        "slots": {
            "diagnoses": [_diag_slot(diag)],
            "diagnoses_treatments": [
                {"record_status": "point", "record_hi": 0.0, "obj": diag["treatments"][0]},
                {"record_status": "point", "record_hi": 0.0, "obj": diag["treatments"][1]},
            ],
        },
    }
    assert _landmark_raw_values(case, "diagnoses[].treatments[].treatment_type", lm, 0.0) == [
        "Pharmaceutical Therapy, NOS",
    ]
    assert _landmark_raw_values(case, "diagnoses[].treatments[].therapeutic_agents", lm, 0.0) == [
        "BCG Solution",
    ]


def test_same_day_fallback_keeps_earliest_record_when_no_real_class():
    first = {"submitter_id": "TCGA-XX_diagnosis", "days_to_diagnosis": 0,
             "diagnosis_is_primary_disease": False,
             "classification_of_tumor": "not reported", "prior_treatment": "No"}
    later = {"submitter_id": "TCGA-XX_diagnosis3", "days_to_diagnosis": 0,
             "diagnosis_is_primary_disease": False,
             "classification_of_tumor": "not reported", "prior_treatment": "Yes"}
    case = {"diagnoses": [first, later]}
    lm = _landmark(case["diagnoses"], [_diag_slot(first), _diag_slot(later)], 0.0)
    assert _landmark_raw_values(case, "diagnoses[].prior_treatment", lm, 0.0) == ["No"]


def test_explicit_prior_no_day_is_baseline_zero():
    prior = {"submitter_id": "d_prior", "days_to_diagnosis": None,
             "diagnosis_is_primary_disease": False,
             "classification_of_tumor": "Prior primary",
             "prior_treatment": "Yes", "morphology": "8070/3"}
    case = {"diagnoses": [prior]}
    lm = _landmark(case["diagnoses"], [_diag_slot(prior)], 0.0)
    assert _landmark_raw_values(case, "diagnoses[].morphology", lm, 0.0) == ["8070/3"]

    tx = {"submitter_id": "tx_prior", "timepoint_category": "Prior to Procurement",
          "treatment_type": "Pharmaceutical Therapy, NOS",
          "treatment_or_therapy": "yes"}
    case2 = {"diagnoses": [dict(prior, treatments=[tx])]}
    lm2 = {
        "last_time": 0.0,
        "slots": {
            "diagnoses": [_diag_slot(case2["diagnoses"][0])],
            "diagnoses_treatments": [
                {"record_status": "point", "record_hi": 0.0, "obj": tx},
            ],
        },
    }
    assert _landmark_raw_values(case2, "diagnoses[].treatments[].treatment_type", lm2, 0.0) == [
        "Pharmaceutical Therapy, NOS",
    ]

    pd = {"submitter_id": "path_prior", "margin_status": "Involved"}
    case3 = {"diagnoses": [dict(prior, pathology_details=[pd])]}
    lm3 = {
        "last_time": 0.0,
        "slots": {
            "diagnoses": [_diag_slot(case3["diagnoses"][0])],
            "diagnoses_pathology_details": [
                {"record_status": "point", "record_hi": 0.0, "obj": pd},
            ],
        },
    }
    assert _landmark_raw_values(case3, "diagnoses[].pathology_details[].margin_status", lm3, 0.0) == [
        "Involved",
    ]


def _availability_counts(cases, path):
    return _availability(cases, sorted(cases), [path], "TCGA-TEST")[path]


def _case(pid, **diagnosis):
    diagnosis.setdefault("submitter_id", f"{pid}_diagnosis")
    diagnosis.setdefault("days_to_diagnosis", 0)
    diagnosis.setdefault("diagnosis_is_primary_disease", True)
    diagnosis.setdefault("classification_of_tumor", "primary")
    return {"submitter_id": pid, "diagnoses": [diagnosis]}


def test_availability_pure_stage_placeholders_have_no_legal_v():
    cases = {
        "p1": _case("p1", ajcc_pathologic_stage="Stage X"),
        "p2": _case("p2", ajcc_pathologic_stage="X"),
    }
    counts = _availability_counts(cases, "diagnoses[].ajcc_pathologic_stage")
    assert counts["observed"] == 0
    assert counts["placeholder"] == 2
    assert counts["missing"] == 0
    assert counts["masked"] == 0
    assert counts["unique_count"] == 0
    assert counts["example_values"] == ""
    assert counts["shared_r_state_frequency"] == {"placeholder": 2}
    decision = pool_decision(
        category="D", role="field", temporal=counts["temporal"],
        observed=counts["observed"], placeholder=counts["placeholder"],
        missing=counts["missing"], unique_count=counts["unique_count"],
        r_state_frequency=counts["shared_r_state_frequency"],
    )
    assert decision["in_formal_dp_pool"] is False
    assert decision["in_research_pool"] is False
    assert decision["current_use"] == ["not_estimable"]


def test_availability_mixed_real_placeholder_keeps_legal_v():
    cases = {"p1": _case("p1", ajcc_pathologic_m="M0 | MX")}
    counts = _availability_counts(cases, "diagnoses[].ajcc_pathologic_m")
    assert counts["observed"] == 1
    assert counts["placeholder"] == 0
    assert counts["unique_count"] == 1
    assert counts["example_values"] == "M0"
    assert counts["shared_r_state_frequency"] == {"observed": 1}


def test_availability_unordered_tx_is_a_real_value():
    cases = {"p1": {"submitter_id": "p1", "demographic": {"race": "TX"}}}
    counts = _availability_counts(cases, "demographic.race")
    assert counts["observed"] == 1
    assert counts["placeholder"] == 0
    assert counts["unique_count"] == 1
    assert counts["example_values"] == "TX"


def test_availability_no_and_numeric_zero_are_legal_v():
    no_case = {"p1": _case("p1", prior_treatment="No")}
    no_counts = _availability_counts(no_case, "diagnoses[].prior_treatment")
    assert no_counts["observed"] == 1
    assert no_counts["unique_count"] == 1
    assert no_counts["example_values"] == "No"
    zero_case = {"p1": _case("p1", age_at_diagnosis=0)}
    zero_counts = _availability_counts(zero_case, "diagnoses[].age_at_diagnosis")
    assert zero_counts["observed"] == 1
    assert zero_counts["unique_count"] == 1
    assert zero_counts["example_values"] == "0.0"


def test_availability_array_order_and_duplicates_use_collapsed_value():
    def case(pid, values):
        return {"submitter_id": pid, "diagnoses": [{
            "submitter_id": f"{pid}_diagnosis", "days_to_diagnosis": 0,
            "diagnosis_is_primary_disease": True,
            "classification_of_tumor": "primary",
            "sites_of_involvement": values,
        }]}

    cases = {
        "p1": case("p1", ["Liver", "Lung"]),
        "p2": case("p2", ["Lung", "Liver"]),
        "p3": case("p3", ["Liver", "Liver", "Lung"]),
    }
    counts = _availability_counts(cases, "diagnoses[].sites_of_involvement")
    assert counts["observed"] == 3
    assert counts["unique_count"] == 1
    assert counts["example_values"] == "Liver|Lung"


def test_availability_future_only_is_missing_but_raw_observed():
    case = {"submitter_id": "p1", "diagnoses": [{
        "submitter_id": "p1_diagnosis", "days_to_diagnosis": 59,
        "diagnosis_is_primary_disease": True,
        "classification_of_tumor": "primary",
        "ajcc_pathologic_stage": "Stage II",
    }]}
    counts = _availability_counts({"p1": case}, "diagnoses[].ajcc_pathologic_stage")
    assert counts["missing"] == 1
    assert counts["observed"] == 0
    assert counts["r_state_frequency"] == {"missing": 1}
    assert counts["shared_r_state_frequency"] == {"missing": 1}
    assert counts["raw_observed"] == 1
