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
    diagnosis = {"diagnosis_id": "d1", "molecular_analysis_method": "Not Reported"}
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
