from field_graph.family_group import (
    PEDIGREE_GROUP,
    SPECS,
    SUMMARY_GROUP,
    build_patient_family_groups,
    inventory_group_rows,
)


def _case(records):
    return {"family_histories": records}


def _by_id(rows):
    return {row["record_id"]: row for row in rows}


def test_specs_component_types_and_no_time_anchor():
    assert set(SPECS) == {PEDIGREE_GROUP, SUMMARY_GROUP}
    pedigree = SPECS[PEDIGREE_GROUP]
    assert pedigree["category"] == "D" and pedigree["role"] == "field"
    assert pedigree["time_anchor"] is None
    assert pedigree["component_types"]["relationship_type"] == "categorical"
    assert pedigree["component_types"]["relationship_primary_diagnosis"] == "categorical"
    assert pedigree["component_types"]["relationship_age_at_diagnosis"] == "numeric"
    assert "relatives_with_cancer_history_count" not in pedigree["components"]
    summary = SPECS[SUMMARY_GROUP]
    assert summary["time_anchor"] is None
    assert summary["component_types"]["relatives_with_cancer_history_count"] == "numeric"
    assert "relationship_type" not in summary["components"]


def test_pedigree_valid_child_mother_pairing_and_no_cross_record_fill():
    case = _case([
        {
            "submitter_id": "p_fh1", "family_history_id": "fh1",
            "relationship_type": "Child", "relationship_primary_diagnosis": "Breast Cancer",
            "relationship_age_at_diagnosis": 45, "relative_with_cancer_history": "yes",
            "created_datetime": "2024-01-01T00:00:00", "updated_datetime": "2024-01-02T00:00:00",
            "state": "released",
        },
        {
            "submitter_id": "p_fh2", "family_history_id": "fh2",
            "relationship_type": "Mother", "relationship_primary_diagnosis": "Lung Cancer",
            "relative_with_cancer_history": "yes",
        },
    ])
    rows = build_patient_family_groups(case, None, "p1", "TCGA-TEST")
    assert len(rows) == 2
    by_id = _by_id(rows)
    child = by_id["p_fh1"]
    mother = by_id["p_fh2"]
    assert child["group"] == PEDIGREE_GROUP and child["branch"] == "pedigree"
    assert mother["group"] == PEDIGREE_GROUP and mother["branch"] == "pedigree"
    assert child["components"]["relationship_type"] == {"R": "observed", "V": "Child"}
    assert child["components"]["relationship_primary_diagnosis"] == {
        "R": "observed", "V": "Breast Cancer"}
    assert child["components"]["relationship_age_at_diagnosis"] == {"R": "observed", "V": 45.0}
    assert child["components"]["relative_with_cancer_history"] == {"R": "observed", "V": "yes"}
    assert child["selected"] == 1
    # The second record has no age: it stays missing and is not filled from
    # the first record even though both belong to the same pedigree group.
    assert mother["components"]["relationship_age_at_diagnosis"] == {"R": "missing", "V": None}
    # ID / audit / time attributes are never prediction components.
    for row in rows:
        assert not ({"submitter_id", "family_history_id", "created_datetime",
                     "updated_datetime", "state"} & set(row["components"]))
        assert row["source"]["relationship_type"] == row["components"]["relationship_type"]["V"]


def test_summary_generic_cancer_is_a_legal_observed_category():
    case = _case([{
        "submitter_id": "p_fh1", "family_history_id": "fh1",
        "relationship_primary_diagnosis": "Cancer",
        "relative_with_cancer_history": "yes",
    }])
    row = build_patient_family_groups(case, {}, "p1", "TCGA-TEST")[0]
    assert row["group"] == SUMMARY_GROUP and row["branch"] == "summary"
    assert row["object_key"] == "Cancer"
    assert row["components"]["relationship_primary_diagnosis"] == {
        "R": "observed", "V": "Cancer"}


def test_status_no_yes_observed_unknown_placeholder_null_blank_missing():
    case = _case([
        {"submitter_id": "p_no", "relationship_primary_diagnosis": "Cancer",
         "relative_with_cancer_history": "no"},
        {"submitter_id": "p_yes", "relationship_primary_diagnosis": "Cancer",
         "relative_with_cancer_history": "yes"},
        {"submitter_id": "p_unknown", "relationship_primary_diagnosis": "Cancer",
         "relative_with_cancer_history": "Unknown"},
        {"submitter_id": "p_not_reported", "relationship_primary_diagnosis": "Cancer",
         "relative_with_cancer_history": "Not Reported"},
        {"submitter_id": "p_null", "relationship_primary_diagnosis": "Cancer",
         "relative_with_cancer_history": None},
        {"submitter_id": "p_blank", "relationship_primary_diagnosis": "Cancer",
         "relative_with_cancer_history": ""},
    ])
    rows = _by_id(build_patient_family_groups(case, None, "p1", "TCGA-TEST"))
    assert rows["p_no"]["components"]["relative_with_cancer_history"] == {
        "R": "observed", "V": "no"}
    assert rows["p_yes"]["components"]["relative_with_cancer_history"] == {
        "R": "observed", "V": "yes"}
    for rid in ("p_unknown", "p_not_reported"):
        assert rows[rid]["components"]["relative_with_cancer_history"]["R"] == "placeholder"
        assert rows[rid]["components"]["relative_with_cancer_history"]["V"] is None
    for rid in ("p_null", "p_blank"):
        assert rows[rid]["components"]["relative_with_cancer_history"] == {
            "R": "missing", "V": None}


def test_literal_none_is_shared_placeholder_not_missing():
    # Regression for the shared missingness vocabulary: JSON null / blank /
    # absent are missing, while the literal string "None" is a sentinel and
    # therefore placeholder (same as Unknown / Not Reported).  The raw value
    # stays in source for description.
    case = _case([
        {"submitter_id": "p_literal_none", "relationship_primary_diagnosis": "Cancer",
         "relative_with_cancer_history": "None"},
        {"submitter_id": "p_null", "relationship_primary_diagnosis": "Cancer",
         "relative_with_cancer_history": None},
        {"submitter_id": "p_blank", "relationship_primary_diagnosis": "Cancer",
         "relative_with_cancer_history": ""},
        {"submitter_id": "p_absent", "relationship_primary_diagnosis": "Cancer"},
    ])
    rows = _by_id(build_patient_family_groups(case, None, "p1", "TCGA-TEST"))
    assert rows["p_literal_none"]["components"]["relative_with_cancer_history"] == {
        "R": "placeholder", "V": None, "placeholder_token": "None"}
    assert rows["p_literal_none"]["source"]["relative_with_cancer_history"] == "None"
    for rid in ("p_null", "p_blank", "p_absent"):
        assert rows[rid]["components"]["relative_with_cancer_history"] == {
            "R": "missing", "V": None}


def test_missing_cancer_is_not_guessed_and_cancer_not_replaced():
    case = _case([
        {"submitter_id": "p_missing", "relative_with_cancer_history": "yes"},
        {"submitter_id": "p_unknown", "relationship_primary_diagnosis": "Unknown",
         "relative_with_cancer_history": "yes"},
        {"submitter_id": "p_literal_none", "relationship_primary_diagnosis": "None",
         "relative_with_cancer_history": "yes"},
        {"submitter_id": "p_generic", "relationship_primary_diagnosis": "Cancer",
         "relative_with_cancer_history": "no"},
    ])
    rows = _by_id(build_patient_family_groups(case, None, "p1", "TCGA-TEST"))
    missing = rows["p_missing"]
    assert missing["group"] == SUMMARY_GROUP
    assert missing["components"]["relationship_primary_diagnosis"] == {"R": "missing", "V": None}
    assert missing["object_key"] == ""  # no invented "Cancer"
    for rid in ("p_unknown", "p_literal_none"):
        assert rows[rid]["components"]["relationship_primary_diagnosis"]["R"] == "placeholder"
        assert rows[rid]["object_key"] == ""
    generic = rows["p_generic"]
    assert generic["components"]["relationship_primary_diagnosis"]["V"] == "Cancer"
    assert generic["object_key"] == "Cancer"


def test_same_relationship_different_cancer_not_merged():
    case = _case([
        {"submitter_id": "p_fh1", "relationship_type": "Mother",
         "relationship_primary_diagnosis": "Breast Cancer", "relative_with_cancer_history": "yes"},
        {"submitter_id": "p_fh2", "relationship_type": "Mother",
         "relationship_primary_diagnosis": "Ovarian Cancer", "relative_with_cancer_history": "yes"},
    ])
    rows = build_patient_family_groups(case, None, "p1", "TCGA-TEST")
    assert len(rows) == 2
    assert {row["object_key"] for row in rows} == {"Mother|Breast Cancer", "Mother|Ovarian Cancer"}
    assert all(row["group"] == PEDIGREE_GROUP and row["selected"] == 1 for row in rows)


def test_valid_relationship_gate_and_placeholder_relationship_goes_summary():
    case = _case([
        {"submitter_id": "p_child", "relationship_type": "Child",
         "relationship_primary_diagnosis": "Brain Cancer", "relative_with_cancer_history": "yes"},
        {"submitter_id": "p_unknown_rel", "relationship_type": "Unknown",
         "relationship_primary_diagnosis": "Cancer", "relative_with_cancer_history": "no"},
        {"submitter_id": "p_literal_none_rel", "relationship_type": "None",
         "relationship_primary_diagnosis": "Cancer", "relative_with_cancer_history": "no"},
        {"submitter_id": "p_no_rel", "relationship_primary_diagnosis": "Cancer",
         "relative_with_cancer_history": "no"},
    ])
    rows = _by_id(build_patient_family_groups(case, None, "p1", "TCGA-TEST"))
    assert rows["p_child"]["group"] == PEDIGREE_GROUP
    assert rows["p_unknown_rel"]["group"] == SUMMARY_GROUP
    assert rows["p_literal_none_rel"]["group"] == SUMMARY_GROUP
    assert rows["p_no_rel"]["group"] == SUMMARY_GROUP
    # relationship_type is not a summary component.
    assert "relationship_type" not in rows["p_unknown_rel"]["components"]


def test_inventory_registers_both_groups_with_support_fields():
    cases = {
        "p1": _case([{"submitter_id": "p1_fh1", "relationship_type": "Child",
                      "relationship_primary_diagnosis": "Breast Cancer",
                      "relative_with_cancer_history": "yes"}]),
        "p2": _case([{"submitter_id": "p2_fh1",
                      "relationship_primary_diagnosis": "Cancer",
                      "relative_with_cancer_history": "no"}]),
        "p3": {},
    }
    rows = {row["field_path"]: row for row in
            inventory_group_rows(cases, ["p1", "p2", "p3"], "TCGA-TEST")}
    assert set(rows) == {PEDIGREE_GROUP, SUMMARY_GROUP}
    for group, row in rows.items():
        assert row["group_registration"] is True
        assert row["field_kind"] == "group"
        assert row["classification_entity"] == "group"
        assert row["category"] == "D" and row["role"] == "field"
        assert row["split_patients"] == 3
        assert row["observed_patients"] == 1 and row["missing_patients"] == 2
        assert row["in_formal_dp_pool"] is True
        assert row["support_flag"] == "insufficient"  # one supported patient
    assert rows[PEDIGREE_GROUP]["example_values"] == "Child|Breast Cancer"
    assert rows[SUMMARY_GROUP]["example_values"] == "Cancer"


def test_inventory_no_objects_is_not_estimable():
    cases = {"p1": _case([]), "p2": {}}
    rows = inventory_group_rows(cases, ["p1", "p2"], "TCGA-TEST")
    assert len(rows) == 2
    for row in rows:
        assert row["support_flag"] == "not_estimable"
        assert row["v_available"] is False and row["r_available"] is False
        assert row["in_formal_dp_pool"] is False and row["in_research_pool"] is False
        assert row["current_use"] == "registered_not_estimable"
