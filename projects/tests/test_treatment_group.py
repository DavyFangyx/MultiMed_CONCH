from discovery.landmark import resolve_landmark
from field_graph.treatment_group import (
    GROUP,
    O_COMPONENTS,
    SPECS,
    TIME_ANCHORS,
    build_patient_treatment_groups,
    inventory_group_rows,
)


def _landmark(case):
    return resolve_landmark(case, True, landmark_time=0, dataset_name="TCGA-TEST")


def _same_key_case():
    """Two records: same parent/type/start, different agents/sites/route/cycles."""
    return {
        "submitter_id": "TCGA-TT-0001",
        "demographic": {"vital_status": "Alive"},
        "diagnoses": [{
            "diagnosis_id": "dx-1",
            "submitter_id": "TCGA-TT-0001_diagnosis",
            "days_to_diagnosis": 0,
            "diagnosis_is_primary_disease": True,
            "treatments": [
                {
                    "treatment_id": "tx-1",
                    "submitter_id": "TCGA-TT-0001_treatment",
                    "treatment_type": "Pharmaceutical Therapy, NOS",
                    "days_to_treatment_start": -5,
                    "therapeutic_agents": "Cisplatin",
                    "treatment_anatomic_sites": ["Primary Tumor Field"],
                    "route_of_administration": ["Intravenous"],
                    "number_of_cycles": 4,
                    "treatment_outcome": "Complete Response",
                    "treatment_or_therapy": "yes",
                },
                {
                    "treatment_id": "tx-2",
                    "submitter_id": "TCGA-TT-0001_treatment2",
                    "treatment_type": "Pharmaceutical Therapy, NOS",
                    "days_to_treatment_start": -5,
                    "therapeutic_agents": "Paclitaxel",
                    "treatment_anatomic_sites": ["Locoregional Site", "Unknown"],
                    "route_of_administration": ["Oral"],
                    "number_of_cycles": 8,
                    "treatment_outcome": "Unknown",
                    "treatment_or_therapy": "yes",
                },
            ],
        }],
        "follow_ups": [],
    }


def test_same_parent_type_start_merges_to_one_object_with_union_content():
    case = _same_key_case()
    rows = build_patient_treatment_groups(case, _landmark(case), "P1", "TCGA-TEST")
    assert len(rows) == 1
    row = rows[0]
    assert row["group"] == GROUP
    assert row["selected"] == 1
    assert row["selection_rule"] == "same_parent_type_start_object"
    assert row["days_to_treatment_start"] == -5.0
    assert row["start_is_missing"] is False
    assert "dx-1" in row["object_key"]
    assert "Pharmaceutical Therapy, NOS" in row["object_key"]
    assert "start=-5" in row["object_key"]
    # M1: agents and anatomic sites are legal-set unions.
    assert row["components"]["therapeutic_agents"]["V"] == ("Cisplatin", "Paclitaxel")
    assert row["components"]["treatment_anatomic_sites"]["V"] == (
        "Locoregional Site", "Primary Tumor Field",
    )
    # A placeholder token inside an array is not a legal site value.
    assert "Unknown" not in row["components"]["treatment_anatomic_sites"]["V"]
    assert row["components"]["treatment_anatomic_sites"]["placeholder_tokens"] == ["Unknown"]
    # route_of_administration is array[enum] content, unioned but never a key.
    assert row["components"]["route_of_administration"]["V"] == ("Intravenous", "Oral")
    # Differing scalar content keeps the source values; it is not averaged.
    cycles = row["components"]["number_of_cycles"]
    assert cycles["R"] == "observed"
    assert cycles["V"] == (4.0, 8.0)
    assert cycles["conflict"] is True
    assert cycles["source_values"] == [4.0, 8.0]
    # No D-qualified record is dropped by grouping.
    assert row["source"]["record_ids"] == ["tx-1", "tx-2"]
    assert len(row["source"]["records"]) == 2
    assert row["source"]["parent"]["diagnosis_id"] == "dx-1"


def test_different_start_or_parent_stays_separate():
    case = {
        "submitter_id": "TCGA-TT-0002",
        "demographic": {"vital_status": "Alive"},
        "diagnoses": [
            {
                "diagnosis_id": "dx-1",
                "days_to_diagnosis": 0,
                "diagnosis_is_primary_disease": True,
                "treatments": [
                    {"treatment_id": "tx-a", "treatment_type": "Surgery, NOS",
                     "days_to_treatment_start": -5, "treatment_or_therapy": "yes"},
                    {"treatment_id": "tx-b", "treatment_type": "Surgery, NOS",
                     "days_to_treatment_start": 0, "treatment_or_therapy": "yes"},
                ],
            },
            {
                "diagnosis_id": "dx-2",
                "days_to_diagnosis": 0,
                "diagnosis_is_primary_disease": False,
                "treatments": [
                    {"treatment_id": "tx-c", "treatment_type": "Surgery, NOS",
                     "days_to_treatment_start": -5, "treatment_or_therapy": "yes"},
                ],
            },
        ],
        "follow_ups": [],
    }
    rows = build_patient_treatment_groups(case, _landmark(case), "P2", "TCGA-TEST")
    assert len(rows) == 3
    keys = {row["object_key"] for row in rows}
    assert len(keys) == 3
    assert {row["source"]["record_ids"][0] for row in rows} == {"tx-a", "tx-b", "tx-c"}
    assert sum(len(row["source"]["records"]) for row in rows) == 3
    starts = {(row["parent_diagnosis_id"], row["days_to_treatment_start"]) for row in rows}
    assert starts == {("dx-1", -5.0), ("dx-1", 0.0), ("dx-2", -5.0)}


def test_negative_therapy_record_is_not_an_object():
    case = _same_key_case()
    case["diagnoses"][0]["treatments"].append({
        "treatment_id": "tx-no",
        "treatment_type": "Pharmaceutical Therapy, NOS",
        "days_to_treatment_start": -5,
        "therapeutic_agents": "Docetaxel",
        "treatment_or_therapy": "no",
    })
    landmark = _landmark(case)
    slot_ids = [
        slot["obj"].get("treatment_id")
        for slot in landmark["slots"]["diagnoses_treatments"]
    ]
    assert "tx-no" not in slot_ids
    rows = build_patient_treatment_groups(case, landmark, "P3", "TCGA-TEST")
    assert len(rows) == 1
    assert rows[0]["source"]["record_ids"] == ["tx-1", "tx-2"]
    assert sum(len(row["source"]["records"]) for row in rows) == 2


def test_missing_start_is_not_fabricated_and_keeps_its_own_context():
    case = {
        "submitter_id": "TCGA-TT-0003",
        "demographic": {"vital_status": "Alive"},
        "diagnoses": [
            {
                "diagnosis_id": "dx-primary",
                "days_to_diagnosis": 0,
                "diagnosis_is_primary_disease": True,
                "prior_malignancy": "yes",
                "treatments": [],
            },
            {
                "diagnosis_id": "dx-prior",
                "classification_of_tumor": "Prior Primary",
                "days_to_diagnosis": None,
                "treatments": [
                    {"treatment_id": "tx-missing", "treatment_type": "Surgery, NOS",
                     "treatment_or_therapy": "yes"},
                    {"treatment_id": "tx-known", "treatment_type": "Surgery, NOS",
                     "days_to_treatment_start": 0, "treatment_or_therapy": "yes"},
                ],
            },
        ],
        "follow_ups": [],
    }
    landmark = _landmark(case)
    # The D gate locates the undated prior treatment at the baseline point; the
    # object row must still not copy that located day into the start key.
    missing_slot = next(
        slot for slot in landmark["slots"]["diagnoses_treatments"]
        if slot["obj"].get("treatment_id") == "tx-missing"
    )
    assert missing_slot["record_hi"] == 0.0
    rows = build_patient_treatment_groups(case, landmark, "P4", "TCGA-TEST")
    assert len(rows) == 2
    missing = [row for row in rows if row["start_is_missing"]]
    known = [row for row in rows if not row["start_is_missing"]]
    assert len(missing) == 1 and len(known) == 1
    missing_row = missing[0]
    assert missing_row["days_to_treatment_start"] is None
    assert "start_missing" in missing_row["object_key"]
    assert missing_row["object_key"] != known[0]["object_key"]
    assert missing_row["source"]["record_ids"] == ["tx-missing"]
    assert known[0]["days_to_treatment_start"] == 0.0


def test_o_outcome_and_time_anchors_are_context_not_components():
    case = _same_key_case()
    rows = build_patient_treatment_groups(case, _landmark(case), "P5", "TCGA-TEST")
    row = rows[0]
    for field in O_COMPONENTS + TIME_ANCHORS + ("treatment_id", "submitter_id"):
        assert field not in row["components"]
    # O outcome is retained as source/context.
    assert row["context"]["treatment_outcome"] == ["Complete Response", "Unknown"]
    assert row["source"]["records"][0]["treatment_outcome"] == "Complete Response"
    assert row["source"]["records"][1]["treatment_outcome"] == "Unknown"
    spec = SPECS[GROUP]
    assert spec["object_key_fields"] == [
        "parent_diagnosis", "treatment_type", "days_to_treatment_start",
    ]
    assert set(O_COMPONENTS).isdisjoint(spec["components"])
    assert set(TIME_ANCHORS).isdisjoint(spec["components"])
    assert "therapeutic_agents" in spec["set_components"]
    assert spec["category"] == "P"
    assert spec["role"] == "field"


def test_inventory_group_rows_registers_group_from_actual_objects():
    case_p1 = _same_key_case()
    case_p2 = {
        "submitter_id": "TCGA-TT-0004",
        "demographic": {"vital_status": "Alive"},
        "diagnoses": [{
            "diagnosis_id": "dx-p2",
            "days_to_diagnosis": 0,
            "diagnosis_is_primary_disease": True,
            "treatments": [{
                "treatment_id": "tx-p2",
                "treatment_type": "Radiation Therapy, NOS",
                "days_to_treatment_start": -3,
                "treatment_anatomic_sites": ["Breast"],
                "treatment_or_therapy": "yes",
            }],
        }],
        "follow_ups": [],
    }
    rows = inventory_group_rows(
        {"P1": case_p1, "P2": case_p2}, ["P1", "P2", "P3"], "TCGA-TEST"
    )
    assert len(rows) == 1
    row = rows[0]
    assert row["field_path"] == GROUP
    assert row["classification_entity"] == "group"
    assert row["group_registration"] is True
    assert row["field_kind"] == "group"
    assert row["category"] == "P"
    assert row["role"] == "field"
    assert row["timed_family"] == "diagnoses_treatments"
    assert row["split_patients"] == 3
    assert row["observed_patients"] == 2
    assert row["missing_patients"] == 1
    assert row["support_n"] == 2
    assert row["support_basis"] == "object_rows"
    assert row["support_flag"] == "low"
    assert row["v_available"] is True
    assert row["r_available"] is True
    assert row["in_formal_dp_pool"] is True
    assert row["in_research_pool"] is True
    assert row["current_use"] == "formal_model+research_graph"
    assert row["r_variable"] is True
    assert row["v_variable"] is True
    assert row["value_unique_count"] == 2
    assert "dx-1|Pharmaceutical Therapy, NOS|start=-5" in row["example_values"]
    assert "dx-p2|Radiation Therapy, NOS|start=-3" in row["example_values"]
