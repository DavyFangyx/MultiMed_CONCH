"""CPU-only checks for the graph snapshot and structure boundary."""

from __future__ import annotations

from field_graph.cli import synthetic_snapshot, verify_smoke_structure
from field_graph.data import _classification_candidates, preflight
from field_graph.structure import build_structure


def test_synthetic_xor_structure_has_all_outer_deciding_sets():
    snapshot = synthetic_snapshot(100)
    structure = build_structure(snapshot, {"permutation_repeats": 8, "seed": 0})
    checks = verify_smoke_structure(snapshot, structure)
    assert checks["xor_joint_relation_recovered"]
    target = snapshot["smoke_target"]
    assert {str(i) for i in range(5)} <= set(structure["deciding_sets"][target])
    assert all(edge["fold"] == "all" for edge in structure["edges"] if edge["fold"] == "all")


def test_authoritative_nested_entities_are_resolved_without_plural_truncation():
    assert "diagnosis.ajcc_pathologic_stage" in _classification_candidates("diagnoses[].ajcc_pathologic_stage", {})
    assert "other_clinical_attribute.viral_hepatitis_serology_tests" in _classification_candidates(
        "follow_ups[].other_clinical_attributes[].viral_hepatitis_serology_tests", {}
    )
    assert "diagnosi.ajcc_pathologic_stage" not in _classification_candidates("diagnoses[].ajcc_pathologic_stage", {})


def test_structure_bootstrap_intervals_are_patient_level():
    snapshot = synthetic_snapshot(100)
    structure = build_structure(snapshot, {
        "permutation_repeats": 8,
        "seed": 0,
        "bootstrap_repeats": 10,
        "bootstrap_permutation_repeats": 8,
        "bootstrap_edge_scope": "decisions",
    })
    uncertainty = structure["uncertainty"]
    assert uncertainty["method"] == "patient_bootstrap"
    assert uncertainty["n_edges"] > 0
    assert uncertainty["intervals"]
    for interval in uncertainty["intervals"]:
        assert interval["F"]["n"] == 10
        assert interval["s"]["n"] == 10
        assert interval["F"]["lower"] is not None
        assert interval["F"]["upper"] is not None


def test_preflight_rejects_observation_gate_mismatch_without_intersection():
    snapshot = synthetic_snapshot(20)
    field = "demographic.sex_at_birth"
    patient = snapshot["patients"][0]
    del snapshot["nodes"][field]["V"][patient]
    report = preflight(snapshot)
    assert not report["ok"]
    mismatch = [item for item in report["errors"] if item["code"] == "rv_gate_mismatch"]
    assert mismatch and patient in mismatch[0]["observed_without_value"]
