"""Unit regression for the shared ordinary encoding (numeric z-score,
unordered one-hot with rare threshold, thermometer cumulative, binary single
column, shared binary R channel)."""
from __future__ import annotations

import copy
import sys
from pathlib import Path

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
for path in (PROJECT_ROOT, PROJECT_ROOT / "src"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from field_graph.ordinary_encoding import (  # noqa: E402
    R_WIDTH, V_OFFSET, fit_ordinary_encoder,
    ordinary_layout,
    ordinary_rows_from_encoder,
)

OFFICIAL = {
    "demographic.age_at_index": {"type": "integer"},
    "demographic.race": {"type": "enum"},
}


def make_snapshot(patients, r_values, v_values):
    nodes = {}
    for field, v_map in v_values.items():
        nodes[field] = {
            "R": {pid: r_values.get(pid, "reported") for pid in patients},
            "V": v_map,
        }
    return {"patients": patients, "nodes": nodes, "labels": {"survival": [1] * len(patients)}}


def rows_map(encoder, snapshot, ids):
    layout = ordinary_layout(encoder)
    rows = ordinary_rows_from_encoder(encoder, layout, snapshot, ids)
    field_index = {block["field"]: i for i, block in enumerate(encoder["fields"])}
    # No physical gate column exists any more.  For test readability derive the
    # former gate flag from the R observed column + an active V block.
    gates = np.zeros((len(ids), len(encoder["fields"])), dtype=bool)
    for i, block in enumerate(encoder["fields"]):
        if int(block.get("v_width") or 0) > 0 and block.get("v_type") not in (None, "none"):
            gates[:, i] = rows[:, i, 0] == 1.0
    return rows, gates, field_index, layout


def test_thermometer_four_levels():
    patients = ["p1", "p2", "p3", "p4"]
    values = {
        "diagnoses[].ajcc_pathologic_stage": {
            "p1": "Stage I", "p2": "Stage II", "p3": "Stage III", "p4": "Stage IV",
        },
    }
    snap = make_snapshot(patients, {}, values)
    enc = fit_ordinary_encoder(snap, patients, fields=list(values), rare_threshold=1,
                               allow_thermometer=True)
    rows, gates, field_index, layout = rows_map(enc, snap, patients)
    index = field_index["diagnoses[].ajcc_pathologic_stage"]
    block = next(b for b in enc["fields"] if b["field"] == "diagnoses[].ajcc_pathologic_stage")
    assert block["v_width"] == 4  # K-1 for K=5 (Stage 0, I, II, III, IV)
    v = rows[:, index, V_OFFSET:V_OFFSET + block["v_width"]]
    assert np.allclose(v, [[1, 0, 0, 0], [1, 1, 0, 0], [1, 1, 1, 0], [1, 1, 1, 1]])
    assert np.all(gates[:, index])
    # R block observed
    assert np.all(rows[:, index, :R_WIDTH] == [1])


def test_legacy_ordinal_v_type_reads_same_thermometer_rows():
    patients = ["p1", "p2", "p3", "p4"]
    values = {"diagnoses[].ajcc_pathologic_stage": {
        "p1": "Stage I", "p2": "Stage II", "p3": "Stage III", "p4": "Stage IV",
    }}
    snap = make_snapshot(patients, {}, values)
    enc = fit_ordinary_encoder(snap, patients, fields=list(values), rare_threshold=1,
                               allow_thermometer=True)
    block = enc["fields"][0]
    assert block["kind"] == "thermometer" and block["v_type"] == "thermometer"
    layout = ordinary_layout(enc)
    rows_new = ordinary_rows_from_encoder(enc, layout, snap, patients)
    legacy = copy.deepcopy(enc)
    legacy["fields"][0]["v_type"] = "ordinal"
    rows_legacy = ordinary_rows_from_encoder(legacy, layout, snap, patients)
    assert np.array_equal(rows_new, rows_legacy)


def test_config_rows_registers_thermometer_reference_only():
    from field_graph.field_encoding_config import config_rows
    kinds = {row["kind"] for row in config_rows()}
    assert "thermometer_reference_only" in kinds
    assert "ordinal_reference_only" not in kinds


def test_thermometer_placeholder_vs_lowest_level():
    patients = ["p1", "p2", "p3"]
    values = {"diagnoses[].ajcc_pathologic_stage": {
        "p1": "Stage I", "p2": "Stage X", "p3": "Not Reported",
    }}
    snap = make_snapshot(patients, {"p2": "Stage X", "p3": "Not Reported"}, values)
    enc = fit_ordinary_encoder(snap, patients, fields=list(values), rare_threshold=1,
                               allow_thermometer=True)
    rows, gates, field_index, _ = rows_map(enc, snap, patients)
    index = field_index["diagnoses[].ajcc_pathologic_stage"]
    v = rows[:, index, V_OFFSET:V_OFFSET + 4]
    assert np.all(v[0] == [1, 0, 0, 0]) and gates[0, index]
    assert np.all(v[1] == [0, 0, 0, 0]) and not gates[1, index]
    assert np.all(v[2] == [0, 0, 0, 0]) and not gates[2, index]
    # Binary R separates observed from placeholder/missing
    assert np.all(rows[0, index, :R_WIDTH] == [1])
    assert np.all(rows[1, index, :R_WIDTH] == [0])
    assert np.all(rows[2, index, :R_WIDTH] == [0])


def test_thermometer_unknown_level_and_conflict_refuse():
    patients = ["p1", "p2"]
    values = {"diagnoses[].ajcc_pathologic_stage": {"p1": "Stage IVA", "p2": "Stage II | Stage IV"}}
    snap = make_snapshot(patients, {}, values)
    enc = fit_ordinary_encoder(snap, patients, fields=list(values), rare_threshold=1,
                               allow_thermometer=True)
    block = enc["fields"][0]
    assert block["status"] == "unsupported_values"
    assert len(block["unsupported"]) == 2
    with pytest.raises(ValueError):
        rows_map(enc, snap, patients)


def test_default_onehot_for_discrete_stage_and_grade():
    patients = ["p1", "p2", "p3"]
    values = {"diagnoses[].ajcc_pathologic_stage": {"p1": "Stage II", "p2": "Stage III",
                                                    "p3": "Stage X"}}
    snap = make_snapshot(patients, {"p3": "Stage X"}, values)
    enc = fit_ordinary_encoder(snap, patients, fields=list(values), rare_threshold=1)
    block = enc["fields"][0]
    assert block["v_type"] == "unordered"
    assert set(block["v_categories"]) == {"Stage II", "Stage III"}
    assert block["has_other_column"] is False
    rows, gates, index, _ = rows_map(enc, snap, patients)
    i = index["diagnoses[].ajcc_pathologic_stage"]
    # placeholders stay out of the V block: gate 0, V all zero
    assert not gates[2, i]
    assert np.all(rows[2, i, V_OFFSET:] == 0)
    assert np.all(rows[2, i, :R_WIDTH] == [0])  # R placeholder


def test_single_record_binary_direction_and_illegal_value():
    patients = ["p1", "p2"]
    values = {"demographic.sex_at_birth": {"p1": "female", "p2": "male"}}
    snap = make_snapshot(patients, {}, values)
    enc = fit_ordinary_encoder(snap, patients, fields=list(values), rare_threshold=1)
    block = enc["fields"][0]
    assert block["kind"] == "binary"
    assert block["v_width"] == 1
    assert block["binary"] == {"zero": "female", "one": "male"}
    rows, gates, index, _ = rows_map(enc, snap, patients)
    i = index["demographic.sex_at_birth"]
    assert np.all(rows[:, i, V_OFFSET] == [0.0, 1.0])
    assert np.all(gates[:, i])

    bad = make_snapshot(["p3"], {}, {"demographic.sex_at_birth": {"p3": "bogus"}})
    enc_bad = fit_ordinary_encoder(bad, ["p3"], fields=list(values), rare_threshold=1)
    assert enc_bad["fields"][0]["status"] == "unsupported_values"
    with pytest.raises(ValueError):
        rows_map(enc_bad, bad, ["p3"])


def test_multi_record_binary_aggregate_is_legal_category():
    patients = ["p1", "p2", "p3"]
    values = {"diagnoses[].prior_treatment": {
        "p1": "No", "p2": "Yes", "p3": "No | Yes",
    }}
    snap = make_snapshot(patients, {}, values)
    enc = fit_ordinary_encoder(snap, patients, fields=list(values), rare_threshold=1)
    block = enc["fields"][0]
    assert block["kind"] == "unordered"
    assert block["v_type"] == "unordered"
    assert block["status"] == "ok"
    assert set(block["v_categories"]) == {"No", "Yes", "No|Yes"}  # parts joined canonically
    assert block["binary_reference"]["zero"] == "No"
    assert block["binary_reference"]["one"] == "Yes"
    rows, gates, index, _ = rows_map(enc, snap, patients)
    i = index["diagnoses[].prior_treatment"]
    assert np.all(gates[:, i])  # no patient is dropped
    assert np.all(rows[:, i, :R_WIDTH] == [1])  # R stays observed
    composite_col = block["v_map"]["No|Yes"]
    assert rows[2, i, V_OFFSET + composite_col] == 1.0
    # the original snapshot value is unchanged by transform
    assert snap["nodes"]["diagnoses[].prior_treatment"]["V"]["p3"] == "No | Yes"


def test_multi_record_binary_unseen_composite_zero_and_report():
    patients = ["p1", "p2"]
    values = {"diagnoses[].prior_treatment": {"p1": "No", "p2": "Yes"}}
    snap = make_snapshot(patients, {}, values)
    enc = fit_ordinary_encoder(snap, patients, fields=list(values), rare_threshold=1)
    test_snap = make_snapshot(["p3"], {}, {
        "diagnoses[].prior_treatment": {"p3": "No | Yes"},
    })
    layout = ordinary_layout(enc)
    report = {}
    rows = ordinary_rows_from_encoder(
        enc, layout, test_snap, ["p3"], report=report
    )
    block = enc["fields"][0]
    assert np.all(rows[0, 0, V_OFFSET:V_OFFSET + block["v_width"]] == 0.0)
    assert rows[0, 0, 0] == 1.0
    assert np.all(rows[0, 0, :R_WIDTH] == [1])
    assert report == {
        "diagnoses[].prior_treatment": {
            "unseen_categories": ["No|Yes"], "unseen_rows": 1,
        }
    }


def test_multi_record_binary_illegal_value_is_reported():
    patients = ["p1", "p2"]
    values = {"diagnoses[].prior_treatment": {"p1": "No", "p2": "Maybe"}}
    snap = make_snapshot(patients, {}, values)
    enc = fit_ordinary_encoder(snap, patients, fields=list(values), rare_threshold=1)
    block = enc["fields"][0]
    assert block["v_type"] == "unordered"
    assert block["status"] == "unsupported_values"
    assert any("illegal binary value" in note for note in block["unsupported"])


def test_binary_kind_stays_binary_when_one_fold_has_one_value():
    patients = ["p1", "p2"]
    values = {"demographic.sex_at_birth": {"p1": "female", "p2": "female"}}
    snap = make_snapshot(patients, {}, values)
    enc = fit_ordinary_encoder(snap, patients, fields=list(values), rare_threshold=1)
    assert enc["fields"][0]["v_type"] == "binary"
    assert enc["fields"][0]["v_width"] == 1


def test_numeric_zscore_stats_and_placeholder():
    patients = ["p1", "p2", "p3", "p4"]
    values = {"demographic.age_at_index": {"p1": "10", "p2": "20", "p3": "30", "p4": "Unknown"}}
    snap = make_snapshot(patients, {"p4": "Unknown"}, values)
    enc = fit_ordinary_encoder(snap, patients, fields=list(values), rare_threshold=1)
    block = enc["fields"][0]
    stats = block["numeric"]
    assert stats["mean"] == 20.0
    assert abs(stats["std"] - np.sqrt(200.0 / 3.0)) < 1e-9  # ddof=0
    rows, gates, index, _ = rows_map(enc, snap, patients)
    i = index["demographic.age_at_index"]
    z = rows[:, i, V_OFFSET]
    assert abs(z[0] - (-10.0 / stats["std"])) < 1e-6
    assert abs(z[1]) < 1e-9
    assert abs(z[2] - (10.0 / stats["std"])) < 1e-6
    assert z[3] == 0.0 and not gates[3, i]
    assert np.all(gates[:3, i])


def test_numeric_zero_variance_and_no_train_values():
    patients = ["p1", "p2"]
    values = {"demographic.age_at_index": {"p1": "5", "p2": "5"}}
    snap = make_snapshot(patients, {}, values)
    enc = fit_ordinary_encoder(snap, patients, fields=list(values), rare_threshold=1)
    stats = enc["fields"][0]["numeric"]
    assert stats["zero_variance"] and stats["scale"] == 1.0
    empty = make_snapshot(patients, {"p1": "Unknown", "p2": "Unknown"},
                          {"demographic.age_at_index": {}})
    enc2 = fit_ordinary_encoder(empty, patients, fields=list(values), rare_threshold=1)
    assert enc2["fields"][0]["status"] == "unsupported_no_train_values"
    assert enc2["fields"][0]["v_width"] == 0


def test_unordered_rare_merge_and_unseen():
    patients = [f"p{i}" for i in range(1, 8)]
    values = {"demographic.race": {
        "p1": "white", "p2": "white", "p3": "white", "p4": "black", "p5": "asian",
        "p6": "white", "p7": "white",
    }}
    snap = make_snapshot(patients, {}, values)
    enc = fit_ordinary_encoder(snap, patients, fields=list(values), rare_threshold=1)
    block = enc["fields"][0]
    assert set(block["v_categories"]) == {"white", "black", "asian"}
    assert block["has_other_column"] is False
    enc5 = fit_ordinary_encoder(snap, patients, fields=list(values), rare_threshold=5)
    block5 = enc5["fields"][0]
    assert set(block5["v_categories"]) == {"white", "__OTHER__"}
    assert block5["has_other_column"] is True
    assert block5["merged_categories"] == {"black": 1, "asian": 1}
    assert block5["merged_patient_count"] == 2
    new_snap = make_snapshot(patients + ["p7"], {}, {
        "demographic.race": {**values["demographic.race"], "p7": "hawaiian"},
    })
    rows, gates, index, _ = rows_map(enc5, new_snap, ["p7"])
    i = index["demographic.race"]
    other_col = block5["v_map"]["__OTHER__"]
    assert rows[0, i, V_OFFSET + other_col] == 1.0


def test_unseen_category_leaves_v_zero_gate_one_and_reports():
    patients = ["p1", "p2"]
    values = {"demographic.race": {"p1": "white", "p2": "black"}}
    snap = make_snapshot(patients, {}, values)
    enc = fit_ordinary_encoder(snap, patients, fields=list(values), rare_threshold=1)
    block = enc["fields"][0]
    assert block["has_other_column"] is False
    test_snap = make_snapshot(["p3"], {}, {"demographic.race": {"p3": "hawaiian"}})
    layout = ordinary_layout(enc)
    report = {}
    rows = ordinary_rows_from_encoder(
        enc, layout, test_snap, ["p3"], report=report
    )
    assert np.all(rows[0, 0, V_OFFSET:V_OFFSET + block["v_width"]] == 0.0)  # unseen: V block stays 0
    assert rows[0, 0, 0] == 1.0            # R observed stays valid
    assert np.all(rows[0, 0, :R_WIDTH] == [1])  # R observed
    assert report == {
        "demographic.race": {"unseen_categories": ["hawaiian"], "unseen_rows": 1}
    }


def test_pending_official_type_is_not_silently_onehot():
    patients = ["p1", "p2"]
    values = {"project.custom_field": {"p1": "A", "p2": "B"}}
    snap = make_snapshot(patients, {}, values)
    enc = fit_ordinary_encoder(snap, patients, fields=list(values), rare_threshold=1)
    block = enc["fields"][0]
    assert block["kind"] == "pending"
    assert block["status"] == "pending_official_type"
    assert block["v_type"] == "none"
    assert block["v_width"] == 0
    assert "gate_column" not in block
    rows, gates, index, _ = rows_map(enc, snap, patients)
    i = index["project.custom_field"]
    assert np.all(rows[:, i, V_OFFSET:] == 0.0)
    assert not np.any(gates[:, i])
    assert np.all(rows[:, i, :R_WIDTH] == [1])  # R block remains available


def test_explicit_unordered_overrides_beat_official_numeric_type():
    from field_graph.field_encoding_config import resolve_field_kind
    assert resolve_field_kind("field_signal_03_tss_code", {}) == "unordered"
    meta = {"diagnoses[].figo_staging_edition_year": {"type": "integer"}}
    assert resolve_field_kind("diagnoses[].figo_staging_edition_year", meta) == "unordered"
    assert resolve_field_kind("demographic.age_at_index", {"demographic.age_at_index": {"type": "integer"}}) == "numeric"
    assert resolve_field_kind("diagnoses[].figo_stage", {"diagnoses[].figo_stage": {"type": "enum"}}) == "unordered"
    assert resolve_field_kind("project.custom_field", {}) == "pending"


def test_r_block_shared_between_full_and_ronly():
    patients = ["p1", "p2"]
    values = {"diagnoses[].ajcc_pathologic_stage": {"p1": "Stage II", "p2": "Stage X"}}
    snap = make_snapshot(patients, {"p2": "Stage X"}, values)
    full = fit_ordinary_encoder(snap, patients, fields=list(values), rare_threshold=1)
    ronly = fit_ordinary_encoder(snap, patients, fields=list(values), rare_threshold=1,
                                 r_only=True)
    rows_f, _, idx_f, _ = rows_map(full, snap, patients)
    rows_r, _, idx_r, _ = rows_map(ronly, snap, patients)
    assert idx_f["diagnoses[].ajcc_pathologic_stage"] == idx_r["diagnoses[].ajcc_pathologic_stage"]
    assert np.all(rows_f[:, 0, :R_WIDTH] == rows_r[:, 0, :R_WIDTH])
    assert "gate_column" not in ronly["fields"][0]
    assert ordinary_layout(ronly)["width"] == 1


@pytest.mark.parametrize("field,observed,placeholder", [
    ("demographic.age_at_index", "0", "Unknown"),
    ("demographic.race", "white", "not reported"),
    ("diagnoses[].ajcc_pathologic_stage", "Stage II", "Stage X"),
    ("diagnoses[].prior_treatment", "No", "Unknown"),
])
def test_binary_record_status_merges_placeholder_and_missing(field, observed, placeholder):
    patients = ["observed", "placeholder", "missing"]
    snap = make_snapshot(patients, {"missing": "missing"}, {
        field: {"observed": observed, "placeholder": placeholder},
    })
    original = copy.deepcopy(snap)
    full = fit_ordinary_encoder(snap, patients, fields=[field], rare_threshold=1)
    ronly = fit_ordinary_encoder(snap, patients, fields=[field], r_only=True)
    rows, _, _, _ = rows_map(full, snap, patients)
    rrows, _, _, _ = rows_map(ronly, snap, patients)
    assert full["r_width"] == 1
    assert np.array_equal(rows[:, 0, 0], [1, 0, 0])
    assert np.array_equal(rows[1, 0], rows[2, 0])
    assert np.all(rows[1:, 0] == 0)
    assert np.array_equal(rows[:, :, :1], rrows)
    assert snap == original


def test_old_three_state_encoder_is_rejected():
    snap = make_snapshot(["p1"], {}, {"demographic.race": {"p1": "white"}})
    encoder = fit_ordinary_encoder(snap, ["p1"])
    layout = ordinary_layout(encoder)
    encoder["r_width"] = 3
    with pytest.raises(ValueError, match="refit the old three-state encoder"):
        ordinary_layout(encoder)
    with pytest.raises(ValueError, match="refit the old three-state encoder"):
        ordinary_rows_from_encoder(encoder, layout, snap, ["p1"])


def test_screening_matrix_ordinary_path():
    from screening_baseline.data import encode_screening_matrix
    from screening_baseline.neural_screen import build_neural_rows
    patients = ["p1", "p2", "p3"]
    values = {
        "demographic.age_at_index": {"p1": "10", "p2": "20", "p3": "Unknown"},
        "diagnoses[].pathology_details[].lymphatic_invasion_present": {"p1": "No", "p2": "Yes"},
    }
    snap = make_snapshot(patients, {"p3": "Unknown"}, values)
    design = encode_screening_matrix(snap, patients, list(values),
                                     rare_threshold=1, encoding="ordinary")
    assert design["layout_kind"] == "ordinary"
    assert design["matrix"].shape[0] == 3
    names = design["columns"]
    age_cols = design["field_columns"]["demographic.age_at_index"]
    assert names[age_cols[0]] == "demographic.age_at_index:V"
    assert names[age_cols[-1]] == "demographic.age_at_index:R=observed"
    rows = build_neural_rows(snap, patients, design)
    assert rows["rows"].shape == (3, 2, 3)  # multi-record binary -> V(2)+R(1)
    assert rows["width"] == 3


def test_tumor_grade_dataset_systems_and_margin_indeterminate():
    patients = ["p1", "p2", "p3", "p4"]
    values = {"diagnoses[].tumor_grade": {"p1": "Low Grade", "p2": "High Grade",
                                          "p3": "GB", "p4": "G2"},
              "diagnoses[].pathology_details[].margin_status": {"p1": "Uninvolved",
                                                                 "p2": "Involved",
                                                                 "p3": "Indeterminate"}}
    snap = make_snapshot(patients, {}, values)
    snap["dataset"] = "TCGA-BLCA"
    enc = fit_ordinary_encoder(snap, patients, fields=list(values), rare_threshold=1)
    by = {b["field"]: b for b in enc["fields"]}
    grade = by["diagnoses[].tumor_grade"]
    # default: discrete grade is plain one-hot, no forced ordering, GB kept as category
    assert grade["v_type"] == "unordered"
    assert set(grade["v_categories"]) == {"Low Grade", "High Grade", "GB", "G2"}
    assert grade["has_other_column"] is False
    margin = by["diagnoses[].pathology_details[].margin_status"]
    assert margin["status"] == "ok"  # Indeterminate is a placeholder, not an unknown level
    enc_ord = fit_ordinary_encoder(snap, patients, fields=list(values), rare_threshold=1,
                                   allow_thermometer=True)
    grade_ord = next(b for b in enc_ord["fields"] if b["field"] == "diagnoses[].tumor_grade")
    assert grade_ord["ordinal_levels"] == ["Low Grade", "High Grade"]
    assert grade_ord["v_width"] == 1  # two-tier: K-1 = 1
    assert grade_ord["status"] == "unsupported_values"  # GB and G2 outside BLCA system
    # GB and G2 refuse to encode in the ordinal reference (transform raises)
    with pytest.raises(ValueError):
        rows_map(enc_ord, snap, patients)
    clean = make_snapshot(patients[:3], {}, {
        "diagnoses[].tumor_grade": {"p1": "Low Grade", "p2": "High Grade"},
        "diagnoses[].pathology_details[].margin_status": {
            "p1": "Uninvolved", "p2": "Involved", "p3": "Indeterminate"},
    })
    clean["dataset"] = "TCGA-BLCA"
    enc2 = fit_ordinary_encoder(clean, patients[:3], fields=list(values), rare_threshold=1,
                                allow_thermometer=True)
    rows, gates, index, _ = rows_map(enc2, clean, patients[:3])
    i = index["diagnoses[].tumor_grade"]
    v = rows[:, i, V_OFFSET:V_OFFSET + 1]
    assert v[0, 0] == 0.0 and gates[0, i]
    assert v[1, 0] == 1.0 and gates[1, i]
    j = index["diagnoses[].pathology_details[].margin_status"]
    assert rows[2, j, V_OFFSET] == 0.0 and not gates[2, j]


def test_r_observed_with_placeholder_v_projects_placeholder():
    patients = ["p1", "p2"]
    values = {"diagnoses[].ajcc_pathologic_stage": {"p1": "Stage II", "p2": "Stage X"}}
    # raw R says observed for both; the V of p2 is the placeholder Stage X
    snap = make_snapshot(patients, {"p1": "reported", "p2": "reported"}, values)
    enc = fit_ordinary_encoder(snap, patients, fields=list(values), rare_threshold=1)
    rows, gates, index, _ = rows_map(enc, snap, patients)
    i = index["diagnoses[].ajcc_pathologic_stage"]
    assert np.all(rows[0, i, :R_WIDTH] == [1])   # real Stage II -> observed
    assert np.all(rows[1, i, :R_WIDTH] == [0])   # Stage X -> placeholder
    enc_r = fit_ordinary_encoder(snap, patients, fields=list(values), rare_threshold=1,
                                 r_only=True)
    rows_r, _, _, _ = rows_map(enc_r, snap, patients)
    assert np.all(rows_r[:, 0, :R_WIDTH] == rows[:, i, :R_WIDTH])  # Full/R-only identical R


def test_unordered_x_value_not_placeholder():
    patients = ["p1", "p2"]
    values = {"demographic.race": {"p1": "white", "p2": "TX"}}
    snap = make_snapshot(patients, {}, values)
    enc = fit_ordinary_encoder(snap, patients, fields=list(values), rare_threshold=1)
    block = enc["fields"][0]
    assert "TX" in block["v_categories"]
    assert block["status"] == "ok"
    rows, gates, index, _ = rows_map(enc, snap, patients)
    i = index["demographic.race"]
    assert np.all(rows[:, i, :R_WIDTH] == [1])  # R stays observed
    assert rows[1, i, V_OFFSET + block["v_map"]["TX"]] == 1.0


def test_no_physical_gate_column_in_full_matrix():
    patients = ["p1", "p2", "p3"]
    values = {
        "demographic.age_at_index": {"p1": "10", "p2": "20", "p3": "Unknown"},
        "diagnoses[].pathology_details[].lymphatic_invasion_present": {"p1": "No", "p2": "Yes"},
    }
    snap = make_snapshot(patients, {"p3": "Unknown"}, values)
    enc = fit_ordinary_encoder(snap, patients, fields=list(values), rare_threshold=1)
    layout = ordinary_layout(enc)
    for block in enc["fields"]:
        assert "gate_column" not in block
        assert "gate_column" not in layout["fields"][block["field"]]
        assert layout["width"] == max(R_WIDTH + int(b.get("v_width") or 0)
                                      for b in enc["fields"])
    rows = ordinary_rows_from_encoder(enc, layout, snap, patients)
    assert rows.shape[2] == layout["width"]


def test_numeric_no_train_values_leaves_v_inactive():
    patients = ["p1", "p2"]
    values = {"demographic.age_at_index": {}}
    snap = make_snapshot(patients, {"p1": "Unknown", "p2": "Unknown"}, values)
    enc = fit_ordinary_encoder(snap, patients, fields=list(values), rare_threshold=1)
    block = enc["fields"][0]
    assert block["status"] == "unsupported_no_train_values"
    # a test patient with a real value must not get gate=1 with empty V
    test_snap = make_snapshot(["p3"], {}, {"demographic.age_at_index": {"p3": "37"}})
    rows, gates, index, _ = rows_map(enc, test_snap, ["p3"])
    i = index["demographic.age_at_index"]
    assert not gates[0, i]
    assert rows.shape[2] == 1  # no V block was fitted, so there is no V slot
    assert np.all(rows[0, i, :R_WIDTH] == [1])  # R block still usable


def test_derived_v_view_drops_placeholders_and_keeps_real():
    from field_graph.shared_rv_view import project_r, v_view
    patients = ["p1", "p2", "p3"]
    values = {"diagnoses[].ajcc_pathologic_m": {"p1": "M0 | MX", "p2": "MX", "p3": "M1"}}
    snap = make_snapshot(patients, {"p1": "reported", "p2": "reported", "p3": "reported"},
                         values)
    vv = v_view(snap)
    rr = project_r(snap)
    assert vv["diagnoses[].ajcc_pathologic_m"] == {"p1": "M0", "p3": "M1"}
    assert rr["diagnoses[].ajcc_pathologic_m"]["p2"] == "placeholder"
    assert rr["diagnoses[].ajcc_pathologic_m"]["p1"] == "observed"
    assert rr["diagnoses[].ajcc_pathologic_m"]["p3"] == "observed"


def test_cross_consumer_derived_view_consistency():
    import copy
    from field_graph.shared_rv_view import project_r, v_view
    patients = ["p1", "p2", "p3"]
    values = {
        "diagnoses[].ajcc_pathologic_n": {"p1": "NX", "p2": "N1", "p3": "N2"},
        "demographic.race": {"p1": "TX", "p2": "white", "p3": "white"},
    }
    snap = make_snapshot(patients, {"p1": "reported", "p2": "reported", "p3": "reported"},
                         values)
    original = copy.deepcopy(snap)
    enc_full = fit_ordinary_encoder(snap, patients, fields=list(values), rare_threshold=1)
    enc_r = fit_ordinary_encoder(snap, patients, fields=list(values), rare_threshold=1,
                                 r_only=True)
    rows_f, _, idx_f, _ = rows_map(enc_full, snap, patients)
    rows_r, _, idx_r, _ = rows_map(enc_r, snap, patients)
    # Full/R-only R both placeholder for the NX-only patient
    i_n = idx_f["diagnoses[].ajcc_pathologic_n"]
    assert np.all(rows_f[0, i_n, :R_WIDTH] == [0])
    assert np.all(rows_r[0, 0, :R_WIDTH] == [0])
    # derived V view excludes the placeholder-only patient for the stage field
    vv = v_view(snap)
    assert "p1" not in vv["diagnoses[].ajcc_pathologic_n"]
    # unordered TX stays a legal V value
    assert vv["demographic.race"]["p1"] == "TX"
    # original snapshot object is not modified
    assert snap == original
    # Full/R-only R agree for every patient
    assert np.all(rows_f[:, i_n, :R_WIDTH] == rows_r[:, 0, :R_WIDTH])


def test_figo_stage_default_onehot_and_thermometer_reference_only():
    from field_graph.field_encoding_config import resolve_field_kind
    meta = {"diagnoses[].figo_stage": {"type": "enum"}}
    assert resolve_field_kind("diagnoses[].figo_stage", meta) == "unordered"
    # allow_thermometer only promotes fields that have an external ordinal list;
    # figo_stage is not in that list, so it stays one-hot
    assert resolve_field_kind("diagnoses[].figo_stage", meta,
                              allow_thermometer=True) == "unordered"
    assert resolve_field_kind(
        "diagnoses[].ajcc_pathologic_stage",
        {"diagnoses[].ajcc_pathologic_stage": {"type": "enum"}},
        allow_thermometer=True) == "thermometer"


def test_fit_does_not_read_labels():
    patients = ["p1", "p2"]
    values = {"demographic.age_at_index": {"p1": "10", "p2": "20"}}
    snap = make_snapshot(patients, {}, values)
    enc_a = fit_ordinary_encoder(snap, patients, fields=list(values), rare_threshold=1)
    snap["labels"] = {"survival": [999, -1]}
    enc_b = fit_ordinary_encoder(snap, patients, fields=list(values), rare_threshold=1)
    assert enc_a["fields"][0]["numeric"]["mean"] == enc_b["fields"][0]["numeric"]["mean"]


def test_tss_na_is_legal_only_for_tss_field():
    patients = ["p1", "p2"]
    values = {
        "field_signal_03_tss_code": {"p1": "NA", "p2": "AB"},
        "demographic.race": {"p1": "NA", "p2": "white"},
    }
    snap = make_snapshot(patients, {}, values)
    enc = fit_ordinary_encoder(
        snap, patients, fields=list(values), rare_threshold=1)
    rows, _, index, _ = rows_map(enc, snap, patients)
    tss = index["field_signal_03_tss_code"]
    race = index["demographic.race"]
    tss_block = enc["fields"][tss]
    assert tss_block["v_type"] == "unordered"
    assert "NA" in tss_block["v_categories"]
    assert rows[0, tss, 0] == 1.0
    assert rows[0, tss, V_OFFSET + tss_block["v_map"]["NA"]] == 1.0
    # NA remains a placeholder for an unrelated field.
    assert rows[0, race, 0] == 0.0
    assert np.all(rows[0, race, V_OFFSET:] == 0.0)


def test_full_cohort_vocab_but_numeric_stats_train_only():
    patients = ["p1", "p2", "p3"]
    values = {
        "demographic.age_at_index": {"p1": "10", "p2": "20", "p3": "1000"},
        "demographic.race": {"p1": "white", "p2": "white", "p3": "rare"},
    }
    snap = make_snapshot(patients, {}, values)
    train = ["p1", "p2"]
    train_only = fit_ordinary_encoder(snap, train, schema_ids=train, fields=list(values))
    full = fit_ordinary_encoder(snap, train, schema_ids=patients, fields=list(values))
    default = fit_ordinary_encoder(snap, train, fields=list(values))
    assert default["vocab_scope"] == "full_cohort"
    assert default["schema_patient_n"] == len(patients)
    by_train = {b["field"]: b for b in train_only["fields"]}
    by_full = {b["field"]: b for b in full["fields"]}
    assert by_train["demographic.age_at_index"]["numeric"] == by_full["demographic.age_at_index"]["numeric"]
    assert "rare" not in by_train["demographic.race"]["v_categories"]
    assert "rare" in by_full["demographic.race"]["v_categories"]
    assert full["vocab_scope"] == "full_cohort"
    assert full["n_train_patients"] == 2 and full["n_schema_patients"] == 3


def test_set_members_full_schema_multi_hot_and_composite_not_set():
    patients = ["p1", "p2", "p3"]
    values = {
        "diagnoses[].sites_of_involvement": {
            "p1": "Neck, Left | Lung, NOS", "p2": "Liver", "p3": "Retroperitoneum",
        },
        "diagnoses[].prior_treatment": {"p1": "No | Yes", "p2": "No", "p3": "Yes"},
    }
    snap = make_snapshot(patients, {}, values)
    enc = fit_ordinary_encoder(snap, ["p1", "p2"], schema_ids=patients,
                               fields=list(values))
    by = {b["field"]: b for b in enc["fields"]}
    sites = by["diagnoses[].sites_of_involvement"]
    assert sites["v_type"] == "set"
    assert set(sites["v_categories"]) == {"Neck, Left", "Lung, NOS", "Liver", "Retroperitoneum"}
    rows, _, index, _ = rows_map(enc, snap, ["p1"])
    v = rows[0, index["diagnoses[].sites_of_involvement"], V_OFFSET:V_OFFSET + sites["v_width"]]
    assert v[sites["v_map"]["Neck, Left"]] == 1.0
    assert v[sites["v_map"]["Lung, NOS"]] == 1.0
    assert sum(v) == 2.0  # internal comma stays inside one member; two members only
    prior = by["diagnoses[].prior_treatment"]
    assert prior["v_type"] == "unordered"
    assert "No|Yes" in prior["v_categories"]


def test_full_cohort_rare_count_uses_schema():
    patients = ["p1", "p2", "p3"]
    values = {"demographic.race": {"p1": "white", "p2": "white", "p3": "rare"}}
    snap = make_snapshot(patients, {}, values)
    enc = fit_ordinary_encoder(snap, ["p1", "p2"], schema_ids=patients,
                               fields=list(values), rare_threshold=2)
    block = enc["fields"][0]
    assert "white" in block["v_categories"]
    assert "rare" not in block["v_categories"]
    assert "__OTHER__" in block["v_categories"]
    assert block["merged_categories"] == {"rare": 1}
