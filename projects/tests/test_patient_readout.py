"""Unit regression for patient-level semantic readout columns."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
for path in (PROJECT_ROOT, PROJECT_ROOT / "src"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from field_graph.patient_readout import (  # noqa: E402
    R_WIDTH, fit_semantic_readout,
    readout_layout,
    semantic_readout_rows,
)


def state(r, v=None, **extra):
    value = {"R": r, "V": v}
    value.update(extra)
    return value


def snapshot_with_rows(patient_rows):
    patients = sorted(patient_rows)
    return {
        "dataset": "TCGA-TEST",
        "patients": patients,
        "object_rows": patient_rows,
        "folds": [{"fold": 0, "train": patients, "test": []}],
    }


def pathology_row(patient, site, method, nodes_tested=None, nodes_positive=None,
                  involved_site=None):
    components = {
        "lymph_node_dissection_site": state("observed", site) if site else state("missing"),
        "lymph_node_dissection_method": state("observed", method) if method else state("missing"),
        "lymph_nodes_tested": state("observed", nodes_tested) if nodes_tested is not None else state("missing"),
        "lymph_nodes_positive": state("observed", nodes_positive) if nodes_positive is not None else state("missing"),
        "lymph_node_involved_site": state("observed", involved_site) if involved_site else state("missing"),
    }
    return {
        "group": "pathology_detail", "dataset": "TCGA-TEST", "patient": patient,
        "selected": 1, "object_key": f"detail-{site}-{method}",
        "components": components,
    }


def test_pathology_site_method_columns_keep_pairing_and_no_row_number():
    snap = snapshot_with_rows({
        "p1": [pathology_row("p1", "Neck, Left", "Functional", 9, 0, "Neck, Left"),
               pathology_row("p1", "Neck, Right", "Modified", 12, 1, "Neck, Right")],
        "p2": [pathology_row("p2", "Neck, Left", "Modified", 15, 2, "Neck, Left"),
               pathology_row("p2", "Neck, Right", "Functional", 7, 0, "Neck, Right")],
    })
    enc = fit_semantic_readout(snap, ["p1", "p2"], groups=["pathology_detail"])
    ids = [column["id"] for column in enc["columns"]]
    left = next(cid for cid in ids if "lymph_node_dissection_method" in cid and "Neck%2C%20Left" in cid)
    right = next(cid for cid in ids if "lymph_node_dissection_method" in cid and "Neck%2C%20Right" in cid)
    assert left != right
    assert all("detail-" not in cid and "row" not in cid for cid in ids)
    out = semantic_readout_rows(enc, snap, ["p1"])
    row = out["rows"][0]
    by_id = {column["id"]: index for index, column in enumerate(enc["columns"])}
    categories = {column["id"]: column["categories"] for column in enc["columns"]}
    left_row = row[by_id[left]]
    right_row = row[by_id[right]]
    left_value = [categories[left][i] for i in np.flatnonzero(left_row[R_WIDTH:])]
    right_value = [categories[right][i] for i in np.flatnonzero(right_row[R_WIDTH:])]
    assert left_value == ["Functional"]
    assert right_value == ["Modified"]


def test_pathology_parent_keys_removed_from_normal_attributes():
    def row(patient, site, laterality, value):
        return {
            "group": "pathology_detail", "dataset": "TCGA-TEST", "patient": patient,
            "selected": 1, "object_key": f"detail-{site}-{laterality}",
            "components": {
                "vascular_invasion_present": state("observed", value),
                "parent_site_of_resection_or_biopsy": state("observed", site),
                "parent_laterality": state("observed", laterality),
                "measurement_type": state("missing"),
                "measurement_unit": state("missing"),
            },
        }
    snap = snapshot_with_rows({
        "p1": [row("p1", "Liver", "Left", "Yes"), row("p1", "Liver", "Right", "Yes")],
        "p2": [row("p2", "Lung", "Left", "No")],
    })
    enc = fit_semantic_readout(snap, ["p1", "p2"], groups=["pathology_detail"])
    columns = [c for c in enc["columns"] if c["component"] == "vascular_invasion_present"]
    assert len(columns) == 1
    assert columns[0]["id"] == "pathology_detail::vascular_invasion_present"
    assert "parent_site" not in columns[0]["key"] and "parent_laterality" not in columns[0]["key"]
    out = semantic_readout_rows(enc, snap, ["p1"])
    assert out["rows"][0][0][0] == 1.0  # observed R remains
    categories = columns[0]["categories"]
    values = [categories[i] for i in np.flatnonzero(out["rows"][0][0][R_WIDTH:])]
    assert values == ["Yes"]


def test_molecular_result_value_pairing_and_selected_zero_excluded():
    def molecular(patient, obj, result, value, unit, selected=1, method="IHC"):
        return {
            "group": "molecular_marker", "dataset": "TCGA-TEST", "patient": patient,
            "selected": selected, "object_key": obj,
            "components": {
                "object_type": state("observed", "gene"),
                "gene_symbol": state("observed", obj.split("@")[0]),
                "site_or_fusion": state("observed", obj.split("@")[1]) if "@" in obj else state("missing"),
                "antigen": state("missing"),
                "method": state("observed", method),
                "result": state("observed", result) if result else state("placeholder"),
                "value": state("observed", value) if value is not None else state("missing"),
                "unit": state("observed", unit) if unit else state("placeholder", "not report"),
            },
        }
    snap = snapshot_with_rows({
        "p1": [molecular("p1", "IDH1@R140", "Positive", 12.0, "percent"),
               molecular("p1", "CD56", "Positive", None, None),
               molecular("p1", "CD56", "Negative", None, None, selected=0)],
        "p2": [molecular("p2", "IDH1@R140", "Negative", 4.0, "percent")],
    })
    enc = fit_semantic_readout(snap, ["p1", "p2"], groups=["molecular_marker"])
    ids = [column["id"] for column in enc["columns"]]
    assert any("object=IDH1%40R140" in cid and "result" in cid for cid in ids)
    value_cols = [cid for cid in ids if "object=IDH1%40R140" in cid and "value" in cid]
    assert value_cols and "unit=percent" in value_cols[0]
    cd56 = [cid for cid in ids if "CD56" in cid]
    assert len(cd56) == 1  # selected=0 audit record creates no column
    out = semantic_readout_rows(enc, snap, ["p1"])
    by_id = {column["id"]: index for index, column in enumerate(enc["columns"])}
    cd56_col = by_id[cd56[0]]
    categories = next(column["categories"] for column in enc["columns"] if column["id"] == cd56[0])
    values = [categories[i] for i in np.flatnonzero(out["rows"][0][cd56_col][R_WIDTH:])]
    assert values == ["Positive"]


def treatment_row(patient, parent, start, sites, agents, ttype="Surgery, NOS",
                  intent=None, selected=1):
    return {
        "group": "treatment_event", "dataset": "TCGA-TEST", "patient": patient,
        "selected": selected, "object_key": f"{parent}|{ttype}|start={start}",
        "parent_submitter_id": parent, "days_to_treatment_start": start,
        "components": {
            "treatment_type": state("observed", ttype),
            "therapeutic_agents": state("observed", tuple(agents)) if agents else state("missing"),
            "treatment_anatomic_sites": state("observed", tuple(sites)) if sites else state("missing"),
            "route_of_administration": state("missing"),
            "treatment_intent_type": state("observed", intent) if intent else state("missing"),
        },
    }


def test_treatment_selects_whole_nearest_event_without_backfill():
    snap = snapshot_with_rows({
        "p1": [treatment_row("p1", "diagA", -35, ["Colon"], []),
               treatment_row("p1", "diagB", -8, ["Bladder"], [])],
        "p2": [treatment_row("p2", "diagA", -20, ["Breast"], [])],
    })
    enc = fit_semantic_readout(snap, ["p1", "p2"], groups=["treatment_event"])
    out = semantic_readout_rows(enc, snap, ["p1"])
    by_id = {column["id"]: index for index, column in enumerate(enc["columns"])}
    site_col = next(cid for cid in by_id if "treatment_anatomic_sites" in cid)
    categories = next(column["categories"] for column in enc["columns"]
                      if column["id"] == site_col)
    values = [categories[i] for i in np.flatnonzero(out["rows"][0][by_id[site_col]][R_WIDTH:])]
    assert values == ["Bladder"]  # -8 whole event, not Colon and no cross-event merge
    assert out["diagnostics"]["treatment_selection"]["multi_event_selected"] == 1


def test_treatment_ambiguous_same_time_is_reported_not_merged():
    snap = snapshot_with_rows({
        "p1": [treatment_row("p1", "diagA", -8, ["Bladder"], []),
               treatment_row("p1", "diagB", -8, ["Colon"], [])],
        "p2": [treatment_row("p2", "diagA", -20, ["Breast"], [])],
    })
    enc = fit_semantic_readout(snap, ["p1", "p2"], groups=["treatment_event"])
    out = semantic_readout_rows(enc, snap, ["p1"])
    assert out["diagnostics"]["treatment_selection"]["multi_event_unresolved"] == 1
    site_col = next(i for i, cid in enumerate(column["id"] for column in enc["columns"])
                    if "treatment_anatomic_sites" in cid)
    # the ambiguous patient contributes no event; R is missing and V is zero,
    # never the Bladder or Colon value.
    assert out["rows"][0][site_col][0] == 0.0
    assert not np.any(out["rows"][0][site_col][R_WIDTH:])


def test_full_and_r_only_share_r_and_no_gate():
    snap = snapshot_with_rows({
        "p1": [pathology_row("p1", "Neck, Left", "Functional", 9, 0, "Neck, Left")],
        "p2": [pathology_row("p2", "Neck, Right", "Modified", 5, 1, "Neck, Right")],
    })
    enc = fit_semantic_readout(snap, ["p1", "p2"], groups=["pathology_detail"])
    full = semantic_readout_rows(enc, snap, ["p1", "p2"])
    ronly = semantic_readout_rows(enc, snap, ["p1", "p2"], r_only=True)
    assert np.array_equal(full["rows"][:, :, :R_WIDTH], ronly["rows"])
    assert ronly["width"] == 1
    layout = readout_layout(enc)
    assert "gate_column" not in next(iter(layout["columns"].values()))
    assert full["width"] == layout["width"]


def test_readout_binary_status_merges_placeholder_missing_for_numeric_category_and_set():
    import copy

    observed = pathology_row("observed", "Neck, Left", "Functional", 0, 0, "Neck, Left")
    placeholder = pathology_row("placeholder", "Neck, Left", None)
    for component in ("lymph_node_dissection_method", "lymph_nodes_tested", "lymph_node_involved_site"):
        placeholder["components"][component] = state("placeholder", "Unknown")
    missing = pathology_row("missing", "Neck, Left", None)
    snap = snapshot_with_rows({"observed": [observed], "placeholder": [placeholder], "missing": [missing]})
    original = copy.deepcopy(snap)
    encoder = fit_semantic_readout(snap, snap["patients"], groups=["pathology_detail"])
    ids = ["observed", "placeholder", "missing"]
    full = semantic_readout_rows(encoder, snap, ids)
    ronly = semantic_readout_rows(encoder, snap, ids, r_only=True)
    for component in ("lymph_node_dissection_method", "lymph_nodes_tested", "lymph_node_involved_site"):
        index = next(i for i, column in enumerate(encoder["columns"]) if column["component"] == component)
        assert np.array_equal(full["rows"][:, index, 0], [1, 0, 0])
        assert np.all(full["rows"][1:, index] == 0)
    assert np.array_equal(full["rows"][:, :, :1], ronly["rows"])
    assert snap == original


def test_numeric_stats_fit_on_patient_values_not_object_rows():
    def exposure(patient, pack_years):
        return {
            "group": "exposure", "dataset": "TCGA-TEST", "patient": patient,
            "selected": 1, "branch": "Tobacco",
            "components": {
                "exposure_domain": state("observed", "Tobacco"),
                "pack_years_smoked": state("observed", pack_years),
            },
        }
    snap = snapshot_with_rows({
        "p1": [exposure("p1", 1.0), exposure("p1", 1.0)],
        "p2": [exposure("p2", 3.0)],
    })
    enc = fit_semantic_readout(snap, ["p1", "p2"], groups=["exposure"])
    column = next(c for c in enc["columns"] if c["component"] == "pack_years_smoked")
    # patient p1 contributes one value (1), p2 one value (3): mean 2, n 2
    assert column["numeric"]["mean"] == 2.0
    assert column["numeric"]["n_train_values"] == 2
    assert column["n_train_patients"] == 2


def test_molecular_method_layers_are_separate_columns():
    def row(patient, method, result):
        return {
            "group": "molecular_marker", "dataset": "TCGA-TEST", "patient": patient,
            "selected": 1, "object_key": "PML->RARA",
            "components": {
                "object_type": state("observed", "fusion"),
                "gene_symbol": state("observed", "PML"),
                "site_or_fusion": state("observed", "RARA"),
                "antigen": state("missing"),
                "method": state("observed", method),
                "result": state("observed", result),
                "value": state("missing"),
                "unit": state("placeholder", "not report"),
            },
        }
    snap = snapshot_with_rows({
        "p1": [row("p1", "FISH", "Abnormal, NOS"), row("p1", "RT-PCR", "Positive")],
        "p2": [row("p2", "FISH", "Normal"), row("p2", "RT-PCR", "Negative")],
    })
    enc = fit_semantic_readout(snap, ["p1", "p2"], groups=["molecular_marker"])
    result_columns = [c for c in enc["columns"] if c["component"] == "result"]
    assert len(result_columns) == 2
    assert {c["key"]["method"] for c in result_columns} == {"FISH", "RT-PCR"}
    out = semantic_readout_rows(enc, snap, ["p1"])
    by_id = {c["id"]: i for i, c in enumerate(enc["columns"])}
    values = {}
    for column in result_columns:
        cats = column["categories"]
        vec = out["rows"][0][by_id[column["id"]]]
        values[column["key"]["method"]] = [cats[i] for i in np.flatnonzero(vec[R_WIDTH:])]
    assert values == {"FISH": ["Abnormal, NOS"], "RT-PCR": ["Positive"]}


def test_oca_timepoint_not_in_column_name():
    def oca(patient, group, timepoint, bmi):
        return {
            "group": "oca_record", "dataset": "TCGA-TEST", "patient": patient,
            "selected": 1, "timepoint_category": timepoint, "branch": group,
            "components": {
                "semantic_group": state("observed", group),
                "bmi": state("observed", bmi),
            },
        }
    snap = snapshot_with_rows({
        "p1": [oca("p1", "vitals", "Initial Diagnosis", 20.0),
               oca("p1", "vitals", "Prior to Diagnosis", 22.0)],
        "p2": [oca("p2", "vitals", "Initial Diagnosis", 24.0)],
    })
    enc = fit_semantic_readout(snap, ["p1", "p2"], groups=["oca_record"])
    bmi_columns = [c for c in enc["columns"] if c["component"] == "bmi"]
    assert len(bmi_columns) == 1
    assert "timepoint" not in bmi_columns[0]["key"]
    # p1 has two distinct BMI values in one identity: no average is fitted
    assert bmi_columns[0]["n_numeric_conflict_patients"] == 1
    assert bmi_columns[0]["numeric"]["n_train_values"] == 1


def test_unseen_test_value_reported_and_v_zero():
    snap = snapshot_with_rows({
        "p1": [pathology_row("p1", "Neck, Left", "Functional", 9, 0, "Neck, Left")],
        "p2": [pathology_row("p2", "Neck, Left", "Radical", 9, 0, "Neck, Left")],
    })
    enc = fit_semantic_readout(snap, ["p1"], schema_ids=["p1"],
                               groups=["pathology_detail"])
    report = {}
    out = semantic_readout_rows(enc, snap, ["p2"], report=report)
    method_col = next(i for i, c in enumerate(enc["columns"])
                      if "lymph_node_dissection_method" in c["id"])
    assert not np.any(out["rows"][0][method_col][R_WIDTH:])  # unseen category cannot activate V
    assert out["rows"][0][method_col][0] == 1.0  # observed R is preserved
    assert report


def test_full_schema_readout_vocab_full_numeric_train_only():
    snap = snapshot_with_rows({
        "p1": [pathology_row("p1", "Neck, Left", "Functional", 1, 0, "Neck, Left")],
        "p2": [pathology_row("p2", "Neck, Left", "Functional", 2, 0, "Neck, Left")],
        "p3": [pathology_row("p3", "Neck, Left", "Novel", 100, 0, "Neck, Left")],
    })
    train = ["p1", "p2"]
    train_only = fit_semantic_readout(snap, train, schema_ids=train,
                                      groups=["pathology_detail"])
    full = fit_semantic_readout(
        snap, train, schema_ids=["p1", "p2", "p3"], groups=["pathology_detail"])
    default = fit_semantic_readout(snap, train, groups=["pathology_detail"])
    assert default["vocab_scope"] == "full_cohort"
    assert default["schema_patient_n"] == 3
    by_train = {c["id"]: c for c in train_only["columns"]}
    by_full = {c["id"]: c for c in full["columns"]}
    method_id = next(cid for cid in by_full
                     if "lymph_node_dissection_method" in cid and "Neck%2C%20Left" in cid)
    assert "Novel" not in by_train[method_id]["categories"]
    assert "Novel" in by_full[method_id]["categories"]
    numeric_id = next(cid for cid in by_full if "lymph_nodes_tested" in cid)
    assert by_train[numeric_id]["numeric"] == by_full[numeric_id]["numeric"]
    assert full["vocab_scope"] == "full_cohort"
    assert full["n_train_patients"] == 2 and full["n_schema_patients"] == 3
    rows = semantic_readout_rows(full, snap, ["p3"])["rows"]
    column_index = {c["id"]: i for i, c in enumerate(full["columns"])}
    method_row = rows[0, column_index[method_id]]
    assert method_row[0] == 1.0
    assert method_row[R_WIDTH + by_full[method_id]["categories"].index("Novel")] == 1.0
