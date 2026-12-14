from field_graph.molecular_groups import _group_rows, fit_group_encoding, _object_identity


def _rec(rid, **extra):
    rec = {"submitter_id": rid, "molecular_test_id": rid, "timepoint_category": "Initial Diagnosis"}
    rec.update(extra)
    return rec


def test_group_rows_rebind_each_record_branch_and_fusion_partner():
    records = [
        _rec("p_test1", gene_symbol="IDH1", aa_change="R140", test_result="Positive"),
        _rec("p_test2", gene_symbol="Not Applicable", antigen="CD33", test_result="Positive"),
        _rec("p_test3", gene_symbol="PML", second_gene_symbol="RARA", test_result="Negative"),
    ]
    rows, unknown = _group_rows(records, "p", "TCGA-TEST", {id(r): (i, 0) for i, r in enumerate(records)})
    by_id = {row["record_id"]: row for row in rows}
    assert not unknown
    assert by_id["p_test1"]["branch"] == "gene"
    assert by_id["p_test1"]["object_key"] == "IDH1@R140"
    assert by_id["p_test2"]["branch"] == "antigen"
    assert by_id["p_test2"]["components"]["antigen"]["V"] == "CD33"
    assert by_id["p_test3"]["branch"] == "fusion"
    assert by_id["p_test3"]["object_key"] == "PML->RARA"
    assert by_id["p_test3"]["components"]["site_or_fusion"]["V"] == "RARA"
    # no stale branch/components from the previous record
    assert by_id["p_test3"]["components"]["antigen"]["R"] == "missing"


def test_group_rows_nearest_comparable_day_and_fallback():
    records = [
        _rec("p_test1", gene_symbol="IDH1", aa_change="R140", test_result="Negative", days_to_test=-10),
        _rec("p_test2", gene_symbol="IDH1", aa_change="R140", test_result="Positive", days_to_test=0),
    ]
    rows, _ = _group_rows(records, "p", "TCGA-TEST", {id(r): (i, 0) for i, r in enumerate(records)})
    selected = [row for row in rows if row["selected"] == 1]
    assert len(selected) == 1
    assert selected[0]["record_id"] == "p_test2"
    assert selected[0]["selection_rule"] == "nearest_comparable_day"
    # no comparable dates -> established record-order fallback
    records = [
        _rec("p_test2", gene_symbol="IDH1", aa_change="R140", test_result="Negative"),
        _rec("p_test1", gene_symbol="IDH1", aa_change="R140", test_result="Positive"),
    ]
    rows, _ = _group_rows(records, "p", "TCGA-TEST", {id(r): (i, 0) for i, r in enumerate(records)})
    selected = [row for row in rows if row["selected"] == 1]
    assert selected[0]["record_id"] == "p_test1"
    assert selected[0]["selection_rule"] == "earliest_fallback_same_batch"


def test_group_patient_variation_constant_partial_and_same_object_set():
    from field_graph.molecular_groups import group_patient_variation
    components = ("result",)
    def row(pid, value):
        return {"patient": pid, "components": {"result": {"R": "observed", "V": value}}}
    # one constant observed patient + one patient with no object: R variation,
    # but content is constant; estimable under established G rule.
    v = group_patient_variation([row("p1", "Positive")], ["p1", "p2"], components)
    assert v["observed"] == 1 and v["missing"] == 1
    assert v["r_variable"] is True and v["v_variable"] is False
    assert v["estimable"] is True
    # all patients carry the same two-object set: no patient-level variation.
    rows = []
    for pid in ("p1", "p2"):
        rows.extend([row(pid, "A"), row(pid, "B")])
    v = group_patient_variation(rows, ["p1", "p2"], components)
    assert v["observed"] == 2 and v["missing"] == 0
    assert v["r_variable"] is False and v["v_variable"] is False
    assert v["estimable"] is False
    # one patient differs: patient-level V variation.
    rows.append(row("p2", "C"))
    v = group_patient_variation(rows, ["p1", "p2"], components)
    assert v["v_variable"] is True and v["estimable"] is True


def test_generic_group_encoder_categorical_and_independent_numeric_components():
    from field_graph.molecular_groups import fit_group_encoding
    comps = ["measurement_type", "measurement_unit", "tumor_length_measurement", "tumor_width_measurement"]
    spec = {"components": comps, "component_types": {"measurement_type": "categorical", "measurement_unit": "categorical",
                                                      "tumor_length_measurement": "numeric", "tumor_width_measurement": "numeric"},
            "unit_component": "measurement_unit"}
    def row(pid, length, width):
        return {"group": "pathology_detail", "dataset": "TCGA-TEST", "patient": pid, "object_key": "d",
                "selected": 1, "components": {"measurement_type": {"R": "observed", "V": "Radiologic"},
                    "measurement_unit": {"R": "observed", "V": "Centimeters"},
                    "tumor_length_measurement": {"R": "observed", "V": length},
                    "tumor_width_measurement": {"R": "observed", "V": width}},
                "source": {}}
    snapshot = {"dataset": "TCGA-TEST", "patients": ["p1", "p2"], "object_rows": {"p1": [row("p1", 1, 10)], "p2": [row("p2", 3, 30)]}}
    asset = fit_group_encoding(snapshot, ["p1", "p2"], "pathology_detail", spec_override=spec)
    layout = {b["component"]: b for b in asset["encoder"]["layout"]}
    Z = asset["Z"]
    # categorical V/gate must activate
    mt = layout["measurement_type"]; assert Z[0, mt["offset_gate"]] == 1.0
    assert Z[0, mt["offset_v"] + mt["categories"].index("Radiologic")] == 1.0
    # each numeric component has its own context and zscore
    for comp, vals in (("tumor_length_measurement", (1, 3)), ("tumor_width_measurement", (10, 30))):
        b = layout[comp]
        z = Z[:, b["offset_v"]]
        assert abs(z[0] - (-1.0)) < 1e-6 and abs(z[1] - 1.0) < 1e-6
    keys = asset["encoder"]["numeric_contexts"]
    assert any(k.startswith("tumor_length_measurement\t") for k in keys)
    assert any(k.startswith("tumor_width_measurement\t") for k in keys)
