"""Unit tests for the Exp4 CONCH readout prompt view."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from field_graph.conch_readout import (
    ReadoutTemplateError,
    _fmt_number,
    _render,
    build_column_prompt_view,
    build_column_prompt_view_from_states,
    build_scalar_prompt_view,
    load_conch_readout_templates,
)

ROOT = Path(__file__).resolve().parents[1]
TEMPLATE_PATH = ROOT / "templates" / "conch" / "conch_readout_templates.json"


@pytest.mark.parametrize("value", [
    1.23456789, 1234567.89, 9.9, 16.4, 95.0, 0.0, -2.5, 1e-05, 123456789.125,
])
def test_fmt_number_roundtrips_without_silent_rounding(value):
    text = _fmt_number(value)
    assert float(text) == value
    if value.is_integer():
        assert "." not in text


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_fmt_number_rejects_non_finite_values(value):
    with pytest.raises(ReadoutTemplateError):
        _fmt_number(value)


def test_render_rejects_missing_identity_but_allows_optional_empty():
    with pytest.raises(ReadoutTemplateError):
        _render("The {site_text} is {state}.", {"state": "observed"}, column_id="x")
    assert _render("The {speech}{identity} is {state}.",
                   {"speech": "depth", "identity": "", "state": "observed"},
                   column_id="x") == "The depth is observed."


def test_load_templates_rejects_duplicate_component(tmp_path):
    payload = {"rows": [
        {"group": "g", "component": "c", "speech": "s",
         "r_template": "R {state}", "v_template": "V {value}"},
        {"group": "g", "component": "c", "speech": "s",
         "r_template": "R {state}", "v_template": "V {value}"},
    ]}
    path = tmp_path / "templates.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ReadoutTemplateError):
        load_conch_readout_templates(path)


def _pathology_row(value: float) -> dict:
    return {
        "group": "pathology_detail",
        "selected": 1,
        "components": {
            "tumor_depth_measurement": {"R": "observed", "V": value},
            "measurement_type": {"R": "observed", "V": "Pathologic"},
            "measurement_unit": {"R": "observed", "V": "Centimeters"},
        },
    }


def test_numeric_conflict_keeps_r_and_has_no_v_sentence():
    templates = load_conch_readout_templates(TEMPLATE_PATH)
    column_id = ("pathology_detail::tumor_depth_measurement"
                 "@measurement_type=Pathologic@unit=Centimeters")
    snapshot = {
        "dataset": "TCGA-TEST",
        "patients": ["P1"],
        "object_rows": {"P1": [_pathology_row(2.5), _pathology_row(6.0)]},
    }
    encoder = {"columns": [{
        "id": column_id, "group": "pathology_detail",
        "component": "tumor_depth_measurement",
        "key": {"measurement_type": "Pathologic", "unit": "Centimeters"},
        "value_type": "numeric", "array_field": False, "set_valued": False,
    }]}
    view = build_column_prompt_view(snapshot, encoder, ["P1"], templates)
    record = view["records"][0]
    assert record["R"] == "observed"
    assert record["V"] is None
    assert record["V_text"] == ""
    assert record["V_sentence"] == ""
    assert record["V_unavailable_reason"] == "numeric_conflict"
    assert view["sentences"][f"{column_id}:V"] == {}


def test_cached_view_rejects_missing_patient_or_column():
    templates = load_conch_readout_templates(TEMPLATE_PATH)
    column = {
        "id": "pathology_detail::extranodal_extension",
        "group": "pathology_detail", "component": "extranodal_extension",
        "key": {}, "value_type": "categorical", "array_field": False, "set_valued": False,
    }
    column_id = column["id"]
    states = {"P1": {column_id: {"R": "missing", "V": None}}}
    view = build_column_prompt_view_from_states(states, [column], ["P1"], templates,
                                                dataset="TCGA-TEST")
    assert view["records"][0]["R"] == "no_valid_value"
    with pytest.raises(ReadoutTemplateError):
        build_column_prompt_view_from_states({}, [column], ["P1"], templates)
    with pytest.raises(ReadoutTemplateError):
        build_column_prompt_view_from_states({"P1": {}}, [column], ["P1"], templates)
    with pytest.raises(ReadoutTemplateError):
        build_column_prompt_view_from_states(states, [column], ["P2"], templates)

def test_scalar_two_state_placeholder_has_no_v_sentence():
    templates = {
        "scalars": {
            "diagnoses[].ajcc_pathologic_t": {
                "speech": "AJCC Pathologic T",
                "r_template": "The record status of the {speech} is {state}.",
                "v_template": "The AJCC pathologic T category is {value}.",
            },
            "field_signal_03_tss_code": {
                "speech": "tissue source site code",
                "r_template": "The record status of the {speech} is {state}.",
                "v_template": "The tissue source site code is {value}.",
            },
        },
        "rows": {},
    }
    snapshot = {
        "dataset": "TCGA-TEST",
        "nodes": {
            "diagnoses[].ajcc_pathologic_t": {
                "R": {"P1": "observed"},
                "V": {"P1": "TX"},
            },
            "field_signal_03_tss_code": {
                "R": {"P1": "observed"},
                "V": {"P1": "NA"},
            },
        },
        "fields": {},
    }
    view = build_scalar_prompt_view(
        snapshot, ["P1"], templates, fields=["diagnoses[].ajcc_pathologic_t"])
    record = view["records"][0]
    assert record["R"] == "no_valid_value"
    assert record["V"] is None
    assert record["V_sentence"] == ""
    assert "placeholder" not in record["R_sentence"]

    tss = build_scalar_prompt_view(
        snapshot, ["P1"], templates, fields=["field_signal_03_tss_code"])
    record = tss["records"][0]
    assert record["R"] == "observed"
    assert record["V"] == "NA"
    assert "NA" in record["V_sentence"]
