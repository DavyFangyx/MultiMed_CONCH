"""Unit tests for the exposure-domain object group.

Covers the required behaviours: one row per source record, same-domain records
not merged, same-record attribute pairing, no cross-record back-fill, F
three-state semantics (No/0 observed, Unknown placeholder, None/blank
missing), array components, and no fabricated exposure dates.
"""
from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from field_graph.exposure_group import (  # noqa: E402
    COMPONENT_TYPES,
    COMPONENTS,
    GROUP,
    SPECS,
    build_patient_exposure_groups,
    inventory_group_rows,
)

REQUIRED_COMPONENTS = [
    "exposure_domain", "exposure_type", "exposure_source",
    "type_of_smoke_exposure", "tobacco_smoking_status",
    "tobacco_smoking_onset_year", "tobacco_smoking_quit_year",
    "pack_years_smoked", "cigarettes_per_day",
    "alcohol_history", "alcohol_days_per_week", "alcohol_intensity",
    "alcohol_drinks_per_day", "occupation_type",
    "occupation_duration_years", "chemical_exposure_type",
    "asbestos_exposure_type", "age_at_onset", "age_at_last_exposure",
    "exposure_duration_years", "use_per_day", "type_of_tobacco_used",
    "smoking_frequency", "environmental_tobacco_smoke_exposure",
    "time_between_waking_and_first_smoke",
]


def _case(records):
    return {"submitter_id": "P1", "exposures": records}


def _rows(records, patient="P1", dataset="TCGA-TEST"):
    return build_patient_exposure_groups(
        _case(records), None, patient, dataset
    )


def test_specs_expose_one_logical_exposure_group_with_source_components():
    assert GROUP == "exposure"
    assert set(SPECS) == {"exposure"}
    spec = SPECS["exposure"]
    assert spec["category"] == "D"
    assert spec["role"] == "field"
    assert spec["components"][0] == "exposure_domain"
    assert set(REQUIRED_COMPONENTS) <= set(COMPONENTS)
    # Every retained component is actually part of the GDC exposure entity.
    assert set(spec["source_fields"]) == {
        f"exposures[].{name}" for name in COMPONENTS if name != "exposure_domain"
    }
    for numeric in (
        "pack_years_smoked", "cigarettes_per_day", "alcohol_drinks_per_day",
        "alcohol_days_per_week", "tobacco_smoking_onset_year",
        "tobacco_smoking_quit_year", "occupation_duration_years",
        "age_at_onset", "age_at_last_exposure",
        "exposure_duration_years", "use_per_day",
    ):
        assert COMPONENT_TYPES[numeric] == "numeric"
    for categorical in (
        "exposure_domain", "exposure_type", "exposure_source",
        "type_of_smoke_exposure", "tobacco_smoking_status", "alcohol_history",
        "alcohol_intensity", "occupation_type",
        "chemical_exposure_type", "asbestos_exposure_type",
    ):
        assert COMPONENT_TYPES[categorical] == "categorical"
    # No unit component is invented for a family without units.
    assert "unit" not in COMPONENTS


def test_same_domain_records_stay_separate_and_missing_pack_years_is_not_copied():
    rows = _rows([
        {
            "exposure_id": "exp1", "submitter_id": "P1-EXP1",
            "exposure_type": "Tobacco", "tobacco_smoking_status": "Current Smoker",
            "pack_years_smoked": 30.0, "cigarettes_per_day": 20.0,
            "alcohol_history": "No",
            "tobacco_smoking_onset_year": 1970, "tobacco_smoking_quit_year": None,
            "created_datetime": "2020-01-01T00:00:00",
        },
        {
            "exposure_id": "exp2", "submitter_id": "P1-EXP2",
            "exposure_type": "Tobacco", "tobacco_smoking_status": "Unknown",
            "cigarettes_per_day": 5.0, "alcohol_history": None,
            "pack_years_smoked": None,
        },
    ])
    assert len(rows) == 2
    assert all(row["group"] == "exposure" for row in rows)
    assert all(row["selected"] == 1 for row in rows)
    assert all(row["branch"] == "Tobacco" for row in rows)
    assert [row["object_key"] for row in rows] == ["exp1", "exp2"]
    by_id = {row["record_id"]: row for row in rows}

    first = by_id["exp1"]["components"]
    second = by_id["exp2"]["components"]
    # Same-record pairing: the first record keeps its own pack-years/status.
    assert first["exposure_domain"] == {"R": "observed", "V": "Tobacco", "derived": True}
    assert first["pack_years_smoked"] == {"R": "observed", "V": 30.0}
    assert first["cigarettes_per_day"] == {"R": "observed", "V": 20.0}
    # F semantics: No is an observed real value.
    assert first["alcohol_history"] == {"R": "observed", "V": "No"}
    # The second record's missing pack-years stays missing; it is not copied
    # from the first same-domain record.
    assert second["pack_years_smoked"] == {"R": "missing", "V": None}
    assert second["cigarettes_per_day"] == {"R": "observed", "V": 5.0}
    # Unknown is a placeholder, not observed and not missing.
    assert second["tobacco_smoking_status"]["R"] == "placeholder"
    assert second["tobacco_smoking_status"]["V"] is None
    assert second["tobacco_smoking_status"]["placeholder_token"] == "Unknown"
    # Blank / absent attribute is missing.
    assert second["alcohol_history"] == {"R": "missing", "V": None}
    # Raw source stays bound to the record it came from.
    assert by_id["exp1"]["source"]["pack_years_smoked"] == 30.0
    assert by_id["exp2"]["source"]["pack_years_smoked"] is None
    # No unit placeholder is invented for non-unit fields.
    assert all(
        component.get("V") != "not report"
        for row in rows for component in row["components"].values()
    )


def test_chemical_and_occupation_arrays_stay_on_their_own_record():
    rows = _rows([
        {
            "exposure_id": "chem1",
            "chemical_exposure_type": ["Cadmium", "Asbestos", "Arsenic"],
            "occupation_duration_years": 30,
        },
        {
            "exposure_id": "occ1",
            "occupation_type": ["Medical Doctors", "Surgeons"],
            "use_per_day": 0,
        },
        {
            "exposure_id": "occ2",
            "occupation_type": ["Protective Services Workers"],
            "chemical_exposure_type": ["Asbestos", "Solvent"],
        },
    ])
    by_id = {row["record_id"]: row for row in rows}
    assert len(rows) == 3

    chem = by_id["chem1"]
    assert chem["branch"] == "Chemical"
    assert chem["components"]["chemical_exposure_type"]["R"] == "observed"
    assert chem["components"]["chemical_exposure_type"]["V"] == "Arsenic | Asbestos | Cadmium"
    assert chem["components"]["occupation_type"]["R"] == "missing"
    assert chem["components"]["occupation_duration_years"] == {"R": "observed", "V": 30.0}
    assert chem["source"]["chemical_exposure_type"] == ["Cadmium", "Asbestos", "Arsenic"]

    occ = by_id["occ1"]
    assert occ["branch"] == "Occupation"
    assert occ["components"]["occupation_type"]["V"] == "Medical Doctors | Surgeons"
    assert occ["components"]["chemical_exposure_type"]["R"] == "missing"
    # Numeric 0 is an observed value, not missing.
    assert occ["components"]["use_per_day"] == {"R": "observed", "V": 0.0}

    # A record carrying both arrays keeps both on one row; occupation routing
    # takes precedence for the domain, and nothing is spread to other rows.
    both = by_id["occ2"]
    assert both["branch"] == "Occupation"
    assert both["components"]["occupation_type"]["V"] == "Protective Services Workers"
    assert both["components"]["chemical_exposure_type"]["V"] == "Asbestos | Solvent"
    # Same-domain Occupation records are not merged into one row.
    assert sum(1 for row in rows if row["branch"] == "Occupation") == 2
    assert occ["components"]["occupation_type"]["V"] != both["components"]["occupation_type"]["V"]


def test_domain_routing_and_three_state_semantics():
    rows = _rows([
        {"exposure_id": "smoke1", "exposure_type": "Smokeless Tobacco"},
        {"exposure_id": "unrep", "exposure_type": "Not Reported", "alcohol_history": "Unknown"},
        {"exposure_id": "unrep-only", "exposure_type": "Not Reported"},
        {"exposure_id": "empty"},
        {"exposure_id": "zero", "exposure_type": "Tobacco", "pack_years_smoked": 0},
        {"exposure_id": "blank", "exposure_type": "Tobacco", "alcohol_history": "", "exposure_source": None},
    ])
    by_id = {row["record_id"]: row for row in rows}
    assert by_id["smoke1"]["branch"] == "Smokeless"
    # A placeholder exposure_type does not establish a domain, but the
    # populated alcohol block routes the record to Alcohol; exposure_type
    # itself is not synthesized.
    assert by_id["unrep"]["branch"] == "Alcohol"
    assert by_id["unrep"]["components"]["exposure_type"]["R"] == "placeholder"
    assert by_id["unrep"]["source"]["exposure_type"] == "Not Reported"
    assert by_id["unrep"]["components"]["alcohol_history"]["R"] == "placeholder"
    # A placeholder exposure_type without any exposure block is unrecognized.
    assert by_id["unrep-only"]["branch"] == "other"
    # No attributes at all: conservative other domain, everything else missing.
    assert by_id["empty"]["branch"] == "other"
    assert by_id["empty"]["components"]["exposure_type"]["R"] == "missing"
    # 0 is observed under F, not missing/placeholder.
    assert by_id["zero"]["components"]["pack_years_smoked"] == {"R": "observed", "V": 0.0}
    assert by_id["blank"]["components"]["alcohol_history"]["R"] == "missing"
    assert by_id["blank"]["components"]["exposure_source"]["R"] == "missing"


def test_alcohol_block_routes_to_alcohol_without_synthesizing_exposure_type():
    # BA4075-like record: alcohol Yes / 5 days per week / 7 drinks per day and
    # no exposure_type.  The domain must be Alcohol, while the source
    # exposure_type stays absent (never synthesized/rewritten).
    rows = _rows([
        {
            "exposure_id": "BA4075-like",
            "alcohol_history": "Yes",
            "alcohol_days_per_week": 5,
            "alcohol_drinks_per_day": 7,
        },
        {"exposure_id": "no-only", "alcohol_history": "No"},
        {"exposure_id": "unknown-only", "alcohol_intensity": "Unknown"},
        {"exposure_id": "blank-only", "alcohol_history": ""},
        {"exposure_id": "tobacco-wins", "exposure_type": "Tobacco",
         "alcohol_history": "Yes"},
    ])
    by_id = {row["record_id"]: row for row in rows}

    record = by_id["BA4075-like"]
    assert record["branch"] == "Alcohol"
    assert record["components"]["exposure_domain"]["V"] == "Alcohol"
    assert record["source"]["exposure_type"] is None
    assert record["components"]["exposure_type"] == {"R": "missing", "V": None}
    assert record["components"]["alcohol_history"] == {"R": "observed", "V": "Yes"}
    assert record["components"]["alcohol_days_per_week"] == {"R": "observed", "V": 5.0}
    assert record["components"]["alcohol_drinks_per_day"] == {"R": "observed", "V": 7.0}
    assert record["source"]["alcohol_history"] == "Yes"
    assert record["source"]["alcohol_days_per_week"] == 5
    assert record["source"]["alcohol_drinks_per_day"] == 7

    # No and Unknown keep their F states while the block still identifies
    # the Alcohol domain.
    assert by_id["no-only"]["branch"] == "Alcohol"
    assert by_id["no-only"]["components"]["alcohol_history"]["R"] == "observed"
    assert by_id["unknown-only"]["branch"] == "Alcohol"
    assert by_id["unknown-only"]["components"]["alcohol_intensity"]["R"] == "placeholder"
    # A blank value is not a populated block: truly unrecognized stays other.
    assert by_id["blank-only"]["branch"] == "other"
    # A real exposure_type keeps precedence over the alcohol block.
    assert by_id["tobacco-wins"]["branch"] == "Tobacco"


def test_added_clinical_components_use_official_types_and_shared_f_semantics():
    rows = _rows([
        {
            "exposure_id": "full", "exposure_type": "Tobacco",
            "type_of_smoke_exposure": "Smoke exposure, NOS",
            "tobacco_smoking_status": "Current Smoker",
            "tobacco_smoking_onset_year": 1970,
            "tobacco_smoking_quit_year": 2001,
            "alcohol_history": "Yes",
            "alcohol_days_per_week": 3.5,
            "alcohol_intensity": "Not Heavy Drinker",
        },
        {
            "exposure_id": "placeholders", "exposure_type": "Tobacco",
            "type_of_smoke_exposure": "Unknown",
            "tobacco_smoking_onset_year": "Not Reported",
            "tobacco_smoking_quit_year": None,
            "alcohol_days_per_week": 0,
            "alcohol_intensity": "Unknown",
        },
    ])
    by_id = {row["record_id"]: row for row in rows}
    full = by_id["full"]["components"]
    assert full["type_of_smoke_exposure"] == {"R": "observed", "V": "Smoke exposure, NOS"}
    assert full["tobacco_smoking_onset_year"] == {"R": "observed", "V": 1970.0}
    assert full["tobacco_smoking_quit_year"] == {"R": "observed", "V": 2001.0}
    assert full["alcohol_days_per_week"] == {"R": "observed", "V": 3.5}
    assert full["alcohol_intensity"] == {"R": "observed", "V": "Not Heavy Drinker"}
    # Original source values are preserved, including integer year types.
    src = by_id["full"]["source"]
    assert src["type_of_smoke_exposure"] == "Smoke exposure, NOS"
    assert src["tobacco_smoking_onset_year"] == 1970
    assert src["tobacco_smoking_quit_year"] == 2001
    assert src["alcohol_days_per_week"] == 3.5
    assert src["alcohol_intensity"] == "Not Heavy Drinker"

    ph = by_id["placeholders"]["components"]
    assert ph["type_of_smoke_exposure"]["R"] == "placeholder"
    assert ph["type_of_smoke_exposure"]["placeholder_token"] == "Unknown"
    assert ph["tobacco_smoking_onset_year"]["R"] == "placeholder"
    assert ph["tobacco_smoking_onset_year"]["placeholder_token"] == "Not Reported"
    assert ph["tobacco_smoking_quit_year"] == {"R": "missing", "V": None}
    assert ph["alcohol_days_per_week"] == {"R": "observed", "V": 0.0}
    assert ph["alcohol_intensity"]["R"] == "placeholder"

    # GDC official types drive typing; these are scalars, not arrays.
    assert COMPONENT_TYPES["alcohol_days_per_week"] == "numeric"
    assert COMPONENT_TYPES["tobacco_smoking_onset_year"] == "numeric"
    assert COMPONENT_TYPES["tobacco_smoking_quit_year"] == "numeric"
    assert COMPONENT_TYPES["alcohol_intensity"] == "categorical"
    assert COMPONENT_TYPES["type_of_smoke_exposure"] == "categorical"


def test_record_group_source_family_recognizes_all_registered_components():
    from field_graph.record_groups import SOURCE_FAMILIES

    exposure_components = set(SOURCE_FAMILIES["exposures[]"])
    assert set(COMPONENTS) <= exposure_components
    for component in (
        "alcohol_days_per_week", "alcohol_intensity",
        "tobacco_smoking_onset_year", "tobacco_smoking_quit_year",
        "type_of_smoke_exposure",
    ):
        assert component in exposure_components


def test_no_exposure_dates_are_fabricated():
    rows = _rows([
        {
            "exposure_id": "exp1", "exposure_type": "Tobacco",
            "pack_years_smoked": 12.0, "tobacco_smoking_onset_year": 1980,
            "created_datetime": "2020-01-01T00:00:00",
            "updated_datetime": "2021-01-01T00:00:00",
        },
    ])
    row = rows[0]
    assert row["days_to_test"] is None
    assert row["timepoint_category"] is None
    assert row["temporal_status"] == "untimed_no_time_entity"
    # Source contains only the defined exposure components, so no record
    # timestamps or derived day fields can leak in.
    assert all("date" not in key and "days_to" not in key for key in row["source"])
    date_keys = {
        key for key in row
        if key != "days_to_test" and ("date" in key or "days_to" in key)
    }
    assert not date_keys


def test_inventory_group_row_uses_actual_object_rows_and_support():
    cases = {
        "P1": _case([
            {"exposure_id": "exp1", "exposure_type": "Tobacco", "pack_years_smoked": 30.0},
            {"exposure_id": "exp2", "occupation_type": ["Medical Doctors"]},
        ]),
        "P2": _case([
            {"exposure_id": "exp3", "exposure_type": "Smokeless Tobacco"},
        ]),
    }
    rows = inventory_group_rows(cases, ["P1", "P2", "P3"], "TCGA-TEST")
    assert len(rows) == 1
    row = rows[0]
    assert row["field_path"] == "exposure"
    assert row["classification_entity"] == "group"
    assert row["category"] == "D"
    assert row["role"] == "field"
    assert row["group_registration"] is True
    assert row["field_kind"] == "group"
    assert row["timed_family"] == ""
    assert row["temporal_status"] == "untimed_no_time_entity"
    assert row["support_basis"] == "object_rows"
    assert row["split_patients"] == 3
    assert row["observed_patients"] == 2
    assert row["missing_patients"] == 1
    assert row["support_n"] == 2
    assert row["v_available"] is True
    assert row["in_formal_dp_pool"] is True
    assert row["current_use"] == "formal_model+research_graph"
    assert row["support_flag"] in {"low", "ok"}
    assert {"Tobacco", "Occupation", "Smokeless"} & set(row["example_values"].split(";"))


def test_occupation_unknown_and_tobacco_status_route_by_nonnull_identity():
    from field_graph.exposure_group import build_patient_exposure_groups
    case = {"exposures": [
        {"exposure_id": "occ", "occupation_type": ["Unknown"], "occupation_duration_years": None},
        {"exposure_id": "tob", "tobacco_smoking_status": "Current Smoker"},
    ]}
    rows = build_patient_exposure_groups(case, None, "p", "TCGA-TEST")
    by_id = {r["record_id"]: r for r in rows}
    assert by_id["occ"]["branch"] == "Occupation"
    assert by_id["occ"]["components"]["occupation_type"]["R"] == "placeholder"
    assert by_id["tob"]["branch"] == "Tobacco"
    assert by_id["tob"]["components"]["tobacco_smoking_status"]["V"] == "Current Smoker"
    # JSON null does not establish a domain
    rows = build_patient_exposure_groups({"exposures": [{"exposure_id": "n", "occupation_type": None}]}, None, "p", "TCGA-TEST")
    assert rows[0]["branch"] == "other"
