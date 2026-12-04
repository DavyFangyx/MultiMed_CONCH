from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from common.field_policy import r_three_state_token  # noqa: E402
from discovery.inventory_bank import (  # noqa: E402
    onehot_r_layout,
    onehot_r_rows_from_encoder,
    prompt_r_layout,
    prompt_r_patient_matrix,
    r_content_sha256,
)
from discovery.r3r4 import (  # noqa: E402
    _inspect_bank,
    availability_v,
    build_job_plan,
    compute_field_stats,
    registry_constant_stats,
)
from field_graph.prediction import fit_onehot_encoder, transform_onehot  # noqa: E402


def _snapshot() -> dict:
    return {
        "dataset": "SYNTHETIC-R34",
        "patients": ["p1", "p2", "p3", "p4"],
        "fields": {"fixed_r_vary_v": {"category": "D"}, "constant": {"category": "D"},
                   "r_vary_no_v": {"category": "D"}, "all_constant": {"category": "D"}},
        "nodes": {
            "fixed_r_vary_v": {
                "R": {"p1": "observed", "p2": "observed", "p3": "observed", "p4": "observed"},
                "V": {"p1": "a", "p2": "b", "p3": "a", "p4": "b"},
            },
            "constant": {
                "R": {"p1": "observed", "p2": "observed", "p3": "observed", "p4": "observed"},
                "V": {"p1": "a", "p2": "a", "p3": "a", "p4": "a"},
            },
            "r_vary_no_v": {
                "R": {"p1": "observed", "p2": "Unknown", "p3": "Not Reported", "p4": "missing"},
                "V": {},
            },
            "all_constant": {
                "R": {"p1": "observed", "p2": "observed", "p3": "observed", "p4": "observed"},
                "V": {},
            },
        },
        "labels": {
            "p1": {"time": 1.0, "event": 1}, "p2": {"time": 2.0, "event": 0},
            "p3": {"time": 3.0, "event": 1}, "p4": {"time": 4.0, "event": 0},
        },
        "folds": [{"fold": 0, "train": ["p1", "p2", "p3"], "test": ["p4"]}],
    }


def test_three_state_projection_preserves_missing_and_placeholders() -> None:
    assert r_three_state_token("observed") == "observed"
    assert r_three_state_token("Unknown") == "placeholder"
    assert r_three_state_token("Not Reported") == "placeholder"
    assert r_three_state_token("Unknown|Not Reported") == "placeholder"
    assert r_three_state_token("missing") == "missing"
    assert r_three_state_token("") == "missing"


def test_stats_cover_fixed_rv_constant_and_no_v() -> None:
    rows = {row["field"]: row for row in compute_field_stats(_snapshot())}
    fixed = rows["fixed_r_vary_v"]
    assert fixed["coverage"] == 1.0
    assert fixed["full_eligible"] and not fixed["r_only_eligible"]
    assert not fixed["r_variable_raw"]
    assert fixed["v_mode_tie"] is True
    assert fixed["v_mode_tie_values"] == ["b"] or fixed["v_mode_tie_values"] == ["a"]
    assert fixed["minority_support"] == 2

    constant = rows["constant"]
    assert constant["full_eligible"] is False
    assert constant["r_only_eligible"] is False
    assert constant["v_mode_ratio"] == 1.0
    assert constant["full_block_reason"] == "V and raw R constant"

    no_v = rows["r_vary_no_v"]
    assert no_v["v_observed"] == 0
    assert no_v["v_unique_count"] == 0
    assert no_v["v_mode_ratio"] is None
    assert no_v["v_mode"] == ""
    assert no_v["r_variable_raw"] is True
    assert no_v["r_variable_three"] is True
    assert no_v["full_eligible"] is True
    assert no_v["r_only_eligible"] is True
    assert no_v["r_three_state_frequency"] == {"missing": 1, "observed": 1, "placeholder": 2}

    all_constant = rows["all_constant"]
    assert all_constant["full_eligible"] is False
    assert all_constant["r_only_eligible"] is False
    assert all_constant["full_block_reason"] == "no V and raw R constant"


def test_no_v_placeholder_projection_constant_is_recorded() -> None:
    snapshot = _snapshot()
    snapshot["nodes"]["r_vary_no_v"]["R"] = {
        "p1": "Unknown", "p2": "Not Reported", "p3": "Unknown", "p4": "Not Reported",
    }
    row = {r["field"]: r for r in compute_field_stats(snapshot)}["r_vary_no_v"]
    assert row["r_variable_raw"] is True
    assert row["r_variable_three"] is False
    assert row["full_eligible"] is True
    assert row["r_only_eligible"] is False
    assert "three-state projection constant" in row["r_only_block_reason"]


def test_fixed_r_varying_v_changes_full_but_not_r_only_onehot() -> None:
    snapshot = _snapshot()
    train = ["p1", "p2", "p3"]
    full = fit_onehot_encoder(snapshot, train, fields=["fixed_r_vary_v"], rare_threshold=1)
    r_only = fit_onehot_encoder(snapshot, train, fields=["fixed_r_vary_v"],
                                r_only=True, r_projection="three_state")
    before_full = transform_onehot(full, snapshot, ["p1", "p3"]).copy()
    before_r = transform_onehot(r_only, snapshot, ["p1", "p3"]).copy()
    snapshot["nodes"]["fixed_r_vary_v"]["V"]["p1"] = "z"
    after_full = transform_onehot(full, snapshot, ["p1", "p3"])
    after_r = transform_onehot(r_only, snapshot, ["p1", "p3"])
    assert not np.array_equal(before_full, after_full)
    assert np.array_equal(before_r, after_r)


def test_r_only_layouts_have_no_v_slot_and_physical_rows() -> None:
    snapshot = _snapshot()
    encoder = fit_onehot_encoder(snapshot, ["p1", "p2"], fields=["fixed_r_vary_v", "constant"],
                                 r_only=True, r_projection="three_state")
    layout = onehot_r_layout(encoder)
    rows, gates = onehot_r_rows_from_encoder(encoder, layout, snapshot, ["p1", "p2", "p3", "p4"])
    assert rows.shape[1] == 2
    assert layout["fields"]["fixed_r_vary_v"]["v_width"] == 0
    assert gates.sum() == 0
    assert np.all(rows[:, :, layout["width"]:] == 0) if layout["width"] < rows.shape[2] else True
    prompt = prompt_r_layout(["f1", "f2"])
    assert prompt["n_rows"] == 2
    matrix, mask = prompt_r_patient_matrix({"f1:R": {"p1": [1.0]}, "f2:R": {"p1": [2.0]}}, ["f1", "f2"], "p1")
    assert matrix.shape == (2, 1)
    assert mask.tolist() == [True, True]


def test_job_plan_is_dry_run_and_marks_estimability(tmp_path) -> None:
    rows = compute_field_stats(_snapshot())
    tasks, folds = build_job_plan(rows, out_root=tmp_path / "runs", pool="research")
    assert len(tasks) == len(rows) * 6
    assert len(folds) == len(tasks) * 5
    statuses = {row["field"] for row in tasks if row["status"] == "not_estimable"}
    assert "constant" in statuses and "all_constant" in statuses
    assert all(row["status"] != "not_estimable" for row in tasks if row["field"] == "fixed_r_vary_v" and row["view"] == "full")
    assert all(row["status"] == "not_estimable" for row in tasks if row["field"] == "fixed_r_vary_v" and row["view"] == "r_only")
    assert all(not Path(row["output_dir"]).exists() for row in tasks)
    assert not any(tmp_path.glob("Clinic_Analyzer/configs/**/queue/**"))


def test_r_only_content_hash_ignores_v_and_placeholder_word() -> None:
    snapshot = _snapshot()
    patients = snapshot["patients"]
    before = r_content_sha256(snapshot, ["fixed_r_vary_v"], patients)
    snapshot["nodes"]["fixed_r_vary_v"]["V"]["p1"] = "changed-v"
    assert r_content_sha256(snapshot, ["fixed_r_vary_v"], patients) == before
    snapshot["nodes"]["fixed_r_vary_v"]["R"]["p1"] = "Unknown"
    assert r_content_sha256(snapshot, ["fixed_r_vary_v"], patients) != before


def test_empty_bank_index_is_not_ready(tmp_path) -> None:
    bank = tmp_path / "bank"
    bank.mkdir()
    (bank / "field_index.json").write_text("{}", encoding="utf-8")
    status, reason = _inspect_bank(bank, view="r_only", model="clinic_cox", fold=0,
                                   pool="research", field="f", patients_sha256="")
    assert status == "invalid_bank"
    assert "empty" in reason
    fake = tmp_path / "fake"
    fake.mkdir()
    (fake / "field_index.json").write_text(json.dumps({
        "fields": ["x"], "encoding_family": "prompt_rv",
        "row_layout": {"kind": "field_channel_rows"}, "rows_per_field": 2,
    }), encoding="utf-8")
    status, reason = _inspect_bank(fake, view="full", model="mlp", fold=None,
                                   pool="research", field="x", patients_sha256="expected")
    assert status == "invalid_bank"
    assert "missing identity" in reason or "patients" in reason


def test_registry_constant_stats_preserves_missing_evidence(tmp_path) -> None:
    import csv
    path = tmp_path / "field_registry.csv"
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=[
            "dataset", "field_path", "category", "role", "support_flag",
            "r_state_frequency", "split_patients", "observed_patients",
            "placeholder_patients", "missing_patients", "coverage",
            "value_unique_count", "v_available", "research_exclusion_reason",
        ])
        writer.writeheader()
        writer.writerow({
            "dataset": "SYNTH", "field_path": "constant", "category": "D", "role": "field",
            "support_flag": "not_applicable", "r_state_frequency": '{"missing": 4}',
            "split_patients": 4, "observed_patients": 0, "placeholder_patients": 0,
            "missing_patients": 4, "coverage": 0.0, "value_unique_count": 0,
            "v_available": "False", "research_exclusion_reason": "no_value_or_state_variation",
        })
    rows = registry_constant_stats(tmp_path, "SYNTH", pool="research")
    assert len(rows) == 1
    row = rows[0]
    assert row["snapshot_member"] is False
    assert row["full_eligible"] is False and row["r_only_eligible"] is False
    assert row["v_observed"] == 0 and row["v_mode_ratio"] is None
    assert row["full_block_reason"].startswith("registry_excluded")


def test_availability_v_uses_patient_nll() -> None:
    assert availability_v([1.0, 1.0], [2.0, 2.0]) == 0.5
    assert availability_v([2.0, 2.0], [1.0, 1.0]) == -1.0
    assert availability_v([], []) is None
