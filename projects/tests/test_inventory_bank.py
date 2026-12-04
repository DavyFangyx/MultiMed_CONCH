from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from discovery.inventory_bank import (  # noqa: E402
    assert_onehot_layout,
    assert_prompt_layout,
    bank_fingerprint,
    field_column_map,
    field_row_map,
    onehot_rows_from_encoder,
    onehot_rv_layout,
    physical_rows,
    prompt_patient_matrix,
    prompt_rv_layout,
    rv_content_sha256,
    select_fields,
    verify_snapshot_manifest,
    verify_source_snapshot,
)
from field_graph.prediction import fit_onehot_encoder  # noqa: E402


def _snapshot() -> dict:
    return {
        "dataset": "SYNTHETIC-RV",
        "patients": ["p1", "p2", "p3"],
        "fields": {"f1": {"category": "D"}, "f2": {"category": "D"}},
        "nodes": {
            "f1": {
                "R": {"p1": "observed", "p2": "Unknown", "p3": "missing"},
                "V": {"p1": "1.0", "p2": "2.0"},
            },
            "f2": {
                "R": {"p1": "observed", "p2": "Not Reported", "p3": "missing"},
                "V": {},
            },
        },
        "labels": {pid: {"time": float(i + 1), "event": 1} for i, pid in enumerate(("p1", "p2", "p3"))},
        "folds": [{"fold": 0, "train": ["p1", "p2"], "test": ["p3"]}],
    }


def test_prompt_layout_maps_logical_fields_to_two_rows() -> None:
    layout = prompt_rv_layout(["f1", "f2"])
    assert layout["n_rows"] == 4
    index = {"fields": ["f1", "f2"], "n_fields": 2, "row_layout": layout}
    assert_prompt_layout(index)
    assert field_row_map(index, ["f1"]) == [0, 1]
    assert field_row_map(index, ["f2", "f1"]) == [2, 3, 0, 1]
    with pytest.raises(ValueError):
        field_row_map(index, ["missing"])


def test_prompt_patient_matrix_keeps_r_and_zero_v_slot() -> None:
    features = {
        "f1:R": {"p1": [1.0, 0.0], "p2": [0.0, 1.0], "p3": [1.0, 1.0]},
        "f1:V": {"p1": [0.5, 0.5], "p2": [0.2, 0.2]},
        "f2:R": {"p1": [1.0, 0.0], "p2": [0.0, 1.0], "p3": [1.0, 1.0]},
    }
    matrix, mask = prompt_patient_matrix(features, ["f1", "f2"], "p1")
    assert matrix.shape == (4, 2)
    np.testing.assert_allclose(matrix[0], [1.0, 0.0])
    np.testing.assert_allclose(matrix[1], [0.5, 0.5])
    assert mask.tolist() == [True, True, True, False]
    # R-only field keeps its R row; the V slot is exactly zero and masked.
    np.testing.assert_allclose(matrix[3], [0.0, 0.0])

    matrix_p2, mask_p2 = prompt_patient_matrix(features, ["f1", "f2"], "p2")
    assert mask_p2.tolist() == [True, True, True, False]
    # f2 V is absent for every patient.
    np.testing.assert_allclose(matrix_p2[3], [0.0, 0.0])


def test_onehot_layout_has_r_block_v_block_and_gate() -> None:
    snapshot = _snapshot()
    encoder = fit_onehot_encoder(snapshot, ["p1", "p2"], fields=["f1", "f2"])
    layout = onehot_rv_layout(encoder)
    index = {
        "fields": ["f1", "f2"],
        "n_fields": 2,
        "column_layout": layout,
    }
    assert_onehot_layout(index)
    columns = field_column_map(index, ["f1", "f2"])
    assert columns["f1"]["r_offset"] == 0
    assert columns["f1"]["v_offset"] == columns["f1"]["r_width"]
    assert columns["f1"]["gate_column"] == columns["f1"]["r_width"] + columns["f1"]["v_width"]

    rows, gates = onehot_rows_from_encoder(encoder, layout, snapshot, ["p1", "p2", "p3"])
    assert rows.shape == (3, 2, layout["width"])
    assert gates.tolist() == [[True, False], [True, False], [False, False]]
    # Gate is a physical matrix column equal to v_mask for every patient/field.
    for field_index, field in enumerate(["f1", "f2"]):
        gate_column = columns[field]["gate_column"]
        np.testing.assert_allclose(
            rows[:, field_index, gate_column], gates[:, field_index].astype(np.float32)
        )
    # R block is always active; V block is zero for the R-only field.
    assert rows[0, 0, 0:columns["f1"]["r_width"]].sum() == 1.0
    assert rows[:, 1, columns["f2"]["v_offset"]:columns["f2"]["gate_column"]].sum() == 0.0
    # Missing V leaves the whole V block zero and gate 0.
    assert rows[2, 0, columns["f1"]["v_offset"]:columns["f1"]["gate_column"]].sum() == 0.0


def test_physical_rows_and_fingerprint_depend_on_layout() -> None:
    prompt_index = {
        "schema": "field_bank.inventory.v1",
        "encoding": "prompt",
        "encoding_family": "prompt_rv",
        "fields": ["f1", "f2"],
        "n_fields": 2,
        "row_layout": prompt_rv_layout(["f1", "f2"]),
    }
    assert physical_rows(prompt_index, ["f1"]) == [0, 1]
    assert physical_rows(prompt_index, ["f2", "f1"]) == [2, 3, 0, 1]

    onehot_index = dict(prompt_index)
    onehot_index.update({
        "encoding": "onehot",
        "encoding_family": "onehot_rv",
        "rows_per_field": 1,
        "n_rows": 2,
        "column_layout": {"kind": "per_field_blocks", "width": 1, "rows_per_field": 1,
                          "fields": {"f1": {"gate_column": 0}, "f2": {"gate_column": 0}}},
    })
    onehot_index.pop("row_layout", None)
    assert physical_rows(onehot_index, ["f2", "f1"]) == [1, 0]

    # Layout is part of the identity: same fields, different physical rows.
    assert bank_fingerprint(prompt_index) != bank_fingerprint(onehot_index)
    legacy = {"fields": ["f1", "f2"]}
    assert bank_fingerprint(legacy) == bank_fingerprint({"fields": ["f1", "f2"], "encoding": "prompt"})


def test_select_fields_uses_snapshot_order() -> None:
    fields = ["f1", "f2", "f3"]
    assert select_fields(fields, "f3,f1", allow_partial=True) == ["f1", "f3"]
    assert select_fields(fields, None) == fields
    with pytest.raises(ValueError, match="absent"):
        select_fields(fields, "f3,missing", allow_partial=True)


def test_bank_fingerprint_covers_prompt_patient_and_fit_identity() -> None:
    base = {
        "schema": "field_bank.inventory.v2",
        "encoding_protocol_version": "rv2",
        "encoding": "prompt",
        "encoding_family": "prompt_rv",
        "fields": ["f1"],
        "patients_sha256": "p",
        "content_sha256": "v",
        "prompt_sha256": "q",
        "ckpt_sha256": "c",
        "row_layout": prompt_rv_layout(["f1"]),
    }
    fingerprint = bank_fingerprint(base)
    for key, value in (
        ("prompt_sha256", "q2"),
        ("patients_sha256", "p2"),
        ("content_sha256", "v2"),
        ("ckpt_sha256", "c2"),
    ):
        changed = dict(base)
        changed[key] = value
        assert bank_fingerprint(changed) != fingerprint

    onehot = {
        "schema": "field_bank.inventory.v2",
        "encoding_protocol_version": "rv2",
        "encoding": "onehot",
        "encoding_family": "onehot_rv",
        "fields": ["f1"],
        "patients_sha256": "p",
        "fit_patients_sha256": "fit",
        "encoder_sha256": "enc",
        "column_layout": {"kind": "per_field_blocks", "width": 1, "rows_per_field": 1,
                          "fields": {"f1": {"gate_column": 0}}},
    }
    other_fit = dict(onehot)
    other_fit["encoder_sha256"] = "enc2"
    assert bank_fingerprint(onehot) != bank_fingerprint(other_fit)


def test_rv_content_hash_binds_non_fit_patient_values() -> None:
    snapshot = _snapshot()
    fields = ["f1", "f2"]
    patients = ["p1", "p2", "p3"]
    before = rv_content_sha256(snapshot, fields, patients)
    # Change only p3's V, which is not in the encoder fit patients p1/p2.
    snapshot["nodes"]["f1"]["V"]["p3"] = "9.9"
    after = rv_content_sha256(snapshot, fields, patients)
    assert after != before


def test_verify_snapshot_manifest_rejects_changed_snapshot(tmp_path) -> None:
    import hashlib
    import json as jsonlib

    snapshot = _snapshot()
    snapshot["pool"] = "research"
    snapshot["provenance"] = {
        "inventory_pool": "research",
        "inventory_pool_order_sha256": "pool",
    }
    path = tmp_path / "snapshot.json"
    path.write_text(jsonlib.dumps(snapshot), encoding="utf-8")
    fields = [str(field) for field in snapshot["fields"]]
    order = hashlib.sha256(
        ("\n".join(f"SYNTHETIC-RV\t{field}" for field in fields) + "\n").encode()
    ).hexdigest()
    manifest = {"pools": {"research": {"SYNTHETIC-RV": {
        "snapshot_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "field_order_sha256": order,
        "inventory_pool_order_sha256": "pool",
    }}}}
    verify_snapshot_manifest(path, snapshot, manifest)

    # Only one non-fit patient's V changes: the snapshot file hash must fail.
    snapshot["nodes"]["f1"]["V"]["p3"] = "9.9"
    path.write_text(jsonlib.dumps(snapshot), encoding="utf-8")
    with pytest.raises(ValueError, match="snapshot file hash disagrees"):
        verify_snapshot_manifest(path, snapshot, manifest)


def test_verify_source_snapshot_rejects_rv_gate_violation() -> None:
    patients = [f"P{i}" for i in range(10)]
    snapshot = {
        "dataset": "TCGA-TEST",
        "patients": patients,
        "fields": {"primary_site": {"category": "D"}},
        "nodes": {
            "primary_site": {
                "R": {pid: ("missing" if pid == patients[0] else "observed") for pid in patients},
                # V exists for a patient whose R says missing.
                "V": {patients[0]: "value"},
            }
        },
        "labels": {pid: {"time": float(i + 1), "event": 1} for i, pid in enumerate(patients)},
        "folds": [
            {"fold": fold, "train": [pid for i, pid in enumerate(patients) if i % 5 != fold],
             "test": [pid for i, pid in enumerate(patients) if i % 5 == fold]}
            for fold in range(5)
        ],
        "provenance": {
            "inventory_policy_version": "test-policy",
            "inventory_dir": "/nonexistent",
            "inventory_pool": "formal",
            "inventory_fields": ["primary_site"],
        },
    }
    with pytest.raises(ValueError, match="preflight failed"):
        verify_source_snapshot(snapshot, expected_policy_version="test-policy")


def test_load_field_bank_reads_inventory_encoding_from_index(tmp_path) -> None:
    from greedy.data import load_field_bank

    root = tmp_path / "onehot_inventory" / "policy" / "rv2" / "formal" / "fold0" / "landmark_0"
    (root / "embeddings" / "pt").mkdir(parents=True)
    (root / "field_index.json").write_text(__import__("json").dumps({
        "schema": "field_bank.inventory.v2",
        "encoding": "onehot",
        "encoding_family": "onehot_rv",
        "fields": ["f1"],
        "n_fields": 1,
    }), encoding="utf-8")
    loaded = load_field_bank(root)
    assert loaded["encoding"] == "onehot"


def test_evaluate_resolves_physical_rows_for_prompt_bank(tmp_path) -> None:
    clinic_root = PROJECT_ROOT / "Clinic_Analyzer"
    if str(clinic_root) not in sys.path:
        sys.path.insert(0, str(clinic_root))
    from evaluate import resolve_field_indices

    fields = ["primary_site", "diagnoses[].ajcc_pathologic_stage"]
    # Legacy-style index (no inventory schema) to exercise physical row mapping
    # without needing a full accepted-inventory fixture.
    index = {
        "encoding": "prompt",
        "fields": fields,
        "n_fields": len(fields),
        "row_layout": prompt_rv_layout(fields),
    }
    (tmp_path / "field_index.json").write_text(__import__("json").dumps(index), encoding="utf-8")
    clinic_dir = tmp_path / "embeddings" / "pt"
    clinic_dir.mkdir(parents=True)
    template = tmp_path / "template.json"
    template.write_text(__import__("json").dumps({"fields": [fields[1]]}), encoding="utf-8")

    idx, keep, fp = resolve_field_indices(str(clinic_dir), field_template=str(template))
    assert keep == [fields[1]]
    assert idx == [2, 3]  # stage R and V rows, not logical field index 1
    assert fp is None


def test_onehot_fit_sets_are_fold_internal() -> None:
    snapshot = _snapshot()
    fields = ["f1", "f2"]
    fold_a = fit_onehot_encoder(snapshot, ["p1"], fields=fields)
    fold_b = fit_onehot_encoder(snapshot, ["p2"], fields=fields)
    layout_a = onehot_rv_layout(fold_a)
    layout_b = onehot_rv_layout(fold_b)
    rows_a, _ = onehot_rows_from_encoder(fold_a, layout_a, snapshot, ["p3"])
    rows_b, _ = onehot_rows_from_encoder(fold_b, layout_b, snapshot, ["p3"])
    # p3's R state was never fitted in either fold; both map it to __OTHER__.
    # The fitted vocab/scaling must still differ between the two training sets.
    assert fold_a["fields"][0]["r_categories"] != fold_b["fields"][0]["r_categories"]
    assert fold_a["fields"][0]["v_stats"] != fold_b["fields"][0]["v_stats"]
    assert rows_a.shape == rows_b.shape


def test_onehot_transform_does_not_extend_vocabulary() -> None:
    snapshot = _snapshot()
    encoder = fit_onehot_encoder(snapshot, ["p1", "p2"], fields=["f1", "f2"])
    before = repr(encoder)
    layout = onehot_rv_layout(encoder)
    rows, gates = onehot_rows_from_encoder(encoder, layout, snapshot, ["p3"])
    assert repr(encoder) == before
    # p3's R state "missing" was not in training; it maps to __OTHER__.
    f1 = layout["fields"]["f1"]
    r_block = rows[0, 0, f1["r_offset"]:f1["r_offset"] + f1["r_width"]]
    assert r_block.sum() == 1.0
    assert r_block[-1] == 1.0  # __OTHER__ is the last R category
    assert not gates[0, 0]
