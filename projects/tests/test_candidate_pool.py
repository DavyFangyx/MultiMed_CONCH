from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from discovery.candidate_pool import (  # noqa: E402
    assert_bank_covers_pool,
    fields_for_physical_rows,
    resolve_candidate_pool,
    resolve_or_fail,
    validate_inventory_bank,
)
from discovery.inventory_bank import prompt_rv_layout  # noqa: E402


def _inventory(tmp_path: Path) -> Path:
    rows = [
        {"dataset": "TCGA-X", "field_path": "f1", "role": "field", "category": "D",
         "in_formal_dp_pool": "True", "in_research_pool": "True", "unique_count": "3",
         "mode_share": "0.2", "coverage": "1.0", "r_variable": "False"},
        {"dataset": "TCGA-X", "field_path": "f2", "role": "field", "category": "P",
         "in_formal_dp_pool": "True", "in_research_pool": "True", "unique_count": "3",
         "mode_share": "0.2", "coverage": "1.0", "r_variable": "False"},
        {"dataset": "TCGA-X", "field_path": "m1", "role": "field", "category": "M",
         "in_formal_dp_pool": "False", "in_research_pool": "True", "unique_count": "3",
         "mode_share": "0.2", "coverage": "1.0", "r_variable": "False"},
    ]
    with (tmp_path / "field_registry.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (tmp_path / "fingerprints.json").write_text(json.dumps({
        "pool_policy": {"version": "test-policy"},
        "pools": {
            "formal_dp": {"order_sha256": "formal-hash"},
            "research": {"order_sha256": "research-hash"},
        },
    }), encoding="utf-8")
    return tmp_path


def test_candidate_pool_base_and_strategy(tmp_path) -> None:
    inventory = _inventory(tmp_path)
    formal = resolve_candidate_pool("TCGA-X", inventory_dir=inventory, pool="formal")
    assert formal.fields == ("f1", "f2")
    assert formal.identity["inventory_policy_version"] == "test-policy"
    research = resolve_candidate_pool("TCGA-X", inventory_dir=inventory, pool="research")
    assert research.fields == ("f1", "f2", "m1")
    with pytest.raises(ValueError):
        resolve_candidate_pool("TCGA-X", inventory_dir=inventory, pool="bogus")

    strategy = {
        "strategy_id": "drop-f2",
        "base_pool": "formal",
        "rules": [{"rule": "R3_coverage", "threshold": 0.5}],
    }
    stats = {"f1": {"coverage": 1.0}, "f2": {"coverage": 0.1}}
    pooled = resolve_candidate_pool(
        "TCGA-X", inventory_dir=inventory, pool="formal", strategy=strategy, stats=stats
    )
    assert pooled.fields == ("f1",)
    assert pooled.strategy_fingerprint


def test_management_strategy_actually_adds_m(tmp_path) -> None:
    inventory = _inventory(tmp_path)
    base = resolve_candidate_pool("TCGA-X", inventory_dir=inventory, pool="formal")
    b_plus_m = resolve_candidate_pool(
        "TCGA-X", inventory_dir=inventory, pool="formal",
        strategy={"strategy_id": "R1", "base_pool": "formal", "include_management": True},
    )
    assert base.fields == ("f1", "f2")
    assert b_plus_m.fields == ("f1", "f2", "m1")
    assert b_plus_m.declared_management == ("m1",)
    assert b_plus_m.research_diagnostic is True


def test_statistical_strategy_requires_training_stats(tmp_path) -> None:
    inventory = _inventory(tmp_path)
    with pytest.raises(ValueError, match="training-side stats"):
        resolve_candidate_pool(
            "TCGA-X", inventory_dir=inventory, pool="formal",
            strategy={"strategy_id": "R3", "base_pool": "formal",
                      "rules": [{"rule": "R3_coverage", "threshold": 0.3}]},
        )


def test_compute_field_stats_train_side() -> None:
    from discovery.candidate_pool import compute_field_stats

    snapshot = {
        "nodes": {
            "f1": {
                "R": {"p1": "observed", "p2": "observed", "p3": "missing"},
                "V": {"p1": "a", "p2": "a"},
            },
            "f2": {
                "R": {"p1": "observed", "p2": "Unknown", "p3": "missing"},
                "V": {"p1": "x"},
            },
        }
    }
    stats = compute_field_stats(snapshot, ["p1", "p2"], ["f1", "f2"])
    assert stats["f1"]["coverage"] == 1.0
    assert stats["f1"]["unique_count"] == 1
    assert stats["f1"]["mode_share"] == 1.0
    assert stats["f2"]["coverage"] == 0.5
    assert stats["f2"]["r_variable"] is True


def test_compute_field_stats_rejects_unknown_or_duplicate_patients() -> None:
    from discovery.candidate_pool import compute_field_stats

    snapshot = {"patients": ["p1", "p2"],
                "nodes": {"f": {"R": {"p1": "observed", "p2": "observed"}, "V": {"p1": "x"}}}}
    with pytest.raises(ValueError, match="duplicates"):
        compute_field_stats(snapshot, ["p1", "p1"], ["f"])
    with pytest.raises(ValueError, match="absent"):
        compute_field_stats(snapshot, ["p1", "missing"], ["f"])


def test_strategy_can_differ_between_inner_folds() -> None:
    from common.field_policy import StrategySpec, apply_strategy
    from discovery.candidate_pool import compute_field_stats

    snapshot = {
        "patients": [f"p{i}" for i in range(10)] + ["q0", "q1"],
        "nodes": {
            "f1": {"R": {f"p{i}": "observed" for i in range(10)} |
                         {"q0": "observed", "q1": "observed"},
                   "V": {f"p{i}": "x" for i in range(10)}},
            "f2": {
                "R": {f"p{i}": "observed" for i in range(10)} |
                     {"q0": "observed", "q1": "observed"},
                # coverage 4/10 in fold A, 2/10 in fold B (q0/q1 have no V)
                "V": {f"p{i}": "y" for i in range(4)},
            },
        }
    }
    rows = [
        {"field_path": "f1", "role": "field", "category": "D",
         "in_formal_dp_pool": "True", "in_research_pool": "True"},
        {"field_path": "f2", "role": "field", "category": "D",
         "in_formal_dp_pool": "True", "in_research_pool": "True"},
    ]
    spec = StrategySpec(strategy_id="R3", base_pool="formal",
                        rules=({"rule": "R3_coverage", "threshold": 0.3},))
    fold_a = ["p0", "p1", "p2", "p3", "p4", "p5", "p6", "p7", "p8", "p9"]
    fold_b = ["p0", "p1", "p4", "p5", "p6", "p7", "p8", "p9"] + ["q0", "q1"]
    result_a = apply_strategy(spec, rows, stats=compute_field_stats(snapshot, fold_a, ["f1", "f2"]))
    result_b = apply_strategy(spec, rows, stats=compute_field_stats(snapshot, fold_b, ["f1", "f2"]))
    assert "f2" in result_a["fields"]
    assert "f2" not in result_b["fields"]


def test_bank_cover_and_physical_row_mapping() -> None:
    index = {
        "fields": ["f1", "f2", "f3"],
        "row_layout": prompt_rv_layout(["f1", "f2", "f3"]),
    }
    assert assert_bank_covers_pool(index, ["f1", "f3"]) == [0, 2]
    with pytest.raises(ValueError, match="not covered"):
        assert_bank_covers_pool(index, ["f1", "missing"])
    assert fields_for_physical_rows(index, [4, 5, 0, 1]) == ["f3", "f1"]

    onehot = {"fields": ["f1", "f2"], "column_layout": {
        "kind": "per_field_blocks", "width": 1, "rows_per_field": 1,
        "fields": {"f1": {"gate_column": 0}, "f2": {"gate_column": 0}},
    }}
    assert fields_for_physical_rows(onehot, [1, 0]) == ["f2", "f1"]


def _accepted_inventory(tmp_path: Path) -> Path:
    import hashlib

    fields = ["TCGA-X\tprimary_site", "TCGA-X\tdiagnoses[].ajcc_pathologic_stage"]
    with (tmp_path / "formal_dp_pool.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=[
            "dataset", "field_path", "role", "category",
            "in_formal_dp_pool", "in_research_pool",
        ])
        writer.writeheader()
        writer.writerow({"dataset": "TCGA-X", "field_path": "primary_site", "role": "field",
                         "category": "D", "in_formal_dp_pool": "True", "in_research_pool": "True"})
        writer.writerow({"dataset": "TCGA-X", "field_path": "diagnoses[].ajcc_pathologic_stage",
                         "role": "field", "category": "D",
                         "in_formal_dp_pool": "True", "in_research_pool": "True"})
    (tmp_path / "field_registry.csv").write_text("dataset,field_path\n", encoding="utf-8")
    order = hashlib.sha256(("\n".join(fields) + "\n").encode()).hexdigest()
    (tmp_path / "fingerprints.json").write_text(json.dumps({
        "pool_policy": {"version": "test-policy"},
        "pools": {"formal_dp": {"fields": fields, "order_sha256": order}},
    }), encoding="utf-8")
    return tmp_path


def test_validate_inventory_bank_checks_pool_membership(tmp_path) -> None:
    inventory = _accepted_inventory(tmp_path)
    index = {
        "schema": "field_bank.inventory.v2",
        "encoding_family": "prompt_rv",
        "dataset": "TCGA-X",
        "fields": ["primary_site", "diagnoses[].ajcc_pathologic_stage"],
        "inventory": {
            "inventory_dir": str(inventory),
            "inventory_pool": "formal",
            "inventory_policy_version": "test-policy",
        },
    }
    info = validate_inventory_bank(index)
    assert info["status"] == "inventory_bank"
    extra = dict(index)
    extra["fields"] = ["primary_site", "not_in_pool"]
    with pytest.raises(ValueError, match="outside the declared pool"):
        validate_inventory_bank(extra)


def test_resolve_or_fail_requires_inventory_or_explicit_legacy(tmp_path) -> None:
    inventory = _inventory(tmp_path)
    missing = argparse.Namespace(inventory=None, legacy_kept=False)
    with pytest.raises(ValueError, match="requires --inventory"):
        resolve_or_fail("TCGA-X", missing)
    legacy = argparse.Namespace(inventory=None, legacy_kept=True)
    assert resolve_or_fail("TCGA-X", legacy) is None
    args = argparse.Namespace(inventory=inventory, legacy_kept=False, pool="formal", strategy=None)
    pool = resolve_or_fail("TCGA-X", args)
    assert pool.fields == ("f1", "f2")
