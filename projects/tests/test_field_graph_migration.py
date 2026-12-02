from __future__ import annotations

import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from field_graph.cli import expand_estimands  # noqa: E402
from field_graph.migration import build_migration_rows, build_tss_group_folds  # noqa: E402
from field_graph.summary import summarize_shared_bootstrap  # noqa: E402


def _snapshot(centers: dict[str, int]) -> dict:
    patients = []
    labels = {}
    event_index = 0
    for center, count in centers.items():
        for index in range(count):
            pid = f"TCGA-{center}-{index:04d}"
            patients.append(pid)
            labels[pid] = {"time": float(index + 1), "event": int(event_index % 2 == 0)}
            event_index += 1
    return {"dataset": "SYNTHETIC", "patients": patients, "labels": labels, "nodes": {}}


def test_center_exclusive_folds_cover_patients_and_keep_large_center_alone() -> None:
    snapshot = _snapshot({"AA": 20, "BB": 2, "CC": 2, "DD": 2, "EE": 2, "FF": 2})
    result = build_tss_group_folds(snapshot, n_folds=5, large_center_share=0.25,
                                   large_center_min_patients=100)
    assert result["status"] == "complete"
    assert result["large_centers"] == ["AA"]
    assert len(result["folds"]) == 5
    seen = set()
    for fold in result["folds"]:
        assert not (seen & set(fold["test"]))
        seen |= set(fold["test"])
        assert set(fold["train"]) == set(snapshot["patients"]) - set(fold["test"])
        assert fold["test_centers"]
    assert seen == set(snapshot["patients"])
    large_fold = next(fold for fold in result["folds"] if "AA" in fold["test_centers"])
    assert large_fold["test_centers"] == ["AA"]


def test_center_grouping_reports_not_applicable() -> None:
    one_center = _snapshot({"AA": 10})
    result = build_tss_group_folds(one_center, n_folds=5)
    assert result["status"] == "not_applicable"


def test_migration_rows_align_regular_and_grouped_patients() -> None:
    snapshot = _snapshot({"AA": 2, "BB": 2})
    ids = ["TCGA-AA-0000", "TCGA-AA-0001", "TCGA-BB-0000", "TCGA-BB-0001"]
    labels = snapshot["labels"]
    regular = {"patients": [
        {"patient_id": pid, "time": labels[pid]["time"], "event": labels[pid]["event"],
         "fold": str(i % 2), "risk_true": 0.9 - i * 0.1, "nll_true": 1.0 + i * 0.1, "nll_null": 2.0}
        for i, pid in enumerate(ids)
    ]}
    grouped = {"patients": [
        {"patient_id": pid, "time": labels[pid]["time"], "event": labels[pid]["event"],
         "fold": str(i % 2), "risk_true": 0.8 - i * 0.1, "nll_true": 1.1 + i * 0.1, "nll_null": 2.1}
        for i, pid in enumerate(ids)
    ]}
    rows = build_migration_rows(snapshot, regular, grouped, target="field:V", condition_set="Sstar")
    assert [row["migration_score"] for row in rows] == ["cindex", "v"]
    first = rows[0]["patients"][0]
    assert first["fold_regular"] == "0"
    assert first["fold_grouped"] == "0"
    assert first["risk_regular"] == 0.9
    assert first["risk_grouped"] == 0.8
    assert first["nll_null_grouped"] == 2.1


def test_migration_rows_enter_shared_bootstrap() -> None:
    snapshot = _snapshot({"AA": 2, "BB": 2})
    ids = ["TCGA-AA-0000", "TCGA-AA-0001", "TCGA-BB-0000", "TCGA-BB-0001"]
    labels = snapshot["labels"]
    regular = {"patients": [
        {"patient_id": pid, "time": labels[pid]["time"], "event": labels[pid]["event"],
         "fold": str(i % 2), "risk_true": 0.9 - i * 0.1, "nll_true": 1.0 + i * 0.1, "nll_null": 2.0}
        for i, pid in enumerate(ids)
    ]}
    grouped = {"patients": [
        {"patient_id": pid, "time": labels[pid]["time"], "event": labels[pid]["event"],
         "fold": str(i % 2), "risk_true": 0.8 - i * 0.1, "nll_true": 1.1 + i * 0.1, "nll_null": 2.1}
        for i, pid in enumerate(ids)
    ]}
    rows = build_migration_rows(snapshot, regular, grouped, target="field:V", condition_set="Sstar")
    summary = summarize_shared_bootstrap(rows, n_bootstrap=20, seed=0)
    assert summary["status"] in {"complete", "partial"}  # tiny fixture may lack estimable pairs
    assert {row["estimand"] for row in summary["rows"]} == {"migration"}
    assert {row["migration_score"] for row in summary["rows"]} == {"cindex", "v"}


def test_migration_rows_reject_missing_duplicate_and_outcome_mismatch() -> None:
    snapshot = _snapshot({"AA": 2, "BB": 2})
    ids = ["TCGA-AA-0000", "TCGA-AA-0001", "TCGA-BB-0000", "TCGA-BB-0001"]
    labels = snapshot["labels"]
    base = [
        {"patient_id": pid, "time": labels[pid]["time"], "event": labels[pid]["event"],
         "fold": str(i % 2), "risk_true": 0.5, "nll_true": 1.0, "nll_null": 2.0}
        for i, pid in enumerate(ids)
    ]
    with pytest.raises(ValueError, match="do not cover the snapshot patient set"):
        build_migration_rows(snapshot, {"patients": base[:3]}, {"patients": base[:3]},
                             target="field:V", condition_set="Sstar")
    duplicate = [base[0], base[0], *base[1:]]
    with pytest.raises(ValueError, match="duplicate patients"):
        build_migration_rows(snapshot, {"patients": duplicate}, {"patients": base},
                             target="field:V", condition_set="Sstar")
    wrong_time = [dict(base[0], time=99.0), *base[1:]]
    with pytest.raises(ValueError, match="time disagrees with snapshot"):
        build_migration_rows(snapshot, {"patients": wrong_time}, {"patients": base},
                             target="field:V", condition_set="Sstar")
    wrong_event = [dict(base[0], event=2), *base[1:]]
    with pytest.raises(ValueError, match="event must be exactly 0/1"):
        build_migration_rows(snapshot, {"patients": wrong_event}, {"patients": base},
                             target="field:V", condition_set="Sstar")
    missing_event = [dict(base[0]), *base[1:]]
    missing_event[0].pop("event")
    with pytest.raises(ValueError, match="event is missing"):
        build_migration_rows(snapshot, {"patients": missing_event}, {"patients": base},
                             target="field:V", condition_set="Sstar")


def test_expand_estimands_preserves_migration_rows() -> None:
    rows = [
        {"dataset": "SYN", "field": "f", "node_kind": "V", "condition_set": "Sstar",
         "score": "migration", "estimand": "migration", "migration_score": "cindex",
         "three_arm": False, "row_id": "m1", "patients": [{"patient_id": "p1"}]},
        {"dataset": "SYN", "field": "f", "node_kind": "V", "condition_set": "Sstar",
         "score": "migration", "estimand": "migration", "migration_score": "v",
         "three_arm": False, "row_id": "m2", "patients": [{"patient_id": "p1"}]},
    ]
    expanded = expand_estimands({"status": "complete", "rows": rows})
    assert len(expanded) == 2
    assert {row["estimand"] for row in expanded} == {"migration"}
    assert {row["migration_score"] for row in expanded} == {"cindex", "v"}
    assert {row["row_id"] for row in expanded} == {"m1", "m2"}
    with pytest.raises(ValueError, match="incomplete"):
        expand_estimands({"status": "partial", "rows": rows})
