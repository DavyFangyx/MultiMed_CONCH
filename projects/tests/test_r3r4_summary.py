from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from discovery.r3r4_summary import cox_breslow_nll, summarize_predictions, write_summary_bundle  # noqa: E402


def _predictions() -> list[dict]:
    rows = []
    for fold in range(2):
        patients_full = []
        patients_r = []
        for i in range(12):
            pid = f"p{fold}_{i}"
            time = float(i + 1)
            event = int(i % 3 != 0)
            risk = float(i % 4)
            patients_full.append({"patient_id": pid, "time": time, "event": event, "risk": risk})
            patients_r.append({
                "patient_id": pid, "time": time, "event": event, "risk": risk,
                "nll": 1.0 + 0.1 * (i % 3), "baseline_nll": 1.5,
            })
        rows.append({"dataset": "SYNTH", "field": "f", "model": "mlp", "view": "full",
                     "fold": fold, "patients": patients_full})
        rows.append({"dataset": "SYNTH", "field": "f", "model": "mlp", "view": "r_only",
                     "fold": fold, "patients": patients_r})
    return rows


def _support_for(rows: list[dict]) -> dict:
    out = {}
    for row in rows:
        if row["view"] != "full":
            continue
        out.setdefault(row["dataset"], {}).setdefault(str(row["fold"]), [p["patient_id"] for p in row["patients"]])
    return out


def _labels_for(rows: list[dict]) -> dict:
    out = {}
    for row in rows:
        if row["view"] != "full":
            continue
        labels = out.setdefault(row["dataset"], {})
        for patient in row["patients"]:
            labels[patient["patient_id"]] = {"time": patient["time"], "event": patient["event"]}
    return out


def test_summary_pairs_full_and_r_only_with_shared_bootstrap() -> None:
    preds = _predictions()
    rows = summarize_predictions(preds, expected_support=_support_for(preds),
                                 expected_labels=_labels_for(preds), n_bootstrap=30, seed=0)["rows"]
    assert len(rows) == 1
    row = rows[0]
    assert row["n_folds"] == 2
    assert np.isfinite(row["c_full"]) and np.isfinite(row["c_r_only"])
    assert row["c_full_ci"] is not None and row["c_r_only_ci"] is not None
    assert row["v_r_only"] is not None
    assert row["n_bootstrap_valid_c"] == 30


def test_summary_bundle_and_plot_status(tmp_path) -> None:
    stats = [{"dataset": "SYNTH", "field": "f", "coverage": 0.7, "v_mode_ratio": 0.9}]
    preds = _predictions()
    summary = write_summary_bundle(preds, tmp_path, stats_rows=stats,
                                   expected_support=_support_for(preds),
                                   expected_labels=_labels_for(preds), n_bootstrap=10, seed=1)
    assert summary["status"] in {"complete", "partial"}
    assert (tmp_path / "prediction_summary.csv").is_file()
    assert (tmp_path / "summary.json").is_file()
    assert summary["figures"]["status"] in {"complete", "partial", "not_applicable"}


def test_cox_breslow_nll_is_finite_for_supported_event_times() -> None:
    values = cox_breslow_nll(
        [1.0, 2.0, 3.0, 4.0], [1, 0, 1, 1], [0.1, 0.2, 0.3, 0.4],
        [2.0, 3.0, 4.0], [0, 1, 1], [0.2, 0.3, 0.4],
    )
    assert len(values) == 3
    assert all(np.isfinite(value) for value in values)


def _two_fold_balanced() -> list[dict]:
    rows = []
    for fold in range(2):
        full = []
        r = []
        for i in range(15):
            pid = f"q{fold}_{i}"
            item = {"patient_id": pid, "time": 1.0 + i + 100.0 * fold,
                    "event": 1, "risk": -float(i + 1) + 1000.0 * fold}
            full.append(item)
            r.append({**item, "nll": 1.0, "baseline_nll": 1.5})
        rows.append({"dataset": "S", "field": "f", "model": "m", "view": "full", "fold": fold, "patients": full})
        rows.append({"dataset": "S", "field": "f", "model": "m", "view": "r_only", "fold": fold, "patients": r})
    return rows


def test_bootstrap_uses_fold_mean_not_pooled_risk_scale() -> None:
    preds = _two_fold_balanced()
    summary = summarize_predictions(preds, expected_support=_support_for(preds),
                                    expected_labels=_labels_for(preds), n_bootstrap=100, seed=0)
    row = summary["rows"][0]
    assert row["c_full"] == 1.0 and row["c_r_only"] == 1.0
    assert row["c_full_ci"][0] > 0.9 and row["c_r_only_ci"][0] > 0.9
    assert row["c_full_folds"] == [1.0, 1.0]


def test_full_only_row_is_retained() -> None:
    rows = [row for row in _two_fold_balanced() if row["view"] == "full"]
    summary = summarize_predictions(rows, expected_support=_support_for(rows),
                                    expected_labels=_labels_for(rows), n_bootstrap=5, seed=0)
    assert len(summary["rows"]) == 1
    row = summary["rows"][0]
    assert row["c_full"] == 1.0
    assert row["c_r_only"] is None
    assert row["r_only_status"] == "not_available"


def test_missing_patient_or_outcome_conflict_hard_fails() -> None:
    rows = _two_fold_balanced()
    r_row = next(row for row in rows if row["view"] == "r_only")
    r_row["patients"].pop()
    with pytest.raises(ValueError, match="support mismatch|support differs"):
        summarize_predictions(rows, expected_support=_support_for(rows),
                              expected_labels=_labels_for(rows), n_bootstrap=2, seed=0)


def test_missing_nll_does_not_fall_back_to_subset_v() -> None:
    rows = _two_fold_balanced()
    r_row = next(row for row in rows if row["view"] == "r_only")
    del r_row["patients"][0]["nll"]
    row = summarize_predictions(rows, expected_support=_support_for(rows),
                                expected_labels=_labels_for(rows), n_bootstrap=2, seed=0)["rows"][0]
    assert row["v_r_only"] is None
    assert row["v_status"] == "not_estimable"


def test_expected_support_rejects_missing_patient() -> None:
    rows = _two_fold_balanced()
    expected = {"S": {"folds": {0: [], 1: []}}}
    with pytest.raises(ValueError, match="support mismatch"):
        summarize_predictions(rows, expected_labels=_labels_for(rows), n_bootstrap=2,
                              seed=0, expected_support=expected)


def test_cox_grid_nll_hand_calculable_event_censor_ties() -> None:
    edges = [1.0, 3.0, float("inf")]
    event_nll = cox_breslow_nll([1.0, 3.0], [1, 1], [0.0, 0.0], [2.0], [1], [0.0], edges=edges)
    s0, s_half = 1.0, np.exp(-0.5)
    assert np.isclose(event_nll[0], -np.log(s0 - s_half))
    censor_nll = cox_breslow_nll([1.0, 3.0], [1, 1], [0.0, 0.0], [2.0], [0], [0.0], edges=edges)
    assert np.isclose(censor_nll[0], -np.log(s_half))
    boundary = cox_breslow_nll([1.0, 3.0], [1, 1], [0.0, 0.0], [3.0], [1], [0.0], edges=edges)
    assert np.isclose(boundary[0], -np.log(np.exp(-0.5) - np.exp(-1.5)))
    tied = cox_breslow_nll([1.0, 1.0], [1, 1], [0.0, 0.0], [1.0], [1], [0.0],
                           edges=[2.0, float("inf")])
    assert np.isclose(tied[0], -np.log(1.0 - np.exp(-1.0)))
    with pytest.raises(ValueError, match="no training events"):
        cox_breslow_nll([1.0], [0], [0.0], [1.0], [1], [0.0], edges=[1.0, float("inf")])


def test_public_bundle_rejects_missing_expected_fold(tmp_path) -> None:
    full = _predictions()
    expected = _support_for(full)
    missing = [row for row in full if row["fold"] == 0]
    with pytest.raises(ValueError, match="fold support differs"):
        write_summary_bundle(missing, tmp_path, expected_support=expected,
                             expected_labels=_labels_for(missing), n_bootstrap=2, seed=0)


def test_figures_accept_ci_outside_point_and_unestimable_c(tmp_path) -> None:
    from discovery.r3r4_summary import make_figures
    rows = [
        {"dataset": "S", "field": "a", "model": "mlp", "category": "D",
         "n_folds": 1, "coverage": 0.5, "v_mode_ratio": 0.96,
         "c_full": 0.4, "c_full_ci": [0.5, 0.6], "c_r_only": None,
         "c_r_only_ci": None, "minority_support": 3},
        {"dataset": "S", "field": "b", "model": "mlp", "category": "D",
         "n_folds": 1, "coverage": 0.6, "v_mode_ratio": 0.96,
         "c_full": None, "c_full_ci": None, "c_r_only": 0.6,
         "c_r_only_ci": [0.5, 0.7], "minority_support": None},
    ]
    result = make_figures(rows, tmp_path)
    assert result["status"] in {"complete", "partial", "not_applicable"}


def test_cox_rejects_nonbinary_event_and_duplicate_edges_do_not_crash() -> None:
    with pytest.raises(ValueError, match="0/1"):
        cox_breslow_nll([1.0], [2], [0.0], [1.0], [1], [0.0], edges=[1.0, float("inf")])
    values = cox_breslow_nll([1.0, 2.0], [1, 1], [0.0, 0.0], [1.5], [1], [0.0],
                             edges=[1.0, 1.0, float("inf")])
    assert len(values) == 1


def test_expected_labels_mismatch_hard_fails() -> None:
    preds = _predictions()
    support = _support_for(preds)
    labels = {"SYNTH": {p["patient_id"]: {"time": p["time"], "event": p["event"]}
                        for p in preds[0]["patients"]}}
    labels["SYNTH"][preds[0]["patients"][0]["patient_id"]]["time"] = 999.0
    with pytest.raises(ValueError, match="outcome mismatch"):
        summarize_predictions(preds, expected_support=support, expected_labels=labels,
                              n_bootstrap=2, seed=0)


def test_expected_label_event_must_be_binary_not_int_cast() -> None:
    preds = _predictions()
    labels = _labels_for(preds)
    labels["SYNTH"][preds[0]["patients"][0]["patient_id"]]["event"] = 1.9
    with pytest.raises(ValueError, match="event must be exactly 0/1"):
        summarize_predictions(preds, expected_support=_support_for(preds), expected_labels=labels,
                              n_bootstrap=2, seed=0)
