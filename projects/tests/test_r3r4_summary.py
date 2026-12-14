from __future__ import annotations

import json
import multiprocessing
import sys
from concurrent.futures import ProcessPoolExecutor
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


def _dup_field(rows: list[dict], field: str, model: str | None = None) -> list[dict]:
    out = []
    for row in rows:
        item = dict(row)
        item["field"] = field
        if model is not None:
            item["model"] = model
        out.append(item)
    return out


def test_shared_bootstrap_across_fields_models_and_views() -> None:
    base = _predictions()
    rows = base + _dup_field(base, "g") + _dup_field(base, "h", model="snn")
    summary = summarize_predictions(rows, expected_support=_support_for(base),
                                    n_bootstrap=40, seed=0)
    by = {(r["field"], r["model"]): r for r in summary["rows"]}
    f_mlp, g_mlp, h_snn = by[("f", "mlp")], by[("g", "mlp")], by[("h", "snn")]
    assert f_mlp["c_full_ci"] == g_mlp["c_full_ci"] == h_snn["c_full_ci"]
    assert f_mlp["c_r_only_ci"] == g_mlp["c_r_only_ci"] == h_snn["c_r_only_ci"]
    # Full/R-only use the same patient indices inside each field.
    assert f_mlp["c_full_ci"] == f_mlp["c_r_only_ci"]


def test_formal_bootstrap_defaults_are_2000_seed0() -> None:
    from discovery.r3r4_summary import DEFAULT_BOOTSTRAP, DEFAULT_SEED

    assert DEFAULT_BOOTSTRAP == 2000
    assert DEFAULT_SEED == 0


def test_bootstrap_is_within_fold_event_stratified_and_paired(monkeypatch) -> None:
    import discovery.r3r4_summary as summary_module

    preds = _predictions()
    event_by_patient = {
        patient["patient_id"]: int(patient["event"])
        for row in preds if row["view"] == "full"
        for patient in row["patients"]
    }
    calls: list[list[str]] = []
    original = summary_module._cindex

    def recording(patients):
        calls.append([str(patient["patient_id"]) for patient in patients])
        return original(patients)

    monkeypatch.setattr(summary_module, "_cindex", recording)
    n_bootstrap = 5
    summary = summary_module.summarize_predictions(
        preds, expected_support=_support_for(preds),
        expected_labels=_labels_for(preds), n_bootstrap=n_bootstrap, seed=0,
    )
    assert summary["bootstrap_scheme"] == "within_fold_event_censor_stratified_paired"
    # Point estimates happen before the bootstrap; the last n_bootstrap x
    # fold x view calls are the formal-entry resamples.
    boot_calls = calls[-n_bootstrap * 2 * 2:]
    assert len(boot_calls) == n_bootstrap * 2 * 2
    for replicate in range(n_bootstrap):
        for fold in range(2):
            full_ids = boot_calls[(replicate * 2 + fold) * 2]
            r_ids = boot_calls[(replicate * 2 + fold) * 2 + 1]
            assert sorted(full_ids) == sorted(r_ids)
            assert len(full_ids) == 12
            assert sum(event_by_patient[pid] for pid in full_ids) == 8
            assert sum(1 - event_by_patient[pid] for pid in full_ids) == 4


def test_bootstrap_single_layer_fold_preserves_its_count(monkeypatch) -> None:
    import discovery.r3r4_summary as summary_module

    preds = _predictions()
    for row in preds:
        event = 1 if row["fold"] == 0 else 0
        for patient in row["patients"]:
            patient["event"] = event
    event_by_patient = {
        patient["patient_id"]: int(patient["event"])
        for row in preds if row["view"] == "full"
        for patient in row["patients"]
    }
    calls: list[list[str]] = []
    original = summary_module._cindex

    def recording(patients):
        calls.append([str(patient["patient_id"]) for patient in patients])
        return original(patients)

    monkeypatch.setattr(summary_module, "_cindex", recording)
    n_bootstrap = 3
    summary_module.summarize_predictions(
        preds, expected_support=_support_for(preds),
        expected_labels=_labels_for(preds), n_bootstrap=n_bootstrap, seed=0,
    )
    boot_calls = calls[-n_bootstrap * 2 * 2:]
    for replicate in range(n_bootstrap):
        for fold, expected_event in ((0, 1), (1, 0)):
            full_ids = boot_calls[(replicate * 2 + fold) * 2]
            r_ids = boot_calls[(replicate * 2 + fold) * 2 + 1]
            assert sorted(full_ids) == sorted(r_ids)
            assert len(full_ids) == 12
            assert all(event_by_patient[pid] == expected_event for pid in full_ids)


def test_exp2_runner_requires_current_protocol_marker(tmp_path) -> None:
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "exp2_readout_run_protocol",
        PROJECT_ROOT / "scripts" / "exp2_readout_run_20261212.py",
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.OUT = tmp_path
    row = {"run_name": "r", "model": "mlp"}
    directory = tmp_path / "runs" / "r" / "mlp"
    directory.mkdir(parents=True)
    for fold in range(5):
        (directory / f"split_{fold}_results.pkl").write_bytes(b"x")
    (directory / "exp2_task.json").write_text(json.dumps({}), encoding="utf-8")
    assert module.is_complete(row) is False
    (directory / "exp2_task.json").write_text(
        json.dumps({"protocol": module.TASK_PROTOCOL}), encoding="utf-8")
    assert module.is_complete(row) is True


_WORKER_EXP2_MODULE = None


def _worker_exp2_out_root(_):
    return str(_WORKER_EXP2_MODULE.OUT)


def test_exp2_summarize_out_root_reaches_process_worker(tmp_path) -> None:
    global _WORKER_EXP2_MODULE
    module = _exp2_module()
    _WORKER_EXP2_MODULE = module
    module.OUT = tmp_path / "parent"
    try:
        with ProcessPoolExecutor(
                max_workers=1,
                mp_context=multiprocessing.get_context("fork"),
                initializer=module._set_out_root,
                initargs=(str(tmp_path / "worker"),)) as pool:
            observed = pool.submit(_worker_exp2_out_root, None).result()
        assert observed == str(tmp_path / "worker")
    finally:
        _WORKER_EXP2_MODULE = None


def test_exp2_summarize_requires_current_protocol_marker(tmp_path) -> None:
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "exp2_readout_summarize_protocol",
        PROJECT_ROOT / "scripts" / "exp2_readout_summarize_20261212.py",
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.OUT = tmp_path
    directory = tmp_path / "runs" / "r" / "mlp"
    directory.mkdir(parents=True)
    for fold in range(5):
        (directory / f"split_{fold}_results.pkl").write_bytes(b"x")
    (directory / "exp2_task.json").write_text(json.dumps({}), encoding="utf-8")
    assert module.completed_tasks({"r": {}}) == {}
    (directory / "exp2_task.json").write_text(
        json.dumps({"protocol": module.TASK_PROTOCOL}), encoding="utf-8")
    assert module.completed_tasks({"r": {}}) == {"r": directory}


def test_exp2_summary_cache_requires_stratified_bootstrap(tmp_path, monkeypatch) -> None:
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "exp2_readout_summarize_cache",
        PROJECT_ROOT / "scripts" / "exp2_readout_summarize_20261212.py",
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.OUT = tmp_path
    out_dir = tmp_path / "tag" / "SYNTH"
    out_dir.mkdir(parents=True)
    summary_path = out_dir / "summary.json"

    summary_path.write_text(json.dumps({
        "support_contract": "expected_support_v1",
    }), encoding="utf-8")
    stale = module.summarize_dataset("SYNTH", [], "tag", False)
    assert stale.get("status") == "skipped"
    assert stale.get("_reused") is not True

    summary_path.write_text(json.dumps({
        "support_contract": "expected_support_v1",
        "bootstrap_scheme": module.FORMAL_BOOTSTRAP_SCHEME,
        "protocol": module.TASK_PROTOCOL,
        "encoding": module.TASK_ENCODING,
        "vocab_scope": "full_cohort",
    }), encoding="utf-8")
    fresh = module.summarize_dataset("SYNTH", [], "tag", False)
    assert fresh.get("_reused") is True


def test_exp2_summary_cache_rejects_missing_model(tmp_path) -> None:
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "exp2_readout_summarize_model_cache",
        PROJECT_ROOT / "scripts" / "exp2_readout_summarize_20261212.py",
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.OUT = tmp_path
    out_dir = tmp_path / "tag" / "SYNTH"
    out_dir.mkdir(parents=True)
    summary_path = out_dir / "summary.json"
    summary_path.write_text(json.dumps({
        "support_contract": "expected_support_v1",
        "bootstrap_scheme": module.FORMAL_BOOTSTRAP_SCHEME,
        "protocol": module.TASK_PROTOCOL,
        "encoding": module.TASK_ENCODING,
        "vocab_scope": "full_cohort",
        "rows": [{"field": "f", "model": "mlp"}],
    }), encoding="utf-8")
    records = [
        {"field": "f", "model": "mlp", "prediction_path": str(tmp_path / "none-mlp.json"),
         "vocab_scope": "full_cohort"},
        {"field": "f", "model": "snn", "prediction_path": str(tmp_path / "none-snn.json"),
         "vocab_scope": "full_cohort"},
    ]
    result = module.summarize_dataset("SYNTH", records, "tag", False)
    assert result.get("_reused") is not True
    assert result.get("status") == "skipped"

    # Same field×model set may reuse the bundle; missing NN model must not.
    same = module.summarize_dataset(
        "SYNTH", [records[0]], "tag", False)
    assert same.get("_reused") is True


def test_bootstrap_field_order_addition_is_stable() -> None:
    base = _predictions()
    alone = summarize_predictions(base, expected_support=_support_for(base),
                                  n_bootstrap=40, seed=0)["rows"][0]
    combined = summarize_predictions(
        base + _dup_field(base, "a", model="snn") + _dup_field(base, "z"),
        expected_support=_support_for(base), n_bootstrap=40, seed=0,
    )
    row = next(r for r in combined["rows"] if r["field"] == "f" and r["model"] == "mlp")
    assert row["c_full"] == alone["c_full"]
    assert row["c_full_ci"] == alone["c_full_ci"]
    assert row["c_r_only_ci"] == alone["c_r_only_ci"]


def test_expected_support_missing_fold_is_not_complete() -> None:
    base = _predictions()
    support = {"SYNTH": {"folds": {"0": ["p0_0"], "1": ["p1_0"], "2": ["p2_0"]}}}
    with pytest.raises(ValueError, match="support mismatch|fold support differs"):
        summarize_predictions(base, expected_support=support, n_bootstrap=2, seed=0)


def test_expected_support_missing_view_fold_not_complete() -> None:
    base = _predictions()
    # Drop fold 1 from the full view only; the R-only view still has it.
    rows = [row for row in base if not (row["view"] == "full" and row["fold"] == 1)]
    with pytest.raises(ValueError, match="full/R-only fold sets differ"):
        summarize_predictions(rows, expected_support=_support_for(base),
                              n_bootstrap=2, seed=0)


def test_exp2_aggregate_excludes_partial_c_rows() -> None:
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "exp2_readout_summarize",
        PROJECT_ROOT / "scripts" / "exp2_readout_summarize_20261212.py",
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    rows = [
        {"dataset": "D", "model": "mlp", "view": "full", "status": "complete",
         "C_mean": 0.6, "C_ci_low": 0.5, "C_ci_high": 0.7, "is_management": "no"},
        {"dataset": "D", "model": "mlp", "view": "full", "status": "partial",
         "C_mean": 0.9, "C_ci_low": 0.8, "C_ci_high": 1.0, "is_management": "no"},
    ]
    aggregate = module.aggregate(rows)[0]
    assert aggregate["C_mean_of_means"] == 0.6
    assert aggregate["n_C_estimable"] == 1
    assert aggregate["n_complete_5fold"] == 1


def test_exp2_display_main_table_excludes_partial_c(tmp_path) -> None:
    import csv as _csv
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "exp2_display", PROJECT_ROOT / "scripts" / "exp2_display_20261212.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.ROOT = tmp_path
    module.DISPLAY = tmp_path
    module.INDEX = []
    module.setup_style()
    rows = [
        {"dataset": "TCGA-TEST", "field": "complete", "column_type": "scalar",
         "category": "D", "is_management": "no", "endpoint": "OS",
         "model": "mlp_clinic_flatten", "view": "full", "coverage": 0.5,
         "C_mean": 0.6, "C_ci_low": 0.5, "C_ci_high": 0.7,
         "n_folds_complete": 5, "status": "complete"},
        {"dataset": "TCGA-TEST", "field": "partial", "column_type": "scalar",
         "category": "D", "is_management": "no", "endpoint": "OS",
         "model": "mlp_clinic_flatten", "view": "full", "coverage": 0.5,
         "C_mean": 0.9, "C_ci_low": 0.8, "C_ci_high": 1.0,
         "n_folds_complete": 4, "status": "partial"},
    ]
    module.step02(rows, ["TCGA-TEST"])
    table = tmp_path / "02_单字段C" / "Main_02_单字段C表_mlp_clinic_flatten.csv"
    fields = [row["field"] for row in _csv.DictReader(table.open(encoding="utf-8-sig"))]
    assert fields == ["complete"]


def test_float32_label_time_uses_source_precision() -> None:
    rows = _two_fold_balanced()
    labels = _labels_for(rows)
    pid = rows[0]["patients"][0]["patient_id"]
    source_time = 263.0965092402464
    for row in rows:
        for patient in row["patients"]:
            if patient["patient_id"] == pid:
                patient["time"] = float(np.float32(source_time))
    labels["S"][pid]["time"] = source_time
    summary = summarize_predictions(rows, expected_support=_support_for(rows),
                                    expected_labels=labels, n_bootstrap=2, seed=0)
    assert summary["status"] in {"complete", "partial"}


def _exp2_module():
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "exp2_readout_summarize",
        PROJECT_ROOT / "scripts" / "exp2_readout_summarize_20261212.py",
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_exp2_summarize_rejects_missing_expected_support(tmp_path) -> None:
    module = _exp2_module()
    module.OUT = tmp_path
    (tmp_path / "predictions").mkdir(parents=True, exist_ok=True)
    pred = tmp_path / "pred.json"
    pred.write_text(json.dumps([{"dataset": "D", "field": "f", "model": "m",
                                 "view": "full", "fold": 0, "patients": []}]),
                    encoding="utf-8")
    result = module.summarize_dataset(
        "D", [{"dataset": "D", "field": "f", "model": "m", "view": "full",
               "prediction_path": str(pred), "vocab_scope": "full_cohort"}],
        "tag", False,
    )
    assert result["status"] == "failed"
    assert "expected support" in result["reason"]


def test_exp2_output_rows_keeps_failed_arm() -> None:
    module = _exp2_module()
    folds = [{"nll_mean": 1.0, "baseline_nll_mean": 1.5,
              "scoring_status": "complete"} for _ in range(5)]
    good = {"dataset": "D", "field": "f", "model": "good", "view": "full",
            "endpoint": "OS", "folds": folds, "run_dir": "/tmp/good"}
    bad = {"dataset": "D", "field": "f", "model": "bad", "view": "full",
           "endpoint": "OS", "folds": [], "run_dir": "/tmp/bad"}
    summary = {
        "protocol": module.TASK_PROTOCOL,
        "encoding": module.TASK_ENCODING,
        "vocab_scope": "full_cohort",
        "rows": [{
            "field": "f", "model": "good", "category": "D", "c_full": 0.6,
            "c_full_folds": [0.6] * 5, "c_full_ci": [0.5, 0.7],
            "c_status": "complete", "v_status": "not_estimable",
        }],
    }
    rows = module.output_rows("D", summary, [good, bad])
    by_model = {row["model"]: row for row in rows}
    assert by_model["good"]["status"] == "complete"
    assert by_model["bad"]["status"] == "failed"
    assert by_model["bad"]["status_reason"]
