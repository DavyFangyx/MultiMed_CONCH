import json
from pathlib import Path
import sys

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
for item in (ROOT, ROOT / "src", ROOT / "scripts"):
    if str(item) not in sys.path:
        sys.path.insert(0, str(item))

import run_event_stats
from time_stats import WRITE_KIND, _expand_kind_columns, _synthetic_cases, extract_patient_time_record
import liu2018_audit as audit


def _frames():
    records = [extract_patient_time_record(case, dataset_name="synthetic") for case in _synthetic_cases()]
    return pd.DataFrame(_expand_kind_columns(records, WRITE_KIND))


def _fake_tree(tmp_path):
    """建一棵假的 rawdata_stats:TCGA-AA(int event 列)、TCGA-BB(字符串 event 列)、TCGA-CC(无文件)。"""
    write_df = _frames()
    aa_dir = tmp_path / "TCGA-AA" / "time_write"
    aa_dir.mkdir(parents=True)
    write_df.to_csv(aa_dir / "patient_time_stats.csv", index=False)

    bb_dir = tmp_path / "TCGA-BB" / "time_write"
    bb_dir.mkdir(parents=True)
    str_df = pd.DataFrame(
        {
            "submitter_id": ["B1", "B2", "B3"],
            "event": ["1.0", "0.0", ""],
            "ground_truth_time": [100, 200, 300],
        }
    )
    str_df.to_csv(bb_dir / "patient_time_stats.csv", index=False)

    config = {
        "TCGA-AA": {},
        "TCGA-BB": {},
        "TCGA-CC": {},
    }
    config_path = tmp_path / "datasets.json"
    config_path.write_text(json.dumps(config), encoding="utf-8")
    return config_path


def test_write_event_summary(tmp_path):
    write_df = _frames()
    path = run_event_stats.write_event_summary([("synthetic", write_df)], tmp_path)
    assert path is not None and path.exists()
    summary = pd.read_csv(path)
    row = summary.iloc[0].to_dict()
    # label 患者集列(2026-10-09 口径):synthetic 无 label metadata → 空(CSV 读回为 NaN)
    for key in ("n_label_patients", "n_event_label", "n_censored_label"):
        assert pd.isna(row.pop(key))
    assert row == {
        "dataset": "synthetic",
        "n_patients": 2,
        "n_event": 1,
        "n_censored": 1,
        "n_unknown": 0,
        "event_rate": 0.5,
        "n_event_no_time": 0,
        "n_censored_no_time": 0,
        "n_gt_le_0": 0,
        "n_gt_lt_0": 0,
        "n_event_gt_0": 0,
        "n_censored_gt_0": 0,
        "n_unknown_gt_0": 0,
    }


def test_write_event_summary_unknown_vital_and_missing_time(tmp_path):
    cases = _synthetic_cases()
    unknown = dict(cases[0])
    unknown["submitter_id"] = "TCGA-AA-0003"
    unknown["demographic"] = {"vital_status": "Not Reported"}
    dead_no_time = dict(cases[1])
    dead_no_time["submitter_id"] = "TCGA-AA-0004"
    dead_no_time["demographic"] = {"vital_status": "Dead", "days_to_death": None}
    records = [
        extract_patient_time_record(case, dataset_name="synthetic") for case in cases + [unknown, dead_no_time]
    ]
    write_df = pd.DataFrame(_expand_kind_columns(records, WRITE_KIND))
    path = run_event_stats.write_event_summary([("synthetic", write_df)], tmp_path)
    summary = pd.read_csv(path).iloc[0]
    assert summary["n_patients"] == 4
    assert summary["n_event"] == 2  # dead + dead_no_time(仍算事件,只是缺时间)
    assert summary["n_censored"] == 1
    assert summary["n_unknown"] == 1
    assert summary["n_event_no_time"] == 1
    assert summary["n_censored_no_time"] == 0
    assert summary["event_rate"] == round(2 / 3, 4)


def test_gt_le_0_counts_and_patient_list(tmp_path):
    """gt<=0 占位坑:event@0 / censored@0 / 负时间 / 状态未知@0 分类计数 + 排除清单。"""
    cases = _synthetic_cases()

    event0 = dict(cases[1])
    event0["submitter_id"] = "TCGA-AA-0010"
    event0["demographic"] = {"vital_status": "Dead", "days_to_death": 0}

    censored0 = dict(cases[0])
    censored0["submitter_id"] = "TCGA-AA-0011"
    censored0["diagnoses"] = [dict(cases[0]["diagnoses"][0], days_to_last_follow_up=0)]

    negative = dict(cases[1])
    negative["submitter_id"] = "TCGA-AA-0012"
    negative["demographic"] = {"vital_status": "Dead", "days_to_death": -5}

    unknown0 = dict(cases[0])
    unknown0["submitter_id"] = "TCGA-AA-0013"
    unknown0["demographic"] = {"vital_status": "Not Reported", "days_to_death": None}
    unknown0["diagnoses"] = [dict(cases[0]["diagnoses"][0], days_to_last_follow_up=0)]

    records = [
        extract_patient_time_record(case, dataset_name="synthetic")
        for case in cases + [event0, censored0, negative, unknown0]
    ]
    write_df = pd.DataFrame(_expand_kind_columns(records, WRITE_KIND))

    summary = pd.read_csv(run_event_stats.write_event_summary([("synthetic", write_df)], tmp_path)).iloc[0]
    assert summary["n_patients"] == 6
    assert summary["n_gt_le_0"] == 4
    assert summary["n_gt_lt_0"] == 1
    assert summary["n_event_gt_0"] == 1
    assert summary["n_censored_gt_0"] == 1
    assert summary["n_unknown_gt_0"] == 1

    run_event_stats.write_dataset_event_stats(write_df, tmp_path)
    lst = pd.read_csv(tmp_path / "gt_le_0_patients.csv")
    assert list(lst["submitter_id"]) == ["TCGA-AA-0010", "TCGA-AA-0011", "TCGA-AA-0012", "TCGA-AA-0013"]
    assert list(lst["category"]) == ["event_0", "censored_0", "negative", "unknown_0"]
    assert list(lst["ground_truth_time"]) == [0.0, 0.0, -5.0, 0.0]


def test_gt_le_0_list_absent_when_none(tmp_path):
    write_df = _frames()  # 合成病例 gt 均为正,不应产生排除清单
    run_event_stats.write_dataset_event_stats(write_df, tmp_path)
    assert not (tmp_path / "gt_le_0_patients.csv").exists()


def test_write_dataset_event_stats_normalizes_event(tmp_path):
    write_df = _frames()
    str_df = pd.DataFrame(
        {
            "submitter_id": ["B1", "B2", "B3"],
            "event": ["1.0", "0.0", ""],
            "ground_truth_time": [100, 200, 300],
        }
    )
    path = run_event_stats.write_dataset_event_stats(str_df, tmp_path)
    out = pd.read_csv(path)
    assert list(out["event"].iloc[:2]) == [1, 0]
    assert pd.isna(out["event"].iloc[2])
    assert list(out["submitter_id"]) == ["B1", "B2", "B3"]
    # 只保留事件相关的核心列,不带 slot 展开列
    assert "diagnoses_record1" not in out.columns
    assert set(run_event_stats.EVENT_COLUMNS) >= set(out.columns)


def test_main_writes_per_dataset_and_shared_summary(tmp_path, capsys):
    config_path = _fake_tree(tmp_path)
    run_event_stats.main(
        ["--dataset", "all", "--out_root", str(tmp_path), "--datasets_config", str(config_path)]
    )

    out = capsys.readouterr().out
    assert "TCGA-AA" in out and "TCGA-BB" in out
    assert "TCGA-CC" in out and "[跳过]" in out  # 没有 patient_time_stats.csv 的只提示跳过
    assert (tmp_path / "TCGA-AA" / "event_stats.csv").exists()
    assert (tmp_path / "TCGA-BB" / "event_stats.csv").exists()
    assert not (tmp_path / "TCGA-CC" / "event_stats.csv").exists()

    aa = pd.read_csv(tmp_path / "TCGA-AA" / "event_stats.csv")
    assert list(aa["event"]) == [0, 1]  # int 列归一后仍是 1/0

    summary = pd.read_csv(tmp_path / "_shared" / "event_summary.csv")
    assert list(summary["dataset"]) == ["TCGA-AA", "TCGA-BB"]
    assert list(summary["n_event"]) == [1, 1]
    assert list(summary["n_censored"]) == [1, 1]
    assert list(summary["n_unknown"]) == [0, 1]


def test_main_single_dataset_still_summarizes_all_on_disk(tmp_path, capsys):
    config_path = _fake_tree(tmp_path)
    run_event_stats.main(
        ["--dataset", "TCGA-AA", "--out_root", str(tmp_path), "--datasets_config", str(config_path)]
    )

    out = capsys.readouterr().out
    assert (tmp_path / "TCGA-AA" / "event_stats.csv").exists()
    assert not (tmp_path / "TCGA-BB" / "event_stats.csv").exists()  # 只写选中的数据集
    # 汇总表仍然覆盖磁盘上已有的全部数据集
    summary = pd.read_csv(tmp_path / "_shared" / "event_summary.csv")
    assert list(summary["dataset"]) == ["TCGA-AA", "TCGA-BB"]


def test_main_no_patient_time_stats(tmp_path, capsys):
    config_path = tmp_path / "datasets.json"
    config_path.write_text("{}", encoding="utf-8")
    run_event_stats.main(["--out_root", str(tmp_path), "--datasets_config", str(config_path)])
    out = capsys.readouterr().out
    assert not (tmp_path / "_shared").exists()
    assert "请先运行 scripts/run_time_stats.py" in out


# ======================================================================
# Liu2018 Table 3 OS/PFI audit boundary tests (spec section 7.2)
# ======================================================================

STD_COLS = {
    "uuid": "bcr_patient_uuid",
    "patient_id": "bcr_patient_barcode",
    "followup_id": "bcr_followup_barcode",
    "vital": "vital_status",
    "death_time": "death_days_to",
    "contact_time": "last_contact_days_to",
    "tumor": "tumor_status",
    "nte_ind": "new_tumor_event_dx_indicator",
    "nte_type": "new_tumor_event_type",
    "nte_time": "new_tumor_event_dx_days_to",
    "nte_prior_bcr": "new_tumor_event_prior_to_bcr_tumor",
}


def _row(category, line, **values):
    """Synthetic biotab row with the standard column layout."""
    record = {"_file": f"fake_{category}.txt", "_line": line, "_category": category,
              "_cols": STD_COLS}
    record.update(values)
    return record


def _patient(pid, **rows):
    p = audit.BiotabPatient(pid)
    for attr in ("patient_rows", "follow_up_rows", "nte_rows", "follow_up_nte_rows"):
        getattr(p, attr).extend(rows.get(attr, []))
    return p


def _os_records(*items):
    """items = (vital, death_time, contact_time) tuples."""
    return [
        {"vital": v, "death_time": d, "contact_time": c, "row": {"_file": "f", "_line": i}}
        for i, (v, d, c) in enumerate(items, start=1)
    ]


def _pfi_result(events=(), status="no_death", death_time=None, contacts=(), vital="alive"):
    death = {"status": status, "time": death_time, "refs": [], "tumor_values": []}
    return audit._resolve_pfi(list(events), death, list(contacts), vital)


# ---- OS boundaries (spec 7.2 table) ----

def test_audit_os_dead_with_time():
    result = audit.resolve_os_from_records(_os_records(("Dead", 800.0, 700.0)))
    assert result["event"] == 1 and result["time_days"] == 800


def test_audit_os_dead_no_time_with_alive_contact_paper_rule():
    result = audit.resolve_os_from_records(_os_records(("Alive", None, 100.0), ("Dead", None, None)))
    assert result["event"] == 0 and result["time_days"] == 100
    assert "paper_rule_dead_no_time_as_censored" in result["flags"]


def test_audit_os_dead_no_time_no_alive():
    result = audit.resolve_os_from_records(_os_records(("Dead", None, None)))
    assert result["event"] == 1 and result["time_days"] is None
    assert "event_no_time" in result["flags"]


def test_audit_os_alive_max_contact():
    result = audit.resolve_os_from_records(_os_records(("Alive", None, 100.0), ("Alive", None, 200.0)))
    assert result["event"] == 0 and result["time_days"] == 200


def test_audit_os_unknown_vital():
    result = audit.resolve_os_from_records(_os_records(("[Not Available]", None, 100.0)))
    assert result["event"] is None and result["time_days"] == 100


def test_audit_os_conflicting_death_dates_reported():
    result = audit.resolve_os_from_records(_os_records(("Dead", 800.0, None), ("Dead", 900.0, None)))
    assert result["event"] == 1 and result["time_days"] == 800
    assert "multi_death_date" in result["flags"]
    assert any(c["category"] == "status_conflict" for c in result["conflicts"])


def test_audit_os_json_alive_uses_max_and_notes_old_logic():
    case = {
        "submitter_id": "P1",
        "demographic": {"vital_status": "Alive"},
        "diagnoses": [{"days_to_last_follow_up": 100}],
        "follow_ups": [{"days_to_follow_up": 200}],
    }
    result = audit.compute_os_json(case)
    assert result["event"] == 0 and result["time_days"] == 200
    assert "old_logic_contact_diff" in result["flags"]


def test_audit_os_json_dead():
    case = {"submitter_id": "P1", "demographic": {"vital_status": "Dead", "days_to_death": 45}}
    result = audit.compute_os_json(case)
    assert result["event"] == 1 and result["time_days"] == 45


def test_audit_os_json_vital_unknown():
    case = {"submitter_id": "P1", "demographic": {"vital_status": "Not Reported"}}
    result = audit.compute_os_json(case)
    assert result["event"] is None
    assert "vital_unknown" in result["flags"]


# ---- PFI boundaries (spec 7.2 table) ----

def test_audit_pfi_nte_before_tumor_death():
    result = _pfi_result(
        events=[{"date": 300.0, "dated": True, "kind": "x", "refs": []}],
        status="tumor", death_time=800.0,
    )
    assert result["event"] == 1 and result["time_days"] == 300


def test_audit_pfi_multiple_nte_order_independent():
    result = _pfi_result(
        events=[
            {"date": 500.0, "dated": True, "kind": "x", "refs": []},
            {"date": 300.0, "dated": True, "kind": "x", "refs": []},
        ]
    )
    assert result["event"] == 1 and result["time_days"] == 300


def test_audit_pfi_undated_nte_only():
    result = _pfi_result(events=[{"date": None, "dated": False, "kind": "x", "refs": []}])
    assert result["event"] == 1 and result["time_days"] is None
    assert "first_time_indeterminate" in result["flags"]


def test_audit_pfi_undated_plus_later_dated():
    result = _pfi_result(
        events=[
            {"date": None, "dated": False, "kind": "x", "refs": []},
            {"date": 900.0, "dated": True, "kind": "x", "refs": []},
        ]
    )
    assert result["event"] == 1 and result["time_days"] is None
    assert "first_time_indeterminate" in result["flags"]


def test_audit_pfi_tumor_death_only():
    result = _pfi_result(status="tumor", death_time=800.0)
    assert result["event"] == 1 and result["time_days"] == 800


def test_audit_pfi_tumor_free_death_only():
    result = _pfi_result(status="free", death_time=800.0)
    assert result["event"] == 0 and result["time_days"] == 800


def test_audit_pfi_death_tumor_unknown():
    result = _pfi_result(status="undetermined", death_time=800.0)
    assert result["event"] is None and result["time_days"] is None
    assert "death_tumor_undetermined" in result["flags"]


def test_audit_pfi_alive_censored_at_max_contact():
    result = _pfi_result(contacts=[100.0, 200.0], vital="alive")
    assert result["event"] == 0 and result["time_days"] == 200


def test_audit_pfi_vital_unknown_not_censored():
    result = _pfi_result(contacts=[100.0], vital="unknown")
    assert result["event"] is None


# ---- biotab-level PFI evidence boundaries ----

def _nte_evidence(patient):
    events, notes, parse_issues = audit.collect_pfi_evidence_biotab(patient)
    return events, notes


def test_audit_pfi_biotab_nte_then_recovery_then_death():
    patient = _patient(
        "P1",
        follow_up_rows=[
            _row("follow_up", 1, bcr_patient_barcode="P1", new_tumor_event_dx_indicator="YES",
                 new_tumor_event_dx_days_to="300"),
            _row("follow_up", 2, bcr_patient_barcode="P1", vital_status="Alive",
                 tumor_status="TUMOR FREE", last_contact_days_to="400"),
        ],
        patient_rows=[
            _row("patient", 3, bcr_patient_barcode="P1", vital_status="Dead",
                 tumor_status="TUMOR FREE", death_days_to="800"),
        ],
    )
    result = audit.compute_pfi_biotab(patient)
    assert result["event"] == 1 and result["time_days"] == 300
    assert result["basis"] == "nte_dated_min"


def test_audit_pfi_biotab_tumor_death_same_record():
    patient = _patient(
        "P1",
        patient_rows=[
            _row("patient", 1, bcr_patient_barcode="P1", vital_status="Dead",
                 tumor_status="WITH TUMOR", death_days_to="800"),
        ],
    )
    result = audit.compute_pfi_biotab(patient)
    assert result["event"] == 1 and result["time_days"] == 800


def test_audit_pfi_biotab_early_with_tumor_but_death_tumor_free():
    patient = _patient(
        "P1",
        follow_up_rows=[
            _row("follow_up", 1, bcr_patient_barcode="P1", vital_status="Alive",
                 tumor_status="WITH TUMOR", last_contact_days_to="300"),
        ],
        patient_rows=[
            _row("patient", 2, bcr_patient_barcode="P1", vital_status="Dead",
                 tumor_status="TUMOR FREE", death_days_to="800"),
        ],
    )
    result = audit.compute_pfi_biotab(patient)
    assert result["event"] == 0 and result["time_days"] == 800


def test_audit_pfi_biotab_yes_type_missing_dated():
    patient = _patient(
        "P1",
        follow_up_rows=[
            _row("follow_up", 1, bcr_patient_barcode="P1", new_tumor_event_dx_indicator="YES",
                 new_tumor_event_dx_days_to="400"),
        ],
    )
    events, notes = _nte_evidence(patient)
    assert len(events) == 1 and events[0]["dated"] and events[0]["date"] == 400.0


def test_audit_pfi_biotab_new_primary_cross_organ_included():
    patient = _patient(
        "P1",
        nte_rows=[
            _row("nte", 1, bcr_patient_barcode="P1",
                 new_tumor_event_type="New Primary Tumor",
                 new_tumor_event_dx_days_to="200"),
        ],
    )
    result = audit.compute_pfi_biotab(patient)
    assert result["event"] == 1 and result["time_days"] == 200


def test_audit_pfi_biotab_shell_no_indicator_no_event():
    patient = _patient(
        "P1",
        nte_rows=[
            _row("nte", 1, bcr_patient_barcode="P1"),  # empty shell
        ],
        follow_up_rows=[
            _row("follow_up", 2, bcr_patient_barcode="P1",
                 new_tumor_event_dx_indicator="NO",
                 vital_status="Alive", last_contact_days_to="500"),
        ],
    )
    events, notes = _nte_evidence(patient)
    assert events == []
    assert any(n["category"] == "nte_shell_row" for n in notes)
    result = audit.compute_pfi_biotab(patient)
    assert result["event"] == 0 and result["time_days"] == 500


def test_audit_pfi_biotab_patient_yes_prior_bcr_reported_not_excluded():
    # prior_to_bcr=YES 只报告,不自动排除(指标字段本身定义为
    # new_tumor_event_after_initial_treatment,"早于 BCR 肿瘤"未证明早于诊断起点)
    patient = _patient(
        "P1",
        patient_rows=[
            _row("patient", 1, bcr_patient_barcode="P1",
                 new_tumor_event_dx_indicator="YES",
                 new_tumor_event_prior_to_bcr_tumor="YES",
                 vital_status="Alive", last_contact_days_to="600"),
        ],
    )
    result = audit.compute_pfi_biotab(patient)
    assert result["event"] == 1 and result["time_days"] is None  # undated, but an event
    assert "first_time_indeterminate" in result["flags"]
    assert any(n["category"] == "nte_prior_to_bcr_tumor" for n in result["notes"])


def test_audit_pfi_biotab_unknown_type_nte_with_yes_confirmed_dated():
    # 复核 REPRO 1: unknown-type NTE(有日期) + indicator YES -> event,采用日期
    patient = _patient(
        "P1",
        patient_rows=[
            _row("patient", 1, bcr_patient_barcode="P1",
                 new_tumor_event_dx_indicator="YES",
                 vital_status="Alive", last_contact_days_to="500"),
        ],
        nte_rows=[
            _row("nte", 2, bcr_patient_barcode="P1",
                 new_tumor_event_type="[Not Available]",
                 new_tumor_event_dx_days_to="100"),
        ],
    )
    result = audit.compute_pfi_biotab(patient)
    assert result["event"] == 1 and result["time_days"] == 100


def test_audit_pfi_biotab_yes_linked_unknown_type_detail_dated():
    # 复核 REPRO 2: YES + linked unknown-type detail(有日期) -> event@日期,
    # 不能再判 nte_undated_only
    patient = _patient(
        "P1",
        follow_up_rows=[
            _row("follow_up", 1, bcr_patient_barcode="P1",
                 bcr_followup_barcode="P1-F1",
                 new_tumor_event_dx_indicator="YES",
                 vital_status="Alive", last_contact_days_to="500"),
        ],
        follow_up_nte_rows=[
            _row("follow_up_nte", 2, bcr_patient_barcode="P1",
                 bcr_followup_barcode="P1-F1",
                 new_tumor_event_type="[Not Available]",
                 new_tumor_event_dx_days_to="100"),
        ],
    )
    result = audit.compute_pfi_biotab(patient)
    assert result["event"] == 1 and result["time_days"] == 100
    assert result["basis"] == "nte_dated_min"


def test_audit_unknown_type_nte_without_confirmation_not_event():
    # 无任何 YES 确认的 unknown-type NTE 行不计事件(保守,报告)
    patient = _patient(
        "P1",
        nte_rows=[
            _row("nte", 1, bcr_patient_barcode="P1",
                 new_tumor_event_type="[Not Available]",
                 new_tumor_event_dx_days_to="100"),
        ],
        patient_rows=[
            _row("patient", 2, bcr_patient_barcode="P1",
                 vital_status="Alive", last_contact_days_to="500"),
        ],
    )
    result = audit.compute_pfi_biotab(patient)
    assert result["event"] == 0 and result["time_days"] == 500
    assert any(n["category"] == "nte_type_unknown" for n in result["notes"])


def test_audit_parse_failure_reported_in_os():
    # 非法死亡日期必须进入冲突清单(解析失败必须报告)
    patient = _patient(
        "P1",
        patient_rows=[
            _row("patient", 1, bcr_patient_barcode="P1",
                 vital_status="Dead", death_days_to="not-a-number"),
        ],
    )
    result = audit.compute_os_biotab(patient)
    assert result["event"] == 1  # dead confirmed
    assert any(c["category"] == "parse_failure" for c in result["conflicts"])


def test_audit_pfi_biotab_patient_yes_only_is_undated_event():
    patient = _patient(
        "P1",
        patient_rows=[
            _row("patient", 1, bcr_patient_barcode="P1",
                 new_tumor_event_dx_indicator="YES",
                 vital_status="Alive", last_contact_days_to="600"),
        ],
    )
    result = audit.compute_pfi_biotab(patient)
    assert result["event"] == 1 and result["time_days"] is None
    assert "first_time_indeterminate" in result["flags"]


def test_audit_pfi_biotab_yes_linked_details():
    patient = _patient(
        "P1",
        follow_up_rows=[
            _row("follow_up", 1, bcr_patient_barcode="P1",
                 bcr_followup_barcode="P1-F1",
                 new_tumor_event_dx_indicator="YES"),
        ],
        follow_up_nte_rows=[
            _row("follow_up_nte", 2, bcr_patient_barcode="P1",
                 bcr_followup_barcode="P1-F1",
                 new_tumor_event_type="Distant Metastasis",
                 new_tumor_event_dx_days_to="300"),
        ],
    )
    result = audit.compute_pfi_biotab(patient)
    assert result["event"] == 1 and result["time_days"] == 300


def test_audit_pfi_biotab_same_nte_across_files_counted_once():
    patient = _patient(
        "P1",
        follow_up_rows=[
            _row("follow_up", 1, bcr_patient_barcode="P1",
                 new_tumor_event_dx_indicator="YES",
                 new_tumor_event_dx_days_to="300"),
        ],
        nte_rows=[
            _row("nte", 2, bcr_patient_barcode="P1",
                 new_tumor_event_type="Locoregional Recurrence",
                 new_tumor_event_dx_days_to="300"),
        ],
    )
    events, notes = _nte_evidence(patient)
    dated = [e for e in events if e["dated"]]
    assert len(dated) == 1 and dated[0]["date"] == 300.0
    assert len(dated[0]["refs"]) == 2  # duplicate evidence kept
    result = audit.compute_pfi_biotab(patient)
    assert result["event"] == 1 and result["time_days"] == 300


def test_audit_pfi_biotab_multiple_nte_same_followup_no_cartesian():
    # 同一 follow_up 下多个 linked NTE:一条 YES 对应一个事件位,首次时间取
    # min(300),不产生笛卡尔积
    patient = _patient(
        "P1",
        follow_up_rows=[
            _row("follow_up", 1, bcr_patient_barcode="P1",
                 bcr_followup_barcode="P1-F1",
                 new_tumor_event_dx_indicator="YES"),
        ],
        follow_up_nte_rows=[
            _row("follow_up_nte", 2, bcr_patient_barcode="P1",
                 bcr_followup_barcode="P1-F1",
                 new_tumor_event_type="Distant Metastasis",
                 new_tumor_event_dx_days_to="500"),
            _row("follow_up_nte", 3, bcr_patient_barcode="P1",
                 bcr_followup_barcode="P1-F1",
                 new_tumor_event_type="Locoregional Recurrence",
                 new_tumor_event_dx_days_to="300"),
        ],
    )
    events, notes = _nte_evidence(patient)
    assert len(events) == 1  # 一条 YES = 一个事件位,日期取 linked 最小值
    assert events[0]["date"] == 300 and len(events[0]["refs"]) == 3
    assert any(n["category"] == "nte_multiple_dates" for n in notes)
    result = audit.compute_pfi_biotab(patient)
    assert result["event"] == 1 and result["time_days"] == 300


def test_audit_pfi_biotab_undated_yes_without_details():
    patient = _patient(
        "P1",
        follow_up_rows=[
            _row("follow_up", 1, bcr_patient_barcode="P1",
                 new_tumor_event_dx_indicator="YES"),
        ],
    )
    result = audit.compute_pfi_biotab(patient)
    assert result["event"] == 1 and result["time_days"] is None


def test_audit_nte_type_unmapped_reported():
    kind, tokens, unmapped = audit.classify_nte_type("Some New Enum")
    assert kind == "unknown" and unmapped == ["Some New Enum"]


def test_audit_nte_type_multivalue_with_event_token():
    kind, tokens, unmapped = audit.classify_nte_type("Distant Metastasis|[Not Available]")
    assert kind == "event"


def test_audit_nte_type_no_new_tumor_event_is_non_event():
    kind, tokens, unmapped = audit.classify_nte_type("No New Tumor Event")
    assert kind == "non_event"


def test_audit_parse_days_preserves_values_and_reports_failures():
    issues = []
    assert audit.parse_days_value("", issues=issues) is None
    assert audit.parse_days_value("[Not Available]", issues=issues) is None
    assert audit.parse_days_value("5", issues=issues) == 5.0
    assert audit.parse_days_value("-3", issues=issues) == -3.0
    assert audit.parse_days_value("0", issues=issues) == 0.0
    assert audit.parse_days_value("junk", issues=issues, where="t") is None
    assert issues and issues[0]["category"] == "parse_failure"
    assert "junk" in issues[0]["detail"]


def test_audit_pfi_zero_or_negative_time_preserved():
    result = _pfi_result(
        events=[{"date": -5.0, "dated": True, "kind": "x", "refs": []}]
    )
    assert result["event"] == 1 and result["time_days"] == -5.0
    assert "zero_or_negative_time" in result["flags"]


def test_audit_pfi_nte_after_death_flagged():
    result = _pfi_result(
        events=[{"date": 900.0, "dated": True, "kind": "x", "refs": []}],
        status="tumor", death_time=800.0,
    )
    assert result["event"] == 1 and result["time_days"] == 800
    assert "nte_after_death" in result["flags"]
    assert any(c["category"] == "nte_after_death" for c in result["conflicts"])


# ---- JSON-level PFI boundaries ----

def test_audit_pfi_json_yes_with_progression_date():
    case = {
        "submitter_id": "P1",
        "demographic": {"vital_status": "Alive"},
        "follow_ups": [
            {"progression_or_recurrence": "Yes", "days_to_progression": 250,
             "days_to_follow_up": 400}
        ],
    }
    result = audit.compute_pfi_json(case)
    assert result["event"] == 1 and result["time_days"] == 250


def test_audit_pfi_json_undated_yes():
    case = {
        "submitter_id": "P1",
        "demographic": {"vital_status": "Alive"},
        "follow_ups": [{"progression_or_recurrence": "Yes", "days_to_follow_up": 400}],
    }
    result = audit.compute_pfi_json(case)
    assert result["event"] == 1 and result["time_days"] is None


def test_audit_pfi_json_death_matched_with_tumor():
    case = {
        "submitter_id": "P1",
        "demographic": {"vital_status": "Dead", "days_to_death": 400},
        "follow_ups": [
            {"days_to_follow_up": 400, "disease_response": "WT-With Tumor"}
        ],
    }
    result = audit.compute_pfi_json(case)
    assert result["event"] == 1 and result["time_days"] == 400


def test_audit_pfi_json_death_matched_tumor_free():
    case = {
        "submitter_id": "P1",
        "demographic": {"vital_status": "Dead", "days_to_death": 400},
        "follow_ups": [
            {"days_to_follow_up": 400, "disease_response": "TF-Tumor Free"}
        ],
    }
    result = audit.compute_pfi_json(case)
    assert result["event"] == 0 and result["time_days"] == 400


def test_audit_pfi_json_death_without_matching_followup_undetermined():
    case = {
        "submitter_id": "P1",
        "demographic": {"vital_status": "Dead", "days_to_death": 400},
        "follow_ups": [
            {"days_to_follow_up": 350, "disease_response": "WT-With Tumor"}
        ],
    }
    result = audit.compute_pfi_json(case)
    assert result["event"] is None
    assert any(n["category"] == "json_death_followup_unmatched" for n in result["notes"])


def test_audit_pfi_json_death_uses_diagnosis_disease_status():
    # diagnoses[].last_known_disease_status 是规格 5.1 列出的肿瘤状态来源
    case = {
        "submitter_id": "P1",
        "demographic": {"vital_status": "Dead", "days_to_death": 400},
        "diagnoses": [{"last_known_disease_status": "with tumor"}],
        "follow_ups": [{"days_to_follow_up": 400, "disease_response": "Unknown"}],
    }
    result = audit.compute_pfi_json(case)
    assert result["event"] == 1 and result["time_days"] == 400


def test_audit_pfi_json_death_status_conflict_undetermined():
    # 死亡日 WT 与 TF 并存 -> 无法判定,不取任一优先
    case = {
        "submitter_id": "P1",
        "demographic": {"vital_status": "Dead", "days_to_death": 400},
        "follow_ups": [
            {"days_to_follow_up": 400, "disease_response": "WT-With Tumor"},
            {"days_to_follow_up": 400, "disease_response": "TF-Tumor Free"},
        ],
    }
    result = audit.compute_pfi_json(case)
    assert result["event"] is None


# ---- end-to-end audit run (deterministic, isolated tmp tree) ----

def _write_biotab_files(root, dataset, files):
    d = root / f"TCGA-{dataset}"
    d.mkdir(parents=True, exist_ok=True)
    for name, header, rows in files:
        lines = ["\t".join(header), "\t".join(header), "CDE_ID:" + "\tCDE_ID:" * (len(header) - 1)]
        lines += ["\t".join(r) for r in rows]
        (d / name).write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_json_file(path, cases):
    path.write_text(json.dumps(cases), encoding="utf-8")


def test_run_audit_end_to_end(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(audit, "BIOTAB_ROOT", tmp_path)
    dataset = "TEST"
    patient_header = ["bcr_patient_uuid", "bcr_patient_barcode", "vital_status",
                      "death_days_to", "last_contact_days_to", "tumor_status",
                      "new_tumor_event_dx_indicator"]
    fu_header = ["bcr_patient_uuid", "bcr_patient_barcode", "bcr_followup_barcode",
                 "vital_status", "death_days_to", "last_contact_days_to", "tumor_status",
                 "new_tumor_event_dx_indicator", "new_tumor_event_dx_days_to"]
    _write_biotab_files(
        tmp_path,
        dataset,
        [
            ("nationwidechildrens.org_clinical_patient_test.txt", patient_header,
             [
                 ["u1", "P1", "Dead", "800", "700", "WITH TUMOR", "YES"],
                 ["u2", "P2", "Alive", "", "500", "TUMOR FREE", "NO"],
             ]),
            ("nationwidechildrens.org_clinical_follow_up_v1.0_test.txt", fu_header,
             [
                 ["u1", "P1", "P1-F1", "Alive", "", "300", "WITH TUMOR", "YES", "300"],
             ]),
        ],
    )
    json_path = tmp_path / "TCGA-TEST.json"
    _write_json_file(
        json_path,
        [
            {"submitter_id": "P1",
             "demographic": {"vital_status": "Dead", "days_to_death": 800},
             "follow_ups": [{"days_to_follow_up": 800, "disease_response": "WT-With Tumor",
                             "progression_or_recurrence": "Yes", "days_to_progression": 300}]},
            {"submitter_id": "P2",
             "demographic": {"vital_status": "Alive"},
             "diagnoses": [{"days_to_last_follow_up": 500}]},
        ],
    )
    config = tmp_path / "datasets.json"
    config.write_text(json.dumps({"TCGA-TEST": {"clinic_files": [str(json_path)]}}), encoding="utf-8")

    def run():
        return audit.run_audit(str(config), "all", str(tmp_path / "out"))

    first = run()
    out_dir = first["out_dir"]
    for name in ("patients.csv", "table3_comparison.csv", "discrepancies.csv", "run_config.json"):
        assert (out_dir / name).exists(), name

    patients = pd.read_csv(out_dir / "patients.csv")
    # 2 sources x 2 endpoints x 2 patients
    assert len(patients) == 8
    row = patients[
        (patients["source"] == "biotab") & (patients["patient_id"] == "P1") & (patients["endpoint"] == "PFI")
    ].iloc[0]
    assert row["event"] == 1 and row["time_days"] == 300  # NTE 300 before tumor death 800

    comparison = pd.read_csv(out_dir / "table3_comparison.csv")
    biotab_os = comparison[
        (comparison["source"] == "biotab") & (comparison["endpoint"] == "OS")
    ].iloc[0]
    assert biotab_os["n_patients"] == 2
    assert biotab_os["n_event"] == 1 and biotab_os["n_censored"] == 1
    assert pd.isna(biotab_os["diff_n"])  # TEST not in paper table3 -> no diff columns

    # determinism: rerun and compare bytes
    second = run()
    for name in ("patients.csv", "table3_comparison.csv", "discrepancies.csv"):
        assert (out_dir / name).read_bytes() == (second["out_dir"] / name).read_bytes(), name
    cfg = json.loads((out_dir / "run_config.json").read_text(encoding="utf-8"))
    assert cfg["scope"]["datasets"] == ["TEST"]
    assert cfg["conclusions"]["table3_reproduction"] in ("complete", "partial")
