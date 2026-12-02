"""患者级前置过滤(2026-10-09 用户拍板):字段级预处理之前的 label 患者集收敛。

权威患者集 = Clinic_Analyzer label metadata;字段链(stats/filter/bank/baseline/
hgcn)的病例加载一律收敛到该患者集,gt≤0 等不可靠患者在字段级统计/编码之前剔除。
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from common.patient_set import (
    display_to_study,
    label_patient_ids,
    restrict_cases_to_label_patients,
)
import common.patient_set as patient_set


def test_display_to_study_mapping():
    assert display_to_study("TCGA-COAD") == "tcga_coad"
    assert display_to_study("TCGA_LIHC") == "tcga_lihc"
    assert display_to_study("TCGA-UNKNOWN") == "tcga_unknown"


def test_label_patients_and_restrict(tmp_path: Path):
    meta = tmp_path / "meta.csv"
    pd.DataFrame({"case_id": ["P1", "P2"]}).to_csv(meta, index=False)

    cases = [
        {"submitter_id": "P1", "field": "a"},
        {"submitter_id": "P3", "field": "b"},  # 不在 label 患者集(如 gt≤0 剔除)
    ]
    # analyzer_dir 语义 = Clinic_Analyzer 根目录 → data/datasets_csv/metadata 下找
    analyzer = tmp_path / "Clinic_Analyzer"
    (analyzer / "data" / "datasets_csv" / "metadata").mkdir(parents=True)
    meta.rename(analyzer / "data" / "datasets_csv" / "metadata" / "tcga_x.csv")

    ids = label_patient_ids("TCGA-X", analyzer_dir=analyzer)
    assert ids == {"P1", "P2"}
    kept, stats = restrict_cases_to_label_patients(cases, "TCGA-X", analyzer_dir=analyzer, quiet=True)
    assert [c["submitter_id"] for c in kept] == ["P1"]
    assert stats["n_dropped"] == 1 and stats["dropped_ids"] == ["P3"]

    with pytest.raises(FileNotFoundError):
        label_patient_ids("TCGA-NOPE", analyzer_dir=analyzer)


def test_configured_endpoints_are_disjoint_and_reject_mismatch():
    assert len(patient_set.OS_STUDIES) == 24
    assert len(patient_set.PFI_STUDIES) == 8
    assert not patient_set.OS_STUDIES & patient_set.PFI_STUDIES
    assert patient_set.endpoint_for_dataset("TCGA-BRCA") == "PFI"
    assert patient_set.endpoint_for_dataset("TCGA-KIRC") == "OS"
    with pytest.raises(ValueError, match="belongs to endpoint PFI"):
        patient_set.endpoint_for_dataset("TCGA-LGG", "OS")
    with pytest.raises(ValueError, match="excluded"):
        patient_set.endpoint_for_dataset("TCGA-PCPG")


def test_pfi_patient_filter_reads_cdr_instead_of_old_os(tmp_path, monkeypatch):
    pfi = tmp_path / "labels_cdr_pfi"
    pfi.mkdir()
    pd.DataFrame({"case_id": ["PFI_ONLY"], "censorship": [0]}).to_csv(
        pfi / "tcga_brca__no_mask.csv", index=False
    )
    monkeypatch.setitem(patient_set._ENDPOINT_LABEL_ROOTS, "PFI", pfi)
    assert patient_set.label_patient_ids("TCGA-BRCA") == {"PFI_ONLY"}


def test_missing_endpoint_label_is_reported(tmp_path, monkeypatch):
    monkeypatch.setattr(patient_set, "STUDY_BY_DISPLAY", {"TCGA-X": "tcga_x"})
    monkeypatch.setattr(patient_set, "OS_STUDIES", frozenset({"tcga_x"}))
    monkeypatch.setattr(patient_set, "DEFAULT_ANALYZER_LABEL_ROOT", tmp_path)
    with pytest.raises(FileNotFoundError, match="tcga_x.csv"):
        patient_set.tcga_label_event_table("OS")


def test_invalid_event_status_is_not_counted_as_censoring(tmp_path):
    metadata = tmp_path / "data" / "datasets_csv" / "metadata"
    metadata.mkdir(parents=True)
    pd.DataFrame({"case_id": ["P1"], "censorship": [1.5]}).to_csv(
        metadata / "tcga_x.csv", index=False
    )
    with pytest.raises(ValueError, match="invalid censorship"):
        patient_set.label_event_count("TCGA-X", analyzer_dir=tmp_path)


def test_search_events_reject_missing_patients_and_fractional_status(tmp_path):
    from greedy.data import load_events

    label = tmp_path / "labels.csv"
    pd.DataFrame({"case_id": ["P1"], "censorship": [1]}).to_csv(label, index=False)
    with pytest.raises(ValueError, match="missing 1 requested patients"):
        load_events("TCGA-X", ["P1", "P2"], label_file=label)
    pd.DataFrame({"case_id": ["P1"], "censorship": [1.5]}).to_csv(label, index=False)
    with pytest.raises(ValueError, match="invalid censorship"):
        load_events("TCGA-X", ["P1"], label_file=label)
