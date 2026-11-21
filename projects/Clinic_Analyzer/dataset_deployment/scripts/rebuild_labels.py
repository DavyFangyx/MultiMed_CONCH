"""Label 重建:从 t_write 另册 + 原始 GDC JSON 重建生存结局表(规则0 先删坏行)。

协议口径(见 z_notes/tcga_pipeline/tcga_pipeline.md ⓪ / protocol0_cohort_selection/
cohort_rules.md §0.1):患者级坏行(ground_truth_time <= 0,即 days_to_death=0 占位坑 +
负末次随访)在 label 重建时即被全局剔除;之后 ② 统计、④ 编码、词表拟合只在这份
label 患者集上做。

本脚本只写 label CSV 与 clinical CSV,不生成 split——split 由 generate_5fold_splits.py
从现行 label metadata 重生成(多模态 5 集 W∩C∩G∩RNA 完备过滤在那一步,runbook 阶段1 ⓪b)。

时间单位:label 的 survival_months = ground_truth_time(天)/ 30.44;censorship =
event==1 ? 0 : 1(SurvPGC 约定 1=删失)。
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import pandas as pd

ANALYZER_ROOT = Path(__file__).resolve().parents[2]
PROJECTS_ROOT = ANALYZER_ROOT.parent
if str(ANALYZER_ROOT) not in sys.path:
    sys.path.insert(0, str(ANALYZER_ROOT))

from dataset_deployment.registry import (
    ANALYZER_DATA_ROOT,
    get_dataset_config,
    list_enabled_studies,
)

METADATA_COLUMNS = [
    "case_id",
    "slide_id",
    "age",
    "site",
    "survival_months",
    "censorship",
    "is_female",
    "oncotree_code",
    "rna_file_name",
]
CLINICAL_COLUMNS = ["case_id", "stage", "subtype", "grade"]
DAYS_PER_MONTH = 30.44


def resolve_studies(study: str | None, run_all: bool) -> list[str]:
    if study and run_all:
        raise ValueError("Use either --study or --all, not both.")
    if run_all:
        return list_enabled_studies()
    if study:
        get_dataset_config(study)
        return [study]
    return list_enabled_studies()


def json_path_for_study(config) -> Path:
    display = config.display_name
    names = [display, display.replace("_", "-")]
    alias = {"CPTAC": "CPTAC-3", "MMRF": "MMRF-COMMPASS"}.get(display)
    if alias:
        names.append(alias)
    candidates = []
    seen = set()
    for name in names:
        if name in seen:
            continue
        seen.add(name)
        candidates.append(
            PROJECTS_ROOT / "ClinicDatasets" / "gdc_clinical" / "raw_json" / f"{name}.json"
        )
    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError(f"clinical json not found for {config.study}: {candidates}")


def time_stats_path_for_study(config) -> Path:
    display = config.display_name
    base = PROJECTS_ROOT / "rawdata_stats" / display
    candidates = [
        base / "time_write" / "patient_time_stats.csv",
        base / "time_record" / "patient_time_stats.csv",
        base / "time" / "patient_time_stats.csv",
    ]
    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError(f"time stats not found for {config.study}: {candidates}")


def pick_primary_diagnosis(case: dict) -> dict:
    diagnoses = case.get("diagnoses") or []
    for diagnosis in diagnoses:
        if str(diagnosis.get("diagnosis_is_primary_disease", "")).lower() == "true":
            return diagnosis
    return diagnoses[0] if diagnoses else {}


def extract_age(case: dict) -> int | None:
    demographic = case.get("demographic") or {}
    age = demographic.get("age_at_index")
    if age not in (None, "", "'--"):
        return int(age)
    days_to_birth = demographic.get("days_to_birth")
    if days_to_birth not in (None, "", "'--"):
        return int(abs(float(days_to_birth)) / 365.25)
    return None


def extract_is_female(case: dict) -> int:
    demographic = case.get("demographic") or {}
    sex = str(demographic.get("sex_at_birth") or demographic.get("gender") or "").lower()
    return 1 if sex == "female" else 0


def extract_oncotree_code(case: dict, display_name: str) -> str:
    project_id = ((case.get("project") or {}).get("project_id")) or ""
    if project_id.startswith("TCGA-"):
        return project_id.split("-", 1)[1]
    if display_name.startswith("TCGA-") or display_name.startswith("TCGA_"):
        return display_name.split("-", 1)[-1].split("_", 1)[-1]
    return project_id or "N/A"


def normalize_stage(raw_stage) -> str:
    if not raw_stage:
        return "N/A"
    cleaned = str(raw_stage).strip()
    if cleaned.lower().startswith("stage "):
        cleaned = cleaned[6:]
    return cleaned or "N/A"


def normalize_grade(raw_grade) -> str:
    cleaned = "" if raw_grade is None else str(raw_grade).strip()
    return cleaned or "N/A"


def write_indexed_csv(output_path: Path, columns: list[str], rows: list[dict]) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow([""] + columns)
        for index, row in enumerate(rows):
            writer.writerow([index] + [row.get(column, "") for column in columns])


def load_case_lookup(config) -> dict[str, dict]:
    payload = json.loads(json_path_for_study(config).read_text(encoding="utf-8"))
    lookup = {}
    for case in payload:
        submitter_id = str(case.get("submitter_id") or "").strip()
        if submitter_id:
            lookup[submitter_id] = case
    return lookup


def build_clinic_tables(study: str) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, object]]:
    config = get_dataset_config(study)
    time_df = pd.read_csv(time_stats_path_for_study(config))
    case_lookup = load_case_lookup(config)
    metadata_rows = []
    clinical_rows = []
    dropped_no_time = 0
    dropped_gt_le_0 = 0
    dropped_no_json = 0
    for _, row in time_df.iterrows():
        case_id = str(row.get("submitter_id") or "").strip()
        if not case_id:
            continue
        survival_days = row.get("ground_truth_time")
        event = row.get("event")
        if pd.isna(survival_days) or pd.isna(event):
            dropped_no_time += 1
            continue
        # 规则0:gt≤0 全局剔除(days_to_death=0 占位坑 + 负末次随访,cohort_rules §0.1)
        if float(survival_days) <= 0:
            dropped_gt_le_0 += 1
            continue
        case = case_lookup.get(case_id)
        if case is None:
            dropped_no_json += 1
            continue
        diagnosis = pick_primary_diagnosis(case)
        survival_months = float(survival_days) / DAYS_PER_MONTH
        censorship = 0 if int(event) == 1 else 1
        metadata_rows.append(
            {
                "case_id": case_id,
                "slide_id": f"{case_id}.svs",
                "age": extract_age(case),
                "site": case_id.split("-")[1] if "-" in case_id else "",
                "survival_months": survival_months,
                "censorship": censorship,
                "is_female": extract_is_female(case),
                "oncotree_code": extract_oncotree_code(case, config.display_name),
                "rna_file_name": "",
            }
        )
        clinical_rows.append(
            {
                "case_id": case_id,
                "stage": normalize_stage(
                    diagnosis.get("ajcc_pathologic_stage")
                    or diagnosis.get("iss_stage")
                    or diagnosis.get("ann_arbor_clinical_stage")
                ),
                "subtype": extract_oncotree_code(case, config.display_name),
                "grade": normalize_grade(diagnosis.get("tumor_grade")),
            }
        )
    metadata_df = pd.DataFrame(metadata_rows, columns=METADATA_COLUMNS)
    clinical_df = pd.DataFrame(clinical_rows, columns=CLINICAL_COLUMNS)
    summary = {
        "study": study,
        "time_total": int(time_df["submitter_id"].nunique()) if "submitter_id" in time_df.columns else len(time_df),
        "json_cases": len(case_lookup),
        "eligible_cases": int(metadata_df["case_id"].nunique()) if not metadata_df.empty else 0,
        "dropped_no_time": dropped_no_time,
        "dropped_gt_le_0": dropped_gt_le_0,
        "dropped_no_json": dropped_no_json,
        "eligible_event_cases": int((metadata_df["censorship"] == 0).sum()) if not metadata_df.empty else 0,
        "eligible_censored_cases": int((metadata_df["censorship"] == 1).sum()) if not metadata_df.empty else 0,
    }
    return metadata_df, clinical_df, summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Rebuild survival-outcome label CSVs (规则0 先删坏行).")
    parser.add_argument("--study", type=str, default=None)
    parser.add_argument("--all", action="store_true", dest="run_all")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summaries = []
    for study in resolve_studies(args.study, args.run_all):
        try:
            config = get_dataset_config(study)
            metadata_df, clinical_df, summary = build_clinic_tables(study)
            write_indexed_csv(
                ANALYZER_DATA_ROOT / config.metadata_csv,
                METADATA_COLUMNS,
                metadata_df.to_dict("records"),
            )
            write_indexed_csv(
                ANALYZER_DATA_ROOT / config.clinical_csv,
                CLINICAL_COLUMNS,
                clinical_df.to_dict("records"),
            )
            result = {"status": "ok", **summary}
        except Exception as exc:
            result = {"study": study, "status": f"failed: {exc}"}
        summaries.append(result)
        print(result)
    print(f"label 重建完成:{len(summaries)} 个数据集(规则0 已剔除 gt≤0)")


if __name__ == "__main__":
    main()
