"""CDR-PFI label builder (2026-11-26 用户拍板的收敛版方案 B).

8 个 PFI 癌种(BRCA/DLBC/LGG/PRAD/READ/TGCT/THCA/THYM)统一改用作者发布的
TCGA-CDR-SupplementalTableS1 的 PFI / PFI.time 作为生存标签来源:

  survival_months = PFI.time / 30.44(与现行 Clinic_Analyzer 单位一致)
  censorship      = 0 if PFI == 1 else 1(SurvPGC 约定 1=删失)

范围约束(用户拍板):
  1. 特征层冻结:JSON、字段清单、模板、现有 prompt 编码一律不动;
  2. 标签统一来源:8 个癌种全部读同一版 CDR,不逐人混用 JSON/biotab 补时间;
  3. OS 不动:24 个 OS 癌种继续现有口径;
  4. 隔离保存:旧标签(results/labels/*)与旧结果不动,新标签写
     results/labels_cdr_pfi/,重跑实验由新 conf 经 LABEL_FILE_PATH 指向这里。

患者集规则:
  - CDR 行需:type 属 8 癌种、非 Redacted、PFI 与 PFI.time 非空且 > 0;
  - 与现行 metadata(特征/编码患者)按 case_id = bcr_patient_barcode 求交,
    只给有编码的患者出标签;两边差集全部计数上报(如 TGCT 有 113 名现有
    患者不在 CDR,队列缩小;BRCA 有 45 名 CDR 合格患者不在现有 split)。
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from common.constants import DAYS_PER_MONTH
from common.paths import RESULTS_ROOT
from common.patient_set import PFI_STUDIES

from .paths import PROJECT_ROOT

# study -> CDR type
CDR_PFI_STUDIES = {
    "tcga_brca": "BRCA",
    "tcga_dlbc": "DLBC",
    "tcga_lgg": "LGG",
    "tcga_prad": "PRAD",
    "tcga_read": "READ",
    "tcga_tgct": "TGCT",
    "tcga_thca": "THCA",
    "tcga_thym": "THYM",
}
if frozenset(CDR_PFI_STUDIES) != PFI_STUDIES:
    raise RuntimeError(
        "CDR_PFI_STUDIES 与 common.patient_set.PFI_STUDIES 不一致; "
        "拒绝在不同癌种集合上生成标签。"
    )

CDR_TSV_PATH = (
    PROJECT_ROOT / "z_notes" / "reference" / "Liu2018_TCGA_CDR_附录" / "工作表内容" / "TCGA-CDR.tsv"
)
CDR_LABEL_SUBDIR = "labels_cdr_pfi"

METADATA_DIR = PROJECT_ROOT / "Clinic_Analyzer" / "data" / "datasets_csv" / "metadata"
SLIDE_METADATA_DIR = PROJECT_ROOT / "Clinic_Analyzer" / "data" / "datasets_csv" / "metadata_slide"
SPLIT_ROOT = PROJECT_ROOT / "Clinic_Analyzer" / "data" / "splits" / "5foldcv"

METADATA_COLUMNS = [
    "case_id",
    "slide_id",
    "age",
    "site",
    "is_female",
    "oncotree_code",
    "rna_file_name",
]


def cdr_label_dir(results_root: Path | str | None = None) -> Path:
    root = Path(results_root) if results_root else RESULTS_ROOT
    return root / CDR_LABEL_SUBDIR


def load_cdr_table() -> pd.DataFrame:
    """CDR 表限定 8 个 PFI 癌种;列名归一。"""
    if not CDR_TSV_PATH.is_file():
        raise FileNotFoundError(f"CDR 表不存在: {CDR_TSV_PATH}")
    cdr = pd.read_csv(CDR_TSV_PATH, sep="\t", low_memory=False)
    if cdr.columns[0] != "type" and cdr.columns[1] == "type":
        cdr = cdr.rename(columns={cdr.columns[0]: "index"})
    types = set(CDR_PFI_STUDIES.values())
    return cdr[cdr["type"].isin(types)].copy()


def _valid_cdr_rows(cdr: pd.DataFrame, study_type: str) -> pd.DataFrame:
    sub = cdr[cdr["type"] == study_type].copy()
    redacted = sub["Redaction"].notna()
    pfi = pd.to_numeric(sub["PFI"], errors="coerce")
    time = pd.to_numeric(sub["PFI.time"], errors="coerce")
    valid = ~redacted & pfi.notna() & time.notna() & (time > 0)
    return sub[valid].assign(_pfi=pfi[valid], _time=time[valid])


def _split_patient_ids(study: str) -> set[str]:
    split_dir = SPLIT_ROOT / study
    ids: set[str] = set()
    if not split_dir.is_dir():
        return ids
    for path in sorted(split_dir.glob("splits_*.csv")):
        df = pd.read_csv(path, low_memory=False)
        for col in ("train", "val", "test"):
            if col in df.columns:
                ids.update(str(v).strip() for v in df[col].dropna())
    return ids


def build_cdr_label_rows(study: str, cdr: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """返回 (标签行, 统计)。标签行 = CDR 有效行 ∩ 现有 metadata 患者。"""
    study_type = CDR_PFI_STUDIES[study]
    metadata_path = METADATA_DIR / f"{study}.csv"
    if not metadata_path.is_file():
        raise FileNotFoundError(f"metadata 不存在: {metadata_path}")
    meta = pd.read_csv(metadata_path, low_memory=False)
    meta_by_case = {str(row["case_id"]): row for _, row in meta.iterrows()}

    valid = _valid_cdr_rows(cdr, study_type)
    split_ids = _split_patient_ids(study)

    rows = []
    n_cdr_no_meta = 0
    for _, cdr_row in valid.iterrows():
        case_id = str(cdr_row["bcr_patient_barcode"]).strip()
        m = meta_by_case.get(case_id)
        if m is None:
            n_cdr_no_meta += 1
            continue
        pfi = int(cdr_row["_pfi"])
        rows.append(
            {
                "case_id": case_id,
                "slide_id": m["slide_id"],
                "age": m["age"],
                "site": m["site"],
                "survival_months": float(cdr_row["_time"]) / DAYS_PER_MONTH,
                "censorship": 0 if pfi == 1 else 1,
                "is_female": m["is_female"],
                "oncotree_code": m["oncotree_code"],
                "rna_file_name": m["rna_file_name"],
            }
        )
    out = pd.DataFrame(rows, columns=["case_id", "slide_id", "age", "site",
                                      "survival_months", "censorship", "is_female",
                                      "oncotree_code", "rna_file_name"])
    out = out.sort_values("case_id", kind="stable").reset_index(drop=True)

    label_ids = set(out["case_id"])
    meta_ids = set(meta_by_case)
    valid_ids = set(str(v) for v in valid["bcr_patient_barcode"])
    stats = {
        "study": study,
        "cdr_type": study_type,
        "cdr_rows": int((cdr["type"] == study_type).sum()),
        "cdr_valid": int(len(valid)),
        "cdr_no_meta": n_cdr_no_meta,
        "meta_rows": int(len(meta)),
        "meta_no_cdr": sorted(meta_ids - valid_ids),
        "n_meta_no_cdr": len(meta_ids - valid_ids),
        "label_rows": int(len(out)),
        "event_rows": int((out["censorship"] == 0).sum()),
        "censored_rows": int((out["censorship"] == 1).sum()),
        "cdr_valid_not_in_splits": sorted(valid_ids - split_ids),
        "n_cdr_valid_not_in_splits": len(valid_ids - split_ids),
        "split_not_in_cdr_valid": sorted(split_ids - valid_ids),
        "n_split_not_in_cdr_valid": len(split_ids - valid_ids),
        "cdr_label_source": str(CDR_TSV_PATH),
    }
    return out, stats


def cdr_label_path(study: str, landmark_time, results_root: Path | str | None = None) -> Path:
    root = Path(results_root) if results_root else RESULTS_ROOT
    return root / CDR_LABEL_SUBDIR / f"{study}__landmark_{int(landmark_time)}.csv"


def cdr_no_mask_label_path(study: str, results_root: Path | str | None = None) -> Path:
    root = Path(results_root) if results_root else RESULTS_ROOT
    return root / CDR_LABEL_SUBDIR / f"{study}__no_mask.csv"


def build_cdr_label_file(
    *,
    study: str,
    landmark_time=0,
    cdr: pd.DataFrame | None = None,
    results_root: Path | str | None = None,
    out_path: Path | str | None = None,
) -> tuple[Path, dict]:
    """写 CDR-PFI 标签 CSV(landmark T 风险集 + 时间原点平移,与现行
    landmark_labels 相同手术;T=0 时无剔除、无平移)。同时写 no_mask 变体
    (无风险集手术,内容与 T=0 相同)。返回 (path, stats)。"""
    landmark_time = float(landmark_time)
    if cdr is None:
        cdr = load_cdr_table()
    rows, stats = build_cdr_label_rows(study, cdr)

    # landmark 手术:T>0 时剔除 gt<=T、平移时间原点(与 landmark_labels 一致)
    df = rows.copy()
    times = pd.to_numeric(df["survival_months"], errors="coerce")
    gt_days = times * DAYS_PER_MONTH
    excluded_mask = gt_days <= landmark_time
    kept = df.loc[~excluded_mask].copy()
    shift_months = landmark_time / DAYS_PER_MONTH
    kept["survival_months"] = pd.to_numeric(kept["survival_months"], errors="coerce") - shift_months

    out_file = (
        Path(out_path)
        if out_path
        else cdr_label_path(study, landmark_time, results_root=results_root)
    )
    out_file.parent.mkdir(parents=True, exist_ok=True)
    kept.to_csv(out_file, index=False)

    # no_mask 变体:同一批 CDR 标签,不做风险集/平移
    no_mask_file = cdr_no_mask_label_path(study, results_root=results_root)
    df.to_csv(no_mask_file, index=False)

    stats.update(
        {
            "landmark_time_days": int(landmark_time),
            "label_out": str(out_file),
            "no_mask_out": str(no_mask_file),
            "days_per_month": DAYS_PER_MONTH,
            "shift_months": shift_months,
            "rows_after": int(len(kept)),
            "event_rows_after": int((kept["censorship"] == 0).sum()),
            "excluded_rows": int(excluded_mask.sum()),
            "excluded_cases": sorted({str(v) for v in df.loc[excluded_mask, "case_id"]}),
        }
    )
    out_file.with_suffix(".json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    no_mask_file.with_suffix(".json").write_text(
        json.dumps({**stats, "label_out": str(no_mask_file), "no_mask": True},
                   ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return out_file, stats


def cdr_slide_label_path(study: str, landmark_time, results_root: Path | str | None = None) -> Path:
    root = Path(results_root) if results_root else RESULTS_ROOT
    return root / CDR_LABEL_SUBDIR / f"{study}__landmark_{int(landmark_time)}_slide.csv"


def build_cdr_slide_label_file(
    *,
    study: str,
    landmark_time=0,
    cdr: pd.DataFrame | None = None,
    results_root: Path | str | None = None,
) -> tuple[Path | None, dict | None]:
    """多模态(WSI filter)专用 slide 级 CDR 标签。

    以 metadata_slide/{study}.csv 的 slide 行为骨架,按 case_id 用 CDR 标签
    覆写 survival_months / censorship;case 无 CDR 标签的 slide 行剔除。
    metadata_slide 未生成时返回 (None, None)(与 cindex._slide_landmark_label_file 同口径)。
    """
    slide_src = SLIDE_METADATA_DIR / f"{study}.csv"
    if not slide_src.is_file():
        return None, None
    if cdr is None:
        cdr = load_cdr_table()
    case_rows, case_stats = build_cdr_label_rows(study, cdr)
    cdr_by_case = {
        str(row["case_id"]): row for _, row in case_rows.iterrows()
    }
    slide = pd.read_csv(slide_src, low_memory=False)
    out_rows = []
    n_slide_dropped = 0
    for _, srow in slide.iterrows():
        cid = str(srow["case_id"]).strip()
        cdr_row = cdr_by_case.get(cid)
        if cdr_row is None:
            n_slide_dropped += 1
            continue
        out_rows.append(
            {
                "case_id": cid,
                "slide_id": srow["slide_id"],
                "age": srow["age"],
                "site": srow["site"],
                "survival_months": cdr_row["survival_months"],
                "censorship": cdr_row["censorship"],
                "is_female": srow["is_female"],
                "oncotree_code": srow["oncotree_code"],
                "rna_file_name": srow["rna_file_name"],
            }
        )
    df = pd.DataFrame(out_rows, columns=["case_id", "slide_id", "age", "site",
                                         "survival_months", "censorship",
                                         "is_female", "oncotree_code", "rna_file_name"])
    df = df.sort_values(["case_id", "slide_id"], kind="stable").reset_index(drop=True)

    landmark_time = float(landmark_time)
    times = pd.to_numeric(df["survival_months"], errors="coerce")
    gt_days = times * DAYS_PER_MONTH
    excluded_mask = gt_days <= landmark_time
    kept = df.loc[~excluded_mask].copy()
    shift_months = landmark_time / DAYS_PER_MONTH
    kept["survival_months"] = pd.to_numeric(kept["survival_months"], errors="coerce") - shift_months

    out_file = cdr_slide_label_path(study, landmark_time, results_root=results_root)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    kept.to_csv(out_file, index=False)
    stats = {
        **{k: v for k, v in case_stats.items() if k not in ("label_out", "no_mask_out")},
        "landmark_time_days": int(landmark_time),
        "label_out": str(out_file),
        "slide_rows_before": int(len(slide)),
        "slide_rows_after": int(len(kept)),
        "n_slide_dropped_no_cdr_label": n_slide_dropped,
        "slide_event_rows_after": int((kept["censorship"] == 0).sum()),
    }
    out_file.with_suffix(".json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    # raw 臂(no_mask)多模态 conf 引用 metadata_slide 原表;CDR 等价物 = 同内容
    # 的 no_mask_slide 变体(T=0 无剔除、无平移,与 landmark_0_slide 内容一致)。
    no_mask_slide = cdr_no_mask_slide_path(study, results_root=results_root)
    df.to_csv(no_mask_slide, index=False)
    no_mask_slide.with_suffix(".json").write_text(
        json.dumps({**stats, "label_out": str(no_mask_slide), "no_mask": True},
                   ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return out_file, stats


def cdr_no_mask_slide_path(study: str, results_root: Path | str | None = None) -> Path:
    root = Path(results_root) if results_root else RESULTS_ROOT
    return root / CDR_LABEL_SUBDIR / f"{study}__no_mask_slide.csv"


def build_all_cdr_labels(
    studies: list[str] | None = None,
    results_root: Path | str | None = None,
) -> pd.DataFrame:
    """全部(或指定)PFI 癌种生成 CDR 标签 + 汇总表 summary.csv。"""
    names = list(studies) if studies else list(CDR_PFI_STUDIES)
    cdr = load_cdr_table()
    summaries = []
    for study in names:
        out_file, stats = build_cdr_label_file(study=study, landmark_time=0, cdr=cdr,
                                               results_root=results_root)
        slide_file, slide_stats = build_cdr_slide_label_file(
            study=study, landmark_time=0, cdr=cdr, results_root=results_root
        )
        summaries.append(stats)
        print(f"{study}: {out_file}")
        print(
            f"  CDR 有效 {stats['cdr_valid']} -> 标签 {stats['label_rows']} 行 "
            f"(事件 {stats['event_rows']} / 删失 {stats['censored_rows']}); "
            f"meta∖CDR {stats['n_meta_no_cdr']} 人, CDR∖meta {stats['cdr_no_meta']} 人"
        )
        if slide_file is not None:
            print(
                f"  slide 级: {slide_file} "
                f"(slide {slide_stats['slide_rows_before']} -> {slide_stats['slide_rows_after']}, "
                f"事件 {slide_stats['slide_event_rows_after']})"
            )
    summary = pd.DataFrame(summaries)
    out_dir = cdr_label_dir(results_root)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / "summary.csv"
    summary.to_csv(summary_path, index=False)
    print(f"summary: {summary_path}")
    return summary
