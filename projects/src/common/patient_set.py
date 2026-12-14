"""Patient-level front filter: authoritative patient set = label metadata.

患者级前置过滤(2026-10-09 用户拍板):gt≤0 等已明确不可靠的患者,应在**字段级
预处理(统计/筛选/编码)之前**就从病例集中剔除——而不是等到评估期才被
label ∩ split 静默丢弃。

权威患者集 = Clinic_Analyzer 的 label metadata(评估实际使用 label ∩ split;
label 已不含 gt≤0 患者,D7 口径)。字段链的病例加载一律收敛到本患者集:
stats / filter / field bank(含 raw 变体)/ baseline / hgcn 的拟合与编码
都只看见可靠患者;审计阶段(time_stats / leak audit / presence / scan)
不经过本过滤——保持原始口径;event_stats 另出 n_event_label 列
(label 患者集有效事件)供数据集分档协议分档。
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]

STUDY_BY_DISPLAY = {
    "TCGA-ACC": "tcga_acc",
    "TCGA-BLCA": "tcga_blca",
    "TCGA-BRCA": "tcga_brca",
    "TCGA-CESC": "tcga_cesc",
    "TCGA-CHOL": "tcga_chol",
    "TCGA-COAD": "tcga_coad",
    "TCGA-DLBC": "tcga_dlbc",
    "TCGA-ESCA": "tcga_esca",
    "TCGA-GBM": "tcga_gbm",
    "TCGA-HNSC": "tcga_hnsc",
    "TCGA-KICH": "tcga_kich",
    "TCGA-KIRC": "tcga_kirc",
    "TCGA-KIRP": "tcga_kirp",
    "TCGA-LAML": "tcga_laml",
    "TCGA-LGG": "tcga_lgg",
    "TCGA-LIHC": "tcga_lihc",
    "TCGA_LIHC": "tcga_lihc",
    "TCGA-LUAD": "tcga_luad",
    "TCGA-LUSC": "tcga_lusc",
    "TCGA-MESO": "tcga_meso",
    "TCGA-OV": "tcga_ov",
    "TCGA-PAAD": "tcga_paad",
    "TCGA-PCPG": "tcga_pcpg",
    "TCGA-PRAD": "tcga_prad",
    "TCGA-READ": "tcga_read",
    "TCGA-SARC": "tcga_sarc",
    "TCGA-SKCM": "tcga_skcm",
    "TCGA-STAD": "tcga_stad",
    "TCGA-TGCT": "tcga_tgct",
    "TCGA-THCA": "tcga_thca",
    "TCGA-THYM": "tcga_thym",
    "TCGA-UCEC": "tcga_ucec",
    "TCGA-UCS": "tcga_ucs",
    "TCGA-UVM": "tcga_uvm",
    "CPTAC": "cptac",
    "MMRF": "mmrf",
}

DEFAULT_ANALYZER_LABEL_ROOT = PROJECT_ROOT / "Clinic_Analyzer" / "data" / "datasets_csv" / "metadata"

# Endpoint assignment used by the experiment entry points.  The CDR-PFI
# labels are an isolated asset; they must not silently replace the OS labels
# for the same cancer (notably BRCA and LGG).
ENDPOINT_OS = "OS"
ENDPOINT_PFI = "PFI"
VALID_ENDPOINTS = (ENDPOINT_OS, ENDPOINT_PFI)
PFI_STUDIES = frozenset({
    "tcga_brca", "tcga_dlbc", "tcga_lgg", "tcga_prad",
    "tcga_read", "tcga_tgct", "tcga_thca", "tcga_thym",
})
OS_STUDIES = frozenset(
    study for study in STUDY_BY_DISPLAY.values()
    if study.startswith("tcga_") and study != "tcga_pcpg" and study not in PFI_STUDIES
)
_ENDPOINT_SPLIT_ROOTS = {
    ENDPOINT_OS: PROJECT_ROOT / "Clinic_Analyzer" / "data" / "splits" / "5foldcv",
    ENDPOINT_PFI: PROJECT_ROOT / "Clinic_Analyzer" / "data" / "splits" / "cdr_pfi",
}
_ENDPOINT_RESULTS_ROOTS = {
    ENDPOINT_OS: PROJECT_ROOT / "results",
    ENDPOINT_PFI: PROJECT_ROOT / "results_cdr_pfi",
}
_ENDPOINT_LABEL_ROOTS = {
    ENDPOINT_PFI: PROJECT_ROOT / "results" / "labels_cdr_pfi",
}


def normalize_endpoint(endpoint: str | None = None) -> str:
    value = str(endpoint or ENDPOINT_OS).strip().upper()
    if value not in VALID_ENDPOINTS:
        raise ValueError(f"unsupported endpoint {endpoint!r}; expected one of: {', '.join(VALID_ENDPOINTS)}")
    return value


def endpoint_for_dataset(dataset: str, endpoint: str | None = None) -> str:
    """Resolve an endpoint, inferring the configured TCGA assignment when omitted."""
    study = display_to_study(dataset)
    if endpoint is None or not str(endpoint).strip():
        value = ENDPOINT_PFI if study in PFI_STUDIES else ENDPOINT_OS
    else:
        value = normalize_endpoint(endpoint)
    return validate_endpoint_for_dataset(dataset, value)


def endpoint_studies(endpoint: str | None = None) -> frozenset[str]:
    value = normalize_endpoint(endpoint)
    return OS_STUDIES if value == ENDPOINT_OS else PFI_STUDIES


def validate_endpoint_for_dataset(dataset: str, endpoint: str | None = None) -> str:
    """Reject a TCGA dataset routed to the other configured endpoint."""
    study = display_to_study(dataset)
    if study == "tcga_pcpg":
        raise ValueError("dataset 'TCGA-PCPG' is excluded from both configured endpoints")
    value = normalize_endpoint(endpoint) if endpoint is not None else (
        ENDPOINT_PFI if study in PFI_STUDIES else ENDPOINT_OS
    )
    if study in OS_STUDIES | PFI_STUDIES and study not in endpoint_studies(value):
        raise ValueError(
            f"dataset {dataset!r} belongs to endpoint {ENDPOINT_PFI if study in PFI_STUDIES else ENDPOINT_OS}, "
            f"not {value}; pass the matching --endpoint explicitly"
        )
    return value


def endpoint_split_root(endpoint: str | None = None, *, root: Path | str | None = None) -> Path:
    path = _ENDPOINT_SPLIT_ROOTS[normalize_endpoint(endpoint)]
    if root is None:
        return path
    return Path(root) / path.relative_to(PROJECT_ROOT)


def endpoint_results_root(endpoint: str | None = None) -> Path:
    return _ENDPOINT_RESULTS_ROOTS[normalize_endpoint(endpoint)]


def endpoint_label_path(
    dataset: str,
    endpoint: str | None = None,
    *,
    analyzer_dir: Path | str | None = None,
) -> Path:
    """Return the base label file for an endpoint without landmark surgery."""
    study = display_to_study(dataset)
    value = validate_endpoint_for_dataset(dataset, endpoint)
    if value == ENDPOINT_OS:
        return label_metadata_path(study, analyzer_dir=analyzer_dir)
    return _ENDPOINT_LABEL_ROOTS[value] / f"{study}__no_mask.csv"


def display_to_study(dataset: str) -> str:
    if dataset in STUDY_BY_DISPLAY:
        return STUDY_BY_DISPLAY[dataset]
    return str(dataset).strip().lower().replace("-", "_")


def label_metadata_path(study: str, *, analyzer_dir: Path | str | None = None) -> Path:
    """metadata CSV 路径;analyzer_dir = Clinic_Analyzer 根目录(默认本仓库的)。"""
    if analyzer_dir is None:
        return DEFAULT_ANALYZER_LABEL_ROOT / f"{study}.csv"
    return Path(analyzer_dir) / "data" / "datasets_csv" / "metadata" / f"{study}.csv"


def label_patient_ids(
    dataset: str,
    *,
    analyzer_dir: Path | str | None = None,
    endpoint: str | None = None,
) -> set[str]:
    path = endpoint_label_path(dataset, endpoint, analyzer_dir=analyzer_dir)
    if not path.exists():
        raise FileNotFoundError(f"label metadata 不存在: {path}(患者级前置过滤需要)")
    df = pd.read_csv(path)
    if "case_id" not in df.columns:
        raise ValueError(f"{path} has no case_id column")
    return {str(x) for x in df["case_id"].tolist()}


def label_event_count(
    dataset: str,
    *,
    analyzer_dir: Path | str | None = None,
    endpoint: str | None = None,
) -> dict:
    """label 患者集的 (n_patients, n_event, n_censored)。

    数据集分档协议主集门槛(2026-10-09 用户拍板)的计数口径 = label 患者集有效事件
    (censorship==0,SurvPGC 约定 1=删失):患者在字段级预处理之前即已收敛到
    label 患者集,门槛须与之同口径(raw n_event 含 gt≤0 等从不进训练的病例)。
    """
    path = endpoint_label_path(dataset, endpoint, analyzer_dir=analyzer_dir)
    if not path.exists():
        raise FileNotFoundError(f"label metadata 不存在: {path}")
    df = pd.read_csv(path)
    censor_cols = [c for c in df.columns if c.lower() == "censorship"]
    if not censor_cols:
        raise ValueError(f"{path} has no censorship column")
    series = pd.to_numeric(df[censor_cols[0]], errors="coerce")
    invalid = ~series.isin((0, 1))
    if invalid.any():
        raise ValueError(f"{path} has invalid censorship values: {df.loc[invalid, censor_cols[0]].tolist()}")
    n_event = int((series == 0).sum())
    n_censored = int((series == 1).sum())
    return {
        "n_patients": len(df),
        "n_event": n_event,
        "n_censored": n_censored,
    }


def tcga_label_event_table(endpoint: str | None = None) -> dict[str, int]:
    """显示名 -> endpoint label 患者集有效事件(仅 TCGA,下划线变体优先)。"""
    allowed_studies = endpoint_studies(endpoint)
    display_by_study: dict[str, str] = {}
    for display in sorted(STUDY_BY_DISPLAY):
        study = STUDY_BY_DISPLAY[display]
        if study in display_by_study and "_" not in display_by_study[study]:
            display_by_study[study] = display
        elif study not in display_by_study:
            display_by_study[study] = display
    table: dict[str, int] = {}
    for study, display in sorted(display_by_study.items()):
        if not display.upper().startswith("TCGA") or study not in allowed_studies:
            continue
        table[display] = label_event_count(display, endpoint=endpoint)["n_event"]
    return table


def pipeline_tcga_datasets() -> list[str]:
    """TCGA projects for the main pipeline: 32, excluding PCPG.

    Event-count thresholds are deliberately not applied here; the main
    pipeline covers all TCGA projects and uses their endpoint-specific labels
    and splits.
    """
    import json

    payload = json.loads((PROJECT_ROOT / "datasets.json").read_text(encoding="utf-8"))
    return sorted(
        name for name in payload
        if str(name).startswith("TCGA") and name != "TCGA-PCPG"
    )


def main_datasets_by_label_events(
    threshold: int = 100,
    *,
    endpoint: str | None = None,
) -> list[str]:
    """Endpoint 主集：endpoint label 有效事件 >= threshold。

    默认 endpoint=OS。PFI 癌种必须显式请求 endpoint=PFI；这防止旧 OS
    metadata 把 BRCA/LGG 等 PFI 癌种混入本轮 OS 主集。
    """
    value = normalize_endpoint(endpoint)
    names = sorted(
        name for name, count in tcga_label_event_table(value).items()
        if count >= threshold
    )
    if not names:
        raise RuntimeError(f"{value} 主集为空(label 患者集有效事件 >= {threshold})")
    return names


def restrict_cases_to_label_patients(
    cases: list[dict],
    dataset: str,
    *,
    analyzer_dir: Path | str | None = None,
    endpoint: str | None = None,
    quiet: bool = False,
) -> tuple[list[dict], dict]:
    """按 label 患者集过滤病例;返回 (kept, stats)。患者级前置口径(2026-10-09)。"""
    patients = label_patient_ids(dataset, analyzer_dir=analyzer_dir, endpoint=endpoint)
    kept: list[dict] = []
    dropped: list[str] = []
    for case in cases:
        pid = str(case.get("submitter_id", "")).strip()
        if pid in patients:
            kept.append(case)
        else:
            dropped.append(pid)
    stats = {
        "dataset": dataset,
        "n_cases_loaded": len(cases),
        "n_label_patients": len(patients),
        "n_kept": len(kept),
        "n_dropped": len(dropped),
        "dropped_ids": sorted(dropped),
    }
    if not quiet:
        print(
            f"  [patient filter] {dataset}: {len(cases)} 病例 → {len(kept)} 保留 / "
            f"{len(dropped)} 剔除(label 患者集 = {len(patients)})"
        )
    return kept, stats
