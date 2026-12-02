"""从现行 label metadata 重生成 5 折 split(只读 label,不再重建 label)。

label 重建已拆到 rebuild_labels.py(t_write + 原始 JSON → 生存结局表,规则0 先删
坏行);本脚本只读 Clinic_Analyzer/data/datasets_csv/metadata/{study}.csv,按
censorship 分层切 5 折(seed 确定性轮转)。多模态 5 集(BRCA/COAD/KIRC/KIRP/LIHC)
在这一步自动做 W∩C∩G∩RNA 完备过滤(依赖 SurvPGC_Workspace 的 WSI .pt / C / G
目录与 rna_clean.csv)→ 多模态功能不受影响(runbook 阶段1 ⓪b)。

5 折文件格式:splits_{fold}.csv,列 = [train, val, test],val 与 test 相同;
greedy 只读不生成(src/greedy/splits.py)。
"""

from __future__ import annotations

import argparse
import csv
import random
import sys
from pathlib import Path

import pandas as pd

ANALYZER_ROOT = Path(__file__).resolve().parents[2]
if str(ANALYZER_ROOT) not in sys.path:
    sys.path.insert(0, str(ANALYZER_ROOT))

from dataset_deployment.registry import (
    ANALYZER_DATA_ROOT,
    MULTIMODAL_STUDIES,
    SURVPGC_ROOT,
    get_dataset_config,
    infer_standard_paths,
    list_enabled_studies,
)
from dataset_deployment.workspace_features import build_case_feature_index


def resolve_studies(study: str | None, run_all: bool) -> list[str]:
    if study and run_all:
        raise ValueError("Use either --study or --all, not both.")
    if run_all:
        return list_enabled_studies()
    if study:
        get_dataset_config(study)
        return [study]
    return list_enabled_studies()


def load_label(config, label_path: Path | None = None) -> pd.DataFrame:
    path = Path(label_path) if label_path else ANALYZER_DATA_ROOT / config.metadata_csv
    if not path.exists():
        raise FileNotFoundError(f"label 文件不存在: {path}(先跑 rebuild_labels.py --all)")
    return pd.read_csv(path)


def save_split_csv(train_ids: list[str], val_ids: list[str], output_path: Path) -> None:
    max_len = max(len(train_ids), len(val_ids))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["", "train", "val", "test"])
        for index in range(max_len):
            train_value = train_ids[index] if index < len(train_ids) else ""
            val_value = val_ids[index] if index < len(val_ids) else ""
            writer.writerow([index, train_value, val_value, val_value])


def build_stratified_folds(case_rows: pd.DataFrame, n_splits: int, seed: int) -> list[list[str]]:
    event_cases = sorted(case_rows.loc[case_rows["censorship"].astype(int) == 0, "case_id"].astype(str).tolist())
    censored_cases = sorted(case_rows.loc[case_rows["censorship"].astype(int) == 1, "case_id"].astype(str).tolist())
    rng = random.Random(seed)
    rng.shuffle(event_cases)
    rng.shuffle(censored_cases)
    folds = [[] for _ in range(n_splits)]
    for index, case_id in enumerate(event_cases):
        folds[index % n_splits].append(case_id)
    for index, case_id in enumerate(censored_cases):
        folds[index % n_splits].append(case_id)
    return folds


def collect_case_set_from_dirs(root: Path) -> tuple[list[str], dict[str, set[str]], set[str]]:
    if not root.exists():
        return [], {}, set()
    dir_names = sorted([path.name for path in root.iterdir() if path.is_dir()])
    case_sets: dict[str, set[str]] = {}
    for name in dir_names:
        case_sets[name] = set(build_case_feature_index(root / name).keys())
    if not case_sets:
        return dir_names, case_sets, set()
    return dir_names, case_sets, set.intersection(*case_sets.values())


def collect_wsi_ready_cases(metadata_df: pd.DataFrame, data_root_dir: Path) -> set[str]:
    if not data_root_dir.exists():
        return set()
    ready_cases: set[str] = set()
    for case_id, group in metadata_df.groupby("case_id", sort=False):
        all_present = True
        for slide_id in group["slide_id"].dropna().astype(str):
            slide_stub = slide_id[:-4] if slide_id.endswith(".svs") else slide_id
            if not (data_root_dir / f"{slide_stub}.pt").exists():
                all_present = False
                break
        if all_present:
            ready_cases.add(str(case_id))
    return ready_cases


def filter_multimodal_complete_cases(study: str, metadata_df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, object]]:
    config = get_dataset_config(study)
    paths = infer_standard_paths(study)
    orig_metadata_path = SURVPGC_ROOT / config.metadata_csv
    orig_metadata_df = pd.read_csv(orig_metadata_path) if orig_metadata_path.exists() else metadata_df
    wsi_cases = collect_wsi_ready_cases(orig_metadata_df, paths["data_root_dir"])
    clinic_dir_names, _, clinic_cases = collect_case_set_from_dirs(paths["workspace_root"] / "C")
    gene_dir_names, _, gene_cases = collect_case_set_from_dirs(paths["workspace_root"] / "G")
    rna_csv_path = paths["omics_dir"] / "rna_clean.csv"
    rna_cases = set()
    if rna_csv_path.exists():
        rna_df = pd.read_csv(rna_csv_path, index_col=0)
        rna_cases = set(rna_df.index.astype(str))
    eligible = set(metadata_df["case_id"].astype(str)) & wsi_cases & clinic_cases & gene_cases & rna_cases
    filtered = metadata_df[metadata_df["case_id"].astype(str).isin(eligible)].copy()
    extra = {
        "wsi_ready_cases": len(wsi_cases),
        "clinic_ready_cases": len(clinic_cases),
        "gene_fm_ready_cases": len(gene_cases),
        "rna_csv_ready_cases": len(rna_cases),
        "pcg_complete_cases": len(eligible),
        "clinic_dirs": ";".join(clinic_dir_names),
        "gene_dirs": ";".join(gene_dir_names),
        "eligibility_mode": "pcg_complete",
    }
    return filtered, extra


def generate_splits_from_label(
    study: str,
    n_splits: int = 5,
    seed: int = 1,
    label_path: Path | None = None,
    out_dir: Path | None = None,
    no_multimodal_filter: bool = False,
) -> dict[str, object]:
    config = get_dataset_config(study)
    metadata_df = load_label(config, label_path)
    summary = {
        "study": study,
        "label_source": str(label_path) if label_path else str(ANALYZER_DATA_ROOT / config.metadata_csv),
        "label_patients": int(metadata_df["case_id"].nunique()),
        "label_event_cases": int((metadata_df["censorship"] == 0).sum()),
        "label_censored_cases": int((metadata_df["censorship"] == 1).sum()),
        "eligibility_mode": "clinic_only",
    }
    # CDR 隔离 split(--no-multimodal-filter)不套 W∩C∩G∩RNA 完备过滤:
    # 新标签患者集即 split 患者集,缺模态的病例由训练时按标签文件交集处理。
    if study in MULTIMODAL_STUDIES and not no_multimodal_filter:
        metadata_df, extra = filter_multimodal_complete_cases(study, metadata_df)
        summary.update(extra)
    split_dir = Path(out_dir) if out_dir else ANALYZER_DATA_ROOT / "splits" / "5foldcv" / config.study
    split_dir.mkdir(parents=True, exist_ok=True)
    relative_split_dir = split_dir.relative_to(ANALYZER_ROOT)
    case_ids = metadata_df["case_id"].astype(str).tolist()
    status = "ok"
    if len(case_ids) < n_splits:
        for fold in range(n_splits):
            (split_dir / f"splits_{fold}.csv").unlink(missing_ok=True)
        status = "insufficient_eligible_cases"
        return {"folds": n_splits, "output": str(relative_split_dir), "status": status, **summary}
    folds = build_stratified_folds(metadata_df, n_splits=n_splits, seed=seed)
    for fold, val_ids in enumerate(folds):
        train_ids = [case_id for idx, fold_cases in enumerate(folds) if idx != fold for case_id in fold_cases]
        save_split_csv(train_ids, val_ids, split_dir / f"splits_{fold}.csv")
    return {"folds": n_splits, "output": str(relative_split_dir), "status": status, **summary}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate Clinic Analyzer clinic-only 5-fold splits.")
    parser.add_argument("--study", type=str, default=None)
    parser.add_argument("--all", action="store_true", dest="run_all")
    parser.add_argument("--n-splits", type=int, default=5)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument(
        "--label-file",
        type=str,
        default=None,
        help="用指定 label CSV 代替现行 metadata 生成 split(隔离标签源,如 CDR-PFI 标签)",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default=None,
        help="split 输出目录;缺省沿用 data/splits/5foldcv/{study}",
    )
    parser.add_argument(
        "--no-multimodal-filter",
        action="store_true",
        help="多模态癌种不做 W∩C∩G∩RNA 完备过滤(隔离标签源场景,如 CDR-PFI split)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.label_file and args.run_all:
        raise ValueError("--label-file 只支持单癌种(--study);--all 会串用同一份标签文件")
    label_path = Path(args.label_file).expanduser().resolve() if args.label_file else None
    out_dir = Path(args.out_dir).expanduser().resolve() if args.out_dir else None
    summaries = []
    for study in resolve_studies(args.study, args.run_all):
        try:
            result = generate_splits_from_label(
                study,
                n_splits=args.n_splits,
                seed=args.seed,
                label_path=label_path,
                out_dir=out_dir / study if out_dir else None,
                no_multimodal_filter=args.no_multimodal_filter,
            )
        except Exception as exc:
            result = {"study": study, "status": f"failed: {exc}"}
        summaries.append(result)
        print(result)
    summary_dir = out_dir if out_dir else ANALYZER_DATA_ROOT / "splits" / "5foldcv"
    summary_path = summary_dir / "summary.csv"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(summaries).to_csv(summary_path, index=False)
    print(f"wrote {summary_path}")


if __name__ == "__main__":
    main()
