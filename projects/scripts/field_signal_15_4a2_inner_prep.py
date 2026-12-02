#!/usr/bin/env python3
"""Exp03-MM-ext07 4a-2 内层划分 prep：外层训练集 → 4 个内层折（定稿交叉拟合口径）。

规格：experiments/Exp03_编码模型与模态背景对照/Exp03-MM-ext07_信息层与实现层拆解.md
（顶部"2026-11-30 修订（4a 交叉拟合修正）"段 + 执行任务 4a-2 第 1 步）。

要点：
  - 外层折 f 的训练患者 = 官方 5foldcv splits_{f}.csv 的 train 列 ∩ label case_id。
    label：brca/kirc/lihc 用 results/labels/{study}__landmark_0_slide.csv；
    luad/lusc 用 phase1/_work/labels/{study}__landmark_0_slide_covered.csv（与 4a-2 任务
    文本一致；与 ext06 P/G/PG 训练同 label）。绝不动官方 split 文件。
  - 内层划分沿用官方 generate_5fold_splits.build_stratified_folds 的分层口径：
    事件（censorship==0）/删失（censorship==1）分组、组内 sorted 后 shuffle、
    round-robin 轮转分配；k=4；随机源 np.random.default_rng(0)（与
    field_signal_14_inner_prep.py 同族，仅 k 从 5 改 4）。
  - 内层 split 文件落盘（官方同款格式：列 ["", train, val, test]，val==test）：
      outputs/field_signal/15_crossfit_inner/{DS}/fold{f}/splits_{0..3}.csv
    划分记录：outputs/field_signal/15_crossfit_inner/{DS}/fold{f}/split_meta.json
  - 每 (arm, 内层折 j) 的隔离单折 run split 目录（evaluate.py --k 1 --k_start 0 --k_end 1 用）：
      outputs/field_signal/15_crossfit_inner/{DS}/fold{f}/run_splits/{arm}_i{j}/splits_0.csv
    （train=其余 3 内层折并集、val=第 j 折；字节级稳定，可重复生成）
  - C_搜索 fields.json：复制 outputs/field_signal/14_inner_search/{DS}/fold{f}/fields.json
    （逐字段核对 = 该折 result.json 的 recommended_subset）到
      outputs/field_signal/15_crossfit_inner/{DS}/fold{f}/fields_csearch.json
    并记录 SHA256；C_论文直接使用 templates/manual_schemes/SURVPGC/fields.json。
  - 总清单：outputs/field_signal/15_crossfit_inner/prep_manifest.json
  - 纯 pandas/numpy，重复运行产生字节一致文件（可安全重跑）。

运行（cwd=CONCH-main/projects）：
  /data/fangyuxuan/miniconda3/envs/SurvPGC/bin/python scripts/field_signal_15_4a2_inner_prep.py [--force]
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT_ROOT = ROOT / "outputs" / "field_signal" / "15_crossfit_inner"
SPLIT_ROOT = ROOT / "Clinic_Analyzer" / "data" / "splits" / "5foldcv"
LABEL_DIR = ROOT / "results" / "labels"
COVERED_LABEL_DIR = (ROOT / "results" / "field_signal" / "Exp03_context_dependence"
                     / "multimodal" / "ext06_base_increment" / "phase1" / "_work" / "labels")
INNER_SEARCH_OUT = ROOT / "outputs" / "field_signal" / "14_inner_search"
PAPER_TEMPLATE = ROOT / "templates" / "manual_schemes" / "SURVPGC" / "fields.json"

# (display_name, study, label_path)；display 与 outputs/、results/ 目录一致（LIHC 为下划线）。
STUDIES = [
    ("TCGA-BRCA", "tcga_brca", LABEL_DIR / "tcga_brca__landmark_0_slide.csv"),
    ("TCGA-KIRC", "tcga_kirc", LABEL_DIR / "tcga_kirc__landmark_0_slide.csv"),
    ("TCGA_LIHC", "tcga_lihc", LABEL_DIR / "tcga_lihc__landmark_0_slide.csv"),
    ("TCGA-LUAD", "tcga_luad", COVERED_LABEL_DIR / "tcga_luad__landmark_0_slide_covered.csv"),
    ("TCGA-LUSC", "tcga_lusc", COVERED_LABEL_DIR / "tcga_lusc__landmark_0_slide_covered.csv"),
]
INNER_N_FOLDS = 4
INNER_SEED = 0  # 任务指定：np.random.default_rng(0)

ARMS = ["P", "G", "PG", "Cpaper", "Csearch"]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_label_cases(label_path: Path) -> pd.DataFrame:
    """label 结构核对 + 患者级去重（slide 级 label 的重复 slide 行先核对时间/删失一致）。"""
    df = pd.read_csv(label_path)
    for col in ("case_id", "survival_months", "censorship"):
        if col not in df.columns:
            raise SystemExit(f"[prep] {label_path} 缺列 {col}（现有: {list(df.columns)}）")
    cens_vals = set(pd.to_numeric(df["censorship"], errors="coerce").dropna().astype(int).unique())
    if not cens_vals <= {0, 1}:
        raise SystemExit(f"[prep] {label_path} censorship 取值异常: {cens_vals}")
    if pd.to_numeric(df["censorship"], errors="coerce").isna().any():
        raise SystemExit(f"[prep] {label_path} censorship 含 NaN")
    times = pd.to_numeric(df["survival_months"], errors="coerce")
    if times.isna().any() or (times <= 0).any():
        raise SystemExit(f"[prep] {label_path} survival_months 含 NaN 或 <=0 行")
    for cid, g in df.groupby("case_id", sort=False):
        if g["survival_months"].nunique() > 1 or g["censorship"].nunique() > 1:
            raise SystemExit(f"[prep] {label_path} 患者 {cid} 多 slide 行时间/删失不一致")
    cases = df.drop_duplicates("case_id").copy()
    cases["case_id"] = cases["case_id"].astype(str)
    cases["censorship"] = cases["censorship"].astype(int)
    cases["survival_months"] = cases["survival_months"].astype(float)
    return cases.reset_index(drop=True)


def read_official_splits(study: str) -> list[dict]:
    """读官方 5foldcv 划分并验证分区性质（val==test、val 互斥、train = 全集−val）。"""
    split_dir = SPLIT_ROOT / study
    files = sorted(split_dir.glob("splits_*.csv"))
    if len(files) != 5:
        raise SystemExit(f"[prep] {split_dir} 应有 5 个 splits_*.csv，实际 {len(files)}")
    folds = []
    for path in files:
        df = pd.read_csv(path)
        for col in ("train", "val", "test"):
            if col not in df.columns:
                raise SystemExit(f"[prep] {path} 缺列 {col}")
        row = {col: {str(x) for x in df[col].dropna()} for col in ("train", "val", "test")}
        if row["val"] != row["test"]:
            raise SystemExit(f"[prep] {path}: val != test")
        folds.append((path, row))
    vals = [r["val"] for _, r in folds]
    for i in range(5):
        for j in range(i + 1, 5):
            if vals[i] & vals[j]:
                raise SystemExit(f"[prep] {study} val 折 {i}/{j} 有交集")
    all_patients = set().union(*vals)
    for i, (path, row) in enumerate(folds):
        if row["train"] != all_patients - vals[i]:
            raise SystemExit(f"[prep] {path}: train != 全集 − val_{i}")
    return [{"path": p, **r} for p, r in folds]


def build_stratified_folds(case_rows: pd.DataFrame, n_splits: int, rng) -> list[list[str]]:
    """官方 generate_5fold_splits.build_stratified_folds 同口径（随机源换成任务指定的 rng）。"""
    event = sorted(case_rows.loc[case_rows["censorship"].astype(int) == 0, "case_id"].astype(str).tolist())
    censored = sorted(case_rows.loc[case_rows["censorship"].astype(int) == 1, "case_id"].astype(str).tolist())
    rng.shuffle(event)
    rng.shuffle(censored)
    folds = [[] for _ in range(n_splits)]
    for index, case_id in enumerate(event):
        folds[index % n_splits].append(case_id)
    for index, case_id in enumerate(censored):
        folds[index % n_splits].append(case_id)
    return folds


def save_split_csv(train_ids: list[str], val_ids: list[str], output_path: Path) -> None:
    """官方 save_split_csv 同款格式（列 ["", train, val, test]，val==test，空位写 ""）。"""
    max_len = max(len(train_ids), len(val_ids))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["", "train", "val", "test"])
        for index in range(max_len):
            train_value = train_ids[index] if index < len(train_ids) else ""
            val_value = val_ids[index] if index < len(val_ids) else ""
            writer.writerow([index, train_value, val_value, val_value])


def prep_one(display: str, study: str, label_path: Path, fold: int, cases: pd.DataFrame,
             official: list[dict]) -> dict:
    fold_root = OUT_ROOT / display / f"fold{fold}"
    official_split_path = official[fold]["path"]

    train_ids = sorted(official[fold]["train"] & set(cases["case_id"]))
    train_rows = cases[cases["case_id"].isin(train_ids)].reset_index(drop=True)
    if len(train_rows) < INNER_N_FOLDS * 2:
        raise SystemExit(f"[prep] {display} fold{fold} 外层训练患者 {len(train_rows)} 过少")

    rng = np.random.default_rng(INNER_SEED)
    inner_folds = build_stratified_folds(train_rows, INNER_N_FOLDS, rng)

    split_hashes = {}
    per_fold = []
    for k, val_ids in enumerate(inner_folds):
        fold_train = [cid for j, f_ids in enumerate(inner_folds) if j != k for cid in f_ids]
        split_path = fold_root / f"splits_{k}.csv"
        save_split_csv(fold_train, val_ids, split_path)
        split_hashes[str(k)] = sha256_file(split_path)
        n_ev = sum(1 for cid in val_ids if int(cases.set_index("case_id").loc[cid, "censorship"]) == 0)
        per_fold.append({"fold": k, "n": len(val_ids), "n_events": n_ev,
                         "n_censored": len(val_ids) - n_ev})

    # ---- 每 (arm, 内层折 j) 的隔离单折 run split 目录
    run_split_hashes = {}
    for arm in ARMS:
        for k, val_ids in enumerate(inner_folds):
            fold_train = [cid for j, f_ids in enumerate(inner_folds) if j != k for cid in f_ids]
            run_path = fold_root / "run_splits" / f"{arm}_i{k}" / "splits_0.csv"
            save_split_csv(fold_train, val_ids, run_path)
            run_split_hashes[f"{arm}_i{k}"] = sha256_file(run_path)

    # ---- C_搜索 fields.json（复制 14_inner_search fold f 的 fields.json，核对 = recommended_subset）
    src_fields = INNER_SEARCH_OUT / display / f"fold{fold}" / "fields.json"
    src_result = INNER_SEARCH_OUT / display / f"fold{fold}" / "result.json"
    if not src_fields.is_file() or not src_result.is_file():
        raise SystemExit(f"[prep] {display} fold{fold} 缺 14_inner_search fields.json/result.json（先有内层搜索）")
    rec_subset = list((json.loads(src_result.read_text(encoding="utf-8")).get("recommended_subset") or []))
    src_subset = list((json.loads(src_fields.read_text(encoding="utf-8")).get("fields") or []))
    if src_subset != rec_subset:
        raise SystemExit(f"[prep] {display} fold{fold}: 14_inner_search fields.json != result.json recommended_subset")
    dst_fields = fold_root / "fields_csearch.json"
    shutil.copyfile(src_fields, dst_fields)

    n_outer_ev = int((train_rows["censorship"] == 0).sum())
    meta = {
        "experiment": "field_signal_15 4a-2 内层划分 (Exp03-MM-ext07 交叉拟合定稿)",
        "dataset": display,
        "study": study,
        "outer_fold": fold,
        "label_file": str(label_path),
        "label_sha256": sha256_file(label_path),
        "label_n_patients": int(cases["case_id"].nunique()),
        "label_n_events": int((cases["censorship"] == 0).sum()),
        "label_n_censored": int((cases["censorship"] == 1).sum()),
        "official_split_file": str(official_split_path),
        "official_split_sha256": sha256_file(official_split_path),
        "official_split_n_train": len(official[fold]["train"]),
        "official_split_n_val": len(official[fold]["val"]),
        "outer_train_source": "官方 5foldcv splits_{f}.csv train 列 ∩ label case_id（防泄露：绝不使用外层 val/test 患者）",
        "n_outer_train": len(train_ids),
        "n_outer_train_events": n_outer_ev,
        "n_outer_train_censored": len(train_ids) - n_outer_ev,
        "inner_method": (
            "沿用 Clinic_Analyzer/dataset_deployment/scripts/generate_5fold_splits.py "
            "build_stratified_folds 的分层口径：事件(censorship==0)/删失(censorship==1)分组、"
            f"组内 sorted 后 shuffle、round-robin 轮转分配 {INNER_N_FOLDS} 折；"
            f"随机源按任务指定 = np.random.default_rng({INNER_SEED})"
            "（与 scripts/field_signal_14_inner_prep.py 同族，仅 k 从 5 改为 4）"
        ),
        "inner_seed": INNER_SEED,
        "inner_folds": per_fold,
        "split_file_sha256": split_hashes,
        "run_split_sha256": run_split_hashes,
        "csearch_fields": {
            "source": str(src_fields),
            "source_sha256": sha256_file(src_fields),
            "copied_to": str(dst_fields),
            "copied_sha256": sha256_file(dst_fields),
            "subset": rec_subset,
            "matched_recommended_subset": True,
        },
        "paper_fields_template": str(PAPER_TEMPLATE),
        "paper_fields_template_sha256": sha256_file(PAPER_TEMPLATE),
        "written_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    (fold_root / "split_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[prep] {display} fold{fold}: outer_train={len(train_ids)} (ev={n_outer_ev}) "
          f"inner_folds={per_fold}", flush=True)
    return meta


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="强制重写（默认跳过已完成的 fold）")
    args = ap.parse_args()

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    records = []
    for display, study, label_path in STUDIES:
        cases = load_label_cases(label_path)
        official = read_official_splits(study)
        split_patients = set().union(*[r["train"] | r["val"] for r in official])
        label_patients = set(cases["case_id"])
        print(f"[prep] {display}: label={len(label_patients)} split={len(split_patients)} "
              f"split_not_in_label={len(split_patients - label_patients)} "
              f"label_not_in_split={len(label_patients - split_patients)}", flush=True)
        for fold in range(5):
            fold_root = OUT_ROOT / display / f"fold{fold}"
            if not args.force and (fold_root / "split_meta.json").exists():
                meta = json.loads((fold_root / "split_meta.json").read_text(encoding="utf-8"))
                ok = all((fold_root / f"splits_{k}.csv").exists() for k in range(INNER_N_FOLDS))
                ok = ok and (fold_root / "fields_csearch.json").exists()
                if ok:
                    print(f"[prep] {display} fold{fold}: 已存在，跳过", flush=True)
                    records.append(meta)
                    continue
            meta = prep_one(display, study, label_path, fold, cases, official)
            records.append(meta)

    manifest = {
        "experiment": "field_signal_15 4a-2 内层划分 prep (Exp03-MM-ext07 交叉拟合定稿)",
        "generated": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "studies": [{"display": d, "study": s, "label_file": str(l)} for d, s, l in STUDIES],
        "inner_seed": INNER_SEED,
        "inner_n_folds": INNER_N_FOLDS,
        "n_tasks": len(records),
        "outputs_root": str(OUT_ROOT),
        "command": (
            f"cd {ROOT} && /data/fangyuxuan/miniconda3/envs/SurvPGC/bin/python "
            "scripts/field_signal_15_4a2_inner_prep.py" + (" --force" if args.force else "")
        ),
        "tasks": records,
    }
    (OUT_ROOT / "prep_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[prep] 完成 {len(records)} 个 (DS, fold) 内层划分 → {OUT_ROOT}/prep_manifest.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
