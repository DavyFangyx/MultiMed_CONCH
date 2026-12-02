#!/usr/bin/env python3
"""字段实验 14 阶段 1 内层划分 prep（Exp03-MM-ext06）：外层训练集 → 5 个内层折。

规格：experiments/Exp03_编码模型与模态背景对照/Exp03-MM-ext06_多模态在临床基线之上的增量.md（阶段 1）。
要点：
  - 外层折 f 的训练患者 = 官方 5foldcv splits_{f}.csv 的 train 列 ∩ label case_id
    （label：brca/kirc/lihc 用 results/labels/{study}__landmark_0_slide.csv，
    luad/lusc 用 results/labels/{study}__landmark_0.csv）。绝不动官方 split 文件。
  - 内层划分沿用官方 generate_5fold_splits.build_stratified_folds 的分层口径：
    事件（censorship==0）/删失（censorship==1）分组、组内 sorted 后 shuffle、
    round-robin 轮转分配；随机源按任务指定 = np.random.default_rng(0)
    （官方外层 split 本身用 random.Random(1)，与本内层划分无关）。
  - 内层 split 文件落盘（官方同款格式：列 ["", train, val, test]，val==test）：
      outputs/field_signal/14_inner_search/{DS}/fold{f}/splits_{0..4}.csv
    划分记录：outputs/field_signal/14_inner_search/{DS}/fold{f}/split_meta.json
    总清单：outputs/field_signal/14_inner_search/prep_manifest.json
  - 纯 pandas/numpy，重复运行产生字节一致文件（可安全重跑）。

运行（cwd=CONCH-main/projects）：
  /data/fangyuxuan/miniconda3/envs/SurvPGC/bin/python scripts/field_signal_14_inner_prep.py [--force]
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT_ROOT = ROOT / "outputs" / "field_signal" / "14_inner_search"
SPLIT_ROOT = ROOT / "Clinic_Analyzer" / "data" / "splits" / "5foldcv"
LABEL_DIR = ROOT / "results" / "labels"

# (display_name, study, label_kind)；display 与 outputs/、results/ 目录一致（LIHC 为下划线）。
STUDIES = [
    ("TCGA-BRCA", "tcga_brca", "slide"),
    ("TCGA-KIRC", "tcga_kirc", "slide"),
    ("TCGA_LIHC", "tcga_lihc", "slide"),
    ("TCGA-LUAD", "tcga_luad", "patient"),
    ("TCGA-LUSC", "tcga_lusc", "patient"),
]
INNER_N_FOLDS = 5
INNER_SEED = 0  # 任务指定：np.random.default_rng(0)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def label_path_of(study: str, kind: str) -> Path:
    suffix = "_slide" if kind == "slide" else ""
    return LABEL_DIR / f"{study}__landmark_0{suffix}.csv"


def load_label_cases(study: str, kind: str) -> pd.DataFrame:
    """label 结构核对 + 患者级去重（slide 级 label 的重复 slide 行先核对时间/删失一致）。"""
    path = label_path_of(study, kind)
    df = pd.read_csv(path)
    for col in ("case_id", "survival_months", "censorship"):
        if col not in df.columns:
            raise SystemExit(f"[prep] {path} 缺列 {col}（现有: {list(df.columns)}）")
    cens_vals = set(pd.to_numeric(df["censorship"], errors="coerce").dropna().astype(int).unique())
    if not cens_vals <= {0, 1}:
        raise SystemExit(f"[prep] {path} censorship 取值异常: {cens_vals}")
    if "censorship" in df.columns and pd.to_numeric(df["censorship"], errors="coerce").isna().any():
        raise SystemExit(f"[prep] {path} censorship 含 NaN")
    times = pd.to_numeric(df["survival_months"], errors="coerce")
    if times.isna().any() or (times <= 0).any():
        raise SystemExit(f"[prep] {path} survival_months 含 NaN 或 <=0 行（gt<=0 口径外）")
    if kind == "slide":
        for cid, g in df.groupby("case_id", sort=False):
            if g["survival_months"].nunique() > 1 or g["censorship"].nunique() > 1:
                raise SystemExit(f"[prep] {path} 患者 {cid} 多 slide 行时间/删失不一致")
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


def prep_one(display: str, study: str, kind: str, fold: int, cases: pd.DataFrame,
             official: list[dict]) -> dict:
    fold_root = OUT_ROOT / display / f"fold{fold}"
    label_path = label_path_of(study, kind)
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

    n_outer_ev = int((train_rows["censorship"] == 0).sum())
    meta = {
        "dataset": display,
        "study": study,
        "outer_fold": fold,
        "label_file": str(label_path),
        "label_sha256": sha256_file(label_path),
        "label_kind": kind,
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
            "（官方外层 split 的 random.Random(1) 仅用于外层划分，与本内层重划分无关）"
        ),
        "inner_seed": INNER_SEED,
        "inner_folds": per_fold,
        "split_file_sha256": split_hashes,
        "written_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    (fold_root / "split_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[prep] {display} fold{fold}: outer_train={len(train_ids)} "
          f"(ev={n_outer_ev}) inner_folds={per_fold}", flush=True)
    return meta


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="强制重写（默认跳过已完成的 fold）")
    args = ap.parse_args()

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    records = []
    for display, study, kind in STUDIES:
        cases = load_label_cases(study, kind)
        official = read_official_splits(study)
        # 官方 split 患者集 vs label 患者集（记录，不拦截）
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
                if ok:
                    print(f"[prep] {display} fold{fold}: 已存在，跳过", flush=True)
                    records.append(meta)
                    continue
            meta = prep_one(display, study, kind, fold, cases, official)
            records.append(meta)

    manifest = {
        "experiment": "field_signal_14 阶段 1 内层划分 prep (Exp03-MM-ext06)",
        "generated": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "studies": [{"display": d, "study": s, "label_kind": k} for d, s, k in STUDIES],
        "inner_seed": INNER_SEED,
        "inner_n_folds": INNER_N_FOLDS,
        "n_tasks": len(records),
        "outputs_root": str(OUT_ROOT),
        "command": (
            f"cd {ROOT} && /data/fangyuxuan/miniconda3/envs/SurvPGC/bin/python "
            "scripts/field_signal_14_inner_prep.py" + (" --force" if args.force else "")
        ),
        "tasks": [
            {k: v for k, v in m.items() if k != "inner_folds"} | {"inner_folds": m["inner_folds"]}
            for m in records
        ],
    }
    (OUT_ROOT / "prep_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[prep] 完成 {len(records)} 个 (DS, fold) 内层划分 → {OUT_ROOT}/prep_manifest.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
