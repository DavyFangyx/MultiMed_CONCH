#!/usr/bin/env python3
"""Exp02-method02 嵌套搜索配对 bootstrap:搜索臂 vs 固定臂(论文 4 方案 + FULL)。

协议逐字沿用 field_exp_ext09_bootstrap.py / field_signal_03_verify.py:
  2000 次患者级配对 bootstrap, rng=numpy.random.default_rng(0), 每个(数据集, 固定臂)
  比较各自重置; 折内按事件状态(censorship==0/==1)分层有放回抽取原组人数; 每次重采样
  重算 5 折 C 与等权平均差, Δ = C(搜索臂嵌套) − C(固定臂);
  np.quantile(finite, [0.025, 0.975], method='linear'); tied_tol=1e-8; ε=0.005。
判定: lo>ε 有增益 / hi<−ε 性能下降 / 区间完整落在±ε内 未见实质增益 / 其余 证据不足/不确定
  / 存在退化重采样则 区间不验收。
输入:
  搜索臂(每外层折一个 run): results/nested_lm0/search/{DS}/outer_{f}/test/greedy/prompt/
    landmark_0/{DS}/runs/{scheme}/mlp_clinic_flatten(split_0_results_val.pkl +
    val_result_fold0.csv; glob runs/*/mlp_clinic_flatten 须恰好一个)
  固定臂: results/nested_lm0/paper_lm0/runs/tcga_{study}__work_lm0_{WORK}_{DS}__landmark_0/
    mlp_clinic_flatten 与 tcga_{study}__full_lm0_{DS}__landmark_0/mlp_clinic_flatten
    (split_{f}_results_val.pkl + val_result_fold{f}.csv)
  统一划分: Clinic_Analyzer/data/splits/5foldcv/{study}/splits_{f}.csv 的 val 列。
逐折核验(任一不过即报错): 两臂 pkl 患者键 == val 患者集合; 两臂同一患者 time/censorship
  逐位一致; 重算 C 与两臂 val_result_fold*.csv 记录值误差 <= 1e-8。
输出:
  results_display/Exp02_field_selection/nested/nested_paired_bootstrap.csv(每癌种 5 行)
  results_display/Exp02_field_selection/nested/nested_paired_bootstrap_folds.csv(每癌种 25 行)
"""

from __future__ import annotations

import argparse
import math
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sksurv.metrics import concordance_index_censored

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from common.patient_set import main_datasets_by_label_events, validate_endpoint_for_dataset  # noqa: E402

SEARCH_ROOT = PROJECT_ROOT / "results" / "nested_lm0" / "search"
PAPER_RUNS = PROJECT_ROOT / "results" / "nested_lm0" / "paper_lm0" / "runs"
SPLIT_ROOT = PROJECT_ROOT / "Clinic_Analyzer" / "data" / "splits" / "5foldcv"
OUT_DIR = PROJECT_ROOT / "results_display" / "Exp02_field_selection" / "nested"

ARMS = ["MULTISURV", "SURVPGC", "MMSURV", "INTEGRATIVE_DNN", "FULL"]
N_BOOT = 2000
EPSILON = 0.005
TIED_TOL = 1e-8


def study_of(dataset: str) -> str:
    return dataset.strip().lower().replace("-", "_")


def search_run_dir(dataset: str, fold: int) -> Path:
    runs_root = (
        SEARCH_ROOT
        / dataset
        / f"outer_{fold}"
        / "test"
        / "greedy"
        / "prompt"
        / "landmark_0"
        / dataset
        / "runs"
    )
    candidates = sorted(runs_root.glob("*/mlp_clinic_flatten"))
    if len(candidates) != 1:
        raise FileNotFoundError(
            f"{dataset} outer_{fold}: runs/*/mlp_clinic_flatten 期望恰好 1 个, "
            f"实际 {len(candidates)}: {[str(c) for c in candidates]}"
        )
    return candidates[0]


def fixed_run_dir(dataset: str, arm: str) -> Path:
    study = study_of(dataset)
    if arm == "FULL":
        tag = f"{study}__full_lm0_{dataset}__landmark_0"
    else:
        tag = f"{study}__work_lm0_{arm}_{dataset}__landmark_0"
    return PAPER_RUNS / tag / "mlp_clinic_flatten"


def load_fold_risk(dir_path: Path, fold: int) -> dict:
    with open(dir_path / f"split_{fold}_results_val.pkl", "rb") as f:
        return pickle.load(f)


def cindex(time, censorship, risk):
    risk = np.asarray(risk, dtype=np.float64)
    time = np.asarray(time, dtype=np.float64)
    censorship = np.asarray(censorship, dtype=np.float64)
    nan_mask = np.isnan(risk)
    risk = np.delete(risk, np.argwhere(nan_mask))
    censorship = np.delete(censorship, np.argwhere(nan_mask))
    time = np.delete(time, np.argwhere(nan_mask))
    event = (1 - censorship).astype(bool)
    return concordance_index_censored(event, time, risk, tied_tol=TIED_TOL)[0]


def n_comparable_pairs(time, censorship):
    time = np.asarray(time, dtype=np.float64)
    censorship = np.asarray(censorship, dtype=np.float64)
    event_times = time[censorship == 0]
    if len(event_times) == 0:
        return 0
    sorted_t = np.sort(time)
    return int(np.sum(len(time) - np.searchsorted(sorted_t, event_times, side="right")))


def analyze_comparison(dataset: str, arm: str):
    search_dirs = [search_run_dir(dataset, f) for f in range(5)]
    fixed_dir = fixed_run_dir(dataset, arm)
    for f, d in enumerate(search_dirs):
        if not (d / "split_0_results_val.pkl").exists():
            raise FileNotFoundError(f"{dataset} outer_{f} 搜索臂缺 split_0_results_val.pkl: {d}")
    if not fixed_dir.exists():
        raise FileNotFoundError(f"{dataset} {arm} 固定臂 run 目录缺失: {fixed_dir}")
    study = study_of(dataset)

    fold_data = {}
    errors = []
    for fold in range(5):
        split_df = pd.read_csv(SPLIT_ROOT / study / f"splits_{fold}.csv")
        val_patients_sorted = sorted(set(split_df["val"].dropna().astype(str).tolist()))
        arm_arrays = {}
        for arm_name, dir_path, pkl_fold, csv_fold in (
            ("search", search_dirs[fold], 0, 0),
            ("fixed", fixed_dir, fold, fold),
        ):
            pkl = load_fold_risk(dir_path, pkl_fold)
            keys = set(pkl.keys())
            expected = set(val_patients_sorted)
            if keys != expected:
                errors.append(
                    f"{dataset} fold {fold} {arm_name}: pkl 患者 {len(keys)} != val 列 {len(expected)};"
                    f" 缺 {sorted(expected - keys)[:3]} 多 {sorted(keys - expected)[:3]}"
                )
            order = sorted(val_patients_sorted)
            times = np.array([pkl[p]["time"] for p in order], dtype=np.float64)
            censorships = np.array([pkl[p]["censorship"] for p in order], dtype=np.float64)
            risks = np.array([pkl[p]["risk"] for p in order], dtype=np.float64)
            c = cindex(times, censorships, risks)
            val_csv = pd.read_csv(dir_path / f"val_result_fold{csv_fold}.csv")
            recorded = float(val_csv["val_cindex"].iloc[-1])
            if not math.isclose(c, recorded, rel_tol=0.0, abs_tol=1e-8):
                errors.append(f"{dataset} fold {fold} {arm_name}: 重算 C={c!r} vs 记录 {recorded!r}")
            arm_arrays[arm_name] = (times, censorships, risks)
        ts, cen_s, rs = arm_arrays["search"]
        tf, cen_f, rf = arm_arrays["fixed"]
        if not (np.array_equal(ts, tf) and np.array_equal(cen_s, cen_f)):
            errors.append(f"{dataset} fold {fold}: 两臂验证时间或事件不一致")
        n_pairs = n_comparable_pairs(ts, cen_s)
        if n_pairs == 0:
            errors.append(f"{dataset} fold {fold}: 原始折无可比较生存对")
        fold_data[fold] = {
            "patients": sorted(val_patients_sorted),
            "times": ts,
            "censorships": cen_s,
            "risks": {"search": rs, "fixed": rf},
            "c": {"search": cindex(ts, cen_s, rs), "fixed": cindex(tf, cen_f, rf)},
            "n": len(val_patients_sorted),
            "n_events": int((cen_s == 0).sum()),
        }
    if errors:
        for e in errors:
            print(f"  [err] {e}")
        raise RuntimeError(f"{dataset} vs {arm} 逐折核验失败")

    # ---- bootstrap(系列同款; 每个数据集×臂比较各自重置 rng) ----
    rng = np.random.default_rng(0)
    event_idx = {}
    censored_idx = {}
    for fold in range(5):
        c = fold_data[fold]["censorships"]
        order = np.argsort(fold_data[fold]["patients"])
        event_idx[fold] = order[c[order] == 0]
        censored_idx[fold] = order[c[order] == 1]

    deltas = []
    degenerate = 0
    for _ in range(N_BOOT):
        cs = {"search": [], "fixed": []}
        bad = False
        for fold in range(5):
            e_draw = rng.choice(event_idx[fold], size=len(event_idx[fold]), replace=True)
            c_draw = rng.choice(censored_idx[fold], size=len(censored_idx[fold]), replace=True)
            idx = np.concatenate([e_draw, c_draw])
            t = fold_data[fold]["times"][idx]
            cen = fold_data[fold]["censorships"][idx]
            for arm_name in ("search", "fixed"):
                if n_comparable_pairs(t, cen) == 0:
                    bad = True
                    continue
                r = fold_data[fold]["risks"][arm_name][idx]
                cs[arm_name].append(cindex(t, cen, r))
        if bad:
            degenerate += 1
            deltas.append(np.nan)
            continue
        deltas.append(float(np.mean(cs["search"]) - np.mean(cs["fixed"])))
    deltas = np.asarray(deltas)
    n_nan = int(np.isnan(deltas).sum())
    finite = deltas[np.isfinite(deltas)]
    lo, hi = np.quantile(finite, [0.025, 0.975], method="linear")

    c_s_folds = [fold_data[f]["c"]["search"] for f in range(5)]
    c_f_folds = [fold_data[f]["c"]["fixed"] for f in range(5)]
    d_folds = [s - f for s, f in zip(c_s_folds, c_f_folds)]
    c_s_mean = float(np.mean(c_s_folds))
    c_f_mean = float(np.mean(c_f_folds))
    d_mean = c_s_mean - c_f_mean

    if n_nan > 0:
        verdict = "区间不验收:存在无可比较生存对的 bootstrap 重采样"
    elif lo > EPSILON:
        verdict = "有超过预设界值的增益"
    elif hi < -EPSILON:
        verdict = "性能下降"
    elif -EPSILON <= lo and hi <= EPSILON:
        verdict = "当前评估下未见实质增益"
    else:
        verdict = "证据不足/不确定"

    fold_rows = [
        {
            "dataset": dataset,
            "arm": arm,
            "fold": f,
            "n_val": fold_data[f]["n"],
            "n_events": fold_data[f]["n_events"],
            "c_search": fold_data[f]["c"]["search"],
            "c_arm": fold_data[f]["c"]["fixed"],
            "d_k": d_folds[f],
        }
        for f in range(5)
    ]
    print(
        f"[bootstrap] {dataset} vs {arm}: C(搜索)={c_s_mean:.4f} C({arm})={c_f_mean:.4f} "
        f"ΔC={d_mean:+.4f} CI=[{lo:.4f}, {hi:.4f}] nan={n_nan} → {verdict}"
    )
    return {
        "dataset": dataset,
        "arm": arm,
        "c_search_mean": c_s_mean,
        "c_search_std": float(np.std(c_s_folds, ddof=1)),
        "c_arm_mean": c_f_mean,
        "c_arm_std": float(np.std(c_f_folds, ddof=1)),
        "delta_mean": d_mean,
        "ci_low": float(lo),
        "ci_high": float(hi),
        "n_boot": N_BOOT,
        "n_boot_degenerate": n_nan,
        "epsilon": EPSILON,
        "verdict": verdict,
    }, fold_rows


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="OS 嵌套搜索与固定配置的患者配对 bootstrap")
    parser.add_argument("--datasets", default=None, help="逗号分隔；默认当前 OS 主集")
    args = parser.parse_args(argv)
    datasets = ([name.strip() for name in args.datasets.split(",") if name.strip()]
                if args.datasets else main_datasets_by_label_events(threshold=100))
    if not datasets:
        parser.error("--datasets 不能为空")
    for dataset in datasets:
        validate_endpoint_for_dataset(dataset, "OS")
    rows = []
    all_folds = []
    failed = []
    for ds in datasets:
        for arm in ARMS:
            try:
                row, fold_rows = analyze_comparison(ds, arm)
                rows.append(row)
                all_folds.extend(fold_rows)
            except Exception as exc:  # noqa: BLE001
                failed.append((ds, arm, exc))
                print(f"[bootstrap] FAIL {ds} vs {arm}: {exc}")
    if failed:
        print(f"[bootstrap] {len(failed)} 个比较失败,不写表")
        return 2
    summary = pd.DataFrame(rows)
    folds_df = pd.DataFrame(all_folds)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    summary.to_csv(OUT_DIR / "nested_paired_bootstrap.csv", index=False)
    folds_df.to_csv(OUT_DIR / "nested_paired_bootstrap_folds.csv", index=False)
    print(f"[bootstrap] 表已写: {OUT_DIR / 'nested_paired_bootstrap.csv'} / "
          f"{OUT_DIR / 'nested_paired_bootstrap_folds.csv'}")
    print(f"[bootstrap] {len(rows)} 行结果表:")
    print(summary.to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
