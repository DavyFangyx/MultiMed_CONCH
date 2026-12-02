#!/usr/bin/env python3
"""Exp01-ext09 bootstrap 区间敏感性:JOINT(整段)vs PER-FIELD(逐字段)。

协议逐字沿用系列口径(field_signal_03_verify):
  2000 次患者级配对 bootstrap, rng=numpy.random.default_rng(0) 单次重置,
  折内按事件状态分层有放回抽取原组人数, 每次重算 5 折 C 与等权平均差,
  quantile(method='linear') 取 2.5%/97.5%; tied_tol=1e-8; ε=0.005。
输入 = 两臂 run 目录的 split_{fold}_results_val.pkl(患者级 time/risk/censorship);
逐折核验: 两臂验证患者/时间/事件一致, 重算 C 与 val_result_fold{f}.csv 差 <= 1e-8。
输出:
  results/field_signal/Exp01_field_effects/extensions/ext09_joint_vs_perfield/
    {bootstrap_ci.csv, bootstrap_folds.csv}
"""

from __future__ import annotations

import math
import pickle
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC = PROJECT_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sksurv.metrics import concordance_index_censored  # noqa: E402

import Test_3_common as C  # noqa: E402
from greedy.data import display_to_study  # noqa: E402

EXT09 = PROJECT_ROOT / "results" / "field_signal" / "Exp01_field_effects" / "extensions" / "ext09_joint_vs_perfield"
PERFIELD_RUNS = PROJECT_ROOT / "results" / "paper_lm0" / "runs"
SPLIT_ROOT = PROJECT_ROOT / "Clinic_Analyzer" / "data" / "splits" / "5foldcv"

N_BOOT = 2000
EPSILON = 0.005
TIED_TOL = 1e-8


def run_dir(dataset: str, arm: str) -> Path:
    study = display_to_study(dataset)
    if arm == "joint":
        return EXT09 / "paper_lm0" / "runs" / f"{study}__joint_lm0_{dataset}__landmark_0" / "mlp_clinic_flatten"
    return PERFIELD_RUNS / f"{study}__greedy_lm0_{dataset}__landmark_0" / "mlp_clinic_flatten"


def load_fold_risk(dir_path: Path, fold: int) -> dict[str, dict]:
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


def analyze_dataset(dataset: str):
    joint_dir = run_dir(dataset, "joint")
    perfield_dir = run_dir(dataset, "perfield")
    if not (joint_dir / "s_0_checkpoint.pt").exists() or not (perfield_dir / "s_0_checkpoint.pt").exists():
        raise FileNotFoundError(f"缺少 run 目录: joint={joint_dir.exists()} perfield={perfield_dir.exists()} ({dataset})")
    study = display_to_study(dataset)

    fold_data = {}
    errors = []
    for fold in range(5):
        split_df = pd.read_csv(SPLIT_ROOT / study / f"splits_{fold}.csv")
        val_patients_sorted = sorted(set(split_df["val"].dropna().astype(str).tolist()))
        arm_arrays = {}
        for arm, dir_path in (("perfield", perfield_dir), ("joint", joint_dir)):
            pkl = load_fold_risk(dir_path, fold)
            keys = set(pkl.keys())
            expected = set(val_patients_sorted)
            if keys != expected:
                errors.append(
                    f"{dataset} fold {fold} {arm}: pkl 患者 {len(keys)} != val 列 {len(expected)};"
                    f" 缺 {sorted(expected - keys)[:3]} 多 {sorted(keys - expected)[:3]}"
                )
            order = sorted(val_patients_sorted)
            times = np.array([pkl[p]["time"] for p in order], dtype=np.float64)
            censorships = np.array([pkl[p]["censorship"] for p in order], dtype=np.float64)
            risks = np.array([pkl[p]["risk"] for p in order], dtype=np.float64)
            c = cindex(times, censorships, risks)
            val_csv = pd.read_csv(dir_path / f"val_result_fold{fold}.csv")
            recorded = float(val_csv["val_cindex"].iloc[-1])
            if not math.isclose(c, recorded, rel_tol=0.0, abs_tol=1e-8):
                errors.append(f"{dataset} fold {fold} {arm}: 重算 C={c!r} vs 记录 {recorded!r}")
            arm_arrays[arm] = (times, censorships, risks)
        tp, cp, rp = arm_arrays["perfield"]
        tj, cj, rj = arm_arrays["joint"]
        if not (np.array_equal(tp, tj) and np.array_equal(cp, cj)):
            errors.append(f"{dataset} fold {fold}: 两臂验证时间或事件不一致")
        n_pairs = n_comparable_pairs(tp, cp)
        if n_pairs == 0:
            errors.append(f"{dataset} fold {fold}: 原始折无可比较生存对")
        fold_data[fold] = {
            "patients": sorted(val_patients_sorted),
            "times": tp,
            "censorships": cp,
            "risks": {"perfield": rp, "joint": rj},
            "c": {"perfield": cindex(tp, cp, rp), "joint": cindex(tj, cj, rj)},
            "n": len(val_patients_sorted),
            "n_events": int((cp == 0).sum()),
        }
    if errors:
        for e in errors:
            print(f"  [err] {e}")
        raise RuntimeError(f"{dataset} 逐折核验失败")

    # ---- bootstrap(系列同款) ----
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
        cs = {"perfield": [], "joint": []}
        bad = False
        for fold in range(5):
            e_draw = rng.choice(event_idx[fold], size=len(event_idx[fold]), replace=True)
            c_draw = rng.choice(censored_idx[fold], size=len(censored_idx[fold]), replace=True)
            idx = np.concatenate([e_draw, c_draw])
            t = fold_data[fold]["times"][idx]
            cen = fold_data[fold]["censorships"][idx]
            if n_comparable_pairs(t, cen) == 0:
                bad = True
                continue
            for arm in ("perfield", "joint"):
                r = fold_data[fold]["risks"][arm][idx]
                cs[arm].append(cindex(t, cen, r))
        if bad:
            degenerate += 1
            deltas.append(np.nan)
            continue
        deltas.append(float(np.mean(cs["joint"]) - np.mean(cs["perfield"])))
    deltas = np.asarray(deltas)
    n_nan = int(np.isnan(deltas).sum())
    finite = deltas[np.isfinite(deltas)]
    lo, hi = np.quantile(finite, [0.025, 0.975], method="linear")

    c_p_folds = [fold_data[f]["c"]["perfield"] for f in range(5)]
    c_j_folds = [fold_data[f]["c"]["joint"] for f in range(5)]
    d_folds = [j - p for p, j in zip(c_p_folds, c_j_folds)]
    c_p_mean = float(np.mean(c_p_folds))
    c_j_mean = float(np.mean(c_j_folds))
    d_mean = c_j_mean - c_p_mean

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
            "fold": f,
            "n_val": fold_data[f]["n"],
            "n_events": fold_data[f]["n_events"],
            "c_perfield": fold_data[f]["c"]["perfield"],
            "c_joint": fold_data[f]["c"]["joint"],
            "d_k": d_folds[f],
        }
        for f in range(5)
    ]
    print(
        f"[bootstrap] {dataset}: C(PER)={c_p_mean:.4f} C(JOINT)={c_j_mean:.4f} "
        f"ΔC={d_mean:+.4f} CI=[{lo:.4f}, {hi:.4f}] nan={n_nan} → {verdict}"
    )
    return {
        "dataset": dataset,
        "c_perfield_mean": c_p_mean,
        "c_perfield_std": float(np.std(c_p_folds, ddof=1)),
        "c_joint_mean": c_j_mean,
        "c_joint_std": float(np.std(c_j_folds, ddof=1)),
        "delta_c_mean": d_mean,
        "ci_low": float(lo),
        "ci_high": float(hi),
        "n_boot": N_BOOT,
        "n_boot_degenerate": n_nan,
        "epsilon": EPSILON,
        "verdict": verdict,
    }, fold_rows


def main() -> int:
    datasets = C.main_datasets()
    rows = []
    all_folds = []
    failed = []
    for ds in datasets:
        try:
            row, fold_rows = analyze_dataset(ds)
            rows.append(row)
            all_folds.extend(fold_rows)
        except Exception as exc:  # noqa: BLE001
            failed.append((ds, exc))
            print(f"[bootstrap] FAIL {ds}: {exc}")
    if failed:
        print(f"[bootstrap] {len(failed)} 数据集失败,不写表")
        return 2
    summary = pd.DataFrame(rows).sort_values("dataset").reset_index(drop=True)
    folds_df = pd.DataFrame(all_folds).sort_values(["dataset", "fold"]).reset_index(drop=True)
    summary.to_csv(EXT09 / "bootstrap_ci.csv", index=False)
    folds_df.to_csv(EXT09 / "bootstrap_folds.csv", index=False)
    print(f"[bootstrap] 表已写: {EXT09 / 'bootstrap_ci.csv'} / {EXT09 / 'bootstrap_folds.csv'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
