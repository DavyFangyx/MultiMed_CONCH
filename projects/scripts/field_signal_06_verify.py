#!/usr/bin/env python3
"""字段实验 06 核验 + bootstrap 区间 + 汇总交付。

核验:
  1) 每臂每折 split_{fold}_results_val.pkl 覆盖该折全部验证患者;
  2) 逐折重算 C(sksurv, tied_tol=1e-8) 与 val_result_fold{fold}.csv 的 val_cindex
     误差 <= 1e-8;
  3) 每折 A/B 验证患者、时间、事件逐一相同。
bootstrap:
  2000 次患者级配对 bootstrap, rng=default_rng(0), 折内按事件状态分层有放回,
  每次重算 5 折 C 与等权平均差, quantile(method="linear") 取 2.5%/97.5%。
交付:
  results/field_signal/Exp01_field_effects/extensions/ext05_hepatitis/{folds.csv, summary.csv, run_config.json}
"""

from __future__ import annotations

import json
import math
import os
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC = PROJECT_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import numpy as np
import pandas as pd
from sksurv.metrics import concordance_index_censored

DATASET = "TCGA_LIHC"
OUT_ROOT = PROJECT_ROOT / "outputs" / "field_signal" / "06_hepatitis"
RESULTS_ROOT = PROJECT_ROOT / "results" / "field_signal" / 'Exp01_field_effects/extensions/ext05_hepatitis'
# 嵌套约定(与 03 一致):results/field_signal/Exp01_field_effects/extensions/ext05_hepatitis/greedy/prompt/landmark_0/TCGA_LIHC/runs/{arm}/mlp_clinic_flatten
ARM_RESULT_DIRS = {
    arm: RESULTS_ROOT / "greedy" / "prompt" / "landmark_0" / DATASET / "runs" / arm / "mlp_clinic_flatten"
    for arm in ("arm_A_RZ", "arm_B_RZH")
}
SPLIT_DIR = PROJECT_ROOT / "Clinic_Analyzer" / "data" / "splits" / "5foldcv" / "tcga_lihc"
LABEL_CSV = PROJECT_ROOT / "Clinic_Analyzer" / "data" / "datasets_csv" / "metadata" / "tcga_lihc.csv"

ARMS = ["arm_A_RZ", "arm_B_RZH"]
N_BOOT = 2000
EPSILON = 0.005
TIED_TOL = 1e-8


def load_fold_risk(arm: str, fold: int) -> dict[str, dict]:
    path = ARM_RESULT_DIRS[arm] / f"split_{fold}_results_val.pkl"
    import pickle

    with open(path, "rb") as f:
        return pickle.load(f)


def sorted_risk_arrays(pkl: dict, patient_order: list[str]):
    times = np.array([pkl[p]["time"] for p in patient_order], dtype=np.float64)
    censorships = np.array([pkl[p]["censorship"] for p in patient_order], dtype=np.float64)
    risks = np.array([pkl[p]["risk"] for p in patient_order], dtype=np.float64)
    return times, censorships, risks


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


def main() -> int:
    started = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    manifest = json.loads((OUT_ROOT / "input_manifest.json").read_text(encoding="utf-8"))
    runs = json.loads((OUT_ROOT / "runs.json").read_text(encoding="utf-8"))

    # ---- 1. 逐折核验 ----
    fold_data = {}
    errors = []
    for fold in range(5):
        split_df = pd.read_csv(SPLIT_DIR / f"splits_{fold}.csv")
        val_patients = split_df["val"].dropna().astype(str).tolist()
        val_patients_sorted = sorted(set(val_patients))
        if len(val_patients_sorted) != len(val_patients):
            errors.append(f"fold {fold}: val 列有重复患者")
        arm_arrays = {}
        for arm in ARMS:
            pkl = load_fold_risk(arm, fold)
            keys = set(pkl.keys())
            expected = set(val_patients_sorted)
            if keys != expected:
                errors.append(
                    f"fold {fold} {arm}: pkl 患者 {len(keys)} != val 列 {len(expected)};"
                    f" 缺 {sorted(expected - keys)[:5]} 多 {sorted(keys - expected)[:5]}"
                )
            times, censorships, risks = sorted_risk_arrays(pkl, val_patients_sorted)
            if not np.all(np.isfinite(times)):
                errors.append(f"fold {fold} {arm}: 时间非有限")
            if not np.all(np.isfinite(risks)):
                errors.append(f"fold {fold} {arm}: 风险非有限")
            if not np.all(np.isin(censorships, [0.0, 1.0])):
                errors.append(f"fold {fold} {arm}: censorship 取值非法")
            c = cindex(times, censorships, risks)
            val_csv = pd.read_csv(ARM_RESULT_DIRS[arm] / f"val_result_fold{fold}.csv")
            recorded = float(val_csv["val_cindex"].iloc[-1])
            if not math.isclose(c, recorded, rel_tol=0.0, abs_tol=1e-8):
                errors.append(f"fold {fold} {arm}: 重算 C={c!r} vs 记录 {recorded!r} 差 {abs(c - recorded):.3e} > 1e-8")
            arm_arrays[arm] = (times, censorships, risks)
        ta, ca, ra = arm_arrays[ARMS[0]]
        tb, cb, rb = arm_arrays[ARMS[1]]
        if not (np.array_equal(ta, tb) and np.array_equal(ca, cb)):
            errors.append(f"fold {fold}: A/B 验证时间或事件不一致")
        n_pairs = n_comparable_pairs(ta, ca)
        if n_pairs == 0:
            errors.append(f"fold {fold}: 原始折无可比较生存对")
        fold_data[fold] = {
            "patients": val_patients_sorted,
            "times": ta,
            "censorships": ca,
            "risks": {ARMS[0]: ra, ARMS[1]: rb},
            "c": {ARMS[0]: cindex(ta, ca, ra), ARMS[1]: cindex(tb, cb, rb)},
            "n": len(val_patients_sorted),
            "n_events": int((ca == 0).sum()),
            "n_comparable_pairs": n_pairs,
        }
    if errors:
        print("[verify] 核验失败:")
        for e in errors:
            print("   ", e)
        return 2
    print("[verify] 逐折核验通过:5 折 × 2 臂患者/时间/事件一致,C 重算误差 <= 1e-8")

    # ---- 2. bootstrap ----
    rng = np.random.default_rng(0)
    event_idx = {}
    censored_idx = {}
    for fold in range(5):
        c = fold_data[fold]["censorships"]
        order = np.argsort(fold_data[fold]["patients"])
        event_idx[fold] = order[c[order] == 0]
        censored_idx[fold] = order[c[order] == 1]

    deltas = []
    degenerate_resamples = 0
    for b in range(N_BOOT):
        cs = {arm: [] for arm in ARMS}
        bad = False
        for fold in range(5):
            e_draw = rng.choice(event_idx[fold], size=len(event_idx[fold]), replace=True)
            c_draw = rng.choice(censored_idx[fold], size=len(censored_idx[fold]), replace=True)
            idx = np.concatenate([e_draw, c_draw])
            t = fold_data[fold]["times"][idx]
            cen = fold_data[fold]["censorships"][idx]
            for arm in ARMS:
                r = fold_data[fold]["risks"][arm][idx]
                if n_comparable_pairs(t, cen) == 0:
                    bad = True
                    continue
                cs[arm].append(cindex(t, cen, r))
        if bad:
            degenerate_resamples += 1
            deltas.append(np.nan)
            continue
        deltas.append(float(np.mean(cs[ARMS[1]]) - np.mean(cs[ARMS[0]])))
    deltas = np.asarray(deltas)
    n_nan = int(np.isnan(deltas).sum())
    finite_deltas = deltas[np.isfinite(deltas)]
    lo, hi = np.quantile(finite_deltas, [0.025, 0.975], method="linear")
    print(
        f"[verify] bootstrap {N_BOOT} 次完成: nan(无可比较对)={n_nan}, "
        f"ΔC 2.5%={lo:.6f} 97.5%={hi:.6f}"
    )

    # ---- 3. 汇总 ----
    c_a_folds = [fold_data[f]["c"][ARMS[0]] for f in range(5)]
    c_b_folds = [fold_data[f]["c"][ARMS[1]] for f in range(5)]
    d_folds = [b - a for a, b in zip(c_a_folds, c_b_folds)]

    def mean_std(vals):
        mean = float(np.mean(vals))
        std = float(np.std(vals, ddof=1))
        return mean, std

    c_a_mean, c_a_std = mean_std(c_a_folds)
    c_b_mean, c_b_std = mean_std(c_b_folds)
    d_mean = c_b_mean - c_a_mean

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

    fold_rows = []
    for f in range(5):
        fold_rows.append(
            {
                "dataset": DATASET,
                "fold": f,
                "n_val": fold_data[f]["n"],
                "n_events": fold_data[f]["n_events"],
                "n_comparable_pairs": fold_data[f]["n_comparable_pairs"],
                "c_A": fold_data[f]["c"][ARMS[0]],
                "c_B": fold_data[f]["c"][ARMS[1]],
                "d_k": d_folds[f],
            }
        )
    folds_df = pd.DataFrame(fold_rows)
    folds_df.to_csv(RESULTS_ROOT / "folds.csv", index=False)

    summary_rows = [
        {
            "dataset": DATASET,
            "comparison": "C(R+Z+H)-C(R+Z)",
            "arm_A": ARMS[0],
            "arm_B": ARMS[1],
            "c_A_mean": c_a_mean,
            "c_A_std": c_a_std,
            "c_B_mean": c_b_mean,
            "c_B_std": c_b_std,
            "delta_c_mean": d_mean,
            "ci_low": float(lo),
            "ci_high": float(hi),
            "n_boot": N_BOOT,
            "n_boot_degenerate": n_nan,
            "epsilon": EPSILON,
            "verdict": verdict,
        }
    ]
    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(RESULTS_ROOT / "summary.csv", index=False)
    print("[verify] folds.csv / summary.csv 已写")

    # ---- 4. run_config.json ----
    run_config = {
        "dataset": DATASET,
        "comparison": "C(R+Z+H)-C(R+Z)",
        "built_at": started,
        "proposition": (
            "肝炎血清学字段的预测信息是否主要与现有种族字段、来源中心重叠。"
            "臂 A=[R(race),Z(TSS)];臂 B=[R,Z,H(viral_hepatitis_serology_tests)]。"
            "ΔC=C(R+Z+H)-C(R+Z),5 折配对。"
        ),
        "inputs": {
            "r": manifest["r"],
            "z": manifest["z"],
            "h": manifest["h"],
            "isolated_bank": str(OUT_ROOT / DATASET / "field_bank" / "prompt" / "landmark_0"),
            "arm_field_order": {
                ARMS[0]: manifest["arms"]["A"]["fields"],
                ARMS[1]: manifest["arms"]["B"]["fields"],
            },
            "sha256": manifest["sha256"],
        },
        "center_stats": manifest["center_stats"],
        "rxz_groups": manifest["rxz_groups"],
        "fold_coverage": manifest["fold_coverage"],
        "fold_val_patients": {
            str(f): {
                "patients": fold_data[f]["patients"],
                "n": fold_data[f]["n"],
                "n_events": fold_data[f]["n_events"],
            }
            for f in range(5)
        },
        "split_coverage": manifest["split_coverage"],
        "h_provenance": {
            "file": str(OUT_ROOT / "h_provenance.csv"),
            "n_slots": int(len(pd.read_csv(OUT_ROOT / "h_provenance.csv"))),
            "note": (
                "H token 实际来源:t0(record_hi<=0,status 非 unlocated/non_informative)"
                "随访 other_clinical_attributes 槽位;取值不推断 HBV/HCV,缺失不归为阴性"
            ),
        },
        "fixed_training_params": runs["fixed_training_params"],
        "metrics": {
            "cindex": "sksurv.metrics.concordance_index_censored(event, time, risk, tied_tol=1e-8)[0];风险越大越危险",
            "summary_rule": "5 折 C 等权算术均值 + 样本标准差(ddof=1);ΔC=mean(d_k),非合并风险另算 C",
            "bootstrap": (
                f"{N_BOOT} 次患者级配对 bootstrap, rng=numpy.random.default_rng(0) 单次重置;"
                "折内按事件状态分层有放回抽取原组人数;每次重算 5 折 C 与等权平均差;"
                "quantile(method='linear') 取 2.5%/97.5%"
            ),
            "epsilon": EPSILON,
            "verdict": verdict,
        },
        "results": {
            "per_arm": {r["arm"]: r for r in runs["runs"]},
            "summary_csv": str(RESULTS_ROOT / "summary.csv"),
            "folds_csv": str(RESULTS_ROOT / "folds.csv"),
        },
        "commands": {
            "prep": manifest["prep_command"],
            "prep_env": {"CUDA_VISIBLE_DEVICES": "0"},
            "run": [sys.executable, str(PROJECT_ROOT / "scripts" / "field_signal_06_run.py")],
            "run_env": {"CUDA_VISIBLE_DEVICES": "0"},
            "verify": [sys.executable, str(PROJECT_ROOT / "scripts" / "field_signal_06_verify.py")],
            "analyzer_per_arm": {
                r["arm"]: json.loads(
                    (OUT_ROOT / "jobs" / f"{r['arm']}.json").read_text(encoding="utf-8")
                ).get("cmd")
                for r in runs["runs"]
            },
        },
        "environment": {
            "python": sys.executable,
            "python_version": platform.python_version(),
            "numpy": np.__version__,
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        },
        "path_migration": {
            "moved_at": "2026-11-26(仓库重组)",
            "old_results_root": "results/field_signal/06_hepatitis/",
            "new_results_root": "results/field_signal/Exp01_field_effects/extensions/ext05_hepatitis/",
            "backward_link": "results/field_signal/06_hepatitis 为指向新路径的符号链接;commands.analyzer_per_arm 记录的是实际执行命令(旧路径,经符号链接仍可解析),未改写历史",
            "inputs_unchanged": "outputs/field_signal/06_hepatitis/ 保持原样(文档约定:输入目录与 run_id 保持原样)",
            "scripts_updated": "scripts/field_signal_06_{prep,run,verify}.py 的 RESULTS_BASE/RESULTS_ROOT 已指向新根",
        },
    }
    with open(RESULTS_ROOT / "run_config.json", "w", encoding="utf-8") as f:
        json.dump(run_config, f, ensure_ascii=False, indent=2, default=str)
        f.write("\n")
    print("[verify] run_config.json 已写")
    print(f"[verify] 结论: {verdict}")
    print(
        f"[verify] C_A={c_a_mean:.4f}±{c_a_std:.4f}  C_B={c_b_mean:.4f}±{c_b_std:.4f}  "
        f"ΔC={d_mean:+.4f}  CI=[{lo:.4f}, {hi:.4f}]"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
