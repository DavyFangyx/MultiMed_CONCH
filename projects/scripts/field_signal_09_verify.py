#!/usr/bin/env python3
"""字段实验 09 核验 + bootstrap 区间 + 汇总交付。

核验:
  1) 每臂每折 split_{fold}_results_val.pkl 覆盖该折全部验证患者;
  2) 逐折重算 C(sksurv, tied_tol=1e-8) 与 val_result_fold{fold}.csv 的 val_cindex
     误差 <= 1e-8;
  3) 每折 A/B 验证患者、时间、事件逐一相同;原始折必须有可比较生存对。
bootstrap:
  每个比较(癌种)单独重置 rng=numpy.random.default_rng(0);
  2000 次患者级配对 bootstrap,折内按事件状态分层有放回抽取原组人数,
  患者按 patient_id 排序后采样;每次重算 5 折 C 与等权平均差,
  quantile(method="linear") 取 2.5%/97.5%。
交付:
  results/field_signal/Exp01_field_effects/extensions/ext06_diagnosis_codes/{folds.csv, summary.csv, run_config.json}
"""

from __future__ import annotations

import json
import math
import os
import pickle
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

OUT_ROOT = PROJECT_ROOT / "outputs" / "field_signal" / "09_diagnosis_codes"
RESULTS_ROOT = PROJECT_ROOT / "results" / "field_signal" / 'Exp01_field_effects/extensions/ext06_diagnosis_codes'
SPLIT_ROOT = PROJECT_ROOT / "Clinic_Analyzer" / "data" / "splits" / "5foldcv"

# 嵌套约定(与 03 一致):results/field_signal/Exp01_field_effects/extensions/ext06_diagnosis_codes/greedy/prompt/landmark_0/{dataset}/runs/{arm}/mlp_clinic_flatten
DATASETS = [
    {"dataset": "TCGA-LUSC", "study": "tcga_lusc"},
    {"dataset": "TCGA-LAML", "study": "tcga_laml"},
]
ARMS = ["arm_A", "arm_B"]
N_BOOT = 2000
EPSILON = 0.005
TIED_TOL = 1e-8


def arm_result_dir(dataset: str, arm: str) -> Path:
    return (
        RESULTS_ROOT / "greedy" / "prompt" / "landmark_0" / dataset / "runs" / arm / "mlp_clinic_flatten"
    )


def load_fold_risk(dataset: str, arm: str, fold: int) -> dict:
    path = arm_result_dir(dataset, arm) / f"split_{fold}_results_val.pkl"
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


def verdict_for(lo: float, hi: float, n_degenerate: int, raw_fail_reasons: list[str]) -> str:
    if raw_fail_reasons:
        return "区间不验收:原始折无可比较生存对"
    if n_degenerate > 0:
        return f"区间不验收:存在 {n_degenerate} 次无可比较生存对的 bootstrap 重采样"
    if lo > EPSILON:
        return "有超过预设界值的增益"
    if hi < -EPSILON:
        return "性能下降"
    if -EPSILON <= lo and hi <= EPSILON:
        return "当前评估下未见实质增益"
    return "证据不足/不确定"


def mean_std(vals):
    mean = float(np.mean(vals))
    std = float(np.std(vals, ddof=1))
    return mean, std


def main() -> int:
    started = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    manifest = json.loads((OUT_ROOT / "input_manifest.json").read_text(encoding="utf-8"))
    runs = json.loads((OUT_ROOT / "runs.json").read_text(encoding="utf-8"))
    runs_by_key = {(r["dataset"], r["arm"]): r for r in runs["runs"]}

    # ---- 1. 逐折核验(每癌种独立) ----
    per_dataset: dict[str, dict] = {}
    errors = []
    for spec in DATASETS:
        dataset = spec["dataset"]
        study = spec["study"]
        split_dir = SPLIT_ROOT / study
        fold_data = {}
        for fold in range(5):
            split_df = pd.read_csv(split_dir / f"splits_{fold}.csv")
            val_patients = split_df["val"].dropna().astype(str).tolist()
            val_patients_sorted = sorted(set(val_patients))
            if len(val_patients_sorted) != len(val_patients):
                errors.append(f"{dataset} fold {fold}: val 列有重复患者")
            arm_arrays = {}
            for arm in ARMS:
                pkl = load_fold_risk(dataset, arm, fold)
                keys = set(pkl.keys())
                expected = set(val_patients_sorted)
                if keys != expected:
                    errors.append(
                        f"{dataset} fold {fold} {arm}: pkl 患者 {len(keys)} != val 列 {len(expected)};"
                        f" 缺 {sorted(expected - keys)[:5]} 多 {sorted(keys - expected)[:5]}"
                    )
                times, censorships, risks = sorted_risk_arrays(pkl, val_patients_sorted)
                if not np.all(np.isfinite(times)):
                    errors.append(f"{dataset} fold {fold} {arm}: 时间非有限")
                if not np.all(np.isfinite(risks)):
                    errors.append(f"{dataset} fold {fold} {arm}: 风险非有限")
                if not np.all(np.isin(censorships, [0.0, 1.0])):
                    errors.append(f"{dataset} fold {fold} {arm}: censorship 取值非法")
                c = cindex(times, censorships, risks)
                val_csv = pd.read_csv(arm_result_dir(dataset, arm) / f"val_result_fold{fold}.csv")
                recorded = float(val_csv["val_cindex"].iloc[-1])
                if not math.isclose(c, recorded, rel_tol=0.0, abs_tol=1e-8):
                    errors.append(
                        f"{dataset} fold {fold} {arm}: 重算 C={c!r} vs 记录 {recorded!r} "
                        f"差 {abs(c - recorded):.3e} > 1e-8"
                    )
                arm_arrays[arm] = (times, censorships, risks)
            ta, ca, ra = arm_arrays[ARMS[0]]
            tb, cb, rb = arm_arrays[ARMS[1]]
            if not (np.array_equal(ta, tb) and np.array_equal(ca, cb)):
                errors.append(f"{dataset} fold {fold}: A/B 验证时间或事件不一致")
            n_pairs = n_comparable_pairs(ta, ca)
            if n_pairs == 0:
                errors.append(f"{dataset} fold {fold}: 原始折无可比较生存对")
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
        per_dataset[dataset] = fold_data
    if errors:
        print("[verify] 核验失败:")
        for e in errors:
            print("   ", e)
        return 2
    print("[verify] 逐折核验通过:2 癌种 × 5 折 × 2 臂患者/时间/事件一致,C 重算误差 <= 1e-8")

    # ---- 2. bootstrap:每个比较单独重置 rng(0) ----
    summary_rows = []
    fold_rows = []
    boot_ci = {}
    for spec in DATASETS:
        dataset = spec["dataset"]
        fold_data = per_dataset[dataset]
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
        raw_fail_reasons = [
            f"fold {f}" for f in range(5) if fold_data[f]["n_comparable_pairs"] == 0
        ]
        verdict = verdict_for(float(lo), float(hi), n_nan, raw_fail_reasons)
        boot_ci[dataset] = {"lo": float(lo), "hi": float(hi), "n_nan": n_nan}
        print(
            f"[verify] {dataset} bootstrap {N_BOOT} 次: nan={n_nan}, "
            f"ΔC 2.5%={lo:.6f} 97.5%={hi:.6f}"
        )

        # ---- 3. 汇总(每比较) ----
        c_a_folds = [fold_data[f]["c"][ARMS[0]] for f in range(5)]
        c_b_folds = [fold_data[f]["c"][ARMS[1]] for f in range(5)]
        d_folds = [b - a for a, b in zip(c_a_folds, c_b_folds)]
        c_a_mean, c_a_std = mean_std(c_a_folds)
        c_b_mean, c_b_std = mean_std(c_b_folds)
        d_mean = c_b_mean - c_a_mean

        md = manifest["datasets"][dataset]
        summary_rows.append(
            {
                "dataset": dataset,
                "comparison": "C(全族)-C(F*)",
                "arm_A": ARMS[0],
                "arm_A_fields": md["arms"][ARMS[0]]["fields"],
                "arm_B": ARMS[1],
                "arm_B_fields": md["arms"][ARMS[1]]["fields"],
                "fstar": md["fstar"],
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
        )
        for f in range(5):
            fold_rows.append(
                {
                    "dataset": dataset,
                    "fold": f,
                    "arm_A": ARMS[0],
                    "arm_B": ARMS[1],
                    "n_val": fold_data[f]["n"],
                    "n_events": fold_data[f]["n_events"],
                    "n_comparable_pairs": fold_data[f]["n_comparable_pairs"],
                    "c_A": fold_data[f]["c"][ARMS[0]],
                    "c_B": fold_data[f]["c"][ARMS[1]],
                    "d_k": d_folds[f],
                }
            )
        print(
            f"[verify] {dataset}: C_A={c_a_mean:.4f}±{c_a_std:.4f}  "
            f"C_B={c_b_mean:.4f}±{c_b_std:.4f}  ΔC={d_mean:+.4f}  CI=[{lo:.4f}, {hi:.4f}]  → {verdict}"
        )

    RESULTS_ROOT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(fold_rows).to_csv(RESULTS_ROOT / "folds.csv", index=False)
    pd.DataFrame(summary_rows).to_csv(RESULTS_ROOT / "summary.csv", index=False)
    print("[verify] folds.csv / summary.csv 已写")

    # ---- 4. run_config.json ----
    inputs = {}
    fold_val_patients = {}
    analyzer_cmds = {}
    for spec in DATASETS:
        dataset = spec["dataset"]
        md = manifest["datasets"][dataset]
        inputs[dataset] = {
            "fstar": md["fstar"],
            "fstar_source_row": md["fstar_source_row"],
            "source_table": md["source_table"],
            "bank": md["bank"],
            "arm_field_order": md["arms"],
            "per_field_valid": md["per_field_valid"],
            "sha256": md["sha256"],
            "patients_csv": md["patients_csv"],
            "label": md["label"],
            "fold_coverage": md["fold_coverage"],
            "split_coverage": md["split_coverage"],
        }
        fold_val_patients[dataset] = {
            str(f): {
                "patients": per_dataset[dataset][f]["patients"],
                "n": per_dataset[dataset][f]["n"],
                "n_events": per_dataset[dataset][f]["n_events"],
            }
            for f in range(5)
        }
        for arm in ARMS:
            job_path = OUT_ROOT / "jobs" / f"{dataset}__{arm}.json"
            job = json.loads(job_path.read_text(encoding="utf-8")) if job_path.is_file() else {}
            analyzer_cmds[f"{dataset}__{arm}"] = job.get("cmd")

    run_config = {
        "experiment": "09_diagnosis_codes",
        "built_at": started,
        "proposition": (
            "LUSC/LAML 既有诊断编码的预测冗余:在指定诊断族内最强单字段 F* 之上,"
            "加入其余指定编码后,增益是否落在预设小幅度范围 ε=0.005 内。"
            "两癌种分别分析;每癌种只做 C(全族)-C(F*) 一个比较。"
        ),
        "comparisons": [
            {
                "dataset": s["dataset"],
                "comparison": "C(全族)-C(F*)",
                "fstar": manifest["datasets"][s["dataset"]]["fstar"],
                "arms": {
                    "arm_A": manifest["datasets"][s["dataset"]]["arms"]["arm_A"]["fields"],
                    "arm_B": manifest["datasets"][s["dataset"]]["arms"]["arm_B"]["fields"],
                },
            }
            for s in DATASETS
        ],
        "inputs": inputs,
        "fold_val_patients": fold_val_patients,
        "fixed_training_params": runs["fixed_training_params"],
        "metrics": {
            "cindex": "sksurv.metrics.concordance_index_censored(event, time, risk, tied_tol=1e-8)[0];风险越大越危险",
            "summary_rule": "5 折 C 等权算术均值 + 样本标准差(ddof=1);ΔC=mean(d_k),非合并风险另算 C",
            "bootstrap": (
                f"{N_BOOT} 次患者级配对 bootstrap,每个比较单独重置 rng=numpy.random.default_rng(0);"
                "折内按事件状态分层有放回抽取原组人数,患者按 patient_id 排序后采样;"
                "同一患者的时间、事件与 A/B 风险一起抽取;每次重算 5 折 C 与等权平均差;"
                "quantile(method='linear') 取 2.5%/97.5%。"
                "固定预测下、条件于现有训练与 checkpoint 选择的描述性区间,"
                "不覆盖重训练波动或字段选择偏差。"
            ),
            "epsilon": EPSILON,
            "verdicts": {s["dataset"]: summary_rows[i]["verdict"] for i, s in enumerate(DATASETS)},
            "caveats": (
                "LAML 现有前 5 还涉及 follow_ups[].molecular_tests[].variant_type/test_value,"
                "不在本次诊断编码族内,未纳入;不声称验证了前 5 全部互相冗余。"
                "本实验只分析联合加入其余编码后的总增益,不拆分每个加入字段的增益。"
                "F* 曾利用现有验证结果选出,属探索性复核,区间不消除选择偏差。"
            ),
        },
        "results": {
            "per_arm": runs["runs"],
            "summary_csv": str(RESULTS_ROOT / "summary.csv"),
            "folds_csv": str(RESULTS_ROOT / "folds.csv"),
        },
        "commands": {
            "prep": manifest["prep_command"],
            "run": [sys.executable, str(PROJECT_ROOT / "scripts" / "field_signal_09_run.py")],
            "run_env": {"CUDA_VISIBLE_DEVICES": ""},
            "verify": [sys.executable, str(PROJECT_ROOT / "scripts" / "field_signal_09_verify.py")],
            "analyzer_per_arm": analyzer_cmds,
        },
        "environment": {
            "python": sys.executable,
            "python_version": platform.python_version(),
            "numpy": np.__version__,
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        },
    }
    with open(RESULTS_ROOT / "run_config.json", "w", encoding="utf-8") as f:
        json.dump(run_config, f, ensure_ascii=False, indent=2, default=str)
        f.write("\n")
    print("[verify] run_config.json 已写")
    print("[verify] 完成")
    return 0


if __name__ == "__main__":
    sys.exit(main())
