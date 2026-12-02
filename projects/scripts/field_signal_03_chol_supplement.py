#!/usr/bin/env python3
"""字段实验 03 补充:TCGA-CHOL 的 F(blood_test_normal_range_lower) 单变量。

回答"其他数据集该字段表现如何"——该字段仅存在于 LIHC 与 CHOL 两个 bank。
与 03 同固定口径(mlp_clinic_flatten, max_epochs=12, seed=0, 5 折, tied_tol=1e-8)。
训练结果写 results/field_signal/Exp01_field_effects/extensions/ext02_reference_range/greedy/prompt/landmark_0/TCGA-CHOL/runs/
汇总写      results/field_signal/Exp01_field_effects/extensions/ext02_reference_range/supplement_chol_univariate/
纯 CPU(CUDA_VISIBLE_DEVICES="")。
"""

from __future__ import annotations

import json
import math
import os
import pickle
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

from common.paths import conda_env_python
from greedy.clinic import evaluate_clinic_dir
from greedy.embeddings import materialize_subset_embeddings_with_python, subset_embedding_dir, subset_scheme_name

DATASET = "TCGA-CHOL"
STUDY = "tcga_chol"
FIELD = "follow_ups[].molecular_tests[].blood_test_normal_range_lower"
BANK_DIR = PROJECT_ROOT / "outputs" / DATASET / "field_bank" / "prompt" / "landmark_0"
OUT_ROOT = PROJECT_ROOT / "outputs" / "field_signal" / "03_reference_range"
RESULTS_BASE = PROJECT_ROOT / "results" / "field_signal" / 'Exp01_field_effects/extensions/ext02_reference_range'
SUPP_DIR = RESULTS_BASE / "supplement_chol_univariate"
SPLIT_DIR = PROJECT_ROOT / "Clinic_Analyzer" / "data" / "splits" / "5foldcv" / STUDY
ANALYZER_DIR = PROJECT_ROOT / "Clinic_Analyzer"
N_BOOT = 2000
TIED_TOL = 1e-8


def cindex(time, censorship, risk):
    risk = np.asarray(risk, dtype=np.float64)
    time = np.asarray(time, dtype=np.float64)
    censorship = np.asarray(censorship, dtype=np.float64)
    nan_mask = np.isnan(risk)
    risk = np.delete(risk, np.argwhere(nan_mask))
    censorship = np.delete(censorship, np.argwhere(nan_mask))
    time = np.delete(time, np.argwhere(nan_mask))
    return concordance_index_censored((1 - censorship).astype(bool), time, risk, tied_tol=TIED_TOL)[0]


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
    index = json.loads((BANK_DIR / "field_index.json").read_text(encoding="utf-8"))
    idx = index["fields"].index(FIELD)
    scheme = subset_scheme_name([idx])
    clinic_dir = subset_embedding_dir(
        DATASET, scheme, OUT_ROOT, encoding="prompt", landmark_tag="landmark_0", experiment=""
    )
    mat = materialize_subset_embeddings_with_python(
        conda_env_python("conch", "CONCH_PYTHON"),
        BANK_DIR,
        [idx],
        clinic_dir,
        fields=[FIELD],
        overwrite=False,
    )
    print(f"[chol] 物化 {scheme} n={mat.get('n_patients')} fields={mat.get('n_fields')}")

    job_log = OUT_ROOT / "jobs" / "chol_F_univariate.json"
    payload = evaluate_clinic_dir(
        clinic_dir,
        dataset=DATASET,
        scheme="F_univariate",
        modality="mlp_clinic_flatten",
        exp_group="",
        python_exe=conda_env_python("SurvPGC", "SURVPGC_PYTHON"),
        analyzer_dir=ANALYZER_DIR,
        k=5,
        k_start=0,
        k_end=5,
        split_dir=SPLIT_DIR,
        max_epochs=12,
        seed=0,
        extra_args=[
            "--batch_size", "1", "--opt", "radam", "--lr", "0.0005",
            "--reg_type", "L2", "--reg", "0.001", "--bag_loss", "nll_surv",
            "--n_classes", "4", "--alpha_surv", "0.5", "--lr_scheduler", "cosine",
            "--warmup_epochs", "1",
        ],
        prefer_val=True,
        reuse=True,
        job_log=job_log,
        results_dir_base=RESULTS_BASE,
        encoding="prompt",
        landmark_tag="landmark_0",
        experiment="",
        kind="greedy",
        min_folds=5,
    )
    results_dir = Path(payload["results_dir"])
    print(f"[chol] 训练完成 C={payload['c_index_mean']:.4f} folds={payload['per_fold']}")
    print(f"[chol] results_dir={results_dir}")

    # ---- 核验 ----
    errors = []
    fold_data = {}
    for fold in range(5):
        split_df = pd.read_csv(SPLIT_DIR / f"splits_{fold}.csv")
        val_patients = sorted(set(split_df["val"].dropna().astype(str)))
        with open(results_dir / f"split_{fold}_results_val.pkl", "rb") as f:
            pkl = pickle.load(f)
        if set(pkl.keys()) != set(val_patients):
            errors.append(f"fold {fold}: pkl 患者 {len(pkl)} != val 列 {len(val_patients)}")
        times = np.array([pkl[p]["time"] for p in val_patients], dtype=np.float64)
        censorships = np.array([pkl[p]["censorship"] for p in val_patients], dtype=np.float64)
        risks = np.array([pkl[p]["risk"] for p in val_patients], dtype=np.float64)
        if not np.all(np.isfinite(times)) or not np.all(np.isfinite(risks)):
            errors.append(f"fold {fold}: 时间/风险非有限")
        c = cindex(times, censorships, risks)
        recorded = float(pd.read_csv(results_dir / f"val_result_fold{fold}.csv")["val_cindex"].iloc[-1])
        if not math.isclose(c, recorded, rel_tol=0.0, abs_tol=1e-8):
            errors.append(f"fold {fold}: 重算 {c!r} vs 记录 {recorded!r}")
        n_pairs = n_comparable_pairs(times, censorships)
        if n_pairs == 0:
            errors.append(f"fold {fold}: 无可比较生存对")
        fold_data[fold] = {
            "times": times, "censorships": censorships, "risks": risks,
            "n": len(val_patients), "n_events": int((censorships == 0).sum()),
            "n_pairs": n_pairs, "c": c,
        }
    if errors:
        for e in errors:
            print("   [chol] 核验失败:", e)
        return 2
    print("[chol] 核验通过: 5 折 pkl 覆盖全部验证患者, C 重算误差 <= 1e-8")

    # ---- bootstrap ----
    rng = np.random.default_rng(0)
    event_idx = {}
    censored_idx = {}
    for fold in range(5):
        cen = fold_data[fold]["censorships"]
        event_idx[fold] = np.flatnonzero(cen == 0)
        censored_idx[fold] = np.flatnonzero(cen == 1)
    means = []
    degenerate = 0
    for _ in range(N_BOOT):
        cs = []
        bad = False
        for fold in range(5):
            e_draw = rng.choice(event_idx[fold], size=len(event_idx[fold]), replace=True)
            c_draw = rng.choice(censored_idx[fold], size=len(censored_idx[fold]), replace=True)
            ii = np.concatenate([e_draw, c_draw])
            t = fold_data[fold]["times"][ii]
            cen = fold_data[fold]["censorships"][ii]
            if n_comparable_pairs(t, cen) == 0:
                bad = True
                continue
            cs.append(cindex(t, cen, fold_data[fold]["risks"][ii]))
        if bad:
            degenerate += 1
            means.append(np.nan)
        else:
            means.append(float(np.mean(cs)))
    means = np.asarray(means)
    finite = means[np.isfinite(means)]
    lo, hi = np.quantile(finite, [0.025, 0.975], method="linear")

    fold_cs = [fold_data[f]["c"] for f in range(5)]
    mean = float(np.mean(fold_cs))
    std = float(np.std(fold_cs, ddof=1))
    print(f"[chol] bootstrap: nan={degenerate}/{N_BOOT}, C={mean:.4f}±{std:.4f}, 95% CI=[{lo:.4f}, {hi:.4f}]")

    SUPP_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        [
            {
                "dataset": DATASET, "field": FIELD, "c_mean": mean, "c_std": std,
                "ci_low": float(lo), "ci_high": float(hi), "n_boot": N_BOOT,
                "n_boot_degenerate": degenerate,
                "note": "补充对照(不在实验 03 正式范围内):该字段仅在 LIHC/CHOL 两个 bank 存在",
            }
        ]
    ).to_csv(SUPP_DIR / "summary.csv", index=False)
    pd.DataFrame(
        [
            {
                "fold": f, "n_val": fold_data[f]["n"], "n_events": fold_data[f]["n_events"],
                "n_comparable_pairs": fold_data[f]["n_pairs"], "c": fold_data[f]["c"],
            }
            for f in range(5)
        ]
    ).to_csv(SUPP_DIR / "folds.csv", index=False)
    job = json.loads(job_log.read_text(encoding="utf-8"))
    config = {
        "dataset": DATASET,
        "field": FIELD,
        "bank_field_idx": idx,
        "built_at": started,
        "note": "字段实验 03 补充对照:回答该字段在其他数据集的表现。同 03 固定口径。",
        "results_dir": str(results_dir),
        "cmd": job.get("cmd"),
        "bootstrap": {
            "n": N_BOOT, "degenerate": degenerate, "rng": "numpy.random.default_rng(0)",
            "ci": [float(lo), float(hi)],
        },
    }
    with open(SUPP_DIR / "run_config.json", "w", encoding="utf-8") as f:
        json.dump(config, f, ensure_ascii=False, indent=2)
        f.write("\n")
    print(f"[chol] 交付 -> {SUPP_DIR}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
