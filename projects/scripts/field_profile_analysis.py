#!/usr/bin/env python3
"""实验三（单字段画像）统计与图表阶段：2a 象限图 + 2b 跨模型一致性。

2c 本入口尚未实现：字段类别现取已完成的 GDC 分类表，结构标签由合并后的
实验一扩展提供；本脚本仍仅执行 2a/2b，不将旧结果改报为已完成 2c。

用法（projects/ 根目录，SurvPGC env python，纯 CPU）：
  /data/fangyuxuan/miniconda3/envs/SurvPGC/bin/python scripts/field_profile_analysis.py

口径（实验三文档 + 任务书，与 field_signal_07_analyze.py 同款 bootstrap 约定）：
  - 指标 C-index 为主；汇总 = 5 折等权均值；点估计直接用各线 CSV 现成逐折值。
  - 单字段 C 与删除损失的 CI：同折患者配对 bootstrap 2000 次（rng(0)），折内按
    事件与删失分层、各层有放回抽原人数；患者的时间/事件/风险一起抽；全字段与
    删除臂在同一次重采样内一起重算，dC = 逐折配对差值的折均值。
  - 重算 C 用 sksurv concordance_index_censored（tied_tol=1e-8）的等价加权实现
    （对 bootstrap 重采样计数向量 w，cindex = wᵀM_num w / wᵀM_den w，与原函数
    逐位验证一致 ≤1e-12）；逐折重算 C 与各线 CSV 折值核对（容差 1e-5）。
  - SHAP 占比 = 该字段 |SHAP| 之和 / 全部字段 |SHAP| 之和（跨折内未参与训练的
    患者汇总）；CI 用患者级 bootstrap 2000 次（rng(0) 每比较重置）。
  - 95% CI = percentile 2.5/97.5（method='linear'）；ε = 0.005。
  - SHAP 覆盖（用户拍板，大 k 本轮暂不分析）：三线均只分析 8 个小 k 癌种
    GBM/KIRC/LAML/LUAD/LUSC/OV/SKCM/STAD；BLCA/HNSC/PAAD/LIHC 无 SHAP，
    缺失逐项报告，不填零、不补值（mlp/cox shap_long.csv 中这 4 癌种的行不参与）。
  - 象限读法：单独强且不可替代=锚点；单独强可替代=冗余候选；单独弱不可替代=
    互补候选；两者都弱=未检出贡献（不直接认定为噪声）。结合 ε 与区间判强弱，
    CI 跨 ε 边界的字段标为不确定；负删除损失原样保留。
  - 缺失量逐项报告；只读输入；产物只写 results/field_profile_lm0/analysis/。
"""
from __future__ import annotations

import csv
import hashlib
import json
import pickle
import sys
from datetime import datetime, timezone
from pathlib import Path

# Keep the graph workflow usable in the base environment without importing
# the legacy plotting and survival-analysis dependencies.
if __name__ == "__main__" and any(
    arg == "--graph-stage" or arg.startswith("--graph-stage=")
    for arg in sys.argv[1:]
):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from field_graph.cli import main as graph_main

    raise SystemExit(graph_main(sys.argv[1:]))

import numpy as np
import pandas as pd
from sksurv.metrics import concordance_index_censored

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

RESULTS = ROOT / "results" / "field_profile_lm0"
RUNS = RESULTS / "paper_lm0" / "runs"
OUT = RESULTS / "analysis"
OUT_QUAD = OUT / "quadrant"
OUT_CM = OUT / "cross_model"

N_BOOT = 2000
SEED = 0
QUANTILES = [0.025, 0.975]
TIED_TOL = 1e-8
EPS = 0.005
CSV_TOL = 1e-5

MODELS = {"MLP": "mlp_clinic_flatten", "SNN": "snn_clinic_flatten", "Cox": "clinic_cox"}
SHAP_DS = ["TCGA-GBM", "TCGA-KIRC", "TCGA-LAML", "TCGA-LUAD", "TCGA-LUSC",
           "TCGA-OV", "TCGA-SKCM", "TCGA-STAD"]  # 用户拍板：大 k 本轮暂不分析
NO_SHAP_DS = ["TCGA-BLCA", "TCGA-HNSC", "TCGA-PAAD", "TCGA_LIHC"]

# 象限（点估计按 ε 阈值）与颜色
QUAD_ANCHOR = "锚点"
QUAD_REDUNDANT = "冗余候选"
QUAD_COMPLEMENT = "互补候选"
QUAD_NONE = "未检出贡献"
MODEL_COLORS = {"MLP": "#2a78d6", "SNN": "#eb6834", "Cox": "#1baf7a"}
INK = "#0b0b0b"
INK2 = "#52514e"
GRID = "#d9d8d4"

LOG: list[str] = []


def log(msg: str) -> None:
    LOG.append(msg)
    print(msg, flush=True)


# ---------------------------------------------------------------- 字体
def setup_font() -> str:
    from matplotlib import font_manager
    cache = Path("/tmp/NotoSansCJKsc-Regular.ttf")
    if not cache.exists():
        from fontTools.ttLib import TTCollection
        tc = TTCollection("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
        tc.fonts[2].save(str(cache))  # face 2 = Noto Sans CJK SC
    font_manager.fontManager.addfont(str(cache))
    return "Noto Sans CJK SC"


# ---------------------------------------------------------------- 数据读取
def read_line_csvs(line: str) -> dict:
    base = RESULTS / line.lower()
    return {
        "solo": pd.read_csv(base / "solo_c.csv"),
        "full": pd.read_csv(base / "full_c.csv"),
        "del": pd.read_csv(base / "deletion_loss.csv"),
        "shap": pd.read_csv(base / "shap_long.csv"),
    }


def study_of(ds: str) -> str:
    return ds.lower().replace("-", "_")


def arm_dir(ds: str, arm: str, modality: str) -> Path:
    return RUNS / f"tcga_{study_of(ds)}__fp_{arm}_{ds}__landmark_0" / modality


def load_fold_arrays(ds: str, arm: str, modality: str) -> list[dict]:
    """读 5 折 test 患者的 risk/time/cens（pkl 数组序 = 患者序，全臂一致）。"""
    out = []
    for fold in range(5):
        p = arm_dir(ds, arm, modality) / f"fold{fold}_metrics_input.pkl"
        with open(p, "rb") as f:
            d = pickle.load(f)
        risk = np.asarray(d["all_risk_scores"], dtype=float)
        time = np.asarray(d["all_event_times"], dtype=float)
        cens = np.asarray(d["all_censorships"], dtype=float)
        if np.isnan(risk).any():
            raise ValueError(f"{p} 存在 NaN 风险")
        out.append({"risk": risk, "time": time, "cens": cens, "n": len(risk)})
    return out


# ---------------------------------------------------------------- 加权 cindex
def comp_matrix(events: np.ndarray, times: np.ndarray) -> np.ndarray:
    """C[i,j]=1 当患者 i 是事件且 j 可比（t_j>t_i，或 t_j==t_i 且 j 删失）；否则 0。"""
    E = events.astype(bool)
    T = times
    return (E[:, None] & ((T[None, :] > T[:, None])
                          | ((T[None, :] == T[:, None]) & ~E[None, :]))).astype(float)


def con_matrix(risks: np.ndarray) -> np.ndarray:
    """R[i,j]：j 风险低于 i 超 tol 记 1；|差|≤tol 记 0.5（并列）；否则 0。"""
    diff = risks[None, :] - risks[:, None]
    R = np.where(diff < -TIED_TOL, 1.0, np.where(diff <= TIED_TOL, 0.5, 0.0))
    return R


def weighted_cindex(w: np.ndarray, M_num: np.ndarray, C: np.ndarray) -> float:
    den = float(w @ C @ w)
    if den <= 0:
        return np.nan
    return float(w @ M_num @ w) / den


def cindex_sksurv(cens: np.ndarray, time: np.ndarray, risk: np.ndarray) -> float:
    return float(concordance_index_censored(
        (1 - cens).astype(bool), time, risk, tied_tol=TIED_TOL)[0])


def verify_weighted_impl(folds: list[dict]) -> None:
    """加权实现 vs sksurv：原折 w=全 1 必须逐位一致；含重复的重采样也必须一致。"""
    rng = np.random.default_rng(12345)
    max_diff = 0.0
    for fi, fd in enumerate(folds[:3]):
        w1 = np.ones(fd["n"])
        for arm_key in ("full", "solo0"):
            M = fd["M_" + arm_key]
            risk = fd["risk_" + arm_key]
            wc = weighted_cindex(w1, M, fd["C"])
            ref = cindex_sksurv(fd["cens"], fd["time"], risk)
            max_diff = max(max_diff, abs(wc - ref))
            for _ in range(60):
                idx = rng.integers(0, fd["n"], fd["n"])
                w = np.bincount(idx, minlength=fd["n"]).astype(float)
                expanded = cindex_sksurv(fd["cens"][idx], fd["time"][idx], risk[idx])
                max_diff = max(max_diff, abs(weighted_cindex(w, M, fd["C"]) - expanded))
    if max_diff > 1e-12:
        raise RuntimeError(f"加权 cindex 与 sksurv 不一致: {max_diff}")
    log(f"[check] 加权 cindex 与 sksurv 一致性 ≤1e-12（最大差 {max_diff:.2e}）")


# ---------------------------------------------------------------- bootstrap
def resample_positions(rng: np.random.Generator, fd: dict) -> np.ndarray:
    ev = fd["ev_pos"]
    ce = fd["cen_pos"]
    return np.concatenate([ev[rng.integers(0, len(ev), len(ev))],
                           ce[rng.integers(0, len(ce), len(ce))]])


def bootstrap_arms(fds: list[dict], n_fields: int) -> tuple[np.ndarray, dict]:
    """返回 reps (A, N_BOOT) 与 NaN 计数；A = 1(full) + n(solo) + n(del)。"""
    A = 1 + 2 * n_fields
    reps = np.full((A, N_BOOT), np.nan)
    rng = np.random.default_rng(SEED)
    for b in range(N_BOOT):
        acc = np.zeros(A)
        bad = False
        for fd in fds:
            idx = resample_positions(rng, fd)
            w = np.bincount(idx, minlength=fd["n"]).astype(float)
            den = float(w @ fd["C"] @ w)
            if den <= 0:
                bad = True
                break
            acc += (fd["M"] @ w * w).sum(axis=1) / den
        if bad:
            continue
        reps[:, b] = acc / 5.0
    nan_counts = {i: int(np.isnan(reps[i]).sum()) for i in range(A) if np.isnan(reps[i]).any()}
    return reps, nan_counts


def percentile_ci(reps: np.ndarray) -> tuple[float, float]:
    lo, hi = np.nanquantile(reps, QUANTILES, method="linear")
    return float(lo), float(hi)


# ---------------------------------------------------------------- 单癌种×单模型 全套
def analyze_ds_model(ds: str, model: str, data: dict) -> dict:
    """bootstrap solo/del/full；返回逐字段 (x, dC, CI, reps) 与核验信息。"""
    modality = MODELS[model]
    solo_df = data["solo"]
    full_df = data["full"]
    del_df = data["del"]
    fields = list(solo_df.loc[solo_df["dataset"] == ds, "field"])
    n_fields = len(fields)
    full_row = full_df.loc[full_df["dataset"] == ds].iloc[0]

    # ---- 载入 pkl 并核验（pkl 重算 C vs CSV 折值；时间数组跨臂一致）
    arm_folds: dict[str, list[dict]] = {}
    idx_of = {r.field: int(r.field_idx) for r in solo_df[solo_df["dataset"] == ds].itertuples()}
    csv_folds = {
        "full": [float(full_row[f"fold_{k}"]) for k in range(5)],
    }
    csv_folds.update({
        f"solo|{f}": [float(solo_df.loc[(solo_df["dataset"] == ds) & (solo_df["field"] == f),
                                         f"fold_{k}"].iloc[0]) for k in range(5)]
        for f in fields})
    csv_folds.update({
        f"del|{f}": [float(del_df.loc[(del_df["dataset"] == ds) & (del_df["field"] == f),
                                      f"d_fold_{k}"].iloc[0]) for k in range(5)]
        for f in fields})
    max_csv_diff = 0.0
    full_k = None
    for arm in ["full"] + [f"solo|{f}" for f in fields] + [f"del|{f}" for f in fields]:
        run_arm = ("full" if arm == "full" else
                   (f"solo_f{idx_of[arm.split('|')[1]]}" if arm.startswith("solo") else
                    f"del_f{idx_of[arm.split('|')[1]]}"))
        folds = load_fold_arrays(ds, run_arm, modality)
        arm_folds[arm] = folds
        if arm == "full":
            ref_times = [f["time"] for f in folds]
            ref_cens = [f["cens"] for f in folds]
        else:
            for k in range(5):
                if not np.array_equal(folds[k]["time"], ref_times[k]):
                    raise RuntimeError(f"{ds} {model} {arm} fold{k} 时间数组与 full 臂不一致")
        if arm.startswith("solo") or arm == "full":
            for k in range(5):
                c = cindex_sksurv(folds[k]["cens"], folds[k]["time"], folds[k]["risk"])
                if arm == "full":
                    max_csv_diff = max(max_csv_diff, abs(c - csv_folds["full"][k]))
                else:
                    max_csv_diff = max(max_csv_diff, abs(c - csv_folds[arm][k]))
        else:  # del 臂核验配对差值（full 折 C 只算一次）
            if full_k is None:
                full_k = [cindex_sksurv(ref_cens[k], ref_times[k], arm_folds["full"][k]["risk"])
                          for k in range(5)]
            for k in range(5):
                c = cindex_sksurv(folds[k]["cens"], folds[k]["time"], folds[k]["risk"])
                d = full_k[k] - c
                max_csv_diff = max(max_csv_diff, abs(d - csv_folds[arm][k]))
    if max_csv_diff > CSV_TOL:
        raise RuntimeError(f"{ds} {model} pkl 重算与 CSV 折值误差 {max_csv_diff:.3e} > {CSV_TOL}")
    log(f"[load] {ds} {model}: {n_fields} 字段, {1 + 2 * n_fields} 臂 × 5 折核对通过 "
        f"(max|pkl−csv|={max_csv_diff:.2e})")

    # ---- 预计算矩阵（C 与折共享；M 按臂）
    fds = []
    for k in range(5):
        rf = arm_folds["full"][k]
        C = comp_matrix(rf["cens"] == 0, rf["time"])
        M_list = [C * con_matrix(rf["risk"])]
        risk_full = rf["risk"]
        for f in fields:
            M_list.append(C * con_matrix(arm_folds[f"solo|{f}"][k]["risk"]))
        for f in fields:
            M_list.append(C * con_matrix(arm_folds[f"del|{f}"][k]["risk"]))
        M = np.stack(M_list, axis=0)
        ev_pos = np.flatnonzero(rf["cens"] == 0)
        cen_pos = np.flatnonzero(rf["cens"] == 1)
        fds.append({"C": C, "M": M, "n": rf["n"], "ev_pos": ev_pos, "cen_pos": cen_pos,
                    "cens": rf["cens"], "time": rf["time"],
                    "M_full": M[0], "M_solo0": M[1],
                    "risk_full": risk_full,
                    "risk_solo0": arm_folds[f"solo|{fields[0]}"][k]["risk"]})

    verify_weighted_impl(fds)

    reps, nan_counts = bootstrap_arms(fds, n_fields)
    full_reps = reps[0]
    solo_reps = reps[1:1 + n_fields]
    del_reps = reps[1 + n_fields:1 + 2 * n_fields]
    dc_reps = full_reps[None, :] - del_reps

    out = {"ds": ds, "model": model, "fields": fields, "n_fields": n_fields,
           "full_reps": full_reps, "solo_reps": solo_reps, "dc_reps": dc_reps,
           "nan_counts": nan_counts,
           "solo_point": np.array([float(solo_df.loc[(solo_df["dataset"] == ds)
                                                     & (solo_df["field"] == f), "cv_c"].iloc[0])
                                    for f in fields]),
           "dc_point": np.array([float(del_df.loc[(del_df["dataset"] == ds)
                                                  & (del_df["field"] == f), "dC"].iloc[0])
                                  for f in fields]),
           "full_point": float(full_row["cv_c"]),
           "csv_max_diff": max_csv_diff}
    for i, f in enumerate(fields):
        solo_lo, solo_hi = percentile_ci(solo_reps[i])
        dc_lo, dc_hi = percentile_ci(dc_reps[i])
        out.setdefault("solo_ci", {})[f] = (solo_lo, solo_hi)
        out.setdefault("dc_ci", {})[f] = (dc_lo, dc_hi)
    return out


# ---------------------------------------------------------------- SHAP
def shap_share(ds: str, model: str, data: dict, fields: list[str]) -> dict:
    """SHAP 占比（|SHAP| 占比汇总口径）+ 患者级 bootstrap CI。"""
    df = data["shap"][data["shap"]["dataset"] == ds].copy()
    df["abs"] = df["shap"].abs()
    patients = sorted(df["patient_id"].unique())
    pidx = {p: i for i, p in enumerate(patients)}
    fidx = {f: i for i, f in enumerate(fields)}
    A = np.zeros((len(patients), len(fields)))
    for row in df.itertuples():
        A[pidx[row.patient_id], fidx[row.field]] += row.abs
    total = A.sum()
    point = A.sum(axis=0) / total
    rng = np.random.default_rng(SEED)
    B = N_BOOT
    reps = np.empty((B, len(fields)))
    for b in range(B):
        idx = rng.integers(0, len(patients), len(patients))
        s = A[idx].sum(axis=0)
        reps[b] = s / s.sum()
    cis = {f: percentile_ci(reps[:, fidx[f]]) for f in fields}
    return {"point": {f: float(point[fidx[f]]) for f in fields}, "ci": cis,
            "n_patients": len(patients)}


# ---------------------------------------------------------------- 象限分类
def quadrant_label(x: float, y: float) -> str:
    strong = x > EPS
    irr = y > EPS
    if strong and irr:
        return QUAD_ANCHOR
    if strong:
        return QUAD_REDUNDANT
    if irr:
        return QUAD_COMPLEMENT
    return QUAD_NONE


def classify(x: float, y: float, solo_ci: tuple, dc_ci: tuple) -> str:
    q = quadrant_label(x, y)
    solo_lo, solo_hi = solo_ci
    dc_lo, dc_hi = dc_ci
    solo_uncertain = solo_lo <= 0.5 + EPS <= solo_hi
    dc_uncertain = dc_lo <= EPS <= dc_hi
    if solo_uncertain or dc_uncertain:
        return f"不确定({q})"
    return q


# ---------------------------------------------------------------- 2b Spearman
def spearman_pair(v1: np.ndarray, v2: np.ndarray) -> tuple | None:
    from scipy.stats import spearmanr
    m = np.isfinite(v1) & np.isfinite(v2)
    if m.sum() < 2:
        return None
    rho, p = spearmanr(v1[m], v2[m])
    return float(rho), float(p), int(m.sum())


# ---------------------------------------------------------------- 绘图
def make_plots(ds: str, res: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.family": [setup_font(), "DejaVu Sans"],
        "axes.unicode_minus": False,
        "font.size": 9,
        "axes.edgecolor": GRID,
        "axes.labelcolor": INK,
        "text.color": INK,
        "xtick.color": INK2,
        "ytick.color": INK2,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    })
    plot_quadrant(ds, res)
    plot_corr(ds, res)


def plot_quadrant(ds: str, res: dict) -> None:
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(19, 6.6))
    xs_all, ys_all, xlo_all, xhi_all, ylo_all, yhi_all = [], [], [], [], [], []
    for model in ("MLP", "SNN", "Cox"):
        r = res[model]
        x = r["solo_point"] - 0.5
        y = r["dc_point"]
        xs_all.extend(x)
        ys_all.extend(y)
        for f in r["fields"]:
            slo, shi = r["solo_ci"][f]
            dlo, dhi = r["dc_ci"][f]
            xlo_all.append(slo - 0.5)
            xhi_all.append(shi - 0.5)
            ylo_all.append(dlo)
            yhi_all.append(dhi)
    xmin = min(0.0, min(xlo_all)) - 0.02
    xmax = max(0.0, max(xhi_all)) + 0.02
    ymin = min(0.0, min(ylo_all)) - 0.02
    ymax = max(0.0, max(yhi_all)) + 0.02

    for ax, model in zip(axes, ("MLP", "SNN", "Cox")):
        r = res[model]
        color = MODEL_COLORS[model]
        x = r["solo_point"] - 0.5
        y = r["dc_point"]
        for i, f in enumerate(r["fields"]):
            slo, shi = r["solo_ci"][f]
            dlo, dhi = r["dc_ci"][f]
            label = classify(x[i], y[i], (slo, shi), (dlo, dhi))
            uncertain = label.startswith("不确定")
            ax.errorbar([x[i]], [y[i]],
                        xerr=[[x[i] - (slo - 0.5)], [(shi - 0.5) - x[i]]],
                        yerr=[[y[i] - dlo], [dhi - y[i]]],
                        fmt="none", ecolor=color, alpha=0.32, lw=0.7, capsize=0, zorder=2)
            ax.scatter([x[i]], [y[i]], s=24,
                       facecolor="white" if uncertain else color,
                       edgecolor=color, linewidths=0.9, alpha=0.95, zorder=4)
            ax.annotate(f, (x[i], y[i]), xytext=(4, 4), textcoords="offset points",
                        fontsize=5.0, color=INK2, zorder=5)
        ax.axvline(EPS, color="#8a8884", ls=(0, (4, 3)), lw=1.0, zorder=1)
        ax.axhline(EPS, color="#8a8884", ls=(0, (4, 3)), lw=1.0, zorder=1)
        ax.axvline(0.0, color="#c4c2bd", ls=(0, (1, 3)), lw=0.8, zorder=0)
        ax.axhline(0.0, color="#c4c2bd", ls=(0, (1, 3)), lw=0.8, zorder=0)
        ax.annotate(f"{QUAD_ANCHOR}：单独强·不可替代", (0.98, 0.96), xycoords="axes fraction",
                    ha="right", va="top", fontsize=7.5, color=INK2)
        ax.annotate(f"{QUAD_COMPLEMENT}：单独弱·不可替代", (0.02, 0.96),
                    xycoords="axes fraction", ha="left", va="top", fontsize=7.5, color=INK2)
        ax.annotate(f"{QUAD_NONE}：未检出贡献", (0.02, 0.045), xycoords="axes fraction",
                    ha="left", va="bottom", fontsize=7.5, color=INK2)
        ax.annotate(f"{QUAD_REDUNDANT}：单独强·可替代", (0.98, 0.045),
                    xycoords="axes fraction", ha="right", va="bottom", fontsize=7.5, color=INK2)
        ax.set_xlim(xmin, xmax)
        ax.set_ylim(ymin, ymax)
        ax.set_xlabel("单字段 C − 0.5")
        ax.set_ylabel("删除损失 dC = C(全) − C(去该字段)")
        ax.set_title(model, fontsize=11, color=INK)
        ax.grid(True, color=GRID, lw=0.4, alpha=0.7)
        ax.set_axisbelow(True)

    handles = [plt.scatter([], [], s=30, facecolor=MODEL_COLORS[m], edgecolor="white",
                           linewidths=0.6, label=m) for m in ("MLP", "SNN", "Cox")]
    handles.append(plt.scatter([], [], s=30, facecolor="white",
                               edgecolor="#6b6a66", linewidths=1.1,
                               label="空心 = 不确定（CI 跨 ε）"))
    fig.legend(handles=handles, loc="upper center", ncol=4, frameon=False,
               bbox_to_anchor=(0.5, 1.02), fontsize=8.5)
    fig.suptitle(f"{ds} 单字段画像象限（虚线 = ε={EPS}；每个点一个字段，误差线 = 95% CI）",
                 fontsize=12, color=INK, y=1.06)
    fig.tight_layout()
    p = OUT_QUAD / f"{ds}.png"
    fig.savefig(p, dpi=220, bbox_inches="tight")
    plt.close(fig)
    log(f"[plot] quadrant/{ds}.png")


def plot_corr(ds: str, res: dict) -> None:
    import matplotlib.pyplot as plt
    from scipy.stats import rankdata
    quantities = [("solo_c", "单字段 C"), ("deletion_loss", "删除损失"), ("shap", "SHAP 占比")]
    pairs = [("MLP", "SNN"), ("MLP", "Cox"), ("SNN", "Cox")]
    fig, axes = plt.subplots(3, 3, figsize=(14.5, 12.5))
    for qi, (qkey, qname) in enumerate(quantities):
        for pi, (ma, mb) in enumerate(pairs):
            ax = axes[qi, pi]
            rho_info = res["spearman"].get(qkey, {}).get(f"{ma}|{mb}")
            if rho_info is None or rho_info.get("missing") or rho_info.get("n") is None:
                ax.text(0.5, 0.5, "缺失\n（用户拍板：大 k 本轮暂不分析）",
                        ha="center", va="center", fontsize=10, color=INK2, transform=ax.transAxes)
            else:
                va = np.asarray(rho_info["va"], dtype=float)
                vb = np.asarray(rho_info["vb"], dtype=float)
                ra, rb = rankdata(va), rankdata(vb)
                ax.scatter(ra, rb, s=26, facecolor=MODEL_COLORS[ma], edgecolor="white",
                           linewidths=0.6, alpha=0.9)
                lo = min(ra.min(), rb.min()) - 0.5
                hi = max(ra.max(), rb.max()) + 0.5
                ax.plot([lo, hi], [lo, hi], color=GRID, lw=0.9, ls=(0, (4, 4)), zorder=0)
                ax.set_xlim(lo, hi)
                ax.set_ylim(lo, hi)
                ax.annotate(f"ρ = {rho_info['rho']:.3f}\nn = {rho_info['n']}",
                            (0.03, 0.96), xycoords="axes fraction", ha="left", va="top",
                            fontsize=9, color=INK)
            ax.grid(True, color=GRID, lw=0.4, alpha=0.7)
            ax.set_axisbelow(True)
            if qi == 0:
                ax.set_title(f"{ma} vs {mb}", fontsize=10.5, color=INK)
            if pi == 0:
                ax.set_ylabel(f"{qname}\n秩（模型内字段排名）", fontsize=9.5)
            if qi == 2:
                ax.set_xlabel("秩（模型内字段排名）", fontsize=8.5)
    fig.suptitle(f"{ds} 跨模型字段排名一致性（Spearman ρ；缺失量见交叉表 CSV）",
                 fontsize=12, color=INK, y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.975])
    p = OUT_CM / f"corr_{ds}.png"
    fig.savefig(p, dpi=200, bbox_inches="tight")
    plt.close(fig)
    log(f"[plot] cross_model/corr_{ds}.png")


# ---------------------------------------------------------------- 主流程
def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    started = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    OUT.mkdir(parents=True, exist_ok=True)
    OUT_QUAD.mkdir(parents=True, exist_ok=True)
    OUT_CM.mkdir(parents=True, exist_ok=True)
    log(f"[start] {started} 输出目录 {OUT}")

    data = {m: read_line_csvs(m) for m in MODELS}
    solo0 = data["MLP"]["solo"]
    datasets = list(solo0["dataset"].unique())
    log(f"[data] 12 癌种: {datasets}")
    for m in MODELS:
        dss = sorted(data[m]["solo"]["dataset"].unique())
        assert dss == sorted(datasets), (m, dss)

    # ---- 2a 象限 + bootstrap（全 12 癌种 × 3 模型）
    res: dict[str, dict] = {}
    for ds in datasets:
        res[ds] = {}
        for model in ("MLP", "SNN", "Cox"):
            res[ds][model] = analyze_ds_model(ds, model, data[model])

    # ---- SHAP（仅 8 小 k 癌种）
    for ds in datasets:
        if ds in SHAP_DS:
            for model in ("MLP", "SNN", "Cox"):
                r = res[ds][model]
                sh = shap_share(ds, model, data[model], r["fields"])
                r["shap"] = sh
        else:
            for model in ("MLP", "SNN", "Cox"):
                res[ds][model]["shap"] = None
            log(f"[shap] {ds} 无 SHAP（用户拍板：大 k 本轮暂不分析；mlp/cox shap_long.csv "
                f"中的该癌种行不参与本轮分析）")

    # ---- quadrant_table.csv
    qrows = []
    for ds in datasets:
        for model in ("MLP", "SNN", "Cox"):
            r = res[ds][model]
            for f in r["fields"]:
                i = r["fields"].index(f)
                x = r["solo_point"][i] - 0.5
                y = r["dc_point"][i]
                slo, shi = r["solo_ci"][f]
                dlo, dhi = r["dc_ci"][f]
                ci = f"solo[{slo:.4f},{shi:.4f}];dC[{dlo:.4f},{dhi:.4f}]"
                qrows.append({"dataset": ds, "field": f, "model": model,
                              "solo_c_minus_05": round(x, 6), "dC": round(y, 6),
                              "ci": ci, "象限归属": classify(x, y, (slo, shi), (dlo, dhi))})
    pd.DataFrame(qrows).to_csv(OUT / "quadrant_table.csv", index=False)
    log(f"[out] quadrant_table.csv ({len(qrows)} 行)")

    # ---- 2b Spearman
    spearman_rows = []
    summary_rows = []
    for ds in datasets:
        res[ds]["spearman"] = {"solo_c": {}, "deletion_loss": {}, "shap": {}}
        for qkey, vals_of in (("solo_c", lambda m: np.array(res[ds][m]["solo_point"])),
                              ("deletion_loss", lambda m: np.array(res[ds][m]["dc_point"])),
                              ("shap", lambda m: (None if res[ds][m]["shap"] is None else
                                                  np.array([res[ds][m]["shap"]["point"][f]
                                                            for f in res[ds][m]["fields"]])))):
            fields = res[ds]["MLP"]["fields"]
            for ma, mb in (("MLP", "SNN"), ("MLP", "Cox"), ("SNN", "Cox")):
                va, vb = vals_of(ma), vals_of(mb)
                missing = va is None or vb is None
                note = ""
                if missing:
                    miss_models = [m for m, v in (("MLP", va), ("SNN", vals_of("SNN")),
                                                  ("Cox", vb)) if v is None]
                    note = f"缺: {','.join(miss_models)} 无 SHAP（大 k 本轮暂不分析）"
                    rho, p, n = None, None, None
                else:
                    got = spearman_pair(va, vb)
                    rho, p, n = got if got is not None else (None, None, None)
                entry = {"ma": ma, "mb": mb, "rho": rho, "p": p, "n": n,
                         "va": None if missing else list(va), "vb": None if missing else list(vb),
                         "common_fields": fields if not missing else [],
                         "missing": missing, "note": note}
                res[ds]["spearman"][qkey][f"{ma}|{mb}"] = entry
                spearman_rows.append({
                    "dataset": ds, "quantity": qkey, "model_a": ma, "model_b": mb,
                    "rho": None if rho is None else round(rho, 4),
                    "p": None if p is None else round(p, 4),
                    "n_fields": n,
                    "common_fields": ";".join(fields) if not missing else "",
                    "note": note})
        # 汇总：每量平均 ρ
        for qkey in ("solo_c", "deletion_loss", "shap"):
            rhos = [e["rho"] for e in res[ds]["spearman"][qkey].values() if e["rho"] is not None]
            n_pairs = len(rhos)
            mean_rho = float(np.mean(rhos)) if rhos else None
            summary_rows.append({
                "dataset": ds, "quantity": qkey,
                "rho_mlp_snn": next((e["rho"] for e in [res[ds]["spearman"][qkey]["MLP|SNN"]]
                                     if e["rho"] is not None), None),
                "rho_mlp_cox": next((e["rho"] for e in [res[ds]["spearman"][qkey]["MLP|Cox"]]
                                     if e["rho"] is not None), None),
                "rho_snn_cox": next((e["rho"] for e in [res[ds]["spearman"][qkey]["SNN|Cox"]]
                                     if e["rho"] is not None), None),
                "n_pairs": n_pairs, "mean_rho": None if mean_rho is None else round(mean_rho, 4),
                "note": ""})
    sp_df = pd.DataFrame(spearman_rows)
    for ds in datasets:
        for qkey in ("solo_c", "deletion_loss", "shap"):
            sub = sp_df[(sp_df["dataset"] == ds) & (sp_df["quantity"] == qkey)]
            sub.to_csv(OUT_CM / f"{qkey}_{ds}.csv", index=False)
    log(f"[out] cross_model/{{量}}_{{ds}}.csv × {len(datasets) * 3}")

    # 顺序检验：单字段 C → 删除损失 → SHAP 是否递减
    order_rows = []
    complete8 = [ds for ds in datasets if ds in SHAP_DS]
    def mean_by_q(ds_list):
        out = {}
        for qkey in ("solo_c", "deletion_loss", "shap"):
            vals = [r["mean_rho"] for r in summary_rows
                    if r["dataset"] in ds_list and r["quantity"] == qkey
                    and r["mean_rho"] is not None]
            out[qkey] = float(np.mean(vals)) if vals else None
        return out
    m8 = mean_by_q(complete8)
    m12 = mean_by_q(datasets)
    def order_str(d):
        present = {q: v for q, v in d.items() if v is not None}
        seq = sorted(present, key=lambda q: -present[q])
        return " ≥ ".join(seq)
    hyp = "单字段C ≥ 删除损失 ≥ SHAP"
    actual8 = order_str(m8)
    actual12 = order_str(m12)
    concl8 = "符合" if actual8 == "solo_c ≥ deletion_loss ≥ shap" else "不符合"
    order_rows = [
        {"dataset": "[顺序检验] 8 个 SHAP 完整癌种", "quantity": "单字段C/删除损失/SHAP 平均 ρ",
         "mean_rho": f"solo_c={m8['solo_c']:.3f} del={m8['deletion_loss']:.3f} shap={m8['shap']:.3f}",
         "note": f"待检验顺序: {hyp}; 实际: {actual8}; 结论: {concl8}"},
        {"dataset": "[顺序检验] 12 癌种(含缺失)", "quantity": "单字段C/删除损失/SHAP 平均 ρ",
         "mean_rho": f"solo_c={m12['solo_c']:.3f} del={m12['deletion_loss']:.3f} shap={m12['shap']:.3f}",
         "note": f"实际: {actual12}（SHAP 仅 8 癌种有全部模型配对）"},
    ]
    for ds in datasets:
        d8 = {r["quantity"]: r["mean_rho"] for r in summary_rows if r["dataset"] == ds}
        if all(v is not None for v in d8.values()):
            o = order_str(d8)
            order_rows.append({"dataset": f"[顺序检验] {ds}", "quantity": "平均 ρ 顺序",
                               "mean_rho": o, "note": "符合" if o == "solo_c ≥ deletion_loss ≥ shap" else "不符合"})
    sum_df = pd.DataFrame(summary_rows + order_rows)
    sum_df.to_csv(OUT / "cross_model_summary.csv", index=False)
    log(f"[out] cross_model_summary.csv")

    # ---- 象限随模型变化的字段表
    shift_rows = []
    for ds in datasets:
        fields = res[ds]["MLP"]["fields"]
        for f in fields:
            labels, point_q, unc = {}, {}, {}
            for m in ("MLP", "SNN", "Cox"):
                r = res[ds][m]
                i = r["fields"].index(f)
                x = r["solo_point"][i] - 0.5
                y = r["dc_point"][i]
                labels[m] = classify(x, y, r["solo_ci"][f], r["dc_ci"][f])
                point_q[m] = quadrant_label(x, y)
                unc[m] = labels[m].startswith("不确定")
            pq = set(point_q.values())
            label_set = set(labels.values())
            if len(label_set) == 1:
                continue
            shift_type = "象限不同" if len(pq) > 1 else "仅确定性不同"
            shift_rows.append({
                "dataset": ds, "field": f, "shift_type": shift_type,
                "mlp_quadrant": labels["MLP"], "snn_quadrant": labels["SNN"],
                "cox_quadrant": labels["Cox"],
                "mlp_xy": f"x={res[ds]['MLP']['solo_point'][res[ds]['MLP']['fields'].index(f)] - 0.5:.4f},dC={res[ds]['MLP']['dc_point'][res[ds]['MLP']['fields'].index(f)]:.4f}",
                "snn_xy": f"x={res[ds]['SNN']['solo_point'][res[ds]['SNN']['fields'].index(f)] - 0.5:.4f},dC={res[ds]['SNN']['dc_point'][res[ds]['SNN']['fields'].index(f)]:.4f}",
                "cox_xy": f"x={res[ds]['Cox']['solo_point'][res[ds]['Cox']['fields'].index(f)] - 0.5:.4f},dC={res[ds]['Cox']['dc_point'][res[ds]['Cox']['fields'].index(f)]:.4f}",
                "mlp_uncertain": bool(unc["MLP"]), "snn_uncertain": bool(unc["SNN"]),
                "cox_uncertain": bool(unc["Cox"])})
    shift_df = pd.DataFrame(shift_rows)
    shift_df = shift_df.sort_values(["shift_type", "dataset", "field"])
    shift_df.to_csv(OUT / "quadrant_shift_fields.csv", index=False)
    log(f"[out] quadrant_shift_fields.csv ({len(shift_rows)} 行)")

    # ---- 图
    for ds in datasets:
        make_plots(ds, res[ds])

    # ---- run_config.json
    input_files = []
    for m in ("mlp", "snn", "cox"):
        for fn in ("solo_c.csv", "full_c.csv", "deletion_loss.csv", "shap_long.csv"):
            input_files.append(f"results/field_profile_lm0/{m}/{fn}")
    config = {
        "started": started,
        "finished": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "inputs_sha256": {p: sha256(ROOT / p) for p in input_files},
        "pkl_source": "results/field_profile_lm0/paper_lm0/runs/{tcga_{study}__fp_{arm}_{DS}__landmark_0}/{modality}/fold{k}_metrics_input.pkl（all_risk_scores/all_event_times/all_censorships，患者序全臂一致）",
        "params": {
            "n_bootstrap": N_BOOT, "seed": SEED, "quantiles": QUANTILES,
            "tied_tol": TIED_TOL, "epsilon": EPS, "csv_tol": CSV_TOL,
            "statistic_solo": "5 折等权均值；每折重采样后逐折重算 C 再取折均值",
            "statistic_dc": "同一重采样内逐折 C(全) − C(去字段)，取折均差值（与 C_full−C_del 等值、折级配对口径一致）",
            "resampling": "折内按事件/删失分层、各层有放回抽原人数；时间/事件/风险一起抽；全臂与全字段共用同一重采样序列（rng(0) 每癌种×模型重置）",
            "cindex": "sksurv concordance_index_censored((1−cens).bool, time, risk, tied_tol=1e-8)[0] 的加权等价实现（wᵀM_num w / wᵀM_den w），与原函数逐位验证 ≤1e-12",
            "shap_share": "该字段 |SHAP| 之和 / 全部字段 |SHAP| 之和（跨折汇总口径）；患者级 bootstrap 2000 次（rng(0) 每比较重置），95% CI percentile linear",
            "shap_coverage": "用户拍板：仅 8 个小 k 癌种（GBM/KIRC/LAML/LUAD/LUSC/OV/SKCM/STAD）；BLCA/HNSC/PAAD/LIHC 无 SHAP（mlp/cox shap_long.csv 中这 4 癌种的行不参与本轮分析），缺失逐项报告",
            "quadrant_rule": "x=单字段C−0.5、y=删除损失；点估计按 ε=0.005 分象限（锚点/冗余候选/互补候选/未检出贡献）；CI 跨 ε 边界 → 不确定；负删除损失原样保留",
        },
        "verification": {
            "pkl_vs_csv": {ds: {m: res[ds][m]["csv_max_diff"] for m in ("MLP", "SNN", "Cox")}
                           for ds in datasets},
            "bootstrap_nan_replicates": {ds: {m: res[ds][m]["nan_counts"] for m in ("MLP", "SNN", "Cox")}
                                         for ds in datasets},
        },
        "command": ("/data/fangyuxuan/miniconda3/envs/SurvPGC/bin/python scripts/field_profile_analysis.py "
                    "（projects/ 根目录；纯 CPU）"),
        "outputs": ["analysis/quadrant/{ds}.png ×12", "analysis/quadrant_table.csv",
                    "analysis/cross_model/{量}_{ds}.csv ×36", "analysis/cross_model/corr_{ds}.png ×12",
                    "analysis/cross_model_summary.csv", "analysis/quadrant_shift_fields.csv",
                    "analysis/bootstrap_stats.json", "analysis/run_config.json", "analysis/REPORT.md"],
        "excluded": ["solo_c_onehot.csv（稳健性检验文件，2a/2b 主口径不涉及）",
                     "mlp/cox shap_long.csv 中 BLCA/HNSC/PAAD/LIHC 的行（大 k 本轮暂不分析）"],
        "log": LOG,
    }
    (OUT / "run_config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2),
                                         encoding="utf-8")
    log("[out] run_config.json")

    # ---- bootstrap_stats.json（供 REPORT 使用）
    stats = {"quadrant_counts": {}, "uncertain_counts": {}, "spearman": {},
             "order": {"hypothesis": hyp, "actual8": actual8, "concl8": concl8,
                       "actual12": actual12, "m8": m8, "m12": m12}}
    for ds in datasets:
        stats["quadrant_counts"][ds] = {m: {} for m in ("MLP", "SNN", "Cox")}
        stats["uncertain_counts"][ds] = {m: 0 for m in ("MLP", "SNN", "Cox")}
        for m in ("MLP", "SNN", "Cox"):
            r = res[ds][m]
            for f in r["fields"]:
                i = r["fields"].index(f)
                lab = classify(r["solo_point"][i] - 0.5, r["dc_point"][i],
                               r["solo_ci"][f], r["dc_ci"][f])
                q = lab.split("(")[-1].rstrip(")") if lab.startswith("不确定") else lab
                stats["quadrant_counts"][ds][m][q] = stats["quadrant_counts"][ds][m].get(q, 0) + 1
                if lab.startswith("不确定"):
                    stats["uncertain_counts"][ds][m] += 1
        stats["spearman"][ds] = {q: {k: v["rho"] for k, v in res[ds]["spearman"][q].items()}
                                 for q in ("solo_c", "deletion_loss", "shap")}
    (OUT / "bootstrap_stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2),
                                              encoding="utf-8")
    log("[out] bootstrap_stats.json")
    log("[done]")
    return 0


if __name__ == "__main__":
    sys.exit(main())
