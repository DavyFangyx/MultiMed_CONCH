#!/usr/bin/env python3
"""Test_5 链 Δ 共享库:臂表读取 / 链 Δ 构建 / 统计量 / 配对散点绘图。

命题(Test_series_spec.md §8bis):换 E/M/Q 轴后两条链的结论不变。
检验对象 = 链 Δ(基线轴 vs 换轴,逐 (dataset, work) 配对),不是绝对水平:

  时间轴链 ΔT(X)  = c(report) − c(deleak)     逐 (dataset, work)  泄漏高估量
  字段轴链 ΔF(X)  = c(reach)  − c(deleak)     逐 (dataset, work)  低估量(可达 − 工作)
  第三臂对 ΔR(X)  = c(reach_raw) − c(reach)   逐 dataset         贪婪字段上的时间效应
                  (2026-10-15 拍板补:Test_4 Δ4 的保护,{reach_raw, reach} 臂对)

X = 轴组合(编码 × 分析器),基线 = prompt × mlp_clinic_flatten。
统计口径(spec §8bis.5):方向一致率(Test_2b 10/15 同款)= sign 逐对一致占比;
paired Wilcoxon(Test_3 sig_stop 同款);top-k 重合(Test_1b 交叠数/k 口径,k=5/10/20)。
指标轴 Q:方向对齐后比较——越高越好(c-index/AUC)Δ = 前项 − 后项;越低越好(IBS)
Δ = 后项 − 前项。这样所有链 Δ 都是"结论效应量"方向,正 = 结论成立。

本模块只读 results/**,不写任何产物;图/表由各轴脚本落 results_display/Exp03_context_dependence/。
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

# CJK 字体按可用性取第一个(Droid Sans Fallback 在本机注册损坏:连 ASCII/数字都缺
# 字形,故排在最后兜底;Noto Sans CJK JP 覆盖全部 CJK 统一表意文字,中文/数字/希腊
# 字母齐全,PNG 内嵌字形,与查看环境无关)。
_CJK_CANDIDATES = ("Noto Sans CJK JP", "Noto Sans CJK SC", "Noto Sans CJK TC",
                   "WenQuanYi Zen Hei", "Droid Sans Fallback")
_AVAILABLE_FONTS = {f.name for f in font_manager.fontManager.ttflist}
for _font in _CJK_CANDIDATES:
    if _font in _AVAILABLE_FONTS:
        plt.rcParams["font.sans-serif"] = [_font] + list(plt.rcParams["font.sans-serif"])
        break
plt.rcParams["axes.unicode_minus"] = False
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
for _p in (ROOT, ROOT / "src"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from manual_pipeline.arm_names import parse_arm_scheme  # noqa: E402

RESULTS = ROOT / "results"
INV = RESULTS / "Test_5_invariance"
PAPER_RAW = RESULTS / "paper_raw"
PAPER_LM0 = RESULTS / "paper_lm0"
TWO_ARM = RESULTS / "greedy_lm0" / "two_arm.csv"

# ---- 视觉常量(与 Test_2b_delta_report.py 同调色板)----
INK = "#0b0b0b"
MUTED = "#898781"
GRIDLINE = "#e1e0d9"
SURFACE = "#fcfcfb"
COL_AGREE = "#2a78d6"    # 两轴同向(结论不变)
COL_FLIP = "#e34948"     # 两轴反向(结论翻转)
COL_ZERO = "#c3c2b7"     # 基线 Δ 为零(无方向可比)

MODALITY_LABELS = {
    "mlp_clinic_flatten": "mlp(基线)",
    "snn_clinic_flatten": "snn",
    "clinic_cox": "clinic_cox",
    "survgc_f": "survgc_f(多模态)",
    "survpc_f": "survpc_f(多模态)",
    "survpgc_f": "survpgc_f(多模态)",
}

CHAIN_LABELS = {
    "time": "时间轴链 ΔT(report − deleak)",
    "field": "字段轴链 ΔF(reach − deleak)",
    "reach": "第三臂对 ΔR(reach_raw − reach)",
}

# Q 轴指标方向:越高越好 = +1,越低越好 = −1
METRIC_DIR = {"cindex": +1, "auc24": +1, "auc60": +1, "ibs": -1}


# ---------------------------------------------------------------------------
# 臂表读取
# ---------------------------------------------------------------------------

def dataset_key(dataset: str) -> str:
    return dataset[:-5] if dataset.endswith("[gdc]") else dataset


def read_cindex(csv: Path) -> pd.DataFrame:
    df = pd.read_csv(csv)
    df["dataset"] = df["dataset"].map(dataset_key)
    return df


def arm_rows(csvs: list[Path], *, encoding: str | None = None,
             modality: str | None = None) -> pd.DataFrame:
    """合并多张 cindex.csv,按 encoding/modality 过滤,解析臂(work/greedy × t)。"""
    frames = []
    for csv in csvs:
        if not csv.is_file():
            continue
        df = read_cindex(csv)
        if encoding is not None:
            df = df[df["encoding"] == encoding]
        if modality is not None:
            df = df[df["modality"] == modality]
        if df.empty:
            continue
        parsed = df["scheme"].map(parse_arm_scheme)
        df = df[parsed.notna()].copy()
        df["arm"] = [p["kind"] for p in parsed[parsed.notna()]]
        df["t"] = [p["t"] for p in parsed[parsed.notna()]]
        df["work"] = [p.get("work", "") for p in parsed[parsed.notna()]]
        cols = ["dataset", "scheme", "work", "arm", "t", "val_c_index_mean", "val_c_index_std"]
        frames.append(df.reindex(columns=cols))  # 缺 std 列的表按 NaN 计
    if not frames:
        # 空表也带数值 dtype:调用方 concat 空表 + 非空表时 pandas 会按 object 抬升整列
        return pd.DataFrame(columns=["dataset", "scheme", "work", "arm", "t",
                                     "val_c_index_mean", "val_c_index_std"]).astype(
            {"val_c_index_mean": float, "val_c_index_std": float})
    out = pd.concat(frames, ignore_index=True)
    # 空表 concat 会把数值列抬成 object,统一转回数值并丢非数行(缺臂/pending 语义)
    for col in ("val_c_index_mean", "val_c_index_std"):
        out[col] = pd.to_numeric(out[col], errors="coerce")
    return out.dropna(subset=["val_c_index_mean"])


def sub_tables(sub: str) -> list[Path]:
    return sorted((INV / sub).glob("*/cindex.csv"))


def paper_tables(family: Path) -> list[Path]:
    return sorted(family.glob("*/cindex.csv"))


# ---------------------------------------------------------------------------
# 链 Δ 构建
# ---------------------------------------------------------------------------

def _pair_work(report: pd.DataFrame, deleak: pd.DataFrame) -> pd.DataFrame:
    """逐 (dataset, work) 的 ΔT = report − deleak。"""
    merged = report.merge(deleak, on=["dataset", "work"], suffixes=("_r", "_d"))
    merged["delta"] = merged["val_c_index_mean_r"] - merged["val_c_index_mean_d"]
    return merged.rename(columns={"val_c_index_mean_r": "c_report",
                                  "val_c_index_mean_d": "c_deleak"})[
        ["dataset", "work", "c_report", "c_deleak", "delta"]]


def _pair_field(deleak: pd.DataFrame, reach: pd.DataFrame) -> pd.DataFrame:
    """逐 (dataset, work) 的 ΔF = reach − deleak(reach 每数据集一行)。"""
    reach_by_ds = reach.groupby("dataset")["val_c_index_mean"].first().rename("c_reach")
    merged = deleak.merge(reach_by_ds, on="dataset")
    merged["delta"] = merged["c_reach"] - merged["val_c_index_mean"]
    return merged.rename(columns={"val_c_index_mean": "c_deleak"})[
        ["dataset", "work", "c_deleak", "c_reach", "delta"]]


def _pair_reach(reach_raw: pd.DataFrame, reach: pd.DataFrame) -> pd.DataFrame:
    """逐 dataset 的 ΔR = reach_raw − reach。"""
    raw_by_ds = reach_raw.groupby("dataset")["val_c_index_mean"].first().rename("c_reach_raw")
    r_by_ds = reach.groupby("dataset")["val_c_index_mean"].first().rename("c_reach")
    merged = raw_by_ds.to_frame().join(r_by_ds, how="inner")
    merged["delta"] = merged["c_reach_raw"] - merged["c_reach"]
    return merged.reset_index()[["dataset", "c_reach_raw", "c_reach", "delta"]]


def build_chain(kind: str, base: dict, swap: dict) -> pd.DataFrame:
    """base/swap = 各臂的 arm_rows DataFrame 字典(键见下),返回配对表。

    键口径:time → {"report","deleak"};field → {"deleak","reach"};reach → {"reach_raw","reach"}。
    输出列:dataset / work(time/field 有)/ delta_base / delta_swap / delta_delta /
    c_* 明细 / agree(方向一致)/ key(排序键)。
    """
    if kind == "time":
        b = _pair_work(base["report"], base["deleak"])
        s = _pair_work(swap["report"], swap["deleak"])
        key_cols = ["dataset", "work"]
    elif kind == "field":
        b = _pair_field(base["deleak"], base["reach"])
        s = _pair_field(swap["deleak"], swap["reach"])
        key_cols = ["dataset", "work"]
    elif kind == "reach":
        b = _pair_reach(base["reach_raw"], base["reach"])
        s = _pair_reach(swap["reach_raw"], swap["reach"])
        key_cols = ["dataset"]
    else:
        raise ValueError(f"未知链: {kind}")
    merged = b.merge(s, on=key_cols, suffixes=("_base", "_swap"))
    merged["delta_delta"] = merged["delta_swap"] - merged["delta_base"]
    merged["agree"] = np.sign(merged["delta_base"]) == np.sign(merged["delta_swap"])
    merged = merged.sort_values("delta_base", ascending=False).reset_index(drop=True)
    merged.insert(0, "chain", kind)
    return merged


# ---------------------------------------------------------------------------
# 统计量
# ---------------------------------------------------------------------------

def direction_agreement(df: pd.DataFrame) -> tuple[int, int]:
    n = len(df)
    if n == 0:
        return 0, 0
    agree = int(df["agree"].sum())
    return agree, n


def topk_overlap(df: pd.DataFrame, ks: tuple[int, ...] = (5, 10, 20)) -> dict[int, float]:
    """链 Δ 降序排名,两轴 top-k 集合交叠数 / k(Test_1b 交叠率口径)。"""
    out: dict[int, float] = {}
    n = len(df)
    if n == 0:
        return {k: float("nan") for k in ks}
    for k in ks:
        if k > n:
            out[k] = float("nan")
            continue
        top_b = set(df.nlargest(k, "delta_base")[key_cols(df)].itertuples(index=False))
        top_s = set(df.nlargest(k, "delta_swap")[key_cols(df)].itertuples(index=False))
        out[k] = len(top_b & top_s) / k
    return out


def key_cols(df: pd.DataFrame) -> list[str]:
    """top-k 排序的键:字段/时间链 = (dataset, work) 对,第三臂对 = dataset。"""
    return ["dataset"] if "work" not in df.columns else ["dataset", "work"]


def wilcoxon_p(df: pd.DataFrame) -> float:
    if len(df) < 2:
        return float("nan")
    try:
        return float(stats.wilcoxon(df["delta_base"], df["delta_swap"], alternative="two-sided").pvalue)
    except ValueError:
        return float("nan")


def chain_stats(df: pd.DataFrame) -> dict:
    agree, n = direction_agreement(df)
    topk = topk_overlap(df)
    return {
        "n_pairs": n,
        "agree": agree,
        "agree_rate": (agree / n) if n else float("nan"),
        "mean_delta_delta": float(df["delta_delta"].mean()) if n else float("nan"),
        "wilcoxon_p": wilcoxon_p(df),
        **{f"top{k}": topk.get(k, float("nan")) for k in (5, 10, 20)},
    }


# ---------------------------------------------------------------------------
# 配对散点(头条图:基线轴链 Δ vs 换轴链 Δ)
# ---------------------------------------------------------------------------

def chain_scatter(df: pd.DataFrame, *, title: str, out_path: Path,
                  xlabel: str, ylabel: str) -> Path:
    if df.empty:
        raise ValueError("空配对表,无法画图")
    fig, ax = plt.subplots(figsize=(8.0, 6.4))
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#c3c2b7")
    ax.tick_params(colors=MUTED, labelsize=8.5)
    ax.axhline(0, color=GRIDLINE, lw=1.0)
    ax.axvline(0, color=GRIDLINE, lw=1.0)
    flip = ~df["agree"] & (np.sign(df["delta_base"]) != 0)
    zero = np.sign(df["delta_base"]) == 0
    agree = df["agree"] & ~zero
    ax.scatter(df.loc[agree, "delta_base"], df.loc[agree, "delta_swap"],
               s=30, c=COL_AGREE, alpha=0.8, edgecolors="none",
               label=f"同向(结论不变, n={int(agree.sum())})")
    ax.scatter(df.loc[flip, "delta_base"], df.loc[flip, "delta_swap"],
               s=30, c=COL_FLIP, alpha=0.8, edgecolors="none",
               label=f"反向(结论翻转, n={int(flip.sum())})")
    if zero.any():
        ax.scatter(df.loc[zero, "delta_base"], df.loc[zero, "delta_swap"],
                   s=30, c=COL_ZERO, alpha=0.8, edgecolors="none",
                   label=f"基线 Δ=0(n={int(zero.sum())})")
    lo = min(df["delta_base"].min(), df["delta_swap"].min())
    hi = max(df["delta_base"].max(), df["delta_swap"].max())
    pad = (hi - lo) * 0.08 + 1e-6
    ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad], ls="--", lw=1.0, color=GRIDLINE,
            label="对角线(完全不变)")
    ax.set_xlim(lo - pad, hi + pad)
    ax.set_ylim(lo - pad, hi + pad)
    ax.set_xlabel(xlabel, color=MUTED)
    ax.set_ylabel(ylabel, color=MUTED)
    st = chain_stats(df)
    ax.set_title(title, color=INK, fontsize=11)
    ax.text(0.03, 0.97,
            f"方向一致 {st['agree']}/{st['n_pairs']}  mean ΔΔ = {st['mean_delta_delta']:+.4f}  "
            f"Wilcoxon p = {st['wilcoxon_p']:.3g}",
            transform=ax.transAxes, va="top", ha="left", fontsize=9, color=INK)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)
    return out_path


def write_pairs_csv(df: pd.DataFrame, out_path: Path) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    return out_path


def write_stats_csv(stats_rows: list[dict], out_path: Path) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(stats_rows).to_csv(out_path, index=False)
    return out_path


# ---------------------------------------------------------------------------
# 字段轴趋势图(2026-10-16 用户拍板新增:横轴 = 字段组合,每轴值一条线,
# 线形一致 = 该轴对字段轴结论无影响;面板网格风格参考 SurvPGC FigB)
# ---------------------------------------------------------------------------

FIELD_WORK_ORDER = ["MULTISURV", "SURVPGC", "MMSURV", "INTEGRATIVE_DNN"]


def field_combo_key(work: str) -> tuple:
    """x 轴排序:4 泛癌种工作按固定序 -> HGCN 绑定工作 -> greedy 最右。"""
    if work == "greedy":
        return (2, "")
    if work.startswith("HGCN"):
        return (1, work)
    return (0, FIELD_WORK_ORDER.index(work) if work in FIELD_WORK_ORDER else 99)


def trend_cells_frame(rows: list[dict]) -> pd.DataFrame:
    """cells 长表 = (panel, x_label, series, t, mean, std)。"""
    return pd.DataFrame(rows, columns=["panel", "x_label", "series", "t", "mean", "std"])


def trend_grid(cells: pd.DataFrame, *, title: str, out_path: Path,
               series_spec: dict[str, dict], ylabel: str = "c-index",
               ncols: int = 4) -> Path:
    """面板网格趋势图:cells = (panel, x_label, series, mean, std),每面板一子图。

    series_spec:series -> {color, marker, linestyle, label}(matplotlib 关键字)。
    """
    if cells.empty:
        raise ValueError("空趋势表,无法画图")
    panels = sorted(cells["panel"].unique())
    nrows = int(np.ceil(len(panels) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 4.6, nrows * 3.2),
                             sharex=False, sharey=True)
    axes = np.atleast_1d(axes).reshape(nrows, ncols)
    for idx, panel in enumerate(panels):
        ax = axes[idx // ncols, idx % ncols]
        ax.set_facecolor(SURFACE)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color("#c3c2b7")
        ax.tick_params(colors=MUTED, labelsize=7.5)
        sub = cells[cells["panel"] == panel]
        x_labels = sorted(sub["x_label"].unique(), key=field_combo_key)
        x = np.arange(len(x_labels))
        for series, spec in series_spec.items():
            ssub = sub[sub["series"] == series]
            if ssub.empty:
                continue
            means = np.array([ssub[ssub["x_label"] == lab]["mean"].iloc[0]
                              if (ssub["x_label"] == lab).any() else np.nan
                              for lab in x_labels])
            stds = np.array([ssub[ssub["x_label"] == lab]["std"].iloc[0]
                             if (ssub["x_label"] == lab).any() else np.nan
                             for lab in x_labels])
            ax.plot(x, means, color=spec["color"], marker=spec.get("marker", "o"),
                    lw=1.8, ms=4.5, linestyle=spec.get("linestyle", "-"),
                    label=spec["label"], zorder=3)
            lower = np.nan_to_num(means - np.nan_to_num(stds, nan=0.0), nan=0.0)
            upper = np.nan_to_num(means + np.nan_to_num(stds, nan=0.0), nan=0.0)
            ax.fill_between(x, lower, upper, color=spec["color"], alpha=0.14, zorder=2)
        ax.set_title(panel, fontsize=10, loc="left")
        ax.set_xticks(x)
        ax.set_xticklabels(x_labels, rotation=35, ha="right", fontsize=7.5)
        ax.grid(axis="y", linestyle="--", alpha=0.25)
    for idx in range(len(panels), nrows * ncols):
        axes[idx // ncols, idx % ncols].axis("off")
    for row in axes[:, 0]:
        row.set_ylabel(ylabel)
    handles = [plt.Line2D([0], [0], color=sp["color"], marker=sp.get("marker", "o"),
                          lw=1.8, ms=5, linestyle=sp.get("linestyle", "-"),
                          label=sp["label"]) for sp in series_spec.values()]
    fig.legend(handles=handles, loc="lower center", ncol=min(len(handles), 6),
               frameon=False, bbox_to_anchor=(0.5, 0.01), fontsize=8.5)
    fig.suptitle(title, fontsize=13, y=0.995)
    fig.tight_layout(rect=(0.0, 0.04, 1.0, 0.95))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)
    return out_path
