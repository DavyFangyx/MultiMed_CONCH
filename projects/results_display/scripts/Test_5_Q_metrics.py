#!/usr/bin/env python3
"""Test_5 Q 轴报表:指标不变性(链结论在 IBS / AUC@24 / AUC@60 下是否不变)。

问题(spec §8bis):换评估指标后两条链的结论是否不变?检验对象 = **链 Δ 配对**
(c-index 链 Δ vs 各指标链 Δ),逐 (dataset, work) 一点;对角线 = 完全不变。
方向对齐:越高越好(c-index/AUC)Δ = 前项 − 后项;越低越好(IBS)Δ = 后项 − 前项,
于是所有链 Δ 都是"结论效应量"方向,正 = 结论成立,两轴 sign 一致 = 结论不变。

数据 = results_display/Test_5_invariance/q_metrics.csv(Test_5_q_recompute.py 离线重算,
每 fold 一行,按 (study, scheme, encoding, modality) 聚合均值)。基线臂 = prompt×mlp
(两条链结论的原始口径);greedy_raw 行在 Q 补算完成后第三臂对 ΔR 自动出现。

输出:results_display/Test_5_invariance/Q/
  Main_chain_by_metric.csv(头条表:三链 × 四指标全行)
  Main_chain_pairs.png(头条图:每链 × 指标一格,c-index 链 Δ vs 指标链 Δ)
  Main_stats.csv / Main_topk_overlap.csv
  Appx_metric_corr.png(附录:原"分布样式"指标间 Spearman,降级保留)
  Meta_sources.csv / README.md

幂等:同输入重跑 diff=0(固定行列序,无随机)。
用法:python3 results_display/scripts/Test_5_Q_metrics.py
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from Test_5_chains import (
    CHAIN_LABELS,
    FIELD_WORK_ORDER,
    METRIC_DIR,
    ROOT,
    chain_scatter,
    chain_stats,
    topk_overlap,
    write_pairs_csv,
    write_stats_csv,
)

from manual_pipeline.arm_names import parse_arm_scheme

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common.patient_set import STUDY_BY_DISPLAY  # noqa: E402

OUT_DIR = ROOT / "results_display" / "Test_5_invariance" / "Q"
Q_CSV = OUT_DIR.parent / "q_metrics.csv"  # 历史落点:Test_5_invariance/ 根目录
METRICS = ("cindex", "ibs", "auc24", "auc60")
METRIC_LABELS = {"cindex": "c-index", "ibs": "IBS(1–60 月)", "auc24": "AUC@24 月", "auc60": "AUC@60 月"}
BASELINE_MODALITY = "mlp_clinic_flatten"

# 蛇形 study(tcga_blca)→ 展示名(TCGA-BLCA / TCGA_LIHC),与 two_arm/paper 表键一致
DISPLAY_BY_STUDY = {v: k for k, v in STUDY_BY_DISPLAY.items()}


def display_of(study: str) -> str:
    return DISPLAY_BY_STUDY.get(study, str(study).upper().replace("_", "-"))


def load_q() -> pd.DataFrame:
    if not Q_CSV.is_file():
        raise SystemExit(f"缺 q_metrics.csv:先跑 Test_5_q_recompute.py(落 {Q_CSV})")
    df = pd.read_csv(Q_CSV)
    df = df[df["source"] == "metrics_input_dump"]
    # 旧版 q_metrics 无 encoding 列:全部按 prompt 计(旧行均为 prompt 臂)
    if "encoding" not in df.columns:
        df["encoding"] = "prompt"
    df = df[df["encoding"] == "prompt"]
    df = df[df["modality"] == BASELINE_MODALITY]
    for col in ("ibs", "auc24", "auc60", "cindex_recomputed"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    # 去掉 landmark 后缀(scheme 与臂表对齐):work_lm0_*__landmark_0 → work_lm0_*
    df["scheme"] = df["scheme"].str.replace("__landmark_0", "", regex=False)
    df["dataset"] = df["study"].map(display_of)
    return df


def arm_metric(df: pd.DataFrame, arm: str, metric: str) -> dict:
    """臂的指标均值:{(dataset, work) 或 dataset: 按 fold 聚合}。arm ∈ report/deleak/reach/reach_raw。"""
    col = "cindex_recomputed" if metric == "cindex" else metric
    want_kind = "greedy" if arm in ("reach", "reach_raw") else "work"
    want_t = "raw" if arm in ("report", "reach_raw") else "lm0"
    sub = df.dropna(subset=[col])
    out: dict = {}
    for (ds, scheme), grp in sub.groupby(["dataset", "scheme"]):
        parsed = parse_arm_scheme(scheme)
        if parsed is None or parsed["kind"] != want_kind or parsed["t"] != want_t:
            continue
        key = (ds, parsed["work"]) if parsed["kind"] == "work" else ds
        out[key] = float(grp[col].mean())
    return out


def build_q_chain(kind: str, arm_metric: dict, metric: str) -> pd.DataFrame:
    """Q 链 Δ:方向对齐后配对(report/deleak 或 reach/deleak 或 reach_raw/reach)。"""
    d = METRIC_DIR[metric]
    rows = []
    if kind == "time":
        for key, rep in arm_metric["report"].items():
            if key in arm_metric["deleak"]:
                ds, work = key
                rows.append({"dataset": ds, "work": work,
                             "delta_metric": d * (rep - arm_metric["deleak"][key])})
    elif kind == "field":
        for key, delk in arm_metric["deleak"].items():
            ds, work = key
            if ds in arm_metric["reach"]:
                rows.append({"dataset": ds, "work": work,
                             "delta_metric": d * (arm_metric["reach"][ds] - delk)})
    elif kind == "reach":
        for ds, rr in arm_metric["reach_raw"].items():
            if ds in arm_metric["reach"]:
                rows.append({"dataset": ds,
                             "delta_metric": d * (rr - arm_metric["reach"][ds])})
    else:
        raise ValueError(f"未知链: {kind}")
    cols = ["dataset", "work"] if kind != "reach" else ["dataset"]
    return pd.DataFrame(rows, columns=cols + ["delta_metric"])


def build_q_pairs(kind: str, q_df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """每指标一张配对表:delta_base = c-index 链 Δ,delta_swap = 该指标链 Δ。"""
    arms = {arm: arm_metric(q_df, arm, "cindex") for arm in ("report", "deleak", "reach", "reach_raw")}
    base = build_q_chain(kind, arms, "cindex").rename(columns={"delta_metric": "delta_base"})
    pairs = {}
    for metric in METRICS:
        if metric == "cindex":
            continue
        arms_m = {arm: arm_metric(q_df, arm, metric) for arm in ("report", "deleak", "reach", "reach_raw")}
        sw = build_q_chain(kind, arms_m, metric)
        if base.empty or sw.empty:
            pairs[metric] = pd.DataFrame(columns=["dataset", "work", "delta_base",
                                                  "delta_metric", "delta_swap",
                                                  "delta_delta", "agree", "chain", "metric"])
            continue
        merged = base.merge(sw, on=["dataset"] + (["work"] if kind != "reach" else []),
                            how="inner")
        merged["delta_swap"] = merged["delta_metric"]
        merged["delta_delta"] = merged["delta_swap"] - merged["delta_base"]
        merged["agree"] = np.sign(merged["delta_base"]) == np.sign(merged["delta_swap"])
        merged["chain"] = kind
        merged["metric"] = metric
        merged = merged.sort_values("delta_base", ascending=False).reset_index(drop=True)
        pairs[metric] = merged
    return pairs


def metric_corr_appendix(q_df: pd.DataFrame, out_dir: Path) -> Path:
    """附录图:原"分布样式"——逐 fold 的指标 × c-index Spearman(指标一致性,非链结论)。"""
    SURFACE = "#fcfcfb"
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.6))
    fig.patch.set_facecolor(SURFACE)
    for ax, (metric, label, expected) in zip(
            axes, (("ibs", "IBS(1–60 月,越低越好)", "负相关 = 方向一致"),
                   ("auc24", "AUC@24 月", "正相关 = 方向一致"))):
        ax.set_facecolor(SURFACE)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color("#c3c2b7")
        ax.tick_params(colors="#898781", labelsize=8.5)
        both = q_df[["cindex_recomputed", metric]].dropna()
        rho = both["cindex_recomputed"].rank().corr(both[metric].rank())
        ax.scatter(both["cindex_recomputed"], both[metric], s=16, c="#2a78d6",
                   alpha=0.6, edgecolors="none")
        ax.set_xlabel("c-index(重算)", color="#898781")
        ax.set_ylabel(label, color="#898781")
        ax.set_title(f"c-index vs {label}:Spearman ρ = {rho:.3f}  ({expected})",
                     color="#0b0b0b", fontsize=10)
    path = out_dir / "Appx_metric_corr.png"
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)
    return path


def q_field_trend(q_df: pd.DataFrame, out_dir: Path) -> Path:
    """头条图(2026-10-16 用户拍板新增):指标轴无法共用坐标系 → 每指标一个子图,
    横轴 = 字段组合(均 lm0 口径);粗线 = 14 主集均值(误差带 = 数据集间 std),
    浅色细线 = 逐数据集。子图间趋势一致 = 换指标后字段轴结论不变。"""
    SURFACE = "#fcfcfb"
    combos = FIELD_WORK_ORDER + ["greedy"]
    q = q_df.dropna(subset=["cindex_recomputed"])
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 8.2))
    fig.patch.set_facecolor(SURFACE)
    for ax, (metric, label, direction) in zip(
            axes.flat,
            (("cindex", "c-index", "越高越好"), ("ibs", "IBS(1–60 月)", "越低越好"),
             ("auc24", "AUC@24 月", "越高越好"), ("auc60", "AUC@60 月", "越高越好"))):
        ax.set_facecolor(SURFACE)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color("#c3c2b7")
        ax.tick_params(colors="#898781", labelsize=8)
        col = "cindex_recomputed" if metric == "cindex" else metric
        # 逐 (dataset, combo) 的 fold 均值
        rows = []
        for (ds, scheme), grp in q.dropna(subset=[col]).groupby(["dataset", "scheme"]):
            parsed = parse_arm_scheme(scheme)
            if parsed is None or parsed["t"] != "lm0":
                continue
            combo = parsed["work"] if parsed["kind"] == "work" else "greedy"
            rows.append({"dataset": ds, "combo": combo, "mean": float(grp[col].mean())})
        cells = pd.DataFrame(rows)
        if cells.empty:
            ax.text(0.5, 0.5, "缺臂(pending)", ha="center", va="center", color="#898781")
            ax.set_xticks([]); ax.set_yticks([])
            continue
        x = np.arange(len(combos))
        for ds, sub in cells.groupby("dataset"):
            ys = [sub[sub["combo"] == c]["mean"].iloc[0] if (sub["combo"] == c).any()
                  else np.nan for c in combos]
            ax.plot(x, ys, color="#c3c2b7", lw=0.9, alpha=0.55, zorder=1)
        agg = cells.groupby("combo")["mean"].agg(["mean", "std"])
        means = np.array([agg.loc[c, "mean"] if c in agg.index else np.nan for c in combos])
        stds = np.array([agg.loc[c, "std"] if c in agg.index else np.nan for c in combos])
        ax.plot(x, means, color="#2a78d6", marker="o", lw=2.2, ms=5.5,
                label="14 主集均值", zorder=3)
        ax.fill_between(x, np.nan_to_num(means - np.nan_to_num(stds, nan=0.0)),
                        np.nan_to_num(means + np.nan_to_num(stds, nan=0.0)),
                        color="#2a78d6", alpha=0.15, zorder=2)
        ax.set_xticks(x)
        ax.set_xticklabels(combos, rotation=30, ha="right", fontsize=8)
        ax.set_title(f"{label}({direction})", fontsize=10)
        ax.grid(axis="y", linestyle="--", alpha=0.25)
    axes[0, 0].legend(frameon=False, fontsize=8, loc="lower right")
    fig.suptitle("Q 轴:字段组合趋势(每指标一个子图;浅线 = 逐数据集,子图间趋势一致 = 指标无影响)",
                 color="#0b0b0b", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    path = out_dir / "Main_field_trend.png"
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description="Test_5 Q 轴报表(链 Δ 配对)")
    parser.add_argument("--out", default=str(OUT_DIR))
    args = parser.parse_args()
    out_dir = Path(args.out)
    if not out_dir.is_absolute():
        out_dir = ROOT / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    q_df = load_q()
    print(f"[Q] {len(q_df)} 行(prompt×mlp,dump 口径)")

    all_pairs: dict[tuple[str, str], pd.DataFrame] = {}
    for kind in ("time", "field", "reach"):
        for metric, df in build_q_pairs(kind, q_df).items():
            all_pairs[(kind, metric)] = df
            print(f"[Q][{kind}][{metric}] 配对 {len(df)} 行")
    if not all_pairs:
        raise SystemExit("[Q] 无配对行:先跑 Test_5_q_recompute.py")

    written = []
    stats_rows = []
    for (kind, metric), df in all_pairs.items():
        if df.empty:
            continue
        st = chain_stats(df)
        st.update({"chain": kind, "axis": "Q", "swap": metric})
        stats_rows.append(st)
    written.append(write_stats_csv(stats_rows, out_dir / "Main_stats.csv"))

    topk_rows = []
    for (kind, metric), df in all_pairs.items():
        if df.empty:
            continue
        for k, rate in topk_overlap(df).items():
            topk_rows.append({"chain": kind, "metric": metric, "k": k,
                              "overlap": rate, "n_pairs": len(df), "axis": "Q"})
    written.append(write_stats_csv(topk_rows, out_dir / "Main_topk_overlap.csv"))

    by_metric = pd.concat([df for (kind, metric), df in all_pairs.items() if not df.empty],
                          ignore_index=True)
    written.append(write_pairs_csv(by_metric, out_dir / "Main_chain_by_metric.csv"))

    n_rows = len({k for k, v in all_pairs.items() if not v.empty})
    fig, axes = plt.subplots(3, 3, figsize=(15.0, 12.0))
    fig.patch.set_facecolor("#fcfcfb")
    for col, kind in enumerate(("time", "field", "reach")):
        for row, metric in enumerate(("ibs", "auc24", "auc60")):
            df = all_pairs.get((kind, metric))
            ax = axes[row, col]
            ax.set_facecolor("#fcfcfb")
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            for side in ("left", "bottom"):
                ax.spines[side].set_color("#c3c2b7")
            ax.tick_params(colors="#898781", labelsize=7)
            if df is None or df.empty:
                ax.text(0.5, 0.5, "缺臂(pending)", ha="center", va="center",
                        color="#898781", fontsize=10)
                ax.set_xticks([]); ax.set_yticks([])
                continue
            flip = ~df["agree"] & (np.sign(df["delta_base"]) != 0)
            agree = df["agree"] & ~(np.sign(df["delta_base"]) == 0)
            ax.scatter(df.loc[agree, "delta_base"], df.loc[agree, "delta_swap"],
                       s=22, c="#2a78d6", alpha=0.8, edgecolors="none")
            ax.scatter(df.loc[flip, "delta_base"], df.loc[flip, "delta_swap"],
                       s=22, c="#e34948", alpha=0.8, edgecolors="none")
            ax.axhline(0, color="#e1e0d9", lw=0.8)
            ax.axvline(0, color="#e1e0d9", lw=0.8)
            lo = min(df["delta_base"].min(), df["delta_swap"].min())
            hi = max(df["delta_base"].max(), df["delta_swap"].max())
            pad = (hi - lo) * 0.08 + 1e-6
            ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad], ls="--", lw=0.9,
                    color="#e1e0d9")
            ax.set_xlim(lo - pad, hi + pad)
            ax.set_ylim(lo - pad, hi + pad)
            st = chain_stats(df)
            ax.set_title(f"{METRIC_LABELS[metric]}(一致 {st['agree']}/{st['n_pairs']},"
                         f"p={st['wilcoxon_p']:.3g})", color="#0b0b0b", fontsize=9)
        axes[2, col].set_xlabel(f"{CHAIN_LABELS[kind]}(c-index)", color="#898781")
        axes[0, col].set_ylabel(f"{CHAIN_LABELS[kind]}(换指标)", color="#898781")
    fig.suptitle("Q 轴:链 Δ 配对(c-index vs 换指标,对角线 = 不变;蓝 = 同向、红 = 反向)",
                 color="#0b0b0b", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    grid_path = out_dir / "Main_chain_pairs.png"
    fig.savefig(grid_path, dpi=150, bbox_inches="tight", facecolor="#fcfcfb")
    plt.close(fig)
    written.append(grid_path)

    written.append(metric_corr_appendix(q_df, out_dir))
    written.append(q_field_trend(q_df, out_dir))

    meta = [{"source": "results_display/Test_5_invariance/q_metrics.csv",
             "rows": len(q_df), "use": "prompt×mlp 臂 × 4 指标,按 (study, scheme) 聚合 fold"},
            {"source": "results_display/scripts/Test_5_q_recompute.py", "rows": None,
             "use": "离线重算(不新增训练);greedy_raw 行补齐后 ΔR 自动出现"}]
    write_stats_csv(meta, out_dir / "Meta_sources.csv")

    readme = """# Test_5 Q 轴:指标不变性(链 Δ 配对,c-index vs IBS / AUC@24 / AUC@60)

**问题**:换评估指标后两条链的结论是否不变?检验对象 = **链 Δ 配对**(c-index 链 Δ vs
各指标链 Δ),逐 (dataset, work) 一点,对角线 = 完全不变。方向对齐:IBS 越低越好 →
Δ = 后项 − 前项;AUC 越高越好 → Δ = 前项 − 后项。所有链 Δ 都是"结论效应量"方向,
两轴 sign 一致 = 结论不变。数据 = q_metrics.csv 离线重算(零新训练,即"0Q")。

**文件角色**:`Main_` = 头条(回答命题)、`Appx_` = 附录、`Meta_` = 数据源审计。

| 文件 | 角色 | 含义 |
|---|---|---|
| `Main_chain_pairs.png` | 头条图 | 3 链 × 3 指标格:c-index 链 Δ vs 指标链 Δ;蓝 = 同向、红 = 反向 |
| `Main_chain_by_metric.csv` | 头条表 | 三链 × 三指标全行:逐对 Δ_base / Δ_swap / ΔΔ / agree |
| `Main_stats.csv` | 头条表 | 每 (链 × 指标) 方向一致率 / mean ΔΔ / Wilcoxon p / top-k 重合 |
| `Main_topk_overlap.csv` | 头条表 | 链 Δ 降序排名的 top-k 集合重合(k=5/10/20,交叠数/k) |
| `Main_field_trend.png` | 头条图 | 每指标一个子图、横轴 = 字段组合;浅线 = 逐数据集,子图间趋势一致 = 指标无影响(2026-10-16 补) |
| `Appx_metric_corr.png` | 附录 | 原"分布样式"逐 fold 指标相关(指标一致性,非链结论) |
| `Meta_sources.csv` | 元数据 | 数据源与行数审计 |

**口径**:基线臂 = prompt×mlp(两条链结论的原始口径);q_metrics.csv 的 encoding 列
区分 prompt/onehot(2026-10-15 起),旧版无该列的行按 prompt 计。greedy_raw 行在
Q 补算完成后第三臂对 ΔR 自动出现,缺臂跳过不中断。
"""
    (out_dir / "README.md").write_text(readme, encoding="utf-8")
    written.append(out_dir / "README.md")
    print(f"[Q] 产物 {len(written)} 件 -> {out_dir}")


if __name__ == "__main__":
    main()
