#!/usr/bin/env python3
"""字段研究全套展示（2026-12-05 用户指令：按附件模板直接交付全部已有实验图表）。

输出：results_display/字段研究_完整结果_20261205/，按研究步骤 01–07 组织，
附 结果索引.csv / 日志.md / README.md。
视觉模板沿用用户附件：方形双向平面 + VV/RR 并排 + 0.9 边带浅色背景 +
灰点与重点点 + 图内计数 + 底部图例；直方图 + 逐癌种比例横条双面板。
颜色：单字段 C−0.5、组合 Δ_pair=C(A+B)−max(C(A),C(B))、
组 Δ_group=C(S)−max 成员 C，蓝正红负。
只读结果源；不重训、不改分数、不覆盖原始 results。
"""
from __future__ import annotations

import csv
import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path("/tmp") / "mplconfig"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results_display" / "字段研究_完整结果_20261205"
SURVEY = ROOT / "results" / "r5_relation_survey_20261203" / "bidirectional_pairs.csv"
COX_R3R4 = ROOT / "results" / "cox_converged_recompute_20261203" / "r3r4_summary" \
    / "cox_r3r4_summary_all.csv"
R3R4_STATS = ROOT / "results" / "r3r4_20261203" / "stats" / "field_stats.csv"
HANDOFF = ROOT / "results" / "r3r4_20261203" / "r3r4_summary_mlp_snn"
COX_PAIRS = ROOT / "results" / "cox_significant_pairs_converged_20261204" / "pairs" \
    / "cox_pairs_all.csv"
COX_PAIR_METRICS = ROOT / "results" / "cox_pair_structure_analysis_20261204" \
    / "pair_structure_metrics.csv"
MLP_PAIRS = ROOT / "results" / "mlp_snn_significant_pairs_20261204" / "pairs_all.csv"
GROUP_EFF = ROOT / "results" / "r5_group_effects_20261204" / "group_effects.csv"
VV_GROUPS = ROOT / "results" / "r5_maximal_groups_20261204" / "vv_maximal_groups.csv"

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK2 = "#52514e"
GRID = "#d9d8d4"
BLUE = "#2a78d6"
RED = "#e34948"
GRAY = "#b8b7b2"
LIGHT = "#f0efec"
BAND = "#e3ecf7"
BAND_CORNER = "#c9dcf2"
CMAP_DELTA = LinearSegmentedColormap.from_list(
    "delta_blue_red", ["#c8372f", "#efb0aa", LIGHT, "#a9cdf0", BLUE])
DATASET_ORDER = ["TCGA-BLCA", "TCGA-GBM", "TCGA-HNSC", "TCGA-KIRC", "TCGA-LAML",
                 "TCGA-LUAD", "TCGA-LUSC", "TCGA-OV", "TCGA-PAAD", "TCGA-SKCM",
                 "TCGA-STAD", "TCGA_LIHC"]
MODELS = [("clinic_cox", "Cox"), ("mlp_clinic_flatten", "MLP"),
          ("snn_clinic_flatten", "SNN")]
# 癌种调色板（经典图式，颜色=癌种；图例单独声明）
CANCER_COLORS = dict(zip(DATASET_ORDER, [
    "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b",
    "#e377c2", "#7f7f7f", "#bcbd22", "#17becf", "#3b5b92", "#b03060"]))

INDEX: list[list[str]] = []


def setup_style() -> None:
    cache = Path("/tmp/NotoSansCJKsc-Regular.ttf")
    if not cache.exists():
        from fontTools.ttLib import TTCollection
        tc = TTCollection("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
        tc.fonts[2].save(str(cache))
    font_manager.fontManager.addfont(str(cache))
    family = font_manager.FontProperties(fname=str(cache)).get_name()
    plt.rcParams.update({
        "font.family": family, "axes.unicode_minus": False,
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE, "text.color": INK,
        "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
        "axes.edgecolor": GRID, "axes.linewidth": 0.8,
        "grid.color": GRID, "grid.linewidth": 0.8,
        "legend.frameon": False, "font.size": 10,
    })


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def fnum(value: str) -> float | None:
    try:
        return float(value)
    except (ValueError, TypeError):
        return None


def save(fig, path: Path, step: str, question: str, model: str = "—",
         cancer: str = "—") -> None:
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    rel = path.relative_to(ROOT)
    INDEX.append([step, question, str(rel), model, cancer, "complete"])
    print(f"wrote {rel}")


def log(msg: str) -> None:
    with (OUT / "日志.md").open("a", encoding="utf-8") as fh:
        fh.write(msg + "\n")
    print("LOG:", msg)


def clean_axes(ax, axis: str = "both") -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.grid(True, axis=axis, alpha=0.6, linewidth=0.8, color=GRID)
    ax.tick_params(length=0)


def short(dataset: str) -> str:
    return dataset.replace("TCGA-", "").replace("TCGA_", "")


def _short_field(path: str, n: int = 24) -> str:
    tail = path.rsplit(".", 1)[-1]
    return tail if len(tail) <= n else tail[:n - 2] + "…"


def _s_limits(dataset: str, pair_type: str = "VV") -> tuple[float, float]:
    vv = [r for r in read_csv(SURVEY)
          if r["dataset"] == dataset and r["pair_type"] == pair_type]
    vals = [v for r in vv for k in ("s_ab", "s_ba")
            if (v := fnum(r[k])) is not None]
    lo, hi = min(vals), max(vals)
    pad = (hi - lo) * 0.04 or 0.01
    return lo - pad, hi + pad


def _plane_frame(ax, dataset: str, pair_type: str = "VV") -> tuple[float, float]:
    lo, hi = _s_limits(dataset, pair_type)
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_aspect("equal")
    ax.axvspan(0.9, hi, color=BAND, alpha=0.8, linewidth=0, zorder=0)
    ax.axhspan(0.9, hi, color=BAND, alpha=0.8, linewidth=0, zorder=0)
    ax.axvspan(0.9, hi, ymin=(0.9 - lo) / (hi - lo), ymax=1.0,
               color=BAND_CORNER, alpha=0.8, linewidth=0, zorder=0)
    ax.plot([lo, hi], [lo, hi], color=INK2, linestyle=(0, (5, 5)),
            linewidth=0.8, zorder=1)
    ax.axvline(0.9, color=INK2, linestyle=(0, (3, 4)), linewidth=0.8, zorder=1)
    ax.axhline(0.9, color=INK2, linestyle=(0, (3, 4)), linewidth=0.8, zorder=1)
    ax.text((0.9 + hi) / 2, (0.9 + hi) / 2, "角区：\n双向强依赖候选",
            fontsize=8, color=INK2, ha="center", va="center")
    ax.set_xlabel("s(A→B)")
    ax.set_ylabel("s(B→A)")
    return lo, hi


def _survey_rows(dataset: str, pair_type: str) -> list[dict[str, str]]:
    return [r for r in read_csv(SURVEY)
            if r["dataset"] == dataset and r["pair_type"] == pair_type]


def _delta_norm(values: list[float]) -> tuple[float, object]:
    vmax = max([abs(v) for v in values], default=0.001)
    return vmax, TwoSlopeNorm(vmin=-vmax, vcenter=0.0, vmax=vmax)


# ================================================================ 01 字段双向结构
def step01() -> None:
    d = OUT / "01_字段双向结构"
    # 总览分面(VV)
    fig, axes = plt.subplots(3, 4, figsize=(19, 13))
    for ax, dataset in zip(axes.ravel(), DATASET_ORDER):
        lo, hi = _plane_frame(ax, dataset, "VV")
        rows = _survey_rows(dataset, "VV")
        n_est = 0
        for r in rows:
            x, y = fnum(r["s_ab"]), fnum(r["s_ba"])
            if x is None or y is None:
                continue
            n_est += 1
            if r["strict_eq"] == "True" or r["strong_both"] == "True":
                ax.scatter(x, y, s=26, color=INK, marker="s", zorder=3)
            elif r["one_sided_strong"] == "True":
                ax.scatter(x, y, s=22, color=INK, marker="^", zorder=3)
            else:
                ax.scatter(x, y, s=12, color=GRAY, zorder=2, alpha=0.8)
        ax.set_title(f"{short(dataset)}（可估 {n_est}）", fontsize=10.5, color=INK)
        clean_axes(ax)
    fig.suptitle("01 字段双向结构：12 癌种 VV 内容关系总览（0.9 边带/角区为候选参照）",
                 fontsize=14, fontweight="bold", color=INK, y=1.0)
    fig.text(0.5, 0.005, "■=严格等价/强双向；▲=单向强依赖；灰=其余；负 s 原样保留",
             ha="center", fontsize=9, color=INK2)
    save(fig, d / "01_总览_VV分面.png", "01", "12 癌种字段双向结构总览")
    # 总览分面(RR)
    fig, axes = plt.subplots(3, 4, figsize=(19, 13))
    for ax, dataset in zip(axes.ravel(), DATASET_ORDER):
        lo, hi = _plane_frame(ax, dataset, "RR")
        rows = _survey_rows(dataset, "RR")
        n_est = 0
        for r in rows:
            x, y = fnum(r["s_ab"]), fnum(r["s_ba"])
            if x is None or y is None:
                continue
            n_est += 1
            if r["strict_eq"] == "True" or r["strong_both"] == "True":
                ax.scatter(x, y, s=26, color=INK, marker="s", zorder=3)
            elif r["one_sided_strong"] == "True":
                ax.scatter(x, y, s=22, color=INK, marker="^", zorder=3)
            else:
                ax.scatter(x, y, s=12, color=GRAY, zorder=2, alpha=0.8)
        ax.set_title(f"{short(dataset)}（可估 {n_est}）", fontsize=10.5, color=INK)
        clean_axes(ax)
    fig.suptitle("01 字段双向结构：12 癌种 RR 记录关系总览（并列补充）",
                 fontsize=14, fontweight="bold", color=INK, y=1.0)
    save(fig, d / "01_总览_RR分面.png", "01", "12 癌种 RR 记录关系总览")
    # 逐癌种 VV/RR 并排
    for dataset in DATASET_ORDER:
        fig, axes = plt.subplots(1, 2, figsize=(13.5, 6.4))
        for ax, ptype, title in ((axes[0], "VV", "VV 内容关系（主）"),
                                 (axes[1], "RR", "RR 记录关系（并列补充）")):
            lo, hi = _plane_frame(ax, dataset, ptype)
            rows = _survey_rows(dataset, ptype)
            n_est = n_undef = 0
            for r in rows:
                x, y = fnum(r["s_ab"]), fnum(r["s_ba"])
                if x is None or y is None:
                    n_undef += 1
                    continue
                n_est += 1
                supp_ok = r["support_sufficient_ab"] == "True" \
                    and r["support_sufficient_ba"] == "True"
                if r["strict_eq"] == "True":
                    ax.scatter(x, y, s=34, color=INK, marker="s", zorder=3,
                               facecolors="none" if not supp_ok else INK,
                               linewidths=1.0)
                elif r["strong_both"] == "True":
                    ax.scatter(x, y, s=30, color=INK, marker="D", zorder=3,
                               facecolors="none" if not supp_ok else INK,
                               linewidths=0.9)
                elif r["one_sided_strong"] == "True":
                    ax.scatter(x, y, s=26, color=INK, marker="^", zorder=3,
                               facecolors="none" if not supp_ok else INK,
                               linewidths=0.9)
                else:
                    ax.scatter(x, y, s=14, color=GRAY, zorder=2, alpha=0.8,
                               facecolors="none" if not supp_ok else GRAY,
                               linewidths=0.6)
            ax.set_title(f"{title}（{short(dataset)}；可估 {n_est}，未定义 {n_undef}）",
                         fontsize=11, color=INK, loc="left", pad=8)
            clean_axes(ax)
        handles = [Line2D([0], [0], marker="s", linestyle="", color=INK,
                          label="严格等价"),
                   Line2D([0], [0], marker="D", linestyle="", color=INK,
                          label="强双向"),
                   Line2D([0], [0], marker="^", linestyle="", color=INK,
                          label="单向强依赖"),
                   Line2D([0], [0], marker="o", linestyle="", color=GRAY,
                          label="其余"),
                   Line2D([0], [0], marker="o", linestyle="",
                          markerfacecolor="none", color=INK, label="支持不足")]
        fig.legend(handles=handles, loc="lower center", ncol=5,
                   bbox_to_anchor=(0.5, 0.005), fontsize=8.5)
        save(fig, d / "逐癌种" / f"01_{dataset}_VV_RR.png", "01",
             "字段双向结构（VV 主 / RR 补充）", cancer=dataset)


def _cancer_legend(fig, datasets: list[str]) -> None:
    handles = [Line2D([0], [0], marker="o", linestyle="",
                      color=CANCER_COLORS[x], label=short(x)) for x in datasets]
    fig.legend(handles=handles, loc="lower center", ncol=6,
               bbox_to_anchor=(0.5, 0.005), fontsize=8)


def step01_overlay() -> None:
    d = OUT / "01_字段双向结构"
    for ptype, title in (("VV", "VV 内容关系（主）"),
                         ("RR", "RR 记录关系（并列补充）")):
        fig, ax = plt.subplots(figsize=(8.8, 7.6))
        lo = min(_s_limits(x, ptype)[0] for x in DATASET_ORDER)
        hi = max(_s_limits(x, ptype)[1] for x in DATASET_ORDER)
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_aspect("equal")
        ax.axvspan(0.9, hi, color=BAND, alpha=0.8, linewidth=0, zorder=0)
        ax.axhspan(0.9, hi, color=BAND, alpha=0.8, linewidth=0, zorder=0)
        ax.axvspan(0.9, hi, ymin=(0.9 - lo) / (hi - lo), ymax=1.0,
                   color=BAND_CORNER, alpha=0.8, linewidth=0, zorder=0)
        ax.plot([lo, hi], [lo, hi], color=INK2, linestyle=(0, (5, 5)),
                linewidth=0.8, zorder=1)
        ax.axvline(0.9, color=INK2, linestyle=(0, (3, 4)), linewidth=0.8)
        ax.axhline(0.9, color=INK2, linestyle=(0, (3, 4)), linewidth=0.8)
        ax.text((0.9 + hi) / 2, (0.9 + hi) / 2, "角区：\n双向强依赖候选",
                fontsize=8, color=INK2, ha="center", va="center")
        n_est = 0
        for dataset in DATASET_ORDER:
            for r in _survey_rows(dataset, ptype):
                x, y = fnum(r["s_ab"]), fnum(r["s_ba"])
                if x is None or y is None:
                    continue
                n_est += 1
                ax.scatter(x, y, s=9, color=CANCER_COLORS[dataset], zorder=3,
                           alpha=0.75, linewidths=0)
        ax.set_xlabel("s(A→B)")
        ax.set_ylabel("s(B→A)")
        ax.set_title(f"01 字段双向结构：12 癌种叠加 {title}"
                     f"（可估 {n_est} 对；负 s 保留；颜色=癌种）",
                     fontsize=11.5, color=INK, loc="left", pad=8)
        clean_axes(ax)
        _cancer_legend(fig, DATASET_ORDER)
        save(fig, d / f"01_总览_{ptype}_全癌种着色.png", "01",
             "12 癌种叠加双向结构（颜色=癌种）")


# ================================================================ 02 单字段 C
def _load_r3r4_rows(model: str) -> list[dict[str, str]]:
    if model == "clinic_cox":
        return [r for r in read_csv(COX_R3R4) if r["model"] == "clinic_cox"]
    return read_csv(HANDOFF / f"handoff_all_{model}.csv")


def _write_table(path: Path, fieldnames: list[str], rows: list[dict[str, str]],
                 step: str, question: str, model: str = "—",
                 cancer: str = "—") -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    INDEX.append([step, question, str(path.relative_to(ROOT)), model, cancer,
                  "complete"])
    print(f"wrote {path.relative_to(ROOT)} ({len(rows)} rows)")


def _ci_parts(row: dict[str, str], model: str) -> tuple[float | None, float | None]:
    if model == "clinic_cox":
        try:
            lo, hi = json.loads(row["c_full_ci"])
            return float(lo), float(hi)
        except Exception:
            return None, None
    return fnum(row["c_full_ci_low"]), fnum(row["c_full_ci_high"])


def step02_labels() -> None:
    d = OUT / "02_单字段C"
    for model, label in MODELS:
        rows = _load_r3r4_rows(model)
        dp = [r for r in rows if r["category"] in ("D", "P")
              and fnum(r["c_full"]) is not None]
        m_rows = [r for r in rows if r["category"] == "M"
                  and fnum(r["c_full"]) is not None]
        all_deltas = [fnum(r["c_full"]) - 0.5 for r in dp + m_rows]
        vmax, norm = _delta_norm(all_deltas)
        for dataset in DATASET_ORDER:
            sub = [r for r in dp if r["dataset"] == dataset]
            sub.sort(key=lambda r: fnum(r["c_full"]) or 0)
            fig, ax = plt.subplots(figsize=(9.5, max(3.0, 0.34 * len(sub) + 1.2)))
            for yi, r in enumerate(sub):
                c = fnum(r["c_full"])
                lo, hi = _ci_parts(r, model)
                color = CMAP_DELTA(norm(c - 0.5))
                ax.errorbar(c, yi, xerr=[[c - lo] if lo is not None else 0,
                                         [hi - c] if hi is not None else 0],
                            fmt="o", color=color, mfc=color, markersize=5,
                            ecolor=INK2, elinewidth=0.7, capsize=1.6,
                            capthick=0.7)
            ax.axvline(0.5, color=INK2, linestyle=(0, (4, 4)), linewidth=0.9)
            ax.set_yticks(np.arange(len(sub)))
            ax.set_yticklabels([r["field"] for r in sub], fontsize=6.5)
            ax.set_xlabel("C-index（点=5 折等权均值，线=95% CI，色=C−0.5）")
            ax.set_title(f"{short(dataset)}（{label}，正式 D/P，n={len(sub)}）",
                         fontsize=11.5, color=INK, loc="left")
            clean_axes(ax, "x")
            save(fig, d / model / "逐癌种" / f"02_{model}_DP_单字段C_{dataset}_带标签.png", "02",
                 "单字段 C 逐癌种完整标签版（D/P）", model=label, cancer=dataset)
        m_rows.sort(key=lambda r: (DATASET_ORDER.index(r["dataset"]),
                                   fnum(r["c_full"]) or 0))
        fig, ax = plt.subplots(figsize=(10.5, max(3.0, 0.34 * len(m_rows) + 1.2)))
        for yi, r in enumerate(m_rows):
            c = fnum(r["c_full"])
            lo, hi = _ci_parts(r, model)
            color = CMAP_DELTA(norm(c - 0.5))
            ax.errorbar(c, yi, xerr=[[c - lo] if lo is not None else 0,
                                     [hi - c] if hi is not None else 0],
                        fmt="o", color=color, mfc=color, markersize=5,
                        ecolor=INK2, elinewidth=0.7, capsize=1.6, capthick=0.7)
        ax.axvline(0.5, color=INK2, linestyle=(0, (4, 4)), linewidth=0.9)
        ax.set_yticks(np.arange(len(m_rows)))
        ax.set_yticklabels(
            [f"{short(r['dataset'])} {r['field']}" for r in m_rows],
            fontsize=6.5)
        ax.set_xlabel("C-index（点=5 折等权均值，线=95% CI，色=C−0.5）")
        ax.set_title(f"{label} M 研究对照完整标签版（n={len(m_rows)}）",
                     fontsize=11.5, color=INK, loc="left")
        clean_axes(ax, "x")
        save(fig, d / model / f"02_{model}_M对照_单字段C_带标签.png", "02",
             "M 研究对照单字段 C 完整标签版", model=label)


def step02() -> None:
    d = OUT / "02_单字段C"
    for model, label in MODELS:
        rows = _load_r3r4_rows(model)
        dp = [r for r in rows if r["category"] in ("D", "P")
              and fnum(r["c_full"]) is not None]
        m_rows = [r for r in rows if r["category"] == "M"
                  and fnum(r["c_full"]) is not None]
        for subset, tag in ((dp, "DP"), (m_rows, "M对照")):
            fig, axes = plt.subplots(3, 4, figsize=(19, 13))
            all_deltas = [fnum(r["c_full"]) - 0.5 for r in subset]
            vmax, norm = _delta_norm(all_deltas)
            for ax, dataset in zip(axes.ravel(), DATASET_ORDER):
                sub = [r for r in subset if r["dataset"] == dataset]
                sub.sort(key=lambda r: fnum(r["c_full"]) or 0)
                for yi, r in enumerate(sub):
                    c = fnum(r["c_full"])
                    lo, hi = _ci_parts(r, model)
                    color = CMAP_DELTA(norm(c - 0.5))
                    ax.errorbar(c, yi, xerr=[[c - lo] if lo is not None else 0,
                                             [hi - c] if hi is not None else 0],
                                fmt="o", color=color, mfc=color, markersize=5,
                                ecolor=INK2, elinewidth=0.7, capsize=1.6,
                                capthick=0.7)
                ax.axvline(0.5, color=INK2, linestyle=(0, (4, 4)), linewidth=0.9)
                ax.set_yticks([])
                ax.set_title(f"{short(dataset)}（n={len(sub)}）", fontsize=10.5,
                             color=INK)
                clean_axes(ax, "x")
            fig.suptitle(f"02 单字段 C（{label}，{'正式 D/P' if tag == 'DP' else 'M 研究对照'}；"
                         f"点=5 折等权均值，线=95% CI，色=C−0.5）",
                         fontsize=14, fontweight="bold", color=INK, y=1.0)
            save(fig, d / model / f"02_{model}_{tag}_单字段C_逐癌种.png", "02",
                 f"单字段 C 逐癌种（{tag}）", model=label)
        # 表
        cols = ["dataset", "field", "category", "coverage", "support_flag",
                "c_full", "ci_low", "ci_high", "status", "run_dir"]
        out_rows = []
        for r in dp + m_rows:
            lo, hi = _ci_parts(r, model)
            out_rows.append({"dataset": r["dataset"], "field": r["field"],
                             "category": r["category"],
                             "coverage": r["coverage"],
                             "support_flag": r.get("support_flag", ""),
                             "c_full": r["c_full"], "ci_low": lo or "",
                             "ci_high": hi or "",
                             "status": r.get("status", r.get("c_status", "")),
                             "run_dir": r.get("run_dir", "")})
        out_rows.sort(key=lambda r: (DATASET_ORDER.index(r["dataset"]),
                                     r["field"]))
        _write_table(d / model / f"02_{model}_单字段C表.csv", cols, out_rows, "02",
                     "单字段 C 表（D/P 与 M 全部单元）", model=label)


# ================================================================ 03 R3/R4
def _stats_map() -> dict[tuple[str, str], dict[str, str]]:
    return {(r["dataset"], r["field"]): r for r in read_csv(R3R4_STATS)}


def _r3_figure(rows: list[dict[str, str]], title: str, path: Path, step: str,
               model: str, cancer: str) -> None:
    left = [(r, fnum(r["coverage"]), fnum(r["c_full"]))
            for r in rows if fnum(r["c_full"]) is not None]
    right = [(r, fnum(r["coverage"]), fnum(r["c_r_only"]))
             for r in rows if fnum(r["c_r_only"]) is not None]
    n_ronly_undef = sum(1 for r in rows if fnum(r["c_r_only"]) is None
                        and fnum(r["c_full"]) is not None)
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.9))
    for ax, pts, t in ((axes[0], left, "完整字段 C"),
                       (axes[1], right, "三态 R-only C")):
        deltas = [c - 0.5 for _, _, c in pts]
        vmax, norm = _delta_norm(deltas)
        for (r, cov, c), delta in zip(pts, deltas):
            ax.scatter(cov, c, s=22, color=CMAP_DELTA(norm(delta)),
                       edgecolors=SURFACE, linewidths=0.5, zorder=3)
        ax.axhline(0.5, color=INK2, linestyle=(0, (4, 4)), linewidth=1.0)
        ax.axvline(0.30, color=GRAY, linestyle=(0, (2, 3)), linewidth=1.0)
        ax.set_ylim(min(0.5 - vmax, 0.35), max(0.5 + vmax, 0.65))
        ax.set_xlabel("实值覆盖率（30% 虚线=历史 R3 参照）")
        ax.set_ylabel("C-index")
        ax.set_title(f"{t}（n={len(pts)}）", fontsize=11, color=INK)
        clean_axes(ax)
    if left:
        for r, cov, c in sorted(left, key=lambda t: t[1])[:2]:
            if cov < 0.35:
                axes[0].annotate(
                    f"{_short_field(r['field'], 20)}\nC={c:.3f}",
                    xy=(cov, c), xytext=(cov + 0.09, c + 0.02), fontsize=7.5,
                    color=INK2,
                    arrowprops=dict(arrowstyle="-", color=INK2, linewidth=0.6))
    fig.suptitle(title, fontsize=13, fontweight="bold", color=INK, y=1.0)
    fig.text(0.5, 0.005,
             f"色=各面板自己的 C−0.5（蓝>0.5/红<0.5）；R 恒定/不可估 "
             f"{n_ronly_undef} 单元不填 0.5、不在图内",
             ha="center", fontsize=8.5, color=INK2)
    save(fig, path, step, "R3 覆盖率×C（完整字段 / R-only）", model, cancer)


def _r4_figure(rows: list[dict[str, str]], stats: dict, title: str,
               path: Path, step: str, model: str, cancer: str) -> None:
    pts = []
    for r in rows:
        c = fnum(r["c_full"])
        if c is None:
            continue
        s = stats.get((r["dataset"], r["field"]))
        if s is None:
            continue
        p = fnum(s["v_mode_ratio"])
        k = fnum(s["v_unique_count"])
        if p is None:
            continue
        pts.append({"field": r["field"], "p": p, "c": c, "k": k})
    with_k = [d for d in pts if d["k"] is not None and d["k"] > 0]
    fig, axes = plt.subplots(1, 3, figsize=(17.5, 5.6))
    vmax, norm = _delta_norm([d["c"] - 0.5 for d in pts])
    ax = axes[0]
    for d in pts:
        ax.scatter(d["p"], d["c"], s=22, color=CMAP_DELTA(norm(d["c"] - 0.5)),
                   edgecolors=SURFACE, linewidths=0.5)
    ax.axhline(0.5, color=INK2, linestyle=(0, (4, 4)), linewidth=1.0)
    ax.axvline(0.95, color=GRAY, linestyle=(0, (2, 3)), linewidth=1.0)
    ax.set_xlabel("实值众数比例 p（95% 虚线=历史 R4 参照）")
    ax.set_ylabel("完整字段 C")
    ax.set_title(f"A　p × C（n={len(pts)}）", fontsize=11, color=INK)
    clean_axes(ax)
    ax = axes[1]
    for d in with_k:
        ax.scatter(d["p"], d["k"], s=22, color=CMAP_DELTA(norm(d["c"] - 0.5)),
                   edgecolors=SURFACE, linewidths=0.5)
    p_ref = np.linspace(0.02, 1.0, 200)
    ax.plot(p_ref, 1.0 / p_ref, color=GRAY, linestyle=(0, (2, 3)), linewidth=1.1)
    ax.axvline(0.95, color=INK2, linestyle=(0, (2, 3)), linewidth=1.0)
    ax.set_yscale("log")
    ax.set_xlabel("实值众数比例 p")
    ax.set_ylabel("实值不同取值数 K（对数；K=0 不进坐标）")
    ax.set_title(f"B　p × K（n={len(with_k)}；虚线=p=1/K 均匀参照）",
                 fontsize=11, color=INK)
    clean_axes(ax)
    ax = axes[2]
    for d in with_k:
        ax.scatter(d["k"], d["c"], s=22, color=CMAP_DELTA(norm(d["c"] - 0.5)),
                   edgecolors=SURFACE, linewidths=0.5)
    ax.axhline(0.5, color=INK2, linestyle=(0, (4, 4)), linewidth=1.0)
    ax.set_xscale("log")
    ax.set_xlabel("实值不同取值数 K（对数）")
    ax.set_ylabel("完整字段 C")
    ax.set_title(f"C　K × C（n={len(with_k)}）", fontsize=11, color=INK)
    clean_axes(ax)
    fig.suptitle(title, fontsize=13, fontweight="bold", color=INK, y=1.0)
    fig.text(0.5, 0.005,
             "色=完整字段 C−0.5；p 与 K 同取 r3r4 stats（v_mode_ratio/"
             "v_unique_count）；K=连续字段的不同数值数",
             ha="center", fontsize=8.5, color=INK2)
    save(fig, path, step, "R4 集中程度×取值种类×C", model, cancer)


def step03() -> None:
    d = OUT / "03_R3R4单字段分析"
    stats = _stats_map()
    for model, label in MODELS:
        rows = [r for r in _load_r3r4_rows(model)
                if r["category"] in ("D", "P")]
        _r3_figure(rows, f"03 R3：实值覆盖率与单字段预测表现"
                         f"（{label}，全癌种 D/P 总览）",
                   d / model / f"03_{model}_R3_全癌种.png", "03", label, "全部癌种")
        _r4_figure(rows, stats, f"03 R4：取值集中程度、取值种类与单字段预测表现"
                               f"（{label}，全癌种 D/P 总览）",
                   d / model / f"03_{model}_R4_全癌种.png", "03", label, "全部癌种")
        for dataset in DATASET_ORDER:
            sub = [r for r in rows if r["dataset"] == dataset]
            _r3_figure(sub, f"03 R3：{short(dataset)}（{label}）",
                       d / model / "逐癌种" / f"03_{model}_R3_{dataset}.png", "03", label, dataset)
            _r4_figure(sub, stats, f"03 R4：{short(dataset)}（{label}）",
                       d / model / "逐癌种" / f"03_{model}_R4_{dataset}.png", "03", label, dataset)


# ================================================================ 04 字段组合
def _pair_rows(model: str) -> list[dict[str, str]]:
    if model == "clinic_cox":
        rows = read_csv(COX_PAIRS)
        metrics = {(r["dataset"], r["field_a"], r["field_b"]): r
                   for r in read_csv(COX_PAIR_METRICS)}
        out = []
        for r in rows:
            m = metrics.get((r["dataset"], r["field_a"], r["field_b"]))
            swapped = False
            if m is None:
                m = metrics.get((r["dataset"], r["field_b"], r["field_a"]))
                swapped = True
            r = dict(r)
            if m is not None:
                r["s_ab"] = m["vv_s_ba"] if swapped else m["vv_s_ab"]
                r["s_ba"] = m["vv_s_ab"] if swapped else m["vv_s_ba"]
                r["support_n"] = m.get("vv_support_n_min", "")
                r["support_sufficient"] = m.get(
                    "vv_support_sufficient_both", "")
                r["Delta_max_ci_low"] = m.get("Delta_max_ci_low", "")
                r["Delta_max_ci_high"] = m.get("Delta_max_ci_high", "")
            out.append(r)
        return out
    rows = [dict(r) for r in read_csv(MLP_PAIRS) if r["model"] == model]
    for r in rows:
        r["s_ab"] = r.get("vv_s_ab", "")
        r["s_ba"] = r.get("vv_s_ba", "")
        r["support_n"] = r.get("vv_support_n_ab", "")
        r["support_sufficient"] = r.get("vv_support_sufficient_both", "")
    return rows


def _pair_delta(r: dict[str, str], model: str) -> float | None:
    return fnum(r.get("Delta_max", r.get("delta_vs_best_single", "")))


def step04() -> None:
    d = OUT / "04_字段组合"
    single = {}
    ranks: dict[str, dict[str, dict[str, int]]] = {}
    for model, _ in MODELS:
        single[model] = [r for r in _load_r3r4_rows(model)
                         if r["category"] in ("D", "P")
                         and fnum(r["c_full"]) is not None]
        ranks[model] = {}
        for dataset in DATASET_ORDER:
            sub = sorted([r for r in single[model] if r["dataset"] == dataset],
                         key=lambda x: -(fnum(x["c_full"]) or 0.0))
            ranks[model][dataset] = {r["field"]: i
                                     for i, r in enumerate(sub, start=1)}
    for model, label in MODELS:
        md = d / model
        md.mkdir(parents=True, exist_ok=True)
        rows = _pair_rows(model)
        c_ab_key = "mean_c" if model == "clinic_cox" else "C_AB"
        # 模板2:增益分布直方图 + 逐癌种比例横条
        deltas = [v for r in rows if (v := _pair_delta(r, model)) is not None]
        pos = [v for v in deltas if v > 0]
        neg = [v for v in deltas if v < 0]
        fig, (ax_hist, ax_bar) = plt.subplots(1, 2, figsize=(13.5, 6.2),
                                              gridspec_kw={"width_ratios":
                                                           [1.15, 1.0]})
        if deltas:
            vmax = max(abs(min(deltas)), abs(max(deltas)))
            bins = np.linspace(-vmax, vmax, 41)
            ax_hist.hist(pos, bins=bins, color=BLUE, alpha=0.85, label="Δ_pair>0")
            ax_hist.hist(neg, bins=bins, color=RED, alpha=0.85, label="Δ_pair<0")
            ax_hist.axvline(0, color=INK2, linewidth=0.9)
        ax_hist.set_xlabel("Δ_pair=C(A+B)−max(C(A),C(B))")
        ax_hist.set_ylabel("对数")
        ax_hist.set_yscale("log")
        ax_hist.set_title(f"组合增益幅度分布（n={len(deltas)}）", fontsize=11.5,
                          color=INK, loc="left")
        ax_hist.legend(fontsize=8.5, loc="upper right")
        clean_axes(ax_hist)
        per_cancer = {}
        for r in rows:
            v = _pair_delta(r, model)
            if v is None:
                continue
            per_cancer.setdefault(r["dataset"], [0, 0, 0])
            per_cancer[r["dataset"]][0 if v > 0 else (1 if v < 0 else 2)] += 1
        datasets = [x for x in DATASET_ORDER if x in per_cancer]
        yy = np.arange(len(datasets))
        shares = [per_cancer[x][0] / sum(per_cancer[x]) for x in datasets]
        colors = [CANCER_COLORS[x] for x in datasets]
        ax_bar.barh(yy, shares, height=0.62, color=colors, edgecolor=SURFACE,
                    linewidth=1.2)
        for yi, x in enumerate(datasets):
            n_pos, n_neg, n_zero = per_cancer[x]
            ax_bar.text(shares[yi] + 0.015, yi,
                        f"{n_pos}/{n_pos + n_neg + n_zero}", va="center",
                        fontsize=8, color=INK2)
        ax_bar.set_yticks(yy)
        ax_bar.set_yticklabels([short(x) for x in datasets], fontsize=9)
        ax_bar.invert_yaxis()
        ax_bar.set_xlim(0, 1.15)
        ax_bar.set_xlabel("正增益对占比（分子/分母=正增益对/该癌种对总数）")
        ax_bar.set_title("逐癌种正增益占比（颜色=癌种）", fontsize=11.5,
                         color=INK, loc="left")
        clean_axes(ax_bar, "x")
        fig.suptitle(f"04 字段组合增益（{label}）", fontsize=13.5,
                     fontweight="bold", color=INK, y=1.0)
        save(fig, md / f"04_{model}_增益分布_逐癌种比例.png", "04",
             "组合增益幅度分布与逐癌种正增益占比（颜色=癌种）", model=label)
        # 方形字段×字段组合 C 热图(对角=该模型单字段 C)
        for dataset in DATASET_ORDER:
            sub = [r for r in rows if r["dataset"] == dataset
                   and fnum(r[c_ab_key]) is not None]
            if not sub:
                log(f"04 {model} {dataset}: 组合池为空,不画空图")
                continue
            fields = sorted({f for r in sub for f in (r["field_a"],
                                                      r["field_b"])})
            f_idx = {f: i for i, f in enumerate(fields)}
            mat = np.full((len(fields), len(fields)), np.nan)
            for r in sub:
                v = fnum(r[c_ab_key])
                i, j = f_idx[r["field_a"]], f_idx[r["field_b"]]
                mat[i, j] = v
                mat[j, i] = v
            for r in single[model]:
                if r["dataset"] == dataset and r["field"] in f_idx:
                    c = fnum(r["c_full"])
                    if c is not None:
                        mat[f_idx[r["field"]], f_idx[r["field"]]] = c
            fig, ax = plt.subplots(figsize=(max(6.2, 0.42 * len(fields) + 1.6),
                                            max(5.2, 0.40 * len(fields) + 0.8)))
            ax.imshow(mat, aspect="auto", cmap="Blues", vmin=0.30, vmax=0.85)
            ax.set_xticks(np.arange(len(fields)))
            ax.set_xticklabels([_short_field(f, 18) for f in fields],
                               rotation=90, fontsize=6.5)
            ax.set_yticks(np.arange(len(fields)))
            ax.set_yticklabels([_short_field(f, 18) for f in fields],
                               fontsize=6.5)
            if len(fields) <= 12:
                for i in range(len(fields)):
                    for j in range(len(fields)):
                        if np.isfinite(mat[i, j]):
                            ax.text(j, i, f"{mat[i, j]:.2f}", ha="center",
                                    va="center", fontsize=6.0,
                                    color="#fff" if mat[i, j] >= 0.66 else INK)
            ax.set_title(f"{short(dataset)}（{label}）字段×字段组合 C"
                         f"（对角=该模型单字段 C；上/下三角=组合 C，共 "
                         f"{len(sub)} 对）", fontsize=11, color=INK, loc="left")
            ax.tick_params(length=0)
            for spine in ax.spines.values():
                spine.set_visible(False)
            save(fig, md / "逐癌种" / f"04_{model}_{dataset}_组合C方形热图.png", "04",
                 "字段×字段组合 C 方形热图（对角=单字段 C）", model=label,
                 cancer=dataset)
        # 附图:按组合 C 前 10 对逐折热图
        for dataset in DATASET_ORDER:
            sub = sorted([r for r in rows if r["dataset"] == dataset
                          and fnum(r[c_ab_key]) is not None],
                         key=lambda r: -(fnum(r[c_ab_key]) or 0.0))[:10]
            if not sub:
                continue
            matrix = np.full((len(sub), 5), np.nan)
            for i, r in enumerate(sub):
                for f in range(5):
                    v = fnum(r.get(f"fold_{f}_c", ""))
                    if v is not None:
                        matrix[i, f] = v
            fig, ax = plt.subplots(figsize=(7.5, 4.6))
            ax.imshow(matrix, aspect="auto", cmap="Blues", vmin=0.30, vmax=0.85)
            ax.set_xticks(np.arange(5))
            ax.set_xticklabels([f"折{f}" for f in range(5)], fontsize=9)
            ax.set_yticks(np.arange(len(sub)))
            ax.set_yticklabels(
                [f"{_short_field(r['field_a'], 16)} +\n"
                 f"{_short_field(r['field_b'], 16)}" for r in sub],
                fontsize=7)
            for i in range(len(sub)):
                for f in range(5):
                    if np.isfinite(matrix[i, f]):
                        ax.text(f, i, f"{matrix[i, f]:.2f}", ha="center",
                                va="center", fontsize=6.2,
                                color="#fff" if matrix[i, f] >= 0.66 else INK)
            ax.set_title(f"{short(dataset)}（{label}）附图：组合 C 前 10 对逐折",
                         fontsize=11, color=INK, loc="left")
            ax.tick_params(length=0)
            for spine in ax.spines.values():
                spine.set_visible(False)
            save(fig, md / "逐癌种" / f"04_{model}_{dataset}_附图_前10对逐折.png", "04",
                 "组合 C 逐折热图（前 10 对，附图）", model=label, cancer=dataset)
        # 逐癌种最佳组合表(按真实联合 C 降序)
        table_rows = []
        for dataset in DATASET_ORDER:
            sub = sorted([r for r in rows if r["dataset"] == dataset
                          and fnum(r[c_ab_key]) is not None],
                         key=lambda r: -(fnum(r[c_ab_key]) or 0.0))[:5]
            for rank, r in enumerate(sub, start=1):
                if model == "clinic_cox":
                    c_a = r.get("single_a_mean_c", "")
                    c_b = r.get("single_b_mean_c", "")
                    c_ab = r.get("mean_c", "")
                    c_ab_lo = r.get("ci_low", "")
                    c_ab_hi = r.get("ci_high", "")
                else:
                    c_a = r.get("C_A", "")
                    c_b = r.get("C_B", "")
                    c_ab = r.get("C_AB", "")
                    c_ab_lo = r.get("ci_low", "")
                    c_ab_hi = r.get("ci_high", "")
                d_lo = r.get("Delta_max_ci_low", "")
                d_hi = r.get("Delta_max_ci_high", "")
                table_rows.append({
                    "dataset": dataset, "rank": rank,
                    "field_a": r["field_a"], "field_b": r["field_b"],
                    "C_A": c_a, "C_B": c_b, "C_AB": c_ab,
                    "Delta_pair": _pair_delta(r, model) is not None
                    and f"{_pair_delta(r, model):.6f}" or "",
                    "Delta_ci_low": d_lo, "Delta_ci_high": d_hi,
                    "C_AB_ci_low": c_ab_lo, "C_AB_ci_high": c_ab_hi,
                    "s_ab": r.get("s_ab", ""), "s_ba": r.get("s_ba", ""),
                    "support_n": r.get("support_n",
                                       r.get("n_patients", "")),
                    "support_sufficient": r.get("support_sufficient", ""),
                    "rank_A": ranks[model][dataset].get(r["field_a"], ""),
                    "rank_B": ranks[model][dataset].get(r["field_b"], ""),
                    "status": r.get("status", ""),
                })
        _write_table(md / f"04_{model}_逐癌种最佳组合表.csv",
                     ["dataset", "rank", "field_a", "field_b", "C_A", "C_B",
                      "C_AB", "Delta_pair", "Delta_ci_low", "Delta_ci_high",
                      "C_AB_ci_low", "C_AB_ci_high", "s_ab", "s_ba",
                      "support_n", "support_sufficient", "rank_A", "rank_B",
                      "status"],
                     table_rows, "04", "逐癌种组合 C 前 5 对表（按 C_AB 降序）",
                     model=label)


# ================================================================ 05 结构与正负组合收益
def step05() -> None:
    d = OUT / "05_结构与正负组合收益"
    for model, label in MODELS:
        md = d / model
        md.mkdir(parents=True, exist_ok=True)
        rows = _pair_rows(model)
        for dataset in DATASET_ORDER:
            sub = [r for r in rows if r["dataset"] == dataset]
            deltas_here = [v for r in sub
                           if (v := _pair_delta(r, model)) is not None]
            vmax, norm = _delta_norm(deltas_here)
            fig, axes = plt.subplots(1, 2, figsize=(13.5, 6.4))
            for ax, ptype, title in ((axes[0], "VV", "VV 平面（组合收益着色）"),
                                     (axes[1], "RR", "RR 平面（同对组合收益）")):
                lo, hi = _plane_frame(ax, dataset, ptype)
                survey = {(r["field_a"], r["field_b"]): r
                          for r in _survey_rows(dataset, ptype)}
                n_located = n_undef = 0
                for r in sub:
                    key = (r["field_a"], r["field_b"])
                    direct = survey.get(key)
                    sv = direct if direct is not None else survey.get(
                        (key[1], key[0]))
                    delta = _pair_delta(r, model)
                    if sv is None:
                        continue
                    swapped = direct is None
                    x = fnum(sv["s_ba"] if swapped else sv["s_ab"])
                    y = fnum(sv["s_ab"] if swapped else sv["s_ba"])
                    if x is None or y is None:
                        n_undef += 1
                        continue
                    n_located += 1
                    supp_ok = sv["support_sufficient_ab"] == "True" \
                        and sv["support_sufficient_ba"] == "True"
                    if delta is not None:
                        color = CMAP_DELTA(norm(delta))
                        size = 14 + 60 * min(abs(delta) / vmax, 1.0)
                        lo_c = fnum(r.get("Delta_max_ci_low", ""))
                        hi_c = fnum(r.get("Delta_max_ci_high", ""))
                        star = (lo_c is not None and lo_c > 0) or \
                            (hi_c is not None and hi_c < 0)
                        ax.scatter(x, y, s=size, color=color,
                                   marker="*" if star else "o", zorder=3,
                                   facecolors="none" if not supp_ok else color,
                                   edgecolors=color,
                                   linewidths=0.6 if supp_ok else 1.0)
                    else:
                        ax.scatter(x, y, s=14, color=GRAY, zorder=2, alpha=0.8,
                                   facecolors="none" if not supp_ok else GRAY,
                                   linewidths=0.6)
                ax.set_title(f"{title}（{short(dataset)}；可定位 {n_located}，"
                             f"未定义 {n_undef} 不入坐标）", fontsize=10.5,
                             color=INK, loc="left", pad=8)
                clean_axes(ax)
            handles = [Line2D([0], [0], marker="o", linestyle="", color=BLUE,
                              label="Δ_pair>0"),
                       Line2D([0], [0], marker="o", linestyle="", color=RED,
                              label="Δ_pair<0"),
                       Line2D([0], [0], marker="o", linestyle="",
                              markerfacecolor="none", markeredgecolor=INK2,
                              color="none", label="结构支持不足"),
                       Line2D([0], [0], marker="*", linestyle="", color=INK,
                              label="Δ 配对区间不含 0")]
            fig.legend(handles=handles, loc="lower center", ncol=4,
                       bbox_to_anchor=(0.5, 0.005), fontsize=8.5,
                       title=f"点大小∝|Δ_pair|，色阶 ±{vmax:.4f}，负 s 保留",
                       title_fontsize=8.5)
            save(fig, md / "逐癌种" / f"05_{model}_{dataset}_VV_RR平面.png", "05",
                 "全部正负组合收益在双向结构平面", model=label, cancer=dataset)
        # 模板2:正负增益幅度 + 逐癌种比例(全部对/可定位/未定义分开计)
        fig, (ax_hist, ax_bar) = plt.subplots(1, 2, figsize=(13.5, 6.2),
                                              gridspec_kw={"width_ratios":
                                                           [1.15, 1.0]})
        all_deltas = [v for r in rows if (v := _pair_delta(r, model)) is not None]
        pos = [v for v in all_deltas if v > 0]
        neg = [v for v in all_deltas if v < 0]
        if all_deltas:
            vmax = max(abs(min(all_deltas)), abs(max(all_deltas)))
            bins = np.linspace(-vmax, vmax, 41)
            ax_hist.hist(pos, bins=bins, color=BLUE, alpha=0.85,
                         label=f"Δ_pair>0（n={len(pos)}）")
            ax_hist.hist(neg, bins=bins, color=RED, alpha=0.85,
                         label=f"Δ_pair<0（n={len(neg)}）")
            ax_hist.axvline(0, color=INK2, linewidth=0.9)
        ax_hist.set_xlabel("Δ_pair=C(A+B)−max(C(A),C(B))")
        ax_hist.set_ylabel("对数")
        ax_hist.set_yscale("log")
        ax_hist.set_title(f"全部对增益幅度（n={len(all_deltas)}）",
                          fontsize=11.5, color=INK, loc="left")
        ax_hist.legend(fontsize=8.5, loc="upper right")
        clean_axes(ax_hist)
        per_cancer = {}
        for r in rows:
            v = _pair_delta(r, model)
            if v is None:
                continue
            per_cancer.setdefault(r["dataset"], [0, 0, 0])
            per_cancer[r["dataset"]][0 if v > 0 else (1 if v < 0 else 2)] += 1
        datasets = [x for x in DATASET_ORDER if x in per_cancer]
        yy = np.arange(len(datasets))
        shares = [per_cancer[x][0] / sum(per_cancer[x]) for x in datasets]
        ax_bar.barh(yy, shares, height=0.62,
                    color=[CANCER_COLORS[x] for x in datasets],
                    edgecolor=SURFACE, linewidth=1.2)
        for yi, x in enumerate(datasets):
            n_pos, n_neg, n_zero = per_cancer[x]
            ax_bar.text(shares[yi] + 0.015, yi,
                        f"{n_pos}/{n_pos + n_neg + n_zero}", va="center",
                        fontsize=8, color=INK2)
        ax_bar.set_yticks(yy)
        ax_bar.set_yticklabels([short(x) for x in datasets], fontsize=9)
        ax_bar.invert_yaxis()
        ax_bar.set_xlim(0, 1.15)
        ax_bar.set_xlabel("正增益对占比（分子/分母=正增益对/该癌种对总数）")
        ax_bar.set_title("逐癌种正增益占比（颜色=癌种）", fontsize=11.5,
                         color=INK, loc="left")
        clean_axes(ax_bar, "x")
        fig.suptitle(f"05 结构与正负组合收益（{label}）", fontsize=13.5,
                     fontweight="bold", color=INK, y=1.0)
        save(fig, md / f"05_{model}_增益分布_逐癌种比例.png", "05",
             "正负增益幅度分布与逐癌种正增益占比（颜色=癌种）", model=label)


def step05_overlays() -> None:
    d = OUT / "05_结构与正负组合收益"
    for model, label in MODELS:
        md = d / model
        rows = _pair_rows(model)
        for ptype in ("VV", "RR"):
            fig, axes = plt.subplots(1, 2, figsize=(15.5, 7.4))
            for ax, sign, title in ((axes[0], "pos", "Δ_pair>0 的组合"),
                                    (axes[1], "neg", "Δ_pair<0 的组合")):
                lo = min(_s_limits(x, ptype)[0] for x in DATASET_ORDER)
                hi = max(_s_limits(x, ptype)[1] for x in DATASET_ORDER)
                ax.set_xlim(lo, hi)
                ax.set_ylim(lo, hi)
                ax.set_aspect("equal")
                ax.axvspan(0.9, hi, color=BAND, alpha=0.8, linewidth=0, zorder=0)
                ax.axhspan(0.9, hi, color=BAND, alpha=0.8, linewidth=0, zorder=0)
                ax.axvspan(0.9, hi, ymin=(0.9 - lo) / (hi - lo), ymax=1.0,
                           color=BAND_CORNER, alpha=0.8, linewidth=0, zorder=0)
                ax.plot([lo, hi], [lo, hi], color=INK2, linestyle=(0, (5, 5)),
                        linewidth=0.8, zorder=1)
                ax.axvline(0.9, color=INK2, linestyle=(0, (3, 4)), linewidth=0.8)
                ax.axhline(0.9, color=INK2, linestyle=(0, (3, 4)), linewidth=0.8)
                n_plotted = 0
                survey_cache = {x: {(r["field_a"], r["field_b"]): r
                                    for r in _survey_rows(x, ptype)}
                                for x in DATASET_ORDER}
                for r in rows:
                    delta = _pair_delta(r, model)
                    if delta is None:
                        continue
                    if sign == "pos" and delta <= 0:
                        continue
                    if sign == "neg" and delta >= 0:
                        continue
                    key = (r["field_a"], r["field_b"])
                    cache = survey_cache[r["dataset"]]
                    direct = cache.get(key)
                    sv = direct if direct is not None else cache.get(
                        (key[1], key[0]))
                    if sv is None:
                        continue
                    swapped = direct is None
                    x = fnum(sv["s_ba"] if swapped else sv["s_ab"])
                    y = fnum(sv["s_ab"] if swapped else sv["s_ba"])
                    if x is None or y is None:
                        continue
                    n_plotted += 1
                    lo_c = fnum(r.get("Delta_max_ci_low", ""))
                    hi_c = fnum(r.get("Delta_max_ci_high", ""))
                    star = (lo_c is not None and lo_c > 0) or \
                        (hi_c is not None and hi_c < 0)
                    supp_ok = sv["support_sufficient_ab"] == "True" \
                        and sv["support_sufficient_ba"] == "True"
                    ax.scatter(x, y, s=14, marker="*" if star else "o",
                               color=CANCER_COLORS[r["dataset"]],
                               zorder=3, alpha=0.85,
                               facecolors="none" if not supp_ok else
                               CANCER_COLORS[r["dataset"]],
                               edgecolors=CANCER_COLORS[r["dataset"]],
                               linewidths=0.7 if supp_ok else 1.1)
                ax.set_xlabel("s(A→B)")
                ax.set_ylabel("s(B→A)")
                ax.set_title(f"{title}（{ptype}；已定位 {n_plotted}）",
                             fontsize=11, color=INK, loc="left", pad=8)
                clean_axes(ax)
            _cancer_legend(fig, DATASET_ORDER)
            fig.suptitle(f"05 结构与正负组合收益（{label}，{ptype}）："
                         f"12 癌种叠加，正/负并列，颜色=癌种", fontsize=13,
                         fontweight="bold", color=INK, y=1.0)
            save(fig, md / "补充材料" / f"05_{model}_总览_{ptype}_正负并列_癌种着色.png",
                 "05", "12 癌种叠加正负组合并列（颜色=癌种）", model=label)


# ================================================================ 06 R5 重合组
def step06() -> None:
    d = OUT / "06_R5重合组"
    groups = read_csv(VV_GROUPS)
    effects = [e for e in read_csv(GROUP_EFF) if e["status"] == "complete"]
    pair_rows = read_csv(COX_PAIRS)
    # 12 癌种平面分面 + L 区 + 组边
    fig, axes = plt.subplots(3, 4, figsize=(19, 13))
    for ax, dataset in zip(axes.ravel(), DATASET_ORDER):
        lo, hi = _plane_frame(ax, dataset, "VV")
        rows = _survey_rows(dataset, "VV")
        for r in rows:
            x, y = fnum(r["s_ab"]), fnum(r["s_ba"])
            if x is None or y is None:
                continue
            ax.scatter(x, y, s=10, color=GRAY, zorder=2, alpha=0.75)
        ds_groups = [g for g in groups if g["dataset"] == dataset]
        for g in ds_groups:
            try:
                fields = json.loads(g["fields"])
            except Exception:
                continue
            for i in range(len(fields)):
                for j in range(i + 1, len(fields)):
                    hits = [r for r in rows
                            if {r["field_a"], r["field_b"]}
                            == {fields[i], fields[j]}]
                    if not hits:
                        continue
                    x, y = fnum(hits[0]["s_ab"]), fnum(hits[0]["s_ba"])
                    if x is None or y is None:
                        continue
                    ax.scatter(x, y, s=70, facecolors="none",
                               edgecolors=BLUE, linewidths=1.5, zorder=4)
        if ds_groups:
            ax.text(0.98, 0.03, f"{len(ds_groups)} 组", transform=ax.transAxes,
                    fontsize=9, color=INK, ha="right")
        ax.set_title(short(dataset), fontsize=10.5, color=INK)
        clean_axes(ax)
    fig.suptitle("06 R5：12 癌种 VV 平面高重合区（蓝圈=14 组候选边位置；"
                 "0.9 边带/角区为候选参照）", fontsize=14, fontweight="bold",
                 color=INK, y=1.0)
    save(fig, d / "06_平面_L区_12癌种分面.png", "06",
         "12 癌种高重合区与候选组边位置")
    # 12 癌种叠加着色版
    fig, ax = plt.subplots(figsize=(9.2, 7.9))
    lo = min(_s_limits(x, "VV")[0] for x in DATASET_ORDER)
    hi = max(_s_limits(x, "VV")[1] for x in DATASET_ORDER)
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_aspect("equal")
    ax.axvspan(0.9, hi, color=BAND, alpha=0.8, linewidth=0, zorder=0)
    ax.axhspan(0.9, hi, color=BAND, alpha=0.8, linewidth=0, zorder=0)
    ax.axvspan(0.9, hi, ymin=(0.9 - lo) / (hi - lo), ymax=1.0,
               color=BAND_CORNER, alpha=0.8, linewidth=0, zorder=0)
    ax.plot([lo, hi], [lo, hi], color=INK2, linestyle=(0, (5, 5)),
            linewidth=0.8, zorder=1)
    ax.axvline(0.9, color=INK2, linestyle=(0, (3, 4)), linewidth=0.8)
    ax.axhline(0.9, color=INK2, linestyle=(0, (3, 4)), linewidth=0.8)
    ax.text((0.9 + hi) / 2, (0.9 + hi) / 2, "角区：\n双向强依赖候选",
            fontsize=8, color=INK2, ha="center", va="center")
    for dataset in DATASET_ORDER:
        for r in _survey_rows(dataset, "VV"):
            x, y = fnum(r["s_ab"]), fnum(r["s_ba"])
            if x is None or y is None:
                continue
            ax.scatter(x, y, s=8, color=CANCER_COLORS[dataset], zorder=2,
                       alpha=0.7, linewidths=0)
    for g in groups:
        fields = json.loads(g["fields"])
        for i in range(len(fields)):
            for j in range(i + 1, len(fields)):
                hits = [r for r in _survey_rows(g["dataset"], "VV")
                        if {r["field_a"], r["field_b"]}
                        == {fields[i], fields[j]}]
                if not hits:
                    continue
                x, y = fnum(hits[0]["s_ab"]), fnum(hits[0]["s_ba"])
                if x is None or y is None:
                    continue
                ax.scatter(x, y, s=70, facecolors="none", edgecolors=INK,
                           linewidths=1.6, zorder=4)
    ax.set_xlabel("s(A→B)")
    ax.set_ylabel("s(B→A)")
    ax.set_title("06 R5：12 癌种叠加高重合区（黑圈=14 组候选边；颜色=癌种）",
                 fontsize=11.5, color=INK, loc="left", pad=8)
    clean_axes(ax)
    _cancer_legend(fig, DATASET_ORDER)
    save(fig, d / "06_平面_L区_12癌种叠加_癌种着色.png", "06",
         "12 癌种叠加高重合区（颜色=癌种）")
    # 全 14 组 Δ_group 区间
    fig, ax = plt.subplots(figsize=(10.5, 6.2))
    all_eff = sorted(effects, key=lambda e: fnum(e["Delta_S"]) or 0.0)
    y = np.arange(len(all_eff))
    for yi, e in enumerate(all_eff):
        dv = fnum(e["Delta_S"]) or 0.0
        lo_e, hi_e = fnum(e["Delta_S_ci_low"]), fnum(e["Delta_S_ci_high"])
        color = BLUE if dv > 0 else (RED if dv < 0 else GRAY)
        ax.errorbar(dv, yi, xerr=[[dv - lo_e] if lo_e is not None else 0,
                                  [hi_e - dv] if hi_e is not None else 0],
                    fmt="o", color=color, mfc=color, markersize=6,
                    ecolor=INK2, elinewidth=0.9, capsize=2.5, capthick=0.9)
    ax.axvline(0, color=INK2, linewidth=0.9)
    ax.axvspan(-0.005, 0.005, color=LIGHT, alpha=0.7, linewidth=0)
    ax.set_yticks(y)
    ax.set_yticklabels(
        [f"{short(e['dataset'])} {e['group_id'].split('_')[-1]}"
         f"（n={e['group_size']}，{e['relationship']}）" for e in all_eff],
        fontsize=8.5)
    ax.set_xlabel("Δ_group=C(S)−max 成员单字段 C（0 与 ±0.005 参照）")
    ax.set_title("06 R5：全 14 组 Δ_group 区间（蓝正/红负）", fontsize=12.5,
                 fontweight="bold", color=INK, loc="left")
    clean_axes(ax, "x")
    save(fig, d / "06_全14组_Δgroup区间.png", "06", "全 14 组组级增益区间")
    # GBM 三字段组示例:成员边与组号对应
    fig, ax = plt.subplots(figsize=(7.6, 6.8))
    lo, hi = _plane_frame(ax, "TCGA-GBM", "VV")
    rows = _survey_rows("TCGA-GBM", "VV")
    for r in rows:
        x, y = fnum(r["s_ab"]), fnum(r["s_ba"])
        if x is None or y is None:
            continue
        ax.scatter(x, y, s=12, color=GRAY, zorder=2, alpha=0.75)
    gbm = [g for g in groups if g["dataset"] == "TCGA-GBM"]
    metrics = {(r["dataset"], r["field_a"], r["field_b"]): r
               for r in read_csv(COX_PAIR_METRICS)}
    label_offsets = [-0.05, 0.05, -0.10]
    for g in gbm:
        fields = json.loads(g["fields"])
        for idx, (a, b) in enumerate((fields[i], fields[j])
                                     for i in range(len(fields))
                                     for j in range(i + 1, len(fields))):
            hits = [r for r in rows if {r["field_a"], r["field_b"]} == {a, b}]
            if not hits:
                continue
            x, y = fnum(hits[0]["s_ab"]), fnum(hits[0]["s_ba"])
            if x is None or y is None:
                continue
            m = metrics.get(("TCGA-GBM", a, b)) or metrics.get(("TCGA-GBM", b, a))
            delta = fnum((m or {}).get("delta_vs_best_single", "")) or 0.0
            color = BLUE if delta > 0 else (RED if delta < 0 else LIGHT)
            ax.scatter(x, y, s=80, facecolors="none", edgecolors=color,
                       linewidths=1.8, zorder=5)
            ax.text(x, y + label_offsets[idx] * (hi - lo),
                    g["group_id"].split("_")[-1], fontsize=8.5, color=INK,
                    ha="center", zorder=6)
    ax.set_title("06 R5 三字段组示例：GBM 年龄组三边与组号对应"
                 "（圈色=该边 Δ_pair）", fontsize=11.5, color=INK, loc="left")
    clean_axes(ax)
    save(fig, d / "06_GBM_三字段组_成员边对应.png", "06",
         "三字段组成员边与组号对应示例", cancer="TCGA-GBM")
    _write_table(d / "06_组效应表.csv", list(effects[0].keys()), effects,
                 "06", "全 14 组组效应与区间（成员明细见 r5_group_effects 源）")


# ================================================================ 07 管理字段扩展
def step07() -> None:
    d = OUT / "07_管理字段扩展"
    lines = [
        "# 07 管理字段扩展（M 单变量 + KM + TSS 合并专题，既有展示直接链接）\n",
        "统一专题目录：results_display/RSTATE_20261203/实验二_字段信息结构与预后作用/管理字段/\n",
        "- 管理字段_主表.csv：70 单元（C/95% CI、支持、5 折、TSS/KM 指针、协议列）；TSS 11 为子集不双计\n",
        "- KM_索引.csv：30 项计划，28 项已出图（指针全核对），2 项 LIHC 待分组\n",
        "- TSS_中心整理.csv：11 单元、296 中心、118 个 n<5；中心内 533 组 C=0.5 / 491 组不可估计为核查项\n",
        "- 图：Main_M_森林图.png / Appx_M_逐折热图.png / TSS_中心规模与核查.png\n",
        "协议版本：field-pool-inventory-2026-12-02-rstate；M solo mlp+CONCH prompt_rv、固定第 12 轮、5 折；分箱按用户裁定沿用。\n",
    ]
    (d / "07_入口.md").write_text("".join(lines), encoding="utf-8")
    INDEX.append(["07", "管理字段扩展（M/KM/TSS 合并专题）",
                  str((d / "07_入口.md").relative_to(ROOT)), "MLP", "—",
                  "complete（KM 2 项待分组）"])
    print(f"wrote {d / '07_入口.md'}")


def main() -> None:
    setup_style()
    for sub in ("01_字段双向结构", "02_单字段C", "03_R3R4单字段分析",
                "04_字段组合", "05_结构与正负组合收益", "06_R5重合组",
                "07_管理字段扩展", "09_多模态结构"):
        (OUT / sub).mkdir(parents=True, exist_ok=True)
    log(f"# 字段研究全套展示 2026-12-05\n"
        f"输入：survey 44936 对、r3r4 三模型 511 单元（Cox 908 任务/"
        f"MLP+SNN 1816 任务）、cox_pairs_all 581、mlp_snn pairs_all 721、"
        f"r5 groups 14/effects 14、M/KM/TSS 既有专题")
    step01()
    step01_overlay()
    step02()
    step02_labels()
    step03()
    step04()
    step05()
    step05_overlays()
    step06()
    step07()
    # 09 由 results_display/scripts/09_多模态结构_20261207.py 生成；本入口只
    # 保留其目录并把它的索引行并入根索引，重跑全套展示时不丢失该入口。
    sub09_index = OUT / "09_多模态结构" / "结果索引.csv"
    if sub09_index.exists():
        with sub09_index.open(encoding="utf-8-sig", newline="") as fh:
            extra = [row for row in csv.DictReader(fh)]
        for row in extra:
            INDEX.append([row.get("step", "09"), row.get("question", ""),
                          row.get("path", ""), "—", row.get("cancer", "—"),
                          row.get("status", "complete")])
    with (OUT / "结果索引.csv").open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["步骤", "问题", "图表路径", "模型", "癌种", "状态"])
        w.writerows(INDEX)
    (OUT / "README.md").write_text(
        "# 字段研究 完整结果 20261205\n"
        "按研究步骤 01–07 组织的全部已有实验图表与表；09 多模态结构由"
        "`results_display/scripts/09_多模态结构_20261207.py` 单独生成并并入本索引；"
        "生成命令：`python results_display/scripts/字段研究_完整结果_20261205.py`；"
        "总入口见 `结果索引.csv`。\n", encoding="utf-8")
    log(f"完成：共 {len(INDEX)} 项（图+表+入口），索引已写")


if __name__ == "__main__":
    main()
