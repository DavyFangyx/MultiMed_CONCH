#!/usr/bin/env python3
"""实验二:有向图合并对照的 Main 图与汇总表(只读 exp2_graph 产物)。"""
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

ROOT = Path(__file__).resolve().parents[1]
PILOT = ROOT / "results" / "encoding_rare_category_pilot_20261207"
EXP2 = PILOT / "exp2_graph"
MAIN = PILOT / "Main_graph_merge_compare.png"
DATASETS = ["TCGA-BLCA", "TCGA-GBM", "TCGA-HNSC", "TCGA-KIRC", "TCGA-LAML",
            "TCGA-LUAD", "TCGA-LUSC", "TCGA-OV", "TCGA-PAAD", "TCGA-SKCM",
            "TCGA-STAD", "TCGA_LIHC"]
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK2 = "#52514e"
GRID = "#d9d8d4"
BLUE = "#2a78d6"
RED = "#e34948"
GRAY = "#b8b7b2"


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


def fnum(v):
    try:
        return float(v)
    except (ValueError, TypeError):
        return None


def main() -> None:
    setup_style()
    rows = list(csv.DictReader(
        open(EXP2 / "Main_边s合并对照.csv", encoding="utf-8-sig")))
    fig, axes = plt.subplots(3, 4, figsize=(19, 13))
    summary = []
    for ax, ds in zip(axes.ravel(), DATASETS):
        sub = [r for r in rows if r["dataset"] == ds]
        xs, ys, colors, markers = [], [], [], []
        n_cross09 = n_cross095 = n_cross_both = 0
        n_cross09_suff = n_cross095_suff = 0
        n_sufficient = 0
        n_status_change = n_suff_change = 0
        for r in sub:
            for a, b in (("ab", "ba"), ("ba", "ab")):
                s5 = fnum(r[f"rare5_s_{a}"])
                s1 = fnum(r[f"rare1_s_{a}"])
                st5 = r[f"rare5_status_{a}"]
                st1 = r[f"rare1_status_{a}"]
                suff5 = str(r[f"rare5_suff_{a}"]).strip().lower() == "true"
                suff1 = str(r[f"rare1_suff_{a}"]).strip().lower() == "true"
                both_suff = suff5 and suff1
                if st5 != st1:
                    n_status_change += 1
                if suff5 != suff1:
                    n_suff_change += 1
                if s5 is None or s1 is None:
                    continue
                xs.append(s5)
                ys.append(s1)
                if both_suff:
                    n_sufficient += 1
                c09 = (s5 >= 0.9) != (s1 >= 0.9)
                c95 = (s5 >= 0.95) != (s1 >= 0.95)
                if c09:
                    n_cross09 += 1
                    if both_suff:
                        n_cross09_suff += 1
                if c95:
                    n_cross095 += 1
                    if both_suff:
                        n_cross095_suff += 1
                if c09 and c95:
                    n_cross_both += 1
                if c09:
                    colors.append(BLUE)
                elif c95:
                    colors.append(RED)
                else:
                    colors.append(GRAY)
                # 实心=两臂支持充分,空心=至少一臂支持不足(图例语义)
                markers.append(both_suff)
        if xs:
            lo = min(min(xs), min(ys)) - 0.05
            hi = max(max(xs), max(ys)) + 0.05
            solid = [i for i, m in enumerate(markers) if m]
            hollow = [i for i, m in enumerate(markers) if not m]
            if solid:
                ax.scatter([xs[i] for i in solid], [ys[i] for i in solid],
                           s=8, c=[colors[i] for i in solid], linewidths=0,
                           alpha=0.6)
            if hollow:
                ax.scatter([xs[i] for i in hollow], [ys[i] for i in hollow],
                           s=9, facecolors="none",
                           edgecolors=[colors[i] for i in hollow],
                           linewidths=0.6, alpha=0.55)
            ax.plot([lo, hi], [lo, hi], color=INK2, linestyle=(0, (5, 5)),
                    linewidth=0.8)
            ax.set_xlim(lo, hi)
            ax.set_ylim(lo, hi)
        ax.axvline(0.9, color=INK2, linestyle=(0, (3, 4)), linewidth=0.6)
        ax.axhline(0.9, color=INK2, linestyle=(0, (3, 4)), linewidth=0.6)
        ax.axvline(0.95, color=INK2, linestyle=(0, (1, 3)), linewidth=0.5)
        ax.axhline(0.95, color=INK2, linestyle=(0, (1, 3)), linewidth=0.5)
        ax.set_xlabel("s(rare5 合并)")
        ax.set_ylabel("s(rare1 保留)")
        # 标题两行精简,避免分面相互遮挡;例子移入配套主表
        short = ds.replace("TCGA-", "").replace("TCGA_", "")
        ax.set_title(f"{short}\n0.9跨越 {n_cross09} · 0.95跨越 {n_cross095}",
                     fontsize=9, color=INK)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.tick_params(length=0)
        examples = [json.loads(r["merged_examples"]) for r in sub
                    if r["merged_examples"]][:1]
        ex_txt = ""
        if examples:
            first = next(iter(examples[0]))
            ex_txt = f"{first[:24]}→OTHER"
        summary.append({
            "dataset": ds,
            "n_directed_points": len(xs),
            "n_directed_sufficient_both": n_sufficient,
            "n_cross_0p9_total": n_cross09,
            "n_cross_0p95_total": n_cross095,
            "n_cross_both": n_cross_both,
            "n_cross_0p95_only": n_cross095 - n_cross_both,
            "n_cross_0p9_sufficient": n_cross09_suff,
            "n_cross_0p95_sufficient": n_cross095_suff,
            "n_status_change": n_status_change,
            "n_support_sufficient_change": n_suff_change,
            "merged_example": ex_txt,
        })
    # 仅间距/文字位置调整:消除行间 x 轴与标题、底部图例与脚注的重叠
    fig.subplots_adjust(left=0.06, right=0.985, top=0.85, bottom=0.14,
                        hspace=0.55, wspace=0.35)
    # 图例与脚注:跨越阈值≠可靠标签改变;支持分层计数见主表
    handles = [
        plt.Line2D([], [], marker="o", linestyle="", markersize=6,
                   color=BLUE, label="0.9 跨越"),
        plt.Line2D([], [], marker="o", linestyle="", markersize=6,
                   color=RED, label="仅 0.95 跨越"),
        plt.Line2D([], [], marker="o", linestyle="", markersize=6,
                   color=GRAY, label="未跨越"),
        plt.Line2D([], [], marker="o", linestyle="", markersize=6,
                   markerfacecolor="none", markeredgecolor=GRAY,
                   label="≥1 臂支持不足"),
    ]
    fig.legend(handles=handles, loc="lower center",
               bbox_to_anchor=(0.5, 0.055), ncol=4, fontsize=9,
               frameon=False)
    fig.suptitle("实验二 有向图合并对照:rare5 vs rare1 双向 s\n"
                 "(每点=一条有向边,同训练折同支持;蓝=0.9 跨越,红=仅 0.95 "
                 "跨越,灰=未跨越;实心=两臂支持充分,空心=至少一臂支持不足;"
                 "虚线=0.9,点线=0.95)", fontsize=13,
                 fontweight="bold", color=INK, y=0.985)
    fig.text(0.5, 0.012,
             "注:图中跨越仅描述数值变化,不构成可靠结构标签改变;"
             "两臂均支持充分(n≥20 且 min_state≥5)方向的分层计数见主表 "
             "Main_图合并对照_逐癌种汇总.csv",
             ha="center", fontsize=9, color=INK2)
    fig.savefig(MAIN, dpi=180)
    plt.close(fig)
    print(f"wrote {MAIN.relative_to(ROOT)}")
    with (PILOT / "Main_图合并对照_逐癌种汇总.csv").open(
            "w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(summary[0].keys()))
        w.writeheader()
        w.writerows(summary)
    for s in summary:
        print(s["dataset"], "points", s["n_directed_points"],
              "suff", s["n_directed_sufficient_both"],
              "cross09", s["n_cross_0p9_total"],
              "cross095", s["n_cross_0p95_total"],
              "both", s["n_cross_both"],
              "cross09_suff", s["n_cross_0p9_sufficient"],
              "cross095_suff", s["n_cross_0p95_sufficient"],
              "status", s["n_status_change"],
              "suff_change", s["n_support_sufficient_change"])


if __name__ == "__main__":
    main()
