#!/usr/bin/env python3
"""主线展示样图（2026-12-05 用户裁定，第二轮修正版）：字段关系贯穿分析。

只读结果源，输出到 results_display/RSTATE_20261203/主线_字段关系贯穿_20261205/。
颜色基准：单字段 Δ=C−0.5；组合 Δ_pair=C(A+B)−max(C(A),C(B))；
组 Δ_group=C(S)−max 成员单字段 C。蓝=正、红=负；蓝≠已确认显著。
不重训、不改分数、不覆盖原始 results。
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
OUT = ROOT / "results_display" / "RSTATE_20261203" / "主线_字段关系贯穿_20261205"
SURVEY = ROOT / "results" / "r5_relation_survey_20261203" / "bidirectional_pairs.csv"
COX_R3R4 = ROOT / "results" / "cox_converged_recompute_20261203" / "r3r4_summary" \
    / "cox_r3r4_summary_all.csv"
R3R4_STATS = ROOT / "results" / "r3r4_20261203" / "stats" / "field_stats.csv"
COX_PAIR = ROOT / "results" / "cox_pair_structure_analysis_20261204" \
    / "pair_structure_metrics.csv"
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
CMAP_DELTA = LinearSegmentedColormap.from_list(
    "delta_blue_red", ["#c8372f", "#efb0aa", LIGHT, "#a9cdf0", BLUE])
DATASET_ORDER = ["TCGA-BLCA", "TCGA-GBM", "TCGA-HNSC", "TCGA-KIRC", "TCGA-LAML",
                 "TCGA-LUAD", "TCGA-LUSC", "TCGA-OV", "TCGA-PAAD", "TCGA-SKCM",
                 "TCGA-STAD", "TCGA_LIHC"]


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


def save(fig, path: Path) -> None:
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {path.relative_to(ROOT)}")


def log(msg: str) -> None:
    with (OUT / "日志.md").open("a", encoding="utf-8") as fh:
        fh.write(msg + "\n")
    print("LOG:", msg)


def clean_axes(ax, axis: str = "both") -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.grid(True, axis=axis, alpha=0.65, linewidth=0.8, color=GRID)
    ax.tick_params(length=0)


def short(dataset: str) -> str:
    return dataset.replace("TCGA-", "").replace("TCGA_", "")


def _s_limits(dataset: str) -> tuple[float, float]:
    vv = [r for r in read_csv(SURVEY)
          if r["dataset"] == dataset and r["pair_type"] == "VV"]
    vals = [v for r in vv for k in ("s_ab", "s_ba")
            if (v := fnum(r[k])) is not None]
    lo, hi = min(vals), max(vals)
    pad = (hi - lo) * 0.04 or 0.01
    return lo - pad, hi + pad


def _scatter_signed(ax, xs, ys, values, vmax, edge_hollow_mask=None):
    cmap, norm = CMAP_DELTA, TwoSlopeNorm(vmin=-vmax, vcenter=0.0, vmax=vmax)
    sc = ax.scatter(xs, ys, s=28, c=values, cmap=cmap, norm=norm,
                    edgecolors=SURFACE, linewidths=0.6, zorder=3)
    if edge_hollow_mask is not None and any(edge_hollow_mask):
        mask = np.asarray(edge_hollow_mask, dtype=bool)
        ax.scatter(np.asarray(xs)[mask], np.asarray(ys)[mask], s=44,
                   facecolors="none", edgecolors=INK2, linewidths=1.1, zorder=4)
    return sc, cmap, norm


def _delta_colorbar(fig, ax, cmap, norm, label: str) -> None:
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    cbar = fig.colorbar(sm, ax=ax, fraction=0.04, pad=0.02)
    cbar.set_label(label, fontsize=9, color=INK2)
    cbar.ax.tick_params(length=0, labelsize=8, colors=INK2)
    cbar.outline.set_visible(False)


def _step_ecdf(ax, values, color, label):
    v = sorted(values)
    if not v:
        return
    n = len(v)
    xs, ys = [v[0]], [0.0]
    for i, x in enumerate(v, start=1):
        xs += [x, x]
        ys += [(i - 1) / n, i / n]
    ax.plot(xs, ys, color=color, linewidth=1.6, label=label)


def _short_field(path: str, n: int = 26) -> str:
    tail = path.rsplit(".", 1)[-1]
    return tail if len(tail) <= n else tail[:n - 2] + "…"


def _ci_text(ci_raw: str) -> str:
    try:
        lo, hi = json.loads(ci_raw)
        return f"{lo:.3f}–{hi:.3f}"
    except Exception:
        return "CI 无"


# ---------------------------------------------------------------- 图1 双向结构平面
def fig1(dataset: str) -> None:
    rows = [r for r in read_csv(SURVEY) if r["dataset"] == dataset]
    vv = [r for r in rows if r["pair_type"] == "VV"]
    rr = [r for r in rows if r["pair_type"] == "RR"]
    lo, hi = _s_limits(dataset)
    fig, axes = plt.subplots(1, 2, figsize=(16.5, 7.4))
    for ax, pairs, title in ((axes[0], vv, "VV 内容关系（主）"),
                             (axes[1], rr, "RR 记录关系（并列补充）")):
        for r in pairs:
            x, y = fnum(r["s_ab"]), fnum(r["s_ba"])
            if x is None or y is None:
                continue
            supp_ok = r["support_sufficient_ab"] == "True" \
                and r["support_sufficient_ba"] == "True"
            if r["strict_eq"] == "True":
                ax.scatter(x, y, s=40, color=INK, marker="s", zorder=4,
                           facecolors="none" if not supp_ok else INK,
                           linewidths=1.1)
            elif r["strong_both"] == "True":
                ax.scatter(x, y, s=34, color=INK, marker="D", zorder=3,
                           facecolors="none" if not supp_ok else INK,
                           linewidths=1.0)
            elif r["near_strong"] == "True":
                ax.scatter(x, y, s=30, color=INK, marker="d", zorder=3,
                           facecolors="none", linewidths=1.0)
            elif r["one_sided_strong"] == "True":
                ax.scatter(x, y, s=28, color=INK, marker="^", zorder=3,
                           facecolors="none" if not supp_ok else INK,
                           linewidths=1.0)
            else:
                ax.scatter(x, y, s=16, color=GRAY, marker="o", zorder=2,
                           facecolors="none" if not supp_ok else GRAY,
                           linewidths=0.8, alpha=0.8)
        ax.axhline(0.9, color=INK2, linestyle=(0, (4, 4)), linewidth=0.9)
        ax.axvline(0.9, color=INK2, linestyle=(0, (4, 4)), linewidth=0.9)
        n_est = sum(1 for r in pairs
                    if fnum(r["s_ab"]) is not None and fnum(r["s_ba"]) is not None)
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_xlabel("s(A→B)")
        ax.set_ylabel("s(B→A)")
        ax.set_title(f"{title}（{short(dataset)}；可估 {n_est}）",
                     fontsize=11, color=INK)
        clean_axes(ax)
    handles = [
        Line2D([0], [0], marker="s", linestyle="", color=INK, label="严格等价"),
        Line2D([0], [0], marker="D", linestyle="", color=INK, label="强双向"),
        Line2D([0], [0], marker="d", linestyle="", color=INK,
               markerfacecolor="none", label="近强双向"),
        Line2D([0], [0], marker="^", linestyle="", color=INK, label="单向强依赖"),
        Line2D([0], [0], marker="o", linestyle="", color=GRAY, label="其余"),
        Line2D([0], [0], marker="o", linestyle="", markerfacecolor="none",
               color=INK, label="支持不足（空心）"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=6,
               bbox_to_anchor=(0.5, 0.005), fontsize=8.5)
    fig.suptitle(f"图1 双向结构平面：字段间有向包含度（{short(dataset)}；"
                 f"x=s(A→B)，y=s(B→A)）", fontsize=13, fontweight="bold",
                 color=INK, y=1.0)
    fig.text(0.5, 0.002,
             "纯结构图不用生存结果；0.9 虚线=候选参照，非严格等价判据；"
             "负 s 原样保留；未定义对数不落 0 坐标（见日志与源表）",
             ha="center", fontsize=8.5, color=INK2)
    save(fig, OUT / "图1_双向结构平面" / f"{dataset}_双向s平面_VV_RR.png")


# ---------------------------------------------------------------- 图2 R3 覆盖×C
def _fig2_panels(rows: list[dict[str, str]], title_prefix: str,
                 path: Path) -> None:
    left = [(r, fnum(r["coverage"]), fnum(r["c_full"]))
            for r in rows if fnum(r["c_full"]) is not None]
    right = [(r, fnum(r["coverage"]), fnum(r["c_r_only"]))
             for r in rows if fnum(r["c_r_only"]) is not None]
    n_r_only_undef = sum(1 for r in rows if fnum(r["c_r_only"]) is None
                         and fnum(r["c_full"]) is not None)
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 6.6))
    for ax, pts, title in ((axes[0], left, "完整字段 C"),
                           (axes[1], right, "三态 R-only C")):
        if not pts:
            ax.text(0.5, 0.5, "无可估点", ha="center", transform=ax.transAxes)
        vmax = max([abs(c - 0.5) for _, _, c in pts], default=0.001)
        sc, cmap, norm = _scatter_signed(
            ax, [c for _, c, _ in pts], [c for _, _, c in pts],
            [c - 0.5 for _, _, c in pts], vmax)
        ax.axhline(0.5, color=INK2, linestyle=(0, (4, 4)), linewidth=1.0)
        ax.axvline(0.30, color=GRAY, linestyle=(0, (2, 3)), linewidth=1.0)
        ax.text(0.305, ax.get_ylim()[1] * 0.995, "30%（历史 R3 参照）",
                fontsize=8, color=INK2, va="top")
        ax.set_xlabel("实值覆盖率")
        ax.set_ylabel("C-index")
        ax.set_title(f"{title}（n={len(pts)}）", fontsize=11, color=INK)
        clean_axes(ax)
    _delta_colorbar(fig, axes, cmap, norm,
                    f"{title_prefix} 各面板自己的 C−0.5（色阶 ±{vmax:.3f}，"
                    f"端点饱和）")
    n_annot = 0
    for r, cov, c in sorted(left, key=lambda t: t[1]):
        if cov is not None and cov < 0.35 and n_annot < 2:
            axes[0].annotate(
                f"{_short_field(r['field'], 22)}\nC={c:.3f} "
                f"[{_ci_text(r['c_full_ci'])}]",
                xy=(cov, c), xytext=(cov + 0.08, c + 0.02), fontsize=7.5,
                color=INK2, arrowprops=dict(arrowstyle="-", color=INK2,
                                            linewidth=0.7))
            n_annot += 1
    fig.suptitle(f"图2 R3：实值覆盖率与单字段预测表现（{title_prefix}，Cox，D/P）",
                 fontsize=13, fontweight="bold", color=INK, y=1.0)
    fig.text(0.5, 0.002,
             f"右面板 R 恒定/不可估 {n_r_only_undef} 个单元不填 0.5、不在图内；"
             f"点=癌种×字段单元；蓝/红=符号与幅度，≠已确认显著",
             ha="center", fontsize=8.5, color=INK2)
    save(fig, path)


def fig2() -> None:
    all_rows = [r for r in read_csv(COX_R3R4)
                if r["category"] in ("D", "P") and r["model"] == "clinic_cox"]
    _fig2_panels(all_rows, "全癌种总览",
                 OUT / "图2_R3_覆盖与C" / "cox_覆盖x_C_全癌种总览.png")
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 10.6))
    for row_idx, dataset in enumerate(("TCGA-BLCA", "TCGA-KIRC")):
        rows = [r for r in all_rows if r["dataset"] == dataset]
        left = [(r, fnum(r["coverage"]), fnum(r["c_full"]))
                for r in rows if fnum(r["c_full"]) is not None]
        right = [(r, fnum(r["coverage"]), fnum(r["c_r_only"]))
                 for r in rows if fnum(r["c_r_only"]) is not None]
        for col_idx, (pts, title) in enumerate(((left, "完整字段 C"),
                                                (right, "三态 R-only C"))):
            ax = axes[row_idx, col_idx]
            if not pts:
                ax.text(0.5, 0.5, "无可估点", ha="center", transform=ax.transAxes)
                continue
            vmax = max([abs(c - 0.5) for _, _, c in pts], default=0.001)
            _scatter_signed(ax, [c for _, c, _ in pts], [c for _, _, c in pts],
                            [c - 0.5 for _, _, c in pts], vmax)
            ax.axhline(0.5, color=INK2, linestyle=(0, (4, 4)), linewidth=1.0)
            ax.axvline(0.30, color=GRAY, linestyle=(0, (2, 3)), linewidth=1.0)
            ax.set_xlabel("实值覆盖率")
            ax.set_ylabel("C-index")
            ax.set_title(f"{short(dataset)} {title}（n={len(pts)}）",
                         fontsize=11, color=INK)
            clean_axes(ax)
    fig.suptitle("图2 R3：代表癌种分面（BLCA / KIRC，Cox，D/P；"
                 "各面板按自己的 C−0.5 染色）", fontsize=13, fontweight="bold",
                 color=INK, y=1.0)
    fig.text(0.5, 0.002,
             "30% 虚线=历史 R3 参照仅标注；R 恒定/不可估不填 0.5 不在图内；"
             "全癌种汇总另见总览图，混合分布不作单癌种规律",
             ha="center", fontsize=8.5, color=INK2)
    save(fig, OUT / "图2_R3_覆盖与C" / "cox_覆盖x_C_代表癌种分面.png")


# ---------------------------------------------------------------- 图3 R4 p×C / p×K / K×C
def _r3r4_stats() -> dict[tuple[str, str], dict[str, str]]:
    return {(r["dataset"], r["field"]): r
            for r in read_csv(R3R4_STATS)}


def fig3() -> None:
    rows = [r for r in read_csv(COX_R3R4)
            if r["category"] in ("D", "P") and r["model"] == "clinic_cox"]
    stats_map = _r3r4_stats()
    pts = []
    issues = []
    for r in rows:
        c = fnum(r["c_full"])
        if c is None:
            continue
        s = stats_map.get((r["dataset"], r["field"]))
        if s is None:
            issues.append(("K 关联缺失", r["dataset"], r["field"]))
            continue
        p = fnum(s["v_mode_ratio"])
        k = fnum(s["v_unique_count"])
        if p is None:
            issues.append(("p 未定义", r["dataset"], r["field"]))
            continue
        if k is not None:
            if k == 0 and p > 0:
                issues.append(("K=0 但 p 已定义", r["dataset"], r["field"]))
            if k == 1 and abs(p - 1.0) > 1e-6:
                issues.append(("K=1 但 p≠1", r["dataset"], r["field"], p))
            if k > 1 and p < 1.0 / k - 1e-9:
                issues.append(("p<1/K", r["dataset"], r["field"], p, k))
        pts.append({"dataset": r["dataset"], "field": r["field"],
                    "p": p, "c": c, "k": k})
    log(f"图3 口径：p 与 K 同取 results/r3r4_20261203/stats/field_stats.csv"
        f"（v_mode_ratio/v_unique_count，与汇总 p 逐位一致）；"
        f"一致性核对问题 {len(issues)} 条：{issues[:6]}")
    with_k = [d for d in pts if d["k"] is not None and d["k"] > 0]

    def _panels(subset: list[dict], path: Path, title_prefix: str) -> None:
        fig, axes = plt.subplots(1, 3, figsize=(17.5, 5.8))
        deltas = [d["c"] - 0.5 for d in subset]
        vmax = max([abs(v) for v in deltas], default=0.001)
        ax = axes[0]
        _scatter_signed(ax, [d["p"] for d in subset], [d["c"] for d in subset],
                        deltas, vmax)
        ax.axhline(0.5, color=INK2, linestyle=(0, (4, 4)), linewidth=1.0)
        ax.axvline(0.95, color=GRAY, linestyle=(0, (2, 3)), linewidth=1.0)
        ax.set_xlabel("实值众数比例 p")
        ax.set_ylabel("完整字段 C")
        ax.set_title(f"A　p × C（n={len(subset)}）", fontsize=11, color=INK)
        clean_axes(ax)
        if subset:
            hi_p = max(subset, key=lambda d: d["p"] if d["p"] < 1 else -1)
            lo_p = min(subset, key=lambda d: d["p"])
            for d in {id(hi_p): hi_p, id(lo_p): lo_p}.values():
                ax.annotate(
                    f"{_short_field(d['field'], 22)}\np={d['p']:.2f}，"
                    f"K={int(d['k']) if d['k'] else '—'}，C={d['c']:.3f}",
                    xy=(d["p"], d["c"]),
                    xytext=(d["p"] + 0.12, d["c"] + 0.02),
                    fontsize=7.5, color=INK2,
                    arrowprops=dict(arrowstyle="-", color=INK2, linewidth=0.7))
        ax = axes[1]
        _scatter_signed(ax, [d["p"] for d in with_k], [d["k"] for d in with_k],
                        [d["c"] - 0.5 for d in with_k], vmax)
        p_ref = np.linspace(0.02, 1.0, 200)
        ax.plot(p_ref, 1.0 / p_ref, color=GRAY, linestyle=(0, (2, 3)),
                linewidth=1.2, label="p=1/K 均匀参照")
        ax.axvline(0.95, color=INK2, linestyle=(0, (2, 3)), linewidth=1.0)
        ax.set_yscale("log")
        ax.set_xlabel("实值众数比例 p")
        ax.set_ylabel("实值不同取值数 K（对数）")
        ax.set_title(f"B　p × K（n={len(with_k)}；K=0 不进对数坐标）",
                     fontsize=11, color=INK)
        ax.legend(fontsize=8, loc="upper right")
        clean_axes(ax)
        ax = axes[2]
        _scatter_signed(ax, [d["k"] for d in with_k], [d["c"] for d in with_k],
                        [d["c"] - 0.5 for d in with_k], vmax)
        ax.axhline(0.5, color=INK2, linestyle=(0, (4, 4)), linewidth=1.0)
        ax.set_xscale("log")
        ax.set_xlabel("实值不同取值数 K（对数）")
        ax.set_ylabel("完整字段 C")
        ax.set_title(f"C　K × C（n={len(with_k)}）", fontsize=11, color=INK)
        clean_axes(ax)
        _delta_colorbar(fig, axes, CMAP_DELTA,
                        TwoSlopeNorm(vmin=-vmax, vcenter=0.0, vmax=vmax),
                        f"完整字段 C−0.5（色阶 ±{vmax:.3f}，端点饱和）")
        fig.suptitle(f"图3 R4：取值集中程度、取值种类与单字段预测表现"
                     f"（{title_prefix}，Cox，D/P）",
                     fontsize=12.5, fontweight="bold", color=INK, y=1.02)
        fig.text(0.5, 0.002,
                 "K=连续字段的不同数值数，非语义类别数；不人为分箱 K 制造象限；"
                 "p=80%、K=6 表示一个取值占 80%，不说明其余 5 种相等；"
                 "K=0 的无 V 原因保留在源表",
                 ha="center", fontsize=8.5, color=INK2)
        save(fig, path)

    _panels(pts, OUT / "图3_R4_集中与种类" / "cox_pxC_pxK_KxC_全癌种总览.png",
            "全癌种总览")
    fig, axes = plt.subplots(3, 2, figsize=(13.5, 13.5))
    for col, dataset in enumerate(("TCGA-BLCA", "TCGA-KIRC")):
        sub = [d for d in pts if d["dataset"] == dataset]
        sub_k = [d for d in sub if d["k"] is not None and d["k"] > 0]
        vmax = max([abs(d["c"] - 0.5) for d in sub], default=0.001)
        ax = axes[0, col]
        _scatter_signed(ax, [d["p"] for d in sub], [d["c"] for d in sub],
                        [d["c"] - 0.5 for d in sub], vmax)
        ax.axhline(0.5, color=INK2, linestyle=(0, (4, 4)), linewidth=1.0)
        ax.axvline(0.95, color=GRAY, linestyle=(0, (2, 3)), linewidth=1.0)
        ax.set_title(f"{short(dataset)}　A p × C（n={len(sub)}）",
                     fontsize=10.5, color=INK)
        clean_axes(ax)
        ax = axes[1, col]
        _scatter_signed(ax, [d["p"] for d in sub_k], [d["k"] for d in sub_k],
                        [d["c"] - 0.5 for d in sub_k], vmax)
        ax.plot(np.linspace(0.02, 1.0, 100), 1.0 / np.linspace(0.02, 1.0, 100),
                color=GRAY, linestyle=(0, (2, 3)), linewidth=1.1)
        ax.axvline(0.95, color=INK2, linestyle=(0, (2, 3)), linewidth=1.0)
        ax.set_yscale("log")
        ax.set_title(f"{short(dataset)}　B p × K（n={len(sub_k)}）",
                     fontsize=10.5, color=INK)
        clean_axes(ax)
        ax = axes[2, col]
        _scatter_signed(ax, [d["k"] for d in sub_k], [d["c"] for d in sub_k],
                        [d["c"] - 0.5 for d in sub_k], vmax)
        ax.axhline(0.5, color=INK2, linestyle=(0, (4, 4)), linewidth=1.0)
        ax.set_xscale("log")
        ax.set_title(f"{short(dataset)}　C K × C（n={len(sub_k)}）",
                     fontsize=10.5, color=INK)
        clean_axes(ax)
    for ax in axes[1:, 1]:
        ax.set_ylabel("")
    fig.suptitle("图3 R4：代表癌种分面（BLCA / KIRC，Cox，D/P；"
                 "各列按自己的 C−0.5 色阶）", fontsize=13, fontweight="bold",
                 color=INK, y=1.0)
    fig.text(0.5, 0.002,
             "p、K 同源（r3r4 stats v_mode_ratio/v_unique_count）；"
             "K=0 不进对数坐标；虚线=p=1/K 均匀参照、95% 历史线",
             ha="center", fontsize=8.5, color=INK2)
    save(fig, OUT / "图3_R4_集中与种类" / "cox_pxC_pxK_KxC_代表癌种分面.png")


# ---------------------------------------------------------------- 图4 组合增益同平面
def fig4() -> None:
    cox = read_csv(COX_PAIR)
    for dataset in ("TCGA-BLCA", "TCGA-KIRC"):
        pairs = [r for r in cox if r["dataset"] == dataset]
        located, undefined = [], []
        for r in pairs:
            s_ab, s_ba = fnum(r["vv_s_ab"]), fnum(r["vv_s_ba"])
            delta = fnum(r["delta_vs_best_single"])
            if s_ab is None or s_ba is None:
                undefined.append(r)
            else:
                located.append((s_ab, s_ba, delta, r))
        deltas = [d[2] for d in located if d[2] is not None]
        vmax = max([abs(v) for v in deltas], default=0.001)
        lo, hi = _s_limits(dataset)
        fig = plt.figure(figsize=(15.5, 6.4))
        grid = fig.add_gridspec(1, 2, width_ratios=[1.25, 1.0], wspace=0.24)
        ax = fig.add_subplot(grid[0, 0])
        supp_ok = [r["vv_support_sufficient_both"] == "True"
                   for _, _, _, r in located]
        sc, cmap, norm = _scatter_signed(
            ax, [v[0] for v in located], [v[1] for v in located], deltas,
            vmax, edge_hollow_mask=[not ok for ok in supp_ok])
        ax.axhline(0.9, color=INK2, linestyle=(0, (4, 4)), linewidth=0.9)
        ax.axvline(0.9, color=INK2, linestyle=(0, (4, 4)), linewidth=0.9)
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_xlabel("s(A→B)")
        ax.set_ylabel("s(B→A)")
        ax.set_title(f"Cox {short(dataset)}：{len(located)} 个可定位对全部按 Δ_pair "
                     f"着色（含低支持，深色空心圈=支持不足）",
                     fontsize=10.5, color=INK)
        clean_axes(ax)
        _delta_colorbar(fig, ax, cmap, norm,
                        f"Δ_pair=C(A+B)−max(C(A),C(B))（对称色阶 ±{vmax:.4f}；"
                        f"蓝=提升/红=下降）")
        ax2 = fig.add_subplot(grid[0, 1])
        pos = [d for d in deltas if d > 0]
        neg = [d for d in deltas if d < 0]
        _step_ecdf(ax2, pos, BLUE, f"Δ_pair>0（n={len(pos)}）")
        _step_ecdf(ax2, [abs(d) for d in deltas if d < 0], RED,
                   f"Δ_pair<0（n={len(neg)}，横轴取绝对值）")
        ax2.set_xlabel("Δ_pair 幅度（负组取绝对值）")
        ax2.set_ylabel("ECDF")
        ax2.set_title("可定位对的增益幅度 ECDF（阶梯）", fontsize=11, color=INK)
        ax2.legend(fontsize=8.5, loc="lower right")
        clean_axes(ax2)
        all_pos = sum(1 for r in pairs
                      if (fnum(r["delta_vs_best_single"]) or 0) > 0)
        all_neg = sum(1 for r in pairs
                      if (fnum(r["delta_vs_best_single"]) or 0) < 0)
        all_zero = sum(1 for r in pairs
                       if (fnum(r["delta_vs_best_single"]) or 0) == 0)
        und_pos = sum(1 for r in undefined
                      if (fnum(r["delta_vs_best_single"]) or 0) > 0)
        und_neg = sum(1 for r in undefined
                      if (fnum(r["delta_vs_best_single"]) or 0) < 0)
        fig.text(0.5, 0.005,
                 f"全部 {len(pairs)} 对：正 {all_pos} / 负 {all_neg} / 零 {all_zero}；"
                 f"结构未定义 {len(undefined)} 对（正 {und_pos} / 负 {und_neg}）"
                 f"只入计数不落 0 坐标；支持不足 {len(located) - sum(supp_ok)} 对"
                 f"同色空心、不丢收益颜色；蓝/红≠显著",
                 ha="center", fontsize=8.5, color=INK2)
        fig.suptitle(f"图4 组合增益与字段间结构（{short(dataset)}，Cox；"
                     f"x=s(A→B)，y=s(B→A)）", fontsize=13, fontweight="bold",
                     color=INK, y=1.0)
        save(fig, OUT / "图4_组合增益平面" / f"cox_{dataset}_Δpair平面_ECDF.png")


# ---------------------------------------------------------------- 图5 R5 高重合区
def fig5() -> None:
    pair_rows = read_csv(COX_PAIR)
    groups = read_csv(VV_GROUPS)
    effects = [e for e in read_csv(GROUP_EFF) if e["status"] == "complete"]
    for dataset in ("TCGA-BLCA", "TCGA-KIRC", "TCGA-GBM", "TCGA-HNSC"):
        vv = [r for r in read_csv(SURVEY)
              if r["dataset"] == dataset and r["pair_type"] == "VV"]
        lo, hi = _s_limits(dataset)
        fig = plt.figure(figsize=(15.5, 6.6))
        grid = fig.add_gridspec(1, 2, width_ratios=[1.25, 1.0], wspace=0.24)
        ax = fig.add_subplot(grid[0, 0])
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.axvspan(0.9, hi, color=LIGHT, alpha=0.6, linewidth=0, zorder=0)
        ax.axhspan(0.9, hi, color=LIGHT, alpha=0.6, linewidth=0, zorder=0)
        ax.axvline(0.9, color=INK2, linestyle=(0, (4, 4)), linewidth=0.9)
        ax.axhline(0.9, color=INK2, linestyle=(0, (4, 4)), linewidth=0.9)
        ax.text(hi * 0.99, hi * 0.985, "边带：单向强依赖候选", fontsize=8,
                color=INK2, ha="right", va="top")
        ax.text(hi * 0.99, 0.90 + (hi - 0.90) * 0.06, "角区：双向强依赖候选",
                fontsize=8, color=INK2, ha="right", va="bottom")
        for r in vv:
            x, y = fnum(r["s_ab"]), fnum(r["s_ba"])
            if x is None or y is None:
                continue
            ax.scatter(x, y, s=14, color=GRAY, zorder=2, alpha=0.7,
                       linewidths=0.7)
        ds_pairs = {(r["field_a"], r["field_b"]): r
                    for r in pair_rows if r["dataset"] == dataset}
        ds_groups = [g for g in groups if g["dataset"] == dataset]
        tested_deltas = []
        label_offsets = [-0.05, 0.05, -0.10, 0.10, -0.15, 0.15]
        for g in ds_groups:
            try:
                fields = json.loads(g["fields"])
            except Exception:
                continue
            label_index = 0
            for i in range(len(fields)):
                for j in range(i + 1, len(fields)):
                    a, b = fields[i], fields[j]
                    hit = ds_pairs.get((a, b)) or ds_pairs.get((b, a))
                    hits = [r for r in vv
                            if {r["field_a"], r["field_b"]} == {a, b}]
                    if not hits:
                        continue
                    x, y = fnum(hits[0]["s_ab"]), fnum(hits[0]["s_ba"])
                    if x is None or y is None:
                        continue
                    if hit is not None:
                        delta = fnum(hit["delta_vs_best_single"]) or 0.0
                        tested_deltas.append(delta)
                        color = BLUE if delta > 0 else (RED if delta < 0
                                                        else LIGHT)
                        ax.scatter(x, y, s=85, facecolors="none",
                                   edgecolors=color, linewidths=1.8, zorder=5)
                    else:
                        ax.scatter(x, y, s=85, facecolors="none",
                                   edgecolors=INK2, linewidths=1.2, zorder=5)
                    dy = label_offsets[label_index % len(label_offsets)] \
                        * (hi - lo)
                    label_index += 1
                    ax.text(x, y + dy, g["group_id"].split("_")[-1],
                            fontsize=8, color=INK, ha="center", zorder=6)
        vmax = max([abs(v) for v in tested_deltas], default=0.001)
        ax.set_xlabel("s(A→B)")
        ax.set_ylabel("s(B→A)")
        ax.set_title(f"VV 平面高重合区（{short(dataset)}）：组边圈色=已测边 "
                     f"Δ_pair（蓝正/红负，色阶 ±{vmax:.4f}）；黑字=组号；"
                     f"黑圈=未测边", fontsize=10, color=INK)
        clean_axes(ax)
        # 右:全 14 组 Δ_group 区间
        ax2 = fig.add_subplot(grid[0, 1])
        all_eff = sorted(effects, key=lambda e: fnum(e["Delta_S"]) or 0.0)
        y = np.arange(len(all_eff))
        for yi, e in enumerate(all_eff):
            d = fnum(e["Delta_S"]) or 0.0
            lo_e, hi_e = fnum(e["Delta_S_ci_low"]), fnum(e["Delta_S_ci_high"])
            color = BLUE if d > 0 else (RED if d < 0 else GRAY)
            ax2.errorbar(d, yi,
                         xerr=[[d - lo_e] if lo_e is not None else 0,
                               [hi_e - d] if hi_e is not None else 0],
                         fmt="o", color=color, mfc=color, markersize=6,
                         ecolor=INK2, elinewidth=0.9, capsize=2.5, capthick=0.9)
        ax2.axvline(0, color=INK2, linestyle="-", linewidth=0.9)
        ax2.axvspan(-0.005, 0.005, color=LIGHT, alpha=0.7, linewidth=0)
        ax2.set_yticks(y)
        ax2.set_yticklabels(
            [f"{short(e['dataset'])} {e['group_id'].split('_')[-1]}"
             f"（n={e['group_size']}）" for e in all_eff], fontsize=8.5)
        ax2.set_xlabel("Δ_group=C(S)−max 成员单字段 C")
        ax2.set_title("全 14 组 Δ_group 区间（蓝正/红负，0 与 ±0.005 参照）",
                      fontsize=10.5, color=INK)
        clean_axes(ax2, "x")
        fig.suptitle(f"图5 R5：高重合区延伸分析（{short(dataset)} 平面；"
                     f"右侧为全 14 组组级区间）", fontsize=13, fontweight="bold",
                     color=INK, y=1.0)
        fig.text(0.5, 0.002,
                 "0.9 边带/角区=候选参照，非严格等价判据；边级 Δ_pair 与"
                 "组级 Δ_group 分开，多字段组不求均值伪造组点；"
                 "未测边中性黑圈；灰点=其余 VV 对",
                 ha="center", fontsize=8.5, color=INK2)
        save(fig, OUT / "图5_R5高重合组" / f"{dataset}_平面L区_组Δ区间.png")


# ---------------------------------------------------------------- 经典样式样张(BLCA 组合效果双向结构图)
def fig4_classic() -> None:
    """用户纠偏:恢复经典图式(参考 r5_overlap_threshold R5_overlap_square_t0p9.png、
    r5_relation_survey Main_bidirectional_s_facets.png、
    positive_negative_structure VV_ECDF_positive_negative.png 的布局/样式),
    仅重做一张 BLCA 组合效果双向结构图,数据口径沿用第二轮修正。"""
    cox = read_csv(COX_PAIR)
    pairs = [r for r in cox if r["dataset"] == "TCGA-BLCA"]
    located, undefined = [], []
    for r in pairs:
        s_ab, s_ba = fnum(r["vv_s_ab"]), fnum(r["vv_s_ba"])
        delta = fnum(r["delta_vs_best_single"])
        if s_ab is None or s_ba is None:
            undefined.append(r)
        else:
            located.append((s_ab, s_ba, delta, r))
    deltas = [d[2] for d in located if d[2] is not None]
    vmax = max([abs(v) for v in deltas], default=0.001)
    lo, hi = _s_limits("TCGA-BLCA")

    fig = plt.figure(figsize=(12.5, 5.9))
    grid = fig.add_gridspec(1, 2, width_ratios=[1.2, 1.0], wspace=0.22)
    ax = fig.add_subplot(grid[0, 0])
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_aspect("equal")
    ax.axvspan(0.9, hi, color="#e3ecf7", alpha=0.8, linewidth=0, zorder=0)
    ax.axhspan(0.9, hi, color="#e3ecf7", alpha=0.8, linewidth=0, zorder=0)
    ax.axvspan(0.9, hi, ymin=(0.9 - lo) / (hi - lo), ymax=1.0,
               color="#c9dcf2", alpha=0.8, linewidth=0, zorder=0)
    ax.plot([lo, hi], [lo, hi], color=INK2, linestyle=(0, (5, 5)),
            linewidth=0.8, zorder=1)
    ax.axvline(0.9, color=INK2, linestyle=(0, (3, 4)), linewidth=0.8, zorder=1)
    ax.axhline(0.9, color=INK2, linestyle=(0, (3, 4)), linewidth=0.8, zorder=1)
    ax.text((0.9 + hi) / 2, (0.9 + hi) / 2, "角区：\n双向强依赖候选", fontsize=8.5,
            color=INK2, ha="center", va="center")
    cmap, norm = CMAP_DELTA, TwoSlopeNorm(vmin=-vmax, vcenter=0.0, vmax=vmax)
    for s_ab, s_ba, delta, r in located:
        supp_ok = r["vv_support_sufficient_both"] == "True"
        color = cmap(norm(delta))
        ax.scatter(s_ab, s_ba, s=20, color=color, zorder=3,
                   edgecolors=INK2 if not supp_ok else "none",
                   linewidths=0.5 if not supp_ok else 0.0)
    order_delta = sorted([d for d in located if d[2] is not None],
                         key=lambda t: t[2])
    annotate_pairs = [order_delta[-1], order_delta[0]]
    strong_near_zero = [d for d in located
                        if d[0] >= 0.9 and d[1] >= 0.9 and abs(d[2]) < 0.002]
    if strong_near_zero:
        annotate_pairs.append(strong_near_zero[0])
    seen = set()
    corner_annotated = False
    for s_ab, s_ba, delta, r in annotate_pairs:
        key = (r["field_a"], r["field_b"])
        if key in seen:
            continue
        seen.add(key)
        label = (f"{_short_field(r['field_a'], 20)} +\n"
                 f"{_short_field(r['field_b'], 20)}\n"
                 f"Δ={delta:+.4f}")
        if s_ab >= 0.9 and s_ba >= 0.9 and abs(delta) < 0.002 \
                and not corner_annotated:
            corner_annotated = True
            xytext = (lo + 0.05 * (hi - lo), lo + 0.85 * (hi - lo))
            ha = "left"
            va = "top"
        elif delta < 0:
            xytext = (s_ab + 0.10 * (hi - lo), s_ba - 0.14 * (hi - lo))
            ha = "left"
            va = "baseline"
        else:
            xytext = (s_ab + 0.10 * (hi - lo), s_ba + 0.10 * (hi - lo))
            ha = "left"
            va = "baseline"
        ax.annotate(label, xy=(s_ab, s_ba), xytext=xytext,
                    fontsize=7.5, color=INK, ha=ha, va=va,
                    arrowprops=dict(arrowstyle="-", color=INK2, linewidth=0.6))
    ax.set_xlabel("s(A→B)")
    ax.set_ylabel("s(B→A)")
    ax.set_title(f"BLCA：组合增益在字段间结构平面（Cox，n={len(located)} 对）",
                 fontsize=11.5, color=INK, loc="left", pad=8)
    clean_axes(ax)

    ax2 = fig.add_subplot(grid[0, 1])
    pos = [d for d in deltas if d > 0]
    neg = [d for d in deltas if d < 0]
    _step_ecdf(ax2, pos, BLUE, f"Δ_pair>0（n={len(pos)}）")
    _step_ecdf(ax2, [abs(d) for d in deltas if d < 0], RED,
               f"Δ_pair<0（n={len(neg)}，取绝对值）")
    ax2.set_xlabel("|Δ_pair| 幅度（负组取绝对值）")
    ax2.set_ylabel("ECDF")
    ax2.set_title("组合增益幅度 ECDF（可定位对）", fontsize=11.5, color=INK,
                  loc="left", pad=8)
    ax2.legend(fontsize=8.5, loc="lower right")
    clean_axes(ax2)
    fig.suptitle("")
    handles = [Line2D([0], [0], marker="o", linestyle="", color=BLUE,
                      label="Δ_pair>0"),
               Line2D([0], [0], marker="o", linestyle="", color=LIGHT,
                      markerfacecolor=LIGHT, label="≈0"),
               Line2D([0], [0], marker="o", linestyle="", color=RED,
                      label="Δ_pair<0"),
               Line2D([0], [0], marker="o", linestyle="", markerfacecolor="none",
                      markeredgecolor=INK2, color="none", label="结构支持不足")]
    fig.legend(handles=handles, loc="lower center", ncol=4,
               bbox_to_anchor=(0.46, 0.005), fontsize=8.5)
    fig.text(0.5, 0.005,
             f"色=Δ_pair=C(A+B)−max(C(A),C(B))（±{vmax:.4f} 对称色阶）；"
             f"0.9 上/右边带=单向强依赖候选，角区=双向强依赖候选（0.9 非严格等价判据）；"
             f"结构未定义 {len(undefined)} 对不入图（见源表）",
             ha="center", fontsize=8.5, color=INK2)
    save(fig, OUT / "图4_组合增益平面" / "样式样张_BLCA_组合效果双向结构图.png")


def main() -> None:
    setup_style()
    for sub in ("图1_双向结构平面", "图2_R3_覆盖与C", "图3_R4_集中与种类",
                "图4_组合增益平面", "图5_R5高重合组"):
        (OUT / sub).mkdir(parents=True, exist_ok=True)
    log(f"# 主线展示样图第二轮修正 2026-12-05\n"
        f"修正：R4 p/K 同源(r3r4 stats)、图4 低支持同色空心+全对计数+阶梯 ECDF、"
        f"图5 不裁负 s+组边 Δ 着色+全 14 组区间、标题精简、R3/R4 加代表癌种分面")
    for dataset in ("TCGA-BLCA", "TCGA-KIRC"):
        fig1(dataset)
    fig2()
    fig3()
    fig4()
    fig5()
    log("第二轮样图完成。状态：partial（待复审）")


if __name__ == "__main__":
    main()
