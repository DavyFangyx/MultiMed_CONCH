#!/usr/bin/env python3
"""RSTATE_20261203 展示：实验一/实验二汇总图 + 实验二字段关系合并表。

只读展示层派生表（`results_display/RSTATE_20261203/**/*.csv`），输出同目录
Main_/Appx_ PNG；字段关系 7 表从 `results/field_structure_pairwise_20261203_rstate_research/`
合并（每表带 dataset 列），写入 `实验二_字段信息结构与预后作用/字段关系/`，
并写 provenance.json（源文件哈希、行数、锚点与校验）。
不读训练原始产物，不复制大文件。

用法（projects/ 根目录，SurvPGC env python）：
  python results_display/scripts/RSTATE_20261203_figures.py
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path("/tmp") / "mplconfig"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "results_display" / "RSTATE_20261203"
EXP1 = BASE / "实验一_字段与数据统计"
EXP2 = BASE / "实验二_字段信息结构与预后作用"

# 设计参数：固定分类色序（MLP/SNN/Cox），中性灰只用于排除类 O。
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK2 = "#52514e"
GRID = "#d9d8d4"
BLUE = "#2a78d6"
ORANGE = "#eb6834"
AQUA = "#1baf7a"
MAGENTA = "#e87ba4"
GRAY = "#b8b7b2"
MOD_COLOR = {"mlp_clinic_flatten": BLUE, "snn_clinic_flatten": ORANGE,
             "clinic_cox": AQUA}
MOD_LABEL = {"mlp_clinic_flatten": "MLP", "snn_clinic_flatten": "SNN",
             "clinic_cox": "Cox"}
MOD_ORDER = ["mlp_clinic_flatten", "snn_clinic_flatten", "clinic_cox"]


def setup_style() -> None:
    cache = Path("/tmp/NotoSansCJKsc-Regular.ttf")
    if not cache.exists():
        from fontTools.ttLib import TTCollection

        tc = TTCollection("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
        tc.fonts[2].save(str(cache))  # face 2 = Noto Sans CJK SC
    font_manager.fontManager.addfont(str(cache))
    family = font_manager.FontProperties(fname=str(cache)).get_name()
    plt.rcParams.update({
        "font.family": family,
        "axes.unicode_minus": False,
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "text.color": INK,
        "axes.labelcolor": INK2,
        "xtick.color": INK2,
        "ytick.color": INK2,
        "axes.edgecolor": GRID,
        "axes.linewidth": 0.8,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "legend.frameon": False,
        "font.size": 10,
    })


def clean_axes(ax, axis: str = "x") -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(True, axis=axis, alpha=0.65, linewidth=0.8)
    ax.tick_params(length=0)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def save(fig, path: Path) -> None:
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    try:
        shown = path.relative_to(ROOT)
    except ValueError:
        shown = path
    print(f"wrote {shown}")


def value_labels(ax, y, values, *, horizontal: bool, offset_frac: float = 0.012,
                 fontsize: float = 8) -> None:
    span = max(max(values), 1)
    for yi, value in zip(y, values):
        if horizontal:
            ax.text(value + span * offset_frac, yi, f"{value:d}", va="center",
                    ha="left", fontsize=fontsize, color=INK2)
        else:
            ax.text(yi, value + span * offset_frac, f"{value:d}", ha="center",
                    va="bottom", fontsize=fontsize, color=INK2)


# ---------------------------------------------------------------- 实验一
def exp1_main(rows: list[dict[str, str]]) -> None:
    datasets = [row["dataset"] for row in rows]
    formal = [int(row["formal_dp_pool"]) for row in rows]
    research = [int(row["research_pool_total"]) for row in rows]
    cats = [("D", [int(row["category_D"]) for row in rows], BLUE),
            ("P", [int(row["category_P"]) for row in rows], ORANGE),
            ("M", [int(row["category_M"]) for row in rows], AQUA),
            ("O", [int(row["category_O"]) for row in rows], GRAY)]
    y = np.arange(len(datasets))
    fig, (ax_left, ax_right) = plt.subplots(
        1, 2, figsize=(15, 7.2), sharey=True,
        gridspec_kw={"width_ratios": [1.05, 1]},
    )
    fig.suptitle("实验一：字段池规模与分类构成（RSTATE，12 癌种）",
                 fontsize=13, fontweight="bold", color=INK, y=1.01)

    ax_left.barh(y - 0.19, formal, height=0.36, color=BLUE, edgecolor=SURFACE,
                 linewidth=1.5, label="formal D/P")
    ax_left.barh(y + 0.19, research, height=0.36, color=ORANGE, edgecolor=SURFACE,
                 linewidth=1.5, label="research D/P/M")
    for yi, fv, rv in zip(y, formal, research):
        ax_left.text(fv + 0.8, yi - 0.19, str(fv), va="center", fontsize=8, color=INK2)
        ax_left.text(rv + 0.8, yi + 0.19, str(rv), va="center", fontsize=8, color=INK2)
    ax_left.set_yticks(y)
    ax_left.set_yticklabels(datasets)
    ax_left.invert_yaxis()
    ax_left.set_xlim(0, max(research + formal) * 1.22)
    ax_left.set_xlabel("字段数")
    ax_left.set_title("两池规模（可估计池：formal D/P、research D/P/M）",
                      fontsize=11, color=INK)
    ax_left.legend(loc="lower right", fontsize=9)
    clean_axes(ax_left, "x")

    left = np.zeros(len(datasets))
    for label, values, color in cats:
        ax_right.barh(y, values, left=left, height=0.66, color=color,
                      edgecolor=SURFACE, linewidth=1.5, label=label)
        left += np.asarray(values)
    ax_right.set_yticks(y)
    ax_right.tick_params(labelleft=False)
    ax_right.set_xlim(0, max(left) * 1.15)
    ax_right.set_xlabel("字段数（注册层全部分类）")
    ax_right.set_title("字段分类构成（注册层，O 仅审计不进研究池）",
                       fontsize=11, color=INK)
    ax_right.legend(ncol=4, loc="lower right", fontsize=9, title="分类")
    clean_axes(ax_right, "x")
    fig.text(0.5, 0.01,
             "左右分母不同：左=可估计两池（合计 formal 441 / research 511），"
             "右=注册层 1745 行全部分类，O 仅审计不进研究池",
             ha="center", fontsize=9, color=INK2)
    save(fig, EXP1 / "Main_field_pool_scale.png")


def exp1_appx_cohort(rows: list[dict[str, str]]) -> None:
    datasets = [row["dataset"] for row in rows]
    split = [int(row["split_patients"]) for row in rows]
    label = [int(row["label_patients"]) for row in rows]
    events = [int(row["split_events"]) for row in rows]
    y = np.arange(len(datasets))
    fig, (ax_left, ax_right) = plt.subplots(
        1, 2, figsize=(14.5, 7.0), sharey=True,
        gridspec_kw={"width_ratios": [1.15, 1]},
    )
    fig.suptitle("附：队列规模与事件数", fontsize=12.5, fontweight="bold",
                 color=INK, y=1.01)
    ax_left.barh(y - 0.19, split, height=0.36, color=BLUE, edgecolor=SURFACE,
                 linewidth=1.5, label="split 患者")
    ax_left.barh(y + 0.19, label, height=0.36, color=ORANGE, edgecolor=SURFACE,
                 linewidth=1.5, label="label 患者")
    for yi, sv, lv in zip(y, split, label):
        ax_left.text(sv + 5, yi - 0.19, str(sv), va="center", fontsize=8, color=INK2)
        ax_left.text(lv + 5, yi + 0.19, str(lv), va="center", fontsize=8, color=INK2)
    ax_left.set_yticks(y)
    ax_left.set_yticklabels(datasets)
    ax_left.invert_yaxis()
    ax_left.set_xlim(0, max(label) * 1.2)
    ax_left.set_xlabel("患者数")
    ax_left.set_title("患者分母", fontsize=11, color=INK)
    ax_left.legend(loc="lower right", fontsize=9)
    clean_axes(ax_left, "x")

    ax_right.barh(y, events, height=0.66, color=BLUE, edgecolor=SURFACE,
                  linewidth=1.5)
    for yi, value in zip(y, events):
        ax_right.text(value + 5, yi, str(value), va="center", fontsize=8, color=INK2)
    ax_right.set_yticks(y)
    ax_right.set_yticklabels([])
    ax_right.set_xlim(0, max(events) * 1.18)
    ax_right.set_xlabel("事件数")
    ax_right.set_title("split 患者事件数", fontsize=11, color=INK)
    clean_axes(ax_right, "x")
    save(fig, EXP1 / "Appx_cohort_and_events.png")


def exp1_coverage_profile(rows: list[dict[str, str]]) -> None:
    registry = read_csv(ROOT / "results" / "field_pool_inventory_20261202_RSTATE"
                        / "field_registry.csv")
    datasets = [row["dataset"] for row in rows]
    per: dict[str, dict[str, object]] = {
        d: {"n_reg": 0, "n_temporal": 0, "n_pool": 0, "n_r_only": 0,
            "n_const": 0, "n_low": 0, "n_state_change": 0, "n_placeholder": 0,
            "cov": [], "slots": [0, 0, 0]} for d in datasets}
    for r in registry:
        d = r["dataset"]
        per[d]["n_reg"] += 1
        if r["temporal_status"] in ("static", "pre_landmark", "pre_landmark_partial"):
            per[d]["n_temporal"] += 1
        if r["in_research_pool"] == "True":
            per[d]["n_pool"] += 1
        if r["v_available"] == "True":
            per[d]["cov"].append(float(r["coverage"]))
        if r["v_available"] == "False" and r["r_available"] == "True":
            per[d]["n_r_only"] += 1
        if r["value_unique_count"] == "1":
            per[d]["n_const"] += 1
        if r["support_flag"] == "low":
            per[d]["n_low"] += 1
        if r["r_state_count"] not in ("", "0", "1"):
            per[d]["n_state_change"] += 1
        try:
            freq = json.loads(r["r_state_frequency"])
        except (ValueError, TypeError):
            freq = {}
        if any(key not in ("observed", "missing") for key in freq):
            per[d]["n_placeholder"] += 1
        per[d]["slots"][0] += int(r["observed_patients"])
        per[d]["slots"][1] += int(r["placeholder_patients"])
        per[d]["slots"][2] += int(r["missing_patients"])

    y = np.arange(len(datasets))
    fig, axes = plt.subplots(2, 2, figsize=(16.5, 12.2))
    fig.suptitle("实验一：注册层字段统计（12 癌种，5032 split 患者）",
                 fontsize=13.5, fontweight="bold", color=INK, y=1.0)

    ax = axes[0, 0]
    n_reg = [per[d]["n_reg"] for d in datasets]
    n_temp = [per[d]["n_temporal"] for d in datasets]
    n_pool = [per[d]["n_pool"] for d in datasets]
    h = 0.26
    ax.barh(y + h, n_reg, height=h, color=GRAY, edgecolor=SURFACE, linewidth=1.5)
    ax.barh(y, n_temp, height=h, color=BLUE, edgecolor=SURFACE, linewidth=1.5)
    ax.barh(y - h, n_pool, height=h, color=ORANGE, edgecolor=SURFACE, linewidth=1.5)
    for yi, (a, b, c) in enumerate(zip(n_reg, n_temp, n_pool)):
        for yy, v in ((yi + h, a), (yi, b), (yi - h, c)):
            ax.text(v + 1, yy, str(v), va="center", fontsize=7.5, color=INK2)
    ax.set_yticks(y)
    ax.set_yticklabels(datasets)
    ax.invert_yaxis()
    ax.set_xlim(0, max(n_reg) * 1.15)
    ax.set_xlabel("字段数")
    ax.set_title("字段层数：注册 / V 时点前置 / 可估计池（非准入漏斗）",
                 fontsize=11, color=INK)
    clean_axes(ax, "x")

    ax = axes[0, 1]
    rng = np.random.default_rng(0)
    positions = np.arange(len(datasets))
    values = [per[d]["cov"] for d in datasets]
    r_only = [per[d]["n_r_only"] for d in datasets]
    ax.boxplot(values, positions=positions, widths=0.52, patch_artist=True,
               boxprops={"facecolor": "#cde2fb", "edgecolor": BLUE, "linewidth": 1.2},
               medianprops={"color": INK, "linewidth": 1.4},
               whiskerprops={"color": INK2, "linewidth": 0.9},
               capprops={"color": INK2, "linewidth": 0.9},
               flierprops={"marker": "", "markersize": 0})
    for position, dataset_values in zip(positions, values):
        jitter = rng.uniform(-0.15, 0.15, size=len(dataset_values))
        ax.scatter(position + jitter, dataset_values, s=10, color=BLUE,
                   alpha=0.35, linewidths=0)
        if dataset_values:
            ax.text(position, 1.03, f"{np.median(dataset_values):.2f}",
                    ha="center", va="bottom", fontsize=8, color=INK2)
    ax.set_xticks(positions)
    ax.set_xticklabels([
        f"{d.replace('TCGA-', '').replace('TCGA_', '')}\nV{len(v)} R{ro}"
        for d, v, ro in zip(datasets, values, r_only)
    ], rotation=45, ha="right", fontsize=7.5)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("V 覆盖率")
    ax.set_title("注册层 V 覆盖率分布（仅 V 有实值字段；横轴 V=有实值字段数，"
                 "R=R-only 字段数，R-only 不画 0）", fontsize=11, color=INK, pad=12)
    clean_axes(ax, "y")

    ax = axes[1, 0]
    left = np.zeros(len(datasets))
    for index, (name, color, label) in enumerate([
            ("obs", BLUE, "实值"), ("ph", ORANGE, "占位词"), ("miss", GRAY, "缺失")]):
        shares = []
        for d in datasets:
            total = sum(per[d]["slots"])
            shares.append(per[d]["slots"][index] / total if total else 0.0)
        ax.barh(y, shares, left=left, height=0.66, color=color,
                edgecolor=SURFACE, linewidth=1.5, label=label)
        left += np.asarray(shares)
    for yi, d in enumerate(datasets):
        total = sum(per[d]["slots"])
        ax.text(1.01, yi, f"n={total:,}", va="center", fontsize=7.5, color=INK2)
    ax.set_yticks(y)
    ax.set_yticklabels(datasets)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.28)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_xticklabels(["0%", "25%", "50%", "75%", "100%"])
    ax.set_xlabel("患者×字段槽位比例")
    ax.set_title("记录组成（注册层，实值/占位词/缺失）", fontsize=11, color=INK)
    ax.legend(loc="lower right", fontsize=8, ncol=3)
    clean_axes(ax, "x")

    ax = axes[1, 1]
    quality = [
        ("n_const", BLUE, "恒定 V"),
        ("n_low", ORANGE, "低支持"),
        ("n_state_change", AQUA, "状态变化"),
        ("n_placeholder", MAGENTA, "占位词≥1"),
        ("n_r_only", GRAY, "R-only"),
    ]
    all_values: list[int] = []
    for index, (key, color, label) in enumerate(quality):
        values = [per[d][key] for d in datasets]
        all_values += values
        offset = (index - 2.0) * 0.19
        ax.barh(y + offset, values, height=0.19, color=color,
                edgecolor=SURFACE, linewidth=1.5, label=label)
    ax.set_yticks(y)
    ax.set_yticklabels(datasets)
    ax.invert_yaxis()
    ax.set_xlim(0, max(all_values) * 1.15)
    ax.set_xlabel("字段数")
    ax.set_title("质量与记录状态特征（注册层计数，口径见脚注）",
                 fontsize=11, color=INK)
    clean_axes(ax, "x")

    fig.legend(handles=[Patch(color=GRAY, label="注册（本地路径全注册，含 O/ID/时间锚）"),
                        Patch(color=BLUE, label="V 时点前置（static / pre_landmark / partial）"),
                        Patch(color=ORANGE, label="可估计池（research D/P/M）")],
               loc="upper center", bbox_to_anchor=(0.16, 0.968),
               ncol=3, fontsize=7.5, frameon=False)
    fig.legend(handles=[Patch(color=color, label=label)
                        for _, color, label in quality],
               loc="upper center", bbox_to_anchor=(0.82, 0.968),
               ncol=5, fontsize=7, frameon=False, columnspacing=1.0)

    fig.text(0.5, 0.016,
             "分母=split 患者；KIRC/LIHC 的 label>split 差集未纳入；"
             "近常数（众数比>95%）注册层未统计，图中不虚构；"
             "不可估计/仅 R 准入/别名组见 Appx_field_quality.png",
             ha="center", fontsize=9, color=INK2)
    fig.text(0.5, 0.003,
             "V 与 R 时点分别判定（如 SKCM clark_level V=post_landmark_only 而 R 合格，"
             "研究池保留 1 例），「V 时点前置」仅描述 V，非准入漏斗。D 面板口径："
             "恒定=value_unique_count=1；低支持=support_flag=low（支持=最少状态人数口径，≠V 覆盖率）；"
             "状态变化=r_state_count>1（含 observed/missing，≠占位词）；"
             "占位词≥1=r_state_frequency 原始占位词键（Unknown/not reported/Not Applicable 等）；"
             "R-only=V 无实值",
             ha="center", fontsize=8.5, color=INK2)
    save(fig, EXP1 / "Main_field_coverage_profile.png")


def exp1_field_family_coverage(rows: list[dict[str, str]]) -> None:
    pool = read_csv(ROOT / "results" / "field_pool_inventory_20261202_RSTATE"
                    / "research_pool.csv")
    datasets = [row["dataset"] for row in rows]
    counts: dict[str, int] = {}
    cells: dict[tuple[str, str], list[float]] = {}
    for row in pool:
        entity = row.get("classification_entity") or "unknown"
        counts[entity] = counts.get(entity, 0) + 1
        coverage = row.get("coverage", "")
        if coverage not in ("", "NA"):
            cells.setdefault((row["dataset"], entity), []).append(float(coverage))
    entities = sorted(counts, key=lambda name: (-counts[name], name))
    matrix = np.full((len(datasets), len(entities)), np.nan)
    for i, dataset in enumerate(datasets):
        for j, entity in enumerate(entities):
            values = cells.get((dataset, entity))
            if values:
                matrix[i, j] = float(np.median(values))
    cmap = plt.get_cmap("Blues").copy()
    cmap.set_bad(SURFACE)
    fig, ax = plt.subplots(figsize=(12.5, 7.6))
    image = ax.imshow(np.ma.masked_invalid(matrix), aspect="auto", cmap=cmap,
                      vmin=0.0, vmax=1.0)
    ax.set_xticks(np.arange(len(entities)))
    ax.set_xticklabels([f"{name}\n(n={counts[name]})" for name in entities],
                       rotation=45, ha="right")
    ax.set_yticks(np.arange(len(datasets)))
    ax.set_yticklabels(datasets)
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            value = matrix[i, j]
            if np.isnan(value):
                continue
            color = "#ffffff" if value >= 0.62 else INK
            ax.text(j, i, f"{value:.2f}", ha="center", va="center",
                    fontsize=8, color=color)
    ax.set_title("附：字段族覆盖率（中位数，research 池）", fontsize=12.5,
                 fontweight="bold", color=INK, pad=10)
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    colorbar = fig.colorbar(image, ax=ax, fraction=0.035, pad=0.02)
    colorbar.set_label("覆盖率中位数", color=INK2, fontsize=9)
    colorbar.ax.tick_params(length=0, labelsize=8, colors=INK2)
    colorbar.outline.set_visible(False)
    save(fig, EXP1 / "Appx_field_family_coverage.png")


def exp1_appx_quality(rows: list[dict[str, str]]) -> None:
    datasets = [row["dataset"] for row in rows]
    metrics = [
        ("not_estimable", "不可估计"),
        ("low_support_formal", "formal 低支持"),
        ("formal_state_only", "仅 R 状态准入"),
        ("formal_alias", "别名组"),
    ]
    y = np.arange(len(datasets))
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.2), sharey=True)
    fig.suptitle("附：字段质量与准入特征（逐癌种计数）", fontsize=12.5,
                 fontweight="bold", color=INK, y=1.01)
    for ax, (key, title) in zip(axes.reshape(-1), metrics):
        values = [int(row[key]) for row in rows]
        ax.barh(y, values, height=0.62, color=BLUE, edgecolor=SURFACE, linewidth=1.5)
        for yi, value in zip(y, values):
            ax.text(value + max(max(values), 1) * 0.04, yi, str(value),
                    va="center", fontsize=8, color=INK2)
        ax.set_yticks(y)
        ax.set_yticklabels(datasets)
        ax.invert_yaxis()
        ax.set_xlim(0, max(max(values), 1) * 1.2)
        ax.set_title(title, fontsize=10.5, color=INK)
        clean_axes(ax, "x")
    for ax in axes[:, 1]:
        ax.set_yticklabels([])
    save(fig, EXP1 / "Appx_field_quality.png")


# ---------------------------------------------------------------- 实验二 纯结构
def _single_bar_panel(ax, datasets, values, title, color=BLUE, fmt="{:d}"):
    x = np.arange(len(datasets))
    ax.bar(x, values, width=0.66, color=color, edgecolor=SURFACE, linewidth=1.5)
    top = max(max(values), 1)
    for xi, value in zip(x, values):
        ax.text(xi, value + top * 0.02, fmt.format(value), ha="center",
                va="bottom", fontsize=8, color=INK2)
    ax.set_xticks(x)
    ax.set_xticklabels([d.replace("TCGA-", "").replace("TCGA_", "")
                        for d in datasets], rotation=45, ha="right")
    ax.set_ylim(0, top * 1.16)
    ax.set_title(title, fontsize=10.5, color=INK)
    clean_axes(ax, "y")


def exp2_structure_main(rows: list[dict[str, str]]) -> None:
    datasets = [row["dataset"] for row in rows]
    fields = [int(row["fields"]) for row in rows]
    edges = [int(row["directed_edges"]) for row in rows]
    classes = [int(row["equivalence_classes"]) for row in rows]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    fig.suptitle("实验二：纯结构 pairwise（research 池，12 癌种）", fontsize=13,
                 fontweight="bold", color=INK, y=1.03)
    _single_bar_panel(axes[0], datasets, fields, "字段数")
    _single_bar_panel(axes[1], datasets, edges, "有向边数")
    _single_bar_panel(axes[2], datasets, classes, "等价类数")
    save(fig, EXP2 / "Main_structure_pairwise.png")


def exp2_structure_appx(rows: list[dict[str, str]]) -> None:
    datasets = [row["dataset"] for row in rows]
    derivation = [int(row["derivation_edges"]) for row in rows]
    missing = [int(row["missing_blocks"]) for row in rows]
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.6))
    fig.suptitle("附：派生边与共缺失块", fontsize=12.5, fontweight="bold",
                 color=INK, y=1.03)
    _single_bar_panel(axes[0], datasets, derivation, "派生边数")
    _single_bar_panel(axes[1], datasets, missing, "共缺失块数", color=ORANGE)
    save(fig, EXP2 / "Appx_structure_derivation_missing.png")


# ---------------------------------------------------------------- 实验二 FULL
def _full_arrays(rows: list[dict[str, str]]):
    datasets = list(dict.fromkeys(row["dataset"] for row in rows))
    means: dict[str, dict[str, float]] = {d: {} for d in datasets}
    folds: dict[str, dict[str, list[float]]] = {d: {} for d in datasets}
    for row in rows:
        d, mod = row["dataset"], row["modality"]
        means[d][mod] = float(row["mean_test_cindex"])
        folds[d][mod] = [float(row[f"fold{i}"]) for i in range(1, 6)]
    return datasets, means, folds


def exp2_full_main(rows: list[dict[str, str]]) -> None:
    datasets, means, folds = _full_arrays(rows)
    ipcw = {(row["dataset"], row["modality"]):
            int(row["ipcw_error_lines"]) > 0 for row in rows}
    x = np.arange(len(datasets))
    width = 0.22
    fig, ax = plt.subplots(figsize=(15, 6.0))
    overall = {mod: np.mean([means[d][mod] for d in datasets]) for mod in MOD_ORDER}
    for index, mod in enumerate(MOD_ORDER):
        offset = (index - 1) * width
        values = np.array([means[d][mod] for d in datasets])
        std = np.array([np.std(folds[d][mod], ddof=1) for d in datasets])
        ax.errorbar(x + offset, values, yerr=std, fmt="o", markersize=7,
                    color=MOD_COLOR[mod], mfc=MOD_COLOR[mod],
                    ecolor=INK2, elinewidth=0.9, capsize=2.5, capthick=0.9,
                    label=f"{MOD_LABEL[mod]}（均值 {overall[mod]:.4f}）")
        hollow = np.array([ipcw.get((d, mod), False) for d in datasets])
        if hollow.any():
            ax.scatter(x[hollow] + offset, values[hollow], s=62,
                       facecolors="none", edgecolors=MOD_COLOR[mod],
                       linewidths=1.4, zorder=5)
    ax.axhline(0.5, color=GRID, linestyle=(0, (4, 4)), linewidth=1.0)
    ax.text(len(datasets) - 0.4, 0.502, "0.5", ha="right", va="bottom",
            fontsize=8.5, color=INK2)
    ax.set_xticks(x)
    ax.set_xticklabels([d.replace("TCGA-", "").replace("TCGA_", "") for d in datasets])
    ax.set_ylabel("5 折 test c-index（点=折均值，误差=折间 ±1 SD，非 95% CI）")
    ax.set_ylim(0.30, 0.85)
    ax.set_title("实验二：FULL 全字段 5 折 test c-index"
                 "（12 癌种 × 3 模型/编码组合，协议待核验 partial）",
                 fontsize=13, fontweight="bold", color=INK, pad=12)
    ax.legend(loc="upper left", ncol=3, fontsize=9)
    clean_axes(ax, "y")
    fig.text(0.5, 0.005,
             "MLP/SNN=CONCH 提示词编码，Cox=one-hot；○=IPCW 报错任务"
             "（Harrell C 正常，IPCW 指标有效性单列）；"
             "5 折非 5 种子，均值最高不证明显著胜出",
             ha="center", fontsize=9, color=INK2)
    save(fig, EXP2 / "Main_FULL_test_cindex.png")


def exp2_full_heatmap(rows: list[dict[str, str]]) -> None:
    datasets, means, _ = _full_arrays(rows)
    ipcw = {(row["dataset"], row["modality"]):
            int(row["ipcw_error_lines"]) > 0 for row in rows}
    matrix = np.array([[means[d][mod] for mod in MOD_ORDER] for d in datasets])
    fig, ax = plt.subplots(figsize=(6.8, 8.0))
    image = ax.imshow(matrix, aspect="auto", cmap="Blues", vmin=0.40, vmax=0.76)
    ax.set_xticks(np.arange(len(MOD_ORDER)))
    ax.set_xticklabels([MOD_LABEL[mod] for mod in MOD_ORDER])
    ax.set_yticks(np.arange(len(datasets)))
    ax.set_yticklabels(datasets)
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            value = matrix[i, j]
            color = "#ffffff" if value >= 0.60 else INK
            mark = "▲" if ipcw.get((datasets[i], MOD_ORDER[j]), False) else ""
            ax.text(j, i, f"{value:.3f}{mark}", ha="center", va="center",
                    fontsize=8.5, color=color)
    ax.set_title("附：FULL 折均值热图（协议待核验；▲=IPCW 报错任务）",
                 fontsize=12, color=INK, pad=10)
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    colorbar = fig.colorbar(image, ax=ax, fraction=0.04, pad=0.03)
    colorbar.set_label("test c-index 均值", color=INK2, fontsize=9)
    colorbar.ax.tick_params(length=0, labelsize=8, colors=INK2)
    colorbar.outline.set_visible(False)
    save(fig, EXP2 / "Appx_FULL_cindex_heatmap.png")


def exp2_full_fold_distribution(rows: list[dict[str, str]]) -> None:
    datasets, means, folds = _full_arrays(rows)
    rng = np.random.default_rng(0)
    x = np.arange(len(datasets))
    width = 0.22
    fig, ax = plt.subplots(figsize=(15, 5.2))
    for index, mod in enumerate(MOD_ORDER):
        offset = (index - 1) * width
        for xi, dataset in zip(x, datasets):
            values = folds[dataset][mod]
            jitter = rng.uniform(-0.055, 0.055, size=len(values))
            ax.scatter(np.full(len(values), xi + offset) + jitter, values,
                       s=14, color=MOD_COLOR[mod], alpha=0.75, linewidths=0)
            ax.plot([xi + offset - 0.06, xi + offset + 0.06],
                    [means[dataset][mod]] * 2, color=INK, linewidth=1.2)
    ax.axhline(0.5, color=GRID, linestyle=(0, (4, 4)), linewidth=1.0)
    ax.set_xticks(x)
    ax.set_xticklabels([d.replace("TCGA-", "").replace("TCGA_", "") for d in datasets])
    ax.set_ylabel("test c-index")
    ax.set_ylim(0.25, 0.90)
    ax.set_title("附：FULL 逐折 test c-index（协议待核验；点=折，横线=折均值）",
                 fontsize=12.5, fontweight="bold", color=INK, pad=12)
    handles = [plt.Line2D([], [], marker="o", linestyle="", markersize=7,
                          color=MOD_COLOR[mod], label=MOD_LABEL[mod])
               for mod in MOD_ORDER]
    ax.legend(handles=handles, loc="upper left", ncol=3, fontsize=9)
    clean_axes(ax, "y")
    save(fig, EXP2 / "Appx_FULL_fold_distribution.png")


# ---------------------------------------------------------------- 字段关系表
REL_DIR = EXP2 / "字段关系"
SRC_REL = ROOT / "results" / "field_structure_pairwise_20261203_rstate_research"


def _rel_datasets() -> list[str]:
    return sorted(p.name for p in SRC_REL.iterdir()
                  if p.is_dir() and p.name.startswith("TCGA"))


def _src_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_rel_table(name: str, fieldnames: list[str],
                     out_rows: list[dict[str, str]],
                     out_dir: Path = None) -> Path:
    path = (out_dir or REL_DIR) / name
    with path.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(out_rows)
    try:
        shown = path.relative_to(ROOT)
    except ValueError:
        shown = path
    print(f"wrote {shown} ({len(out_rows)} rows)")
    return path


def relations() -> None:
    """合并 12 癌种 pairwise 关系表到 实验二/字段关系/,每表带 dataset 列。"""
    REL_DIR.mkdir(parents=True, exist_ok=True)
    datasets = _rel_datasets()
    provenance: dict = {"generated_by":
                        "results_display/scripts/RSTATE_20261203_figures.py::relations",
                        "sources": [], "targets": {}, "anchors": {}, "checks": {}}
    missing_edges: dict[str, list[str]] = {"equal": [], "derivation": [],
                                           "center": []}

    for name in ("nodes", "edges"):
        out_rows: list[dict[str, str]] = []
        fieldnames = ["dataset"]
        for ds in datasets:
            src = SRC_REL / ds / f"{name}.csv"
            src_rows = read_csv(src)
            if src_rows and len(fieldnames) == 1:
                fieldnames += list(src_rows[0].keys())
            out_rows += [{"dataset": ds, **r} for r in src_rows]
            provenance["sources"].append(
                {"file": str(src.relative_to(ROOT)), "sha256": _src_hash(src),
                 "rows": len(src_rows)})
        target = _write_rel_table(f"{name}.csv", fieldnames, out_rows)
        provenance["targets"][f"{name}.csv"] = {
            "path": str(target.relative_to(ROOT)), "rows": len(out_rows),
            "sha256": _src_hash(target)}

    for name in ("equivalence_classes", "derivation_edges", "missing_pairs",
                 "missing_blocks", "center_fingerprints"):
        for ds in datasets:
            src = SRC_REL / ds / f"{name}.csv"
            src_rows = read_csv(src)
            provenance["sources"].append(
                {"file": str(src.relative_to(ROOT)), "sha256": _src_hash(src),
                 "rows": len(src_rows)})
    for name in ("supports.json", "structure.json"):
        for ds in datasets:
            src = SRC_REL / ds / name
            provenance["sources"].append(
                {"file": str(src.relative_to(ROOT)), "sha256": _src_hash(src)})

    def _edges_map(ds: str) -> dict[tuple[str, str], dict[str, str]]:
        return {(r["source"], r["target"]): r
                for r in read_csv(SRC_REL / ds / "edges.csv")}

    edge_maps = {ds: _edges_map(ds) for ds in datasets}

    equal_rows: list[dict[str, str]] = []
    for ds in datasets:
        edges = edge_maps[ds]
        for cls in read_csv(SRC_REL / ds / "equivalence_classes.csv"):
            members = json.loads(cls["nodes"])
            if len(members) < 2:
                continue
            members = sorted(members)
            for i in range(len(members)):
                for j in range(i + 1, len(members)):
                    left, right = members[i], members[j]
                    fwd = edges.get((left, right))
                    rev = edges.get((right, left))
                    if fwd is None or rev is None:
                        missing_edges["equal"].append(
                            f"{ds}:{cls['class_id']}:{left}|{right}")
                        continue
                    equal_rows.append({
                        "dataset": ds, "class_id": cls["class_id"],
                        "left": left, "right": right,
                        "support_id": fwd["support_id"],
                        "support_n": fwd["support_n"],
                        "coverage": fwd["coverage"],
                        "same_defined_support": fwd["same_defined_support"],
                        "F_left_right": fwd["F"], "s_left_right": fwd["s"],
                        "permutation_F_left_right": fwd["permutation_F"],
                        "status_left_right": fwd["status"],
                        "support_sufficient_left_right": fwd["support_sufficient"],
                        "min_state_count_left_right": fwd["min_state_count"],
                        "F_right_left": rev["F"], "s_right_left": rev["s"],
                        "permutation_F_right_left": rev["permutation_F"],
                        "status_right_left": rev["status"],
                        "support_sufficient_right_left": rev["support_sufficient"],
                        "min_state_count_right_left": rev["min_state_count"],
                    })
    target = _write_rel_table(
        "equal.csv",
        ["dataset", "class_id", "left", "right",
         "support_id", "support_n", "coverage", "same_defined_support",
         "F_left_right", "s_left_right", "permutation_F_left_right",
         "status_left_right", "support_sufficient_left_right",
         "min_state_count_left_right",
         "F_right_left", "s_right_left", "permutation_F_right_left",
         "status_right_left", "support_sufficient_right_left",
         "min_state_count_right_left"],
        equal_rows)
    provenance["targets"]["equal.csv"] = {
        "path": str(target.relative_to(ROOT)), "rows": len(equal_rows),
        "sha256": _src_hash(target)}

    eq_rows: list[dict[str, str]] = []
    for ds in datasets:
        for cls in read_csv(SRC_REL / ds / "equivalence_classes.csv"):
            members = json.loads(cls["nodes"])
            if len(members) < 2:
                continue
            for node in members:
                eq_rows.append({"dataset": ds, "class_id": cls["class_id"],
                                "node": node, "support_id": cls["support_id"]})
    target = _write_rel_table("equivalence_classes.csv",
                              ["dataset", "class_id", "node", "support_id"],
                              eq_rows)
    provenance["targets"]["equivalence_classes.csv"] = {
        "path": str(target.relative_to(ROOT)), "rows": len(eq_rows),
        "sha256": _src_hash(target)}

    der_rows: list[dict[str, str]] = []
    for ds in datasets:
        edges = edge_maps[ds]
        for r in read_csv(SRC_REL / ds / "derivation_edges.csv"):
            fwd = edges.get((r["source"], r["target"]))
            rev = edges.get((r["target"], r["source"]))
            if fwd is None or rev is None:
                missing_edges["derivation"].append(
                    f"{ds}:{r['source']}|{r['target']}")
                continue
            der_rows.append({
                "dataset": ds, "source": r["source"], "target": r["target"],
                "source_class": r["source_class"], "target_class": r["target_class"],
                "support_id": fwd["support_id"], "support_n": fwd["support_n"],
                "coverage": fwd["coverage"],
                "same_defined_support": fwd["same_defined_support"],
                "F_forward": fwd["F"], "s_forward": fwd["s"],
                "permutation_F_forward": fwd["permutation_F"],
                "status_forward": fwd["status"],
                "support_sufficient_forward": fwd["support_sufficient"],
                "min_state_count_forward": fwd["min_state_count"],
                "F_reverse": rev["F"], "s_reverse": rev["s"],
                "permutation_F_reverse": rev["permutation_F"],
                "status_reverse": rev["status"],
                "support_sufficient_reverse": rev["support_sufficient"],
                "min_state_count_reverse": rev["min_state_count"],
            })
    target = _write_rel_table(
        "derivation.csv",
        ["dataset", "source", "target", "source_class", "target_class",
         "support_id", "support_n", "coverage", "same_defined_support",
         "F_forward", "s_forward", "permutation_F_forward",
         "status_forward", "support_sufficient_forward", "min_state_count_forward",
         "F_reverse", "s_reverse", "permutation_F_reverse",
         "status_reverse", "support_sufficient_reverse", "min_state_count_reverse"],
        der_rows)
    provenance["targets"]["derivation.csv"] = {
        "path": str(target.relative_to(ROOT)), "rows": len(der_rows),
        "sha256": _src_hash(target)}

    co_rows: list[dict[str, str]] = []
    swaps = 0
    for ds in datasets:
        field_block: dict[str, str] = {}
        for b in read_csv(SRC_REL / ds / "missing_blocks.csv"):
            for field in json.loads(b["fields"]):
                field_block[field] = b["block_id"]
        for r in read_csv(SRC_REL / ds / "missing_pairs.csv"):
            r = dict(r)
            if r["right"] < r["left"]:
                r["left"], r["right"] = r["right"], r["left"]
                r["s_left_to_right"], r["s_right_to_left"] = \
                    r["s_right_to_left"], r["s_left_to_right"]
                r["variable_left"], r["variable_right"] = \
                    r["variable_right"], r["variable_left"]
                swaps += 1
            co_rows.append({
                "dataset": ds, "left": r["left"], "right": r["right"],
                "support_id": r["support_id"], "both_missing": r["both_missing"],
                "jaccard": r["jaccard"], "s_left_to_right": r["s_left_to_right"],
                "s_right_to_left": r["s_right_to_left"],
                "identical": r["identical"], "variable_left": r["variable_left"],
                "variable_right": r["variable_right"],
                "block_id": field_block[r["left"]]
                if r["left"] in field_block
                and field_block[r["left"]] == field_block.get(r["right"]) else "",
            })
    target = _write_rel_table(
        "co_missing.csv",
        ["dataset", "left", "right", "support_id", "both_missing", "jaccard",
         "s_left_to_right", "s_right_to_left", "identical",
         "variable_left", "variable_right", "block_id"],
        co_rows)
    provenance["targets"]["co_missing.csv"] = {
        "path": str(target.relative_to(ROOT)), "rows": len(co_rows),
        "sha256": _src_hash(target)}
    provenance["checks"]["co_missing_source_order_swaps"] = swaps

    center_rows: list[dict[str, str]] = []
    for ds in datasets:
        edges = edge_maps[ds]
        for r in read_csv(SRC_REL / ds / "center_fingerprints.csv"):
            rev = edges.get((r["target"], r["source"]))
            if rev is None:
                missing_edges["center"].append(f"{ds}:{r['source']}")
                continue
            center_rows.append({
                "dataset": ds, "node": r["source"], "tss_node": r["target"],
                "support_id": r["support_id"],
                "F_field_to_tss": r["F"], "s_field_to_tss": r["s"],
                "permutation_F_field_to_tss": r["permutation_F"],
                "status_field_to_tss": r["status"],
                "support_n": r["support_n"], "coverage": r["coverage"],
                "support_sufficient_field_to_tss": r["support_sufficient"],
                "same_defined_support_field_to_tss": r["same_defined_support"],
                "F_tss_to_field": rev["F"], "s_tss_to_field": rev["s"],
                "permutation_F_tss_to_field": rev["permutation_F"],
                "status_tss_to_field": rev["status"],
                "support_id_tss_to_field": rev["support_id"],
                "support_n_tss_to_field": rev["support_n"],
                "coverage_tss_to_field": rev["coverage"],
                "support_sufficient_tss_to_field": rev["support_sufficient"],
                "same_defined_support_tss_to_field": rev["same_defined_support"],
                "min_state_count_tss_to_field": rev["min_state_count"],
            })
    target = _write_rel_table(
        "center.csv",
        ["dataset", "node", "tss_node", "support_id",
         "F_field_to_tss", "s_field_to_tss", "permutation_F_field_to_tss",
         "status_field_to_tss", "support_n", "coverage",
         "support_sufficient_field_to_tss", "same_defined_support_field_to_tss",
         "F_tss_to_field", "s_tss_to_field", "permutation_F_tss_to_field",
         "status_tss_to_field", "support_id_tss_to_field",
         "support_n_tss_to_field", "coverage_tss_to_field",
         "support_sufficient_tss_to_field", "same_defined_support_tss_to_field",
         "min_state_count_tss_to_field"],
        center_rows)
    provenance["targets"]["center.csv"] = {
        "path": str(target.relative_to(ROOT)), "rows": len(center_rows),
        "sha256": _src_hash(target)}

    n_classes = 0
    for ds in datasets:
        for cls in read_csv(SRC_REL / ds / "equivalence_classes.csv"):
            if len(json.loads(cls["nodes"])) >= 2:
                n_classes += 1
    n_blocks = sum(
        len(read_csv(SRC_REL / ds / "missing_blocks.csv")) for ds in datasets)
    provenance["anchors"] = {
        "directed_edges": len(read_csv(REL_DIR / "edges.csv")),
        "non_singleton_classes": n_classes,
        "equal_pairs": len(equal_rows),
        "derivation_edges": len(der_rows),
        "missing_blocks": n_blocks,
        "co_missing_pairs": len(co_rows),
        "center_nodes": len(center_rows),
    }

    # 读回核对:写出的合并表 vs 源表(独立重读,非构建用映射)
    fresh_edges = {ds: _edges_map(ds) for ds in datasets}
    checks: dict[str, bool] = {}
    nodes = read_csv(REL_DIR / "nodes.csv")
    edges = read_csv(REL_DIR / "edges.csv")
    checks["nodes_unique"] = len({(r["dataset"], r["node"]) for r in nodes}) == len(nodes)
    checks["edges_unique"] = len({(r["dataset"], r["source"], r["target"])
                                  for r in edges}) == len(edges)
    checks["equal_unique"] = len({(r["dataset"], r["class_id"], r["left"], r["right"])
                                  for r in equal_rows}) == len(equal_rows)
    checks["co_missing_unique"] = len({(r["dataset"], r["left"], r["right"])
                                       for r in co_rows}) == len(co_rows)
    checks["derivation_unique"] = len({(r["dataset"], r["source"], r["target"])
                                       for r in der_rows}) == len(der_rows)
    src_edges = {(ds, r["source"], r["target"], r["F"], r["s"],
                  r["permutation_F"], r["status"])
                 for ds in datasets for r in read_csv(SRC_REL / ds / "edges.csv")}
    out_edges = {(r["dataset"], r["source"], r["target"], r["F"], r["s"],
                  r["permutation_F"], r["status"]) for r in edges}
    checks["edges_value_identity"] = src_edges == out_edges
    src_nodes = {(ds, r["node"], r["field"], r["category"], r["n_states"],
                  r["representation"])
                 for ds in datasets for r in read_csv(SRC_REL / ds / "nodes.csv")}
    out_nodes = {(r["dataset"], r["node"], r["field"], r["category"],
                  r["n_states"], r["representation"]) for r in nodes}
    checks["nodes_value_identity"] = src_nodes == out_nodes

    def _match(row: dict[str, str], edge: dict[str, str],
               prefix: str) -> bool:
        return (row[f"F_{prefix}"], row[f"s_{prefix}"],
                row[f"permutation_F_{prefix}"], row[f"status_{prefix}"],
                row[f"support_sufficient_{prefix}"],
                row[f"min_state_count_{prefix}"]) == \
               (edge["F"], edge["s"], edge["permutation_F"], edge["status"],
                edge["support_sufficient"], edge["min_state_count"])

    eq_written = read_csv(REL_DIR / "equal.csv")
    eq_errs = []
    for row in eq_written:
        ds = row["dataset"]
        fwd = fresh_edges[ds].get((row["left"], row["right"]))
        rev = fresh_edges[ds].get((row["right"], row["left"]))
        if fwd is None or rev is None:
            eq_errs.append(f"{ds}:{row['left']}|{row['right']}:missing")
            continue
        if not _match(row, fwd, "left_right") or not _match(row, rev, "right_left"):
            eq_errs.append(f"{ds}:{row['left']}|{row['right']}:value")
        if fwd["support_id"] != rev["support_id"]:
            eq_errs.append(f"{ds}:{row['left']}|{row['right']}:support_id")
    checks["equal_bidirectional_raw_match"] = not eq_errs

    der_written = read_csv(REL_DIR / "derivation.csv")
    der_errs = []
    for row in der_written:
        ds = row["dataset"]
        fwd = fresh_edges[ds].get((row["source"], row["target"]))
        rev = fresh_edges[ds].get((row["target"], row["source"]))
        if fwd is None or rev is None:
            der_errs.append(f"{ds}:{row['source']}|{row['target']}:missing")
            continue
        if not _match(row, fwd, "forward") or not _match(row, rev, "reverse"):
            der_errs.append(f"{ds}:{row['source']}|{row['target']}:value")
    checks["derivation_bidirectional_raw_match"] = not der_errs

    center_written = read_csv(REL_DIR / "center.csv")
    center_errs = []
    for row in center_written:
        ds = row["dataset"]
        fp = {(r["source"], r["target"]): r
              for r in read_csv(SRC_REL / ds / "center_fingerprints.csv")}
        fwd = fp.get((row["node"], row["tss_node"]))
        rev = fresh_edges[ds].get((row["tss_node"], row["node"]))
        if fwd is None or rev is None:
            center_errs.append(f"{ds}:{row['node']}:missing")
            continue
        if (row["F_field_to_tss"], row["s_field_to_tss"],
                row["permutation_F_field_to_tss"], row["status_field_to_tss"]) != \
                (fwd["F"], fwd["s"], fwd["permutation_F"], fwd["status"]):
            center_errs.append(f"{ds}:{row['node']}:forward_value")
        if (row["F_tss_to_field"], row["s_tss_to_field"],
                row["permutation_F_tss_to_field"], row["status_tss_to_field"]) != \
                (rev["F"], rev["s"], rev["permutation_F"], rev["status"]):
            center_errs.append(f"{ds}:{row['node']}:reverse_value")
        if row["status_tss_to_field"] != rev["status"] or \
                row["support_sufficient_tss_to_field"] != rev["support_sufficient"]:
            center_errs.append(f"{ds}:{row['node']}:reverse_support")
    checks["center_bidirectional_raw_match"] = not center_errs

    co_written = read_csv(REL_DIR / "co_missing.csv")
    src_pairs = {}
    for ds in datasets:
        src_pairs[ds] = {(r["left"], r["right"]): r
                         for r in read_csv(SRC_REL / ds / "missing_pairs.csv")}
    block_fields = {}
    for ds in datasets:
        block_fields[ds] = {}
        for b in read_csv(SRC_REL / ds / "missing_blocks.csv"):
            block_fields[ds][b["block_id"]] = set(json.loads(b["fields"]))
    co_errs = []
    for row in co_written:
        ds = row["dataset"]
        src = src_pairs[ds].get((row["left"], row["right"]))
        if src is None:
            flipped = src_pairs[ds].get((row["right"], row["left"]))
            if flipped is None:
                co_errs.append(f"{ds}:{row['left']}|{row['right']}:missing")
                continue
            if (row["s_left_to_right"], row["s_right_to_left"]) != \
                    (flipped["s_right_to_left"], flipped["s_left_to_right"]) or \
                    (row["variable_left"], row["variable_right"]) != \
                    (flipped["variable_right"], flipped["variable_left"]):
                co_errs.append(f"{ds}:{row['left']}|{row['right']}:swap_value")
        elif (row["s_left_to_right"], row["s_right_to_left"]) != \
                (src["s_left_to_right"], src["s_right_to_left"]) or \
                (row["variable_left"], row["variable_right"]) != \
                (src["variable_left"], src["variable_right"]):
            co_errs.append(f"{ds}:{row['left']}|{row['right']}:value")
        if row["block_id"]:
            block = block_fields[ds].get(row["block_id"], set())
            if row["identical"] != "True" or row["left"] not in block \
                    or row["right"] not in block:
                co_errs.append(f"{ds}:{row['left']}|{row['right']}:block_id")
    checks["co_missing_source_and_block_match"] = not co_errs

    provenance["checks"].update(checks)
    provenance["checks"]["missing_required_edges"] = dict(missing_edges)
    provenance["checks"]["error_details"] = {
        "equal": eq_errs, "derivation": der_errs,
        "center": center_errs, "co_missing": co_errs}

    prov_path = REL_DIR / "provenance.json"
    prov_path.write_text(json.dumps(provenance, ensure_ascii=False, indent=2),
                         encoding="utf-8")
    print(f"wrote {prov_path.relative_to(ROOT)}")
    print("anchors:", provenance["anchors"])
    print("checks:", {k: v for k, v in provenance["checks"].items()
                      if k != "error_details"})

    failed = (not all(checks.values())
              or any(missing_edges.values())
              or eq_errs or der_errs or center_errs or co_errs)
    if failed:
        print("RELATION CHECKS FAILED:")
        for key, value in provenance["checks"]["error_details"].items():
            if value:
                print(f"  {key}: {value[:10]}")
        sys.exit(1)


# ---------------------------------------------------------------- 管理字段专题
MGMT_DIR = EXP2 / "管理字段"
M_SOLO = ROOT / "results" / "m_solo_cindex_20261203"
KM_SRC = ROOT / "results" / "m_management_km_20261203"
DATASET_ORDER = ["TCGA-BLCA", "TCGA-GBM", "TCGA-HNSC", "TCGA-KIRC", "TCGA-LAML",
                 "TCGA-LUAD", "TCGA-LUSC", "TCGA-OV", "TCGA-PAAD", "TCGA-SKCM",
                 "TCGA-STAD", "TCGA_LIHC"]
# 全部 70 单元的共同训练/分箱协议(与 KM 索引 30 行 display_protocol 逐字一致,
# 亦为 results/management_display_manifest_20261203.md §2 的 M solo 协议)
M_SOLO_PROTOCOL = ("M solo mlp_clinic_flatten + CONCH prompt_rv rv2; "
                   "seed0/12 epochs/fixed epoch12/5 folds; "
                   "binning original full-label (user ruling)")


def management() -> None:
    """M 单变量 + 管理字段 KM + TSS 中心整理合并专题(展示层,不重训)。"""
    MGMT_DIR.mkdir(parents=True, exist_ok=True)
    solo = read_csv(M_SOLO / "summary" / "m_solo_cindex_results.csv")
    km = read_csv(KM_SRC / "index.csv")
    tss = read_csv(M_SOLO / "center_cindex" / "tss_center_cindex.csv")
    folds = read_csv(M_SOLO / "summary" / "fold_cindex.csv")
    km_map = {(r["dataset"], r["field_path"]): r for r in km}
    policy = "field-pool-inventory-2026-12-02-rstate"

    main_cols = ["dataset", "field_path", "category", "support_flag", "support_n",
                 "split_patients", "events_total", "value_unique_count",
                 "v_available", "r_available", "mean_c", "sd_c", "ci_low", "ci_high",
                 "c_minus_0_5", "status", "n_folds", "fold_c",
                 "is_tss", "km_status", "km_files", "km_pdf",
                 "inventory_policy_version", "display_protocol", "notes",
                 "run_name", "result_dir", "bank_fp", "content_sha256"]
    main_rows: list[dict[str, str]] = []
    for r in solo:
        key = (r["dataset"], r["field_path"])
        k = km_map.get(key, {})
        has_km = key in km_map
        km_files = k.get("km_files", "")
        notes = (r["notes"] or "").strip()
        if k.get("notes"):
            notes = (notes + "；" + k["notes"]).strip("；")
        main_rows.append({
            "dataset": r["dataset"], "field_path": r["field_path"],
            "category": r["category"], "support_flag": r["support_flag"],
            "support_n": r["support_n"], "split_patients": r["split_patients"],
            "events_total": r["events_total"],
            "value_unique_count": r["value_unique_count"],
            "v_available": r["v_available"], "r_available": r["r_available"],
            "mean_c": r["mean_c"], "sd_c": r["sd_c"],
            "ci_low": r["ci_low"], "ci_high": r["ci_high"],
            "c_minus_0_5": r["c_minus_0_5"], "status": r["status"],
            "n_folds": r["n_folds"], "fold_c": r["fold_c"],
            "is_tss": "True" if r["field_path"] == "field_signal_03_tss_code"
            else "False",
            "km_status": ("已出图" if km_files else "待分组") if has_km else "无KM计划",
            "km_files": km_files, "km_pdf": k.get("pdf", ""),
            "inventory_policy_version": k.get("inventory_policy_version", policy),
            "display_protocol": k.get("display_protocol") or M_SOLO_PROTOCOL,
            "notes": notes,
            "run_name": r["run_name"], "result_dir": r["result_dir"],
            "bank_fp": r["bank_fp"], "content_sha256": r["content_sha256"],
        })
    _write_rel_table("管理字段_主表.csv", main_cols, main_rows, MGMT_DIR)
    _write_rel_table("KM_索引.csv", list(km[0].keys()), km, MGMT_DIR)
    _write_rel_table("TSS_中心整理.csv", list(tss[0].keys()), tss, MGMT_DIR)

    # 校验:任何负例(缺失/重复/不一致)即失败退出,不静默继续
    checks: dict[str, bool] = {}
    keys_main = {(r["dataset"], r["field_path"]) for r in main_rows}
    keys_tss = {(r["dataset"], r["field_path"]) for r in tss}
    keys_km = {(r["dataset"], r["field_path"]) for r in km}
    checks["main_70_unique"] = len(main_rows) == 70 and len(keys_main) == 70
    checks["tss_11_subset"] = len(tss) == 11 and keys_tss <= keys_main
    checks["km_30_subset_of_main"] = len(km) == 30 and keys_km <= keys_main
    checks["km_plotted_28_pending_2"] = (
        sum(1 for r in km if r["km_files"]) == 28
        and sum(1 for r in km if not r["km_files"]) == 2)
    checks["km_protocol_columns"] = all(
        r["inventory_policy_version"] and r["display_protocol"] for r in km)
    checks["protocol_non_empty_70"] = all(
        r["display_protocol"] and r["inventory_policy_version"]
        for r in main_rows)
    checks["fold_rows_350"] = len(folds) == 350
    checks["constant_risk_folds_60"] = (
        sum(1 for r in folds if r["constant_risk"] == "True") == 60)
    fold_keys = {(r["dataset"], r["field_path"], int(r["fold"])) for r in folds}
    checks["fold_keys_exact_no_dup"] = (
        len(fold_keys) == 350
        and fold_keys == {(*key, f) for key in keys_main for f in range(5)})
    src_map = {(r["dataset"], r["field_path"]): r for r in solo}
    value_errs = []
    for r in main_rows:
        s = src_map[(r["dataset"], r["field_path"])]
        for col in ("mean_c", "sd_c", "ci_low", "ci_high", "c_minus_0_5",
                    "status", "support_n", "events_total"):
            if r[col] != s[col]:
                value_errs.append((r["dataset"], r["field_path"], col))
    checks["main_value_identity_vs_source"] = not value_errs
    missing_km_join = keys_km - keys_main
    checks["km_join_no_missing"] = not missing_km_join
    km_missing_pointers: list[str] = []
    for r in km:
        for col in ("km_files", "pdf", "groups_csv", "group_stats_csv",
                    "km_data_csv", "at_risk_csv"):
            for p in r[col].split(";"):
                p = p.strip()
                if p and not (ROOT / p).exists():
                    km_missing_pointers.append(p)
    checks["km_pointers_exist"] = not km_missing_pointers
    main_map = {(r["dataset"], r["field_path"]): r for r in main_rows}
    tss_errs = []
    for r in tss:
        m = main_map.get((r["dataset"], r["field_path"]))
        if m is None:
            tss_errs.append((r["dataset"], "missing_in_main"))
            continue
        for col in ("mean_c", "ci_low", "ci_high"):
            if abs(float(r[col]) - float(m[col])) > 1e-12:
                tss_errs.append((r["dataset"], col))
    checks["tss_scores_match_main_1e-12"] = not tss_errs
    order = sorted(main_rows, key=lambda r: (
        DATASET_ORDER.index(r["dataset"]) if r["dataset"] in DATASET_ORDER else 99,
        r["field_path"]))
    forest_labels = [f"{r['dataset'].replace('TCGA-', '').replace('TCGA_', '')} "
                     f"{r['field_path']}" for r in order]
    checks["forest_labels_unique_70"] = len(set(forest_labels)) == 70
    heat_labels: list[str] = []
    seen_labels: set[str] = set()
    for r in order:
        base = (f"{r['dataset'].replace('TCGA-', '').replace('TCGA_', '')} "
                f"{r['field_path'].rsplit('.', 1)[-1]}")
        label = base
        suffix = 2
        while label in seen_labels:
            label = f"{base}#{suffix}"
            suffix += 1
        seen_labels.add(label)
        heat_labels.append(label)
    checks["heatmap_labels_unique_70"] = len(set(heat_labels)) == 70
    if not all(checks.values()):
        print("MANAGEMENT CHECKS FAILED:")
        print("  value_errs:", value_errs[:5])
        print("  km_missing_pointers:", km_missing_pointers[:5])
        print("  tss_errs:", tss_errs[:5])
        print("  missing_km_join:", sorted(missing_km_join)[:5])
        for key, ok in checks.items():
            if not ok:
                print(f"  FAIL {key}")
        sys.exit(1)

    # 图 1:M 主森林图
    fig, ax = plt.subplots(figsize=(14.5, 17.5))
    y_positions = np.arange(len(order))
    status_color = {"有超过界值的预测作用": BLUE, "反向表现": ORANGE, "不确定": GRAY}
    for index, r in enumerate(order):
        mean, lo, hi = float(r["mean_c"]), float(r["ci_low"]), float(r["ci_high"])
        color = status_color.get(r["status"], INK2)
        hollow = r["support_flag"] in ("insufficient", "low")
        marker = "D" if r["is_tss"] == "True" else "o"
        ax.errorbar(mean, index, xerr=[[mean - lo], [hi - mean]], fmt="none",
                    ecolor=color, elinewidth=1.0, capsize=2.0, capthick=0.8,
                    alpha=0.85, zorder=2)
        ax.scatter([mean], [index], s=30, color=color, marker=marker,
                   facecolors="none" if hollow else color,
                   edgecolors=color, linewidths=1.1, zorder=3)
    ax.axvline(0.5, color=INK2, linestyle=(0, (4, 4)), linewidth=1.0)
    ax.axvspan(0.495, 0.505, color=GRAY, alpha=0.10, linewidth=0)
    ax.set_yticks(y_positions)
    ax.set_yticklabels(forest_labels, fontsize=7.0)
    ax.invert_yaxis()
    ax.set_xlim(0.34, 0.72)
    ax.set_xlabel("C-index（点=5 折等权均值；误差=固定预测、折内事件/删失分层的"
                  "患者 bootstrap 2000 次，2.5/97.5 分位）")
    ax.set_title("实验二 管理字段研究对照：M 单字段 C（70 单元，mlp+CONCH prompt_rv，"
                 "固定第 12 轮，5 折；逐单元区间，非全局确认性结论）",
                 fontsize=12, fontweight="bold", color=INK, pad=10)
    handles = [Line2D([0], [0], marker="o", linestyle="", color=color,
                      label=f"{label}（n={sum(1 for r in order if r['status'] == label)}）")
               for label, color in status_color.items()]
    handles += [Line2D([0], [0], marker="D", linestyle="", color=INK,
                       markerfacecolor="none", label="TSS 单元（◆）"),
                Line2D([0], [0], marker="o", linestyle="", color=INK,
                       markerfacecolor="none", label="低支持/不足（空心）")]
    ax.legend(handles=handles, loc="center left",
              bbox_to_anchor=(1.005, 0.5), fontsize=8.5, ncol=1)
    clean_axes(ax, "x")
    save(fig, MGMT_DIR / "Main_M_森林图.png")

    # 图 2:逐折热图(70×5)
    fold_map = {(r["dataset"], r["field_path"], int(r["fold"])): r for r in folds}
    matrix = np.full((len(order), 5), np.nan)
    const = np.zeros((len(order), 5), dtype=bool)
    for i, r in enumerate(order):
        for f in range(5):
            row = fold_map.get((r["dataset"], r["field_path"], f))
            if row is not None:
                matrix[i, f] = float(row["c_index"])
                const[i, f] = row["constant_risk"] == "True"
    fig, ax = plt.subplots(figsize=(9.5, 17.5))
    image = ax.imshow(matrix, aspect="auto", cmap="Blues", vmin=0.35, vmax=0.75)
    ax.set_xticks(np.arange(5))
    ax.set_xticklabels([f"fold {f}" for f in range(5)], fontsize=9)
    ax.set_yticks(np.arange(len(order)))
    ax.set_yticklabels(heat_labels, fontsize=6.4)
    for i in range(len(order)):
        for f in range(5):
            if np.isfinite(matrix[i, f]):
                ax.text(f, i, f"{matrix[i, f]:.2f}" + ("×" if const[i, f] else ""),
                        ha="center", va="center", fontsize=5.8,
                        color="#ffffff" if matrix[i, f] >= 0.62 else INK)
    ax.set_title("附：M 单字段逐折 C（×=常数风险折，共 60 折；"
                 "行按 dataset+field_path 排序，完整 ID 按 dataset+field_path "
                 "与主表连接，不以行序对齐）",
                 fontsize=11, fontweight="bold", color=INK, pad=10)
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    colorbar = fig.colorbar(image, ax=ax, fraction=0.03, pad=0.02)
    colorbar.set_label("C-index", color=INK2, fontsize=9)
    colorbar.ax.tick_params(length=0, labelsize=8, colors=INK2)
    colorbar.outline.set_visible(False)
    save(fig, MGMT_DIR / "Appx_M_逐折热图.png")

    # 图 3:TSS 子面板(森林 + 中心规模/内部核查)
    tss_order = sorted(tss, key=lambda r: (
        DATASET_ORDER.index(r["dataset"]) if r["dataset"] in DATASET_ORDER else 99,
        r["field_path"]))
    fig, (ax_left, ax_right) = plt.subplots(
        1, 2, figsize=(16.5, 6.2), gridspec_kw={"width_ratios": [1.25, 1.15]})
    y = np.arange(len(tss_order))
    for yi, r in enumerate(tss_order):
        mean, lo, hi = float(r["mean_c"]), float(r["ci_low"]), float(r["ci_high"])
        color = status_color.get(r["status"], INK2)
        ax_left.errorbar(mean, yi, xerr=[[mean - lo], [hi - mean]], fmt="none",
                         ecolor=color, elinewidth=1.0, capsize=2.0, capthick=0.8)
        ax_left.scatter([mean], [yi], s=34, color=color, marker="D", zorder=3)
    ax_left.axvline(0.5, color=INK2, linestyle=(0, (4, 4)), linewidth=1.0)
    ax_left.axvspan(0.495, 0.505, color=GRAY, alpha=0.10, linewidth=0)
    ax_left.set_yticks(y)
    ax_left.set_yticklabels(
        [f"{r['dataset'].replace('TCGA-', '').replace('TCGA_', '')} "
         f"（{r['n_centers']} 中心）" for r in tss_order], fontsize=9)
    ax_left.invert_yaxis()
    ax_left.set_xlim(0.40, 0.72)
    ax_left.set_xlabel("C-index（同一预测的 5 折均值与 95% CI，非新训练）")
    ax_left.set_title("TSS 单元（11，为 70 主表子集，不双计）",
                      fontsize=11, color=INK)
    clean_axes(ax_left, "x")

    x = np.arange(len(tss_order))
    width = 0.26
    ax_right.bar(x - width, [int(r["n_centers"]) for r in tss_order], width=width,
                 color=BLUE, label="中心数")
    ax_right.bar(x, [int(r["n_centers_lt5"]) for r in tss_order], width=width,
                 color=ORANGE, label="n<5 中心")
    ax_right.bar(x + width, [int(r["single_patient_centers"]) for r in tss_order],
                 width=width, color=GRAY, label="n=1 中心")
    ax_right.set_xticks(x)
    ax_right.set_xticklabels(
        [r["dataset"].replace("TCGA-", "").replace("TCGA_", "") for r in tss_order],
        fontsize=9)
    ax_right.set_xlabel("癌种")
    ax_right.set_ylabel("中心数")
    ax_right.set_title("中心样本规模（296 中心，118 个 n<5 保留；不画中心排名）",
                       fontsize=11, color=INK)
    ax_right.legend(fontsize=8, ncol=3, loc="upper right")
    clean_axes(ax_right, "y")
    fig.suptitle("TSS 专题：单字段预测（左，复用主表同一预测，非新训练）"
                 "与中心样本规模（右）", fontsize=12.5, fontweight="bold",
                 color=INK, y=1.02)
    fig.text(0.5, 0.005,
             "中心内部核查（详表 TSS_中心整理.csv）：同折同中心模型输入相同，"
             "常数风险且有可比较对时中心内 C 恒为 0.5（533/1024 组），"
             "无可比较对不可估计（491/1024：n<2 311、全删失 149、comparable=0 31），"
             "非常数风险组 0——核查项，不是第二个性能发现；"
             "LAML 全中心同码无 TSS 单元，不补 0.5",
             ha="center", fontsize=8.5, color=INK2)
    save(fig, MGMT_DIR / "TSS_中心规模与核查.png")

    # provenance(图生成后写,含 targets 内容哈希)
    target_files = ["管理字段_主表.csv", "KM_索引.csv", "TSS_中心整理.csv",
                    "Main_M_森林图.png", "Appx_M_逐折热图.png",
                    "TSS_中心规模与核查.png"]
    provenance = {
        "generated_by": "results_display/scripts/RSTATE_20261203_figures.py::management",
        "sources": [
            {"file": str((M_SOLO / "summary" / "m_solo_cindex_results.csv").relative_to(ROOT)),
             "sha256": _src_hash(M_SOLO / "summary" / "m_solo_cindex_results.csv")},
            {"file": str((M_SOLO / "summary" / "fold_cindex.csv").relative_to(ROOT)),
             "sha256": _src_hash(M_SOLO / "summary" / "fold_cindex.csv")},
            {"file": str((KM_SRC / "index.csv").relative_to(ROOT)),
             "sha256": _src_hash(KM_SRC / "index.csv")},
            {"file": str((M_SOLO / "center_cindex" / "tss_center_cindex.csv").relative_to(ROOT)),
             "sha256": _src_hash(M_SOLO / "center_cindex" / "tss_center_cindex.csv")},
            {"file": str((M_SOLO / "center_cindex" / "verification.json").relative_to(ROOT)),
             "sha256": _src_hash(M_SOLO / "center_cindex" / "verification.json")},
            {"file": "results/management_display_manifest_20261203.md",
             "sha256": _src_hash(ROOT / "results" / "management_display_manifest_20261203.md"),
             "role": "display protocol manifest (M solo protocol source)"},
            {"file": str((M_SOLO / "summary" / "summary.json").relative_to(ROOT)),
             "sha256": _src_hash(M_SOLO / "summary" / "summary.json"),
             "role": "70-unit verification summary"},
        ],
        "targets": {name: {"path": str((MGMT_DIR / name).relative_to(ROOT)),
                           "sha256": _src_hash(MGMT_DIR / name)}
                    for name in target_files},
        "checks": checks,
        "protocol_note": "主表 display_protocol 非空 70/70:30 行来自 KM 索引,"
                         "40 行填入与 KM 30 行逐字一致的 M solo 共同协议"
                         "(management_display_manifest_20261203.md §2)",
        "anchors": {
            "main_units": len(main_rows), "km_plans": len(km),
            "km_plotted": sum(1 for r in km if r["km_files"]),
            "km_pending": sum(1 for r in km if not r["km_files"]),
            "tss_units": len(tss), "fold_rows": len(folds),
            "constant_risk_folds": sum(1 for r in folds if r["constant_risk"] == "True"),
            "centers_total": sum(int(r["n_centers"]) for r in tss),
            "centers_lt5": sum(int(r["n_centers_lt5"]) for r in tss),
            "within_center_half_groups": sum(
                int(r["within_center_c_half_groups"]) for r in tss),
            "within_center_not_estimable_groups": sum(
                int(r["within_center_not_estimable_groups"]) for r in tss),
        },
    }
    prov_path = MGMT_DIR / "provenance.json"
    prov_path.write_text(json.dumps(provenance, ensure_ascii=False, indent=2),
                         encoding="utf-8")
    print(f"wrote {prov_path.relative_to(ROOT)}")
    print("management anchors:", provenance["anchors"])
    print("management checks:", checks)


def main() -> None:
    setup_style()
    relations()
    management()
    rows1 = read_csv(EXP1 / "字段规模_逐癌种.csv")
    exp1_main(rows1)
    exp1_appx_cohort(rows1)
    exp1_coverage_profile(rows1)
    exp1_field_family_coverage(rows1)
    exp1_appx_quality(rows1)
    rows_s = read_csv(EXP2 / "纯结构_逐癌种.csv")
    exp2_structure_main(rows_s)
    exp2_structure_appx(rows_s)
    rows_f = read_csv(EXP2 / "FULL_逐癌种_逐模型_5折.csv")
    exp2_full_main(rows_f)
    exp2_full_heatmap(rows_f)
    exp2_full_fold_distribution(rows_f)


if __name__ == "__main__":
    main()
