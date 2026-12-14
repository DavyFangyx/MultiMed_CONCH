#!/usr/bin/env python3
"""实验二 问题一 展示层（2026-12-12）：32 癌种字段/读出列两两双向结构。

只读 results/experiment2_structure_20261212/ 的 pairwise 产物；不重算、不训练、
不改阈值。旧展示目录 20261205 已由用户改名为 _backup，本脚本只读其样式，
不写入。输出布局沿用经典图式：Main_ 主图主表、逐癌种/、补充材料/、README.md，
并写入展示根目录 结果索引.csv。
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
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "results" / "experiment2_structure_20261212"
OUT = ROOT / "results_display" / "字段研究_完整结果_20261212" / "01_字段双向结构"
INDEX_PATH = ROOT / "results_display" / "字段研究_完整结果_20261212" / "结果索引.csv"
THRESH = 0.95

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK2 = "#52514e"
GRID = "#d9d8d4"
GRAY = "#b8b7b2"
BAND = "#e3ecf7"
BAND_CORNER = "#c9dcf2"

PALETTE = (list(plt.get_cmap("tab20").colors)
           + list(plt.get_cmap("tab20b").colors)[:8]
           + list(plt.get_cmap("tab20c").colors)[:4])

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
    with path.open(encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def write_csv(path: Path, rows: list[dict], columns: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=columns, lineterminator="\n",
                                extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def fnum(value: str) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def short(dataset: str) -> str:
    return dataset.replace("TCGA-", "").replace("TCGA_", "")


def save(fig, path: Path, step: str, question: str, model: str = "—",
         cancer: str = "—") -> None:
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    rel = path.relative_to(ROOT)
    INDEX.append([step, question, str(rel), model, cancer, "complete"])
    print(f"wrote {rel}")


def clean_axes(ax) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.grid(True, alpha=0.6, linewidth=0.8, color=GRID)
    ax.tick_params(length=0)


def plane_frame(ax, lo: float, hi: float) -> None:
    if not np.isfinite(lo) or not np.isfinite(hi) or hi - lo < 1e-9:
        lo, hi = -0.1, 1.1
    hi = max(hi, THRESH + 0.02)
    lo = min(lo, -0.01)
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_aspect("equal")
    ax.axvspan(THRESH, hi, color=BAND, alpha=0.8, linewidth=0, zorder=0)
    ax.axhspan(THRESH, hi, color=BAND, alpha=0.8, linewidth=0, zorder=0)
    ax.axvspan(THRESH, hi, ymin=(THRESH - lo) / (hi - lo), ymax=1.0,
               color=BAND_CORNER, alpha=0.8, linewidth=0, zorder=0)
    ax.plot([lo, hi], [lo, hi], color=INK2, linestyle=(0, (5, 5)),
            linewidth=0.8, zorder=1)
    ax.axvline(THRESH, color=INK2, linestyle=(0, (3, 4)), linewidth=0.8, zorder=1)
    ax.axhline(THRESH, color=INK2, linestyle=(0, (3, 4)), linewidth=0.8, zorder=1)
    ax.text((THRESH + hi) / 2, (THRESH + hi) / 2, "角区：\n双向强依赖候选",
            fontsize=8, color=INK2, ha="center", va="center")
    ax.set_xlabel("s(A→B)")
    ax.set_ylabel("s(B→A)")


def load_dataset(dataset: str):
    target = BASE / "pairwise" / dataset / dataset
    edges = read_csv(target / "edges.csv")
    nodes = read_csv(target / "nodes.csv")
    classes = read_csv(target / "equivalence_classes.csv")
    structure = json.loads((target / "structure.json").read_text(encoding="utf-8"))
    lookup = {(row["source"], row["target"]): row for row in edges}
    class_of, class_size = {}, {}
    for row in classes:
        members = json.loads(row["nodes"])
        for member in members:
            class_of[member] = row["class_id"]
            class_size[member] = len(members)
    return dict(edges=edges, nodes=nodes, classes=classes,
                structure=structure, lookup=lookup,
                class_of=class_of, class_size=class_size)


def pair_units(loaded, kind: str) -> tuple[list[dict], int]:
    """One record per unordered node pair; x=s(A→B), y=s(B→A)."""
    units, undefined = [], 0
    for row in loaded["edges"]:
        source, target = row["source"], row["target"]
        sc = source.rsplit(":", 1)[1]
        tc = target.rsplit(":", 1)[1]
        if kind == "RR":
            if not (sc == "R" and tc == "R" and source < target):
                continue
        elif kind == "VV":
            if not (sc == "V" and tc == "V" and source < target):
                continue
        else:  # cross channel: keep the R→V orientation only
            if not (sc == "R" and tc == "V"):
                continue
        reverse = loaded["lookup"][(target, source)]
        x, y = fnum(row["s"]), fnum(reverse["s"])
        if x is None or y is None:
            undefined += 1
            continue
        strict = (loaded["class_size"].get(source, 0) > 1
                  and loaded["class_of"].get(source) == loaded["class_of"].get(target))
        suff_ab = row["support_sufficient"] == "True"
        suff_ba = reverse["support_sufficient"] == "True"
        units.append(dict(
            a=source, b=target, x=x, y=y,
            f_ab=fnum(row["F"]), f_ba=fnum(reverse["F"]),
            s_ab=x, s_ba=y,
            support_n=int(row["support_n"]),
            coverage=fnum(row["coverage"]),
            suff=suff_ab and suff_ba,
            strict=strict,
            strong_both=(not strict and suff_ab and suff_ba
                         and x >= THRESH and y >= THRESH),
            one_side=(suff_ab and x >= THRESH) or (suff_ba and y >= THRESH),
        ))
    return units, undefined


def scatter_units(ax, units: list[dict], sizes: dict[str, int]) -> None:
    for unit in units:
        if unit["strict"]:
            marker, key = "s", "strict"
        elif unit["strong_both"]:
            marker, key = "D", "strong_both"
        elif unit["one_side"]:
            marker, key = "^", "one_side"
        else:
            marker, key = "o", "rest"
        filled = unit["suff"]
        ax.scatter(unit["x"], unit["y"], s=sizes[key], marker=marker,
                   color=INK if key != "rest" else GRAY,
                   facecolors=(INK if key != "rest" else GRAY) if filled else "none",
                   linewidths=0.8 if not filled else 0, zorder=3 if key != "rest" else 2,
                   alpha=0.9 if key != "rest" else 0.8)


def limits_for(units: list[dict]) -> tuple[float, float]:
    values = [v for unit in units for v in (unit["x"], unit["y"])]
    if not values:
        return -0.1, 1.1
    lo, hi = min(values), max(values)
    pad = (hi - lo) * 0.04 or 0.01
    return lo - pad, hi + pad


def step01(loaded_by_ds: dict[str, dict], datasets: list[str]) -> None:
    d = OUT
    # Main faceted VV and RR overviews
    for kind, title, name in (
            ("VV", "32 癌种 VV 取值关系总览（0.95 边带/角区为候选参照）", "Main_01_双向结构_VV分面.png"),
            ("RR", "32 癌种 RR 记录关系总览（并列补充）", "Main_01_双向结构_RR分面.png")):
        fig, axes = plt.subplots(4, 8, figsize=(30, 15.5))
        for ax, dataset in zip(axes.ravel(), datasets):
            units, undefined = pair_units(loaded_by_ds[dataset], kind)
            lo, hi = limits_for(units)
            plane_frame(ax, lo, hi)
            scatter_units(ax, units, dict(strict=22, strong_both=20, one_side=15, rest=7))
            ax.set_title(f"{short(dataset)}（可估 {len(units)}，未定义 {undefined}）",
                         fontsize=9, color=INK)
            ax.tick_params(labelsize=6)
            clean_axes(ax)
        fig.suptitle(f"01 字段双向结构：{title}", fontsize=15,
                     fontweight="bold", color=INK, y=0.995)
        fig.text(0.5, 0.005,
                 "■=严格等价（同支持集双向 F=1 且 s≥0.95）；◆=双向强依赖；"
                 "▲=单向强依赖；灰=其余；空心=支持不足；负 s 原样保留",
                 ha="center", fontsize=9, color=INK2)
        save(fig, d / name, "01", "32 癌种字段双向结构总览")

    # Main overlays coloured by cancer
    for kind, title, name in (
            ("VV", "VV 取值关系（主）", "Main_01_双向结构_VV_全癌种着色.png"),
            ("RR", "RR 记录关系（并列补充）", "Main_01_双向结构_RR_全癌种着色.png")):
        all_units = {dataset: pair_units(loaded_by_ds[dataset], kind)[0]
                     for dataset in datasets}
        values = [v for units in all_units.values() for unit in units for v in (unit["x"], unit["y"])]
        lo, hi = min(values), max(values)
        pad = (hi - lo) * 0.03 or 0.01
        fig, ax = plt.subplots(figsize=(10.5, 8.6))
        plane_frame(ax, lo - pad, hi + pad)
        n_est = 0
        for dataset in datasets:
            units = all_units[dataset]
            n_est += len(units)
            ax.scatter([u["x"] for u in units], [u["y"] for u in units],
                       s=8, color=PALETTE[datasets.index(dataset)], zorder=3,
                       alpha=0.65, linewidths=0)
        ax.set_title(f"01 字段双向结构：32 癌种叠加 {title}（可估 {n_est} 对；颜色=癌种）",
                     fontsize=11.5, color=INK, loc="left", pad=8)
        clean_axes(ax)
        handles = [Line2D([0], [0], marker="o", linestyle="", color=PALETTE[i],
                          label=short(ds)) for i, ds in enumerate(datasets)]
        fig.legend(handles=handles, loc="lower center", ncol=8,
                   bbox_to_anchor=(0.5, 0.005), fontsize=7.5)
        fig.subplots_adjust(bottom=0.20)
        save(fig, d / name, "01", "32 癌种叠加双向结构（颜色=癌种）")

    # Per-cancer VV/RR pair
    for dataset in datasets:
        loaded = loaded_by_ds[dataset]
        fig, axes = plt.subplots(1, 2, figsize=(13.5, 6.4))
        for ax, kind, title in ((axes[0], "VV", "VV 取值关系（主）"),
                                (axes[1], "RR", "RR 记录关系（并列补充）")):
            units, undefined = pair_units(loaded, kind)
            lo, hi = limits_for(units)
            plane_frame(ax, lo, hi)
            scatter_units(ax, units, dict(strict=34, strong_both=30, one_side=26, rest=14))
            ax.set_title(f"{title}（{short(dataset)}；可估 {len(units)}，未定义 {undefined}）",
                         fontsize=11, color=INK, loc="left", pad=8)
            clean_axes(ax)
        handles = [Line2D([0], [0], marker="s", linestyle="", color=INK, label="严格等价"),
                   Line2D([0], [0], marker="D", linestyle="", color=INK, label="双向强依赖"),
                   Line2D([0], [0], marker="^", linestyle="", color=INK, label="单向强依赖"),
                   Line2D([0], [0], marker="o", linestyle="", color=GRAY, label="其余"),
                   Line2D([0], [0], marker="o", linestyle="", markerfacecolor="none",
                          color=INK, label="支持不足")]
        fig.legend(handles=handles, loc="lower center", ncol=5,
                   bbox_to_anchor=(0.5, 0.005), fontsize=8.5)
        save(fig, d / "逐癌种" / f"01_{dataset}_VV_RR.png", "01",
             "字段双向结构（VV 主 / RR 补充）", cancer=dataset)


def supplement(loaded_by_ds: dict[str, dict], datasets: list[str]) -> None:
    d = OUT / "补充材料"
    # Four-channel aggregated planes (RR / cross RV / VV)
    fig, axes = plt.subplots(1, 3, figsize=(20, 6.4))
    panels = (("RR", "RR 记录关系"), ("RV", "R→V / V→R 跨通道"), ("VV", "VV 取值关系"))
    for ax, (kind, title) in zip(axes, panels):
        all_units = [unit for dataset in datasets
                     for unit in pair_units(loaded_by_ds[dataset], kind)[0]]
        values = [v for unit in all_units for v in (unit["x"], unit["y"])]
        lo, hi = min(values), max(values)
        pad = (hi - lo) * 0.03 or 0.01
        plane_frame(ax, lo - pad, hi + pad)
        rest = [u for u in all_units if not (u["strict"] or u["strong_both"] or u["one_side"])]
        strong = [u for u in all_units if u["strict"] or u["strong_both"] or u["one_side"]]
        ax.scatter([u["x"] for u in rest], [u["y"] for u in rest], s=5,
                   color=GRAY, alpha=0.5, linewidths=0, zorder=2)
        ax.scatter([u["x"] for u in strong], [u["y"] for u in strong], s=14,
                   color=INK, alpha=0.8, linewidths=0, zorder=3)
        n_strict = sum(u["strict"] for u in all_units)
        n_both = sum(u["strong_both"] for u in all_units)
        ax.set_title(f"{title}（可估 {len(all_units)} 对；严格等价 {n_strict}，双向强依赖 {n_both}）",
                     fontsize=10.5, color=INK, loc="left", pad=8)
        clean_axes(ax)
    fig.suptitle("01 补充：32 癌种四通道两两结构叠加（0.95 参照；负 s 保留）",
                 fontsize=13.5, fontweight="bold", color=INK, y=0.995)
    fig.legend(handles=[Line2D([0], [0], marker="o", linestyle="", color=GRAY, label="其余"),
                        Line2D([0], [0], marker="o", linestyle="", color=INK,
                               label="严格等价/双向或单向强依赖")],
               loc="lower center", ncol=2, bbox_to_anchor=(0.5, 0.005), fontsize=9)
    save(fig, d / "01_四通道双向结构_全癌种.png", "01",
         "四通道两两结构叠加（RR/RV/VV）")
    # Reused pairwise tables, rewritten with the display BOM convention.
    copies = {
        "equivalence_classes.csv": "01_等价类_全表.csv",
        "equivalence_nodes.csv": "01_等价类节点_全表.csv",
        "derivation_edges.csv": "01_派生链_全表.csv",
        "missing_blocks.csv": "01_缺失块_全表.csv",
        "center_fingerprints.csv": "01_中心指纹_全表.csv",
        "nodes.csv": "01_节点支持_全表.csv",
        "edge_channel_counts.csv": "01_边通道统计_全表.csv",
    }
    for source, name in copies.items():
        rows = read_csv(BASE / "structure_reads" / source)
        write_csv(d / name, rows, list(rows[0]) if rows else ["dataset"])
        INDEX.append(["01", f"结构读取表（{source} 复用）",
                      str((d / name).relative_to(ROOT)), "—", "—", "complete"])
        print(f"wrote {(d / name).relative_to(ROOT)}")
    notes = (
        "# 补充材料说明\n\n"
        "- `01_等价类_全表.csv` / `01_等价类节点_全表.csv`：相同支持集上双向 F=1、双向 s≥0.95、"
        "支持人数≥20 且每状态≥5；含单节点类，`class_size>1` 才是合并类。\n"
        "- `01_派生链_全表.csv`：相同支持集上正向 F=1 且 s≥0.95、反向 F<1；不是因果方向。\n"
        "- `01_缺失块_全表.csv`：按完全相同且非常数的 R 缺失掩码分组；互补缺失不叫一起缺失。\n"
        "- `01_中心指纹_全表.csv`：字段/列 R/V→TSS:V 的 `s` 与 TSS:V→字段/列 的 `s_tss_to_field`；"
        "`support_sufficient`/`support_flag` 标明展示阈值下支持不足，`reverse_estimable` 标明反向可估。\n"
        "- `01_节点支持_全表.csv`：每列 R/V 节点的支持人数、状态数、最小状态人数与离散化表示。\n"
        "- `01_边通道统计_全表.csv`：每癌种 RR/RV/VR/VV 的有向边数、可估数、支持不足数与支持充分数。\n"
        "- 全部表直接复用 pairwise 主干输出并按数据集拼接；来源 "
        "`results/experiment2_structure_20261212/pairwise/<dataset>/<dataset>/`，"
        "汇总脚本 `scripts/summarize_experiment2_structure_20261212.py`。\n"
    )
    (d / "01_方法说明.md").write_text(notes, encoding="utf-8")


def main_table(loaded_by_ds: dict[str, dict], datasets: list[str]) -> None:
    summary = read_csv(BASE / "per_dataset_structure_summary.csv")
    rows = []
    for row in summary:
        rows.append({
            "dataset": row["dataset"], "patients": row["patients"],
            "fields": row["fields"], "nodes_R": row["nodes_R"],
            "nodes_V": row["nodes_V"], "edges": row["edges"],
            "edge_support_min": row["edge_support_min"],
            "edge_support_max": row["edge_support_max"],
            "tss_V_support": row["tss_V_support"],
            "equivalence_classes_total": row["equivalence_classes_total"],
            "equivalence_classes_multi": row["equivalence_classes_multi"],
            "equivalence_nodes_multi": row["equivalence_nodes_multi"],
            "derivation_edges": row["derivation_edges"],
            "missing_blocks": row["missing_blocks"],
            "center_fingerprint_rows": row["center_fingerprint_rows"],
            "center_support_sufficient_rows": row["center_support_sufficient_rows"],
            "status": row["status"],
        })
    totals = {
        "dataset": "合计", "patients": sum(int(r["patients"]) for r in rows),
        "fields": sum(int(r["fields"]) for r in rows),
        "nodes_R": sum(int(r["nodes_R"]) for r in rows),
        "nodes_V": sum(int(r["nodes_V"]) for r in rows),
        "edges": sum(int(r["edges"]) for r in rows),
        "edge_support_min": min(int(r["edge_support_min"]) for r in rows),
        "edge_support_max": max(int(r["edge_support_max"]) for r in rows),
        "tss_V_support": "",
        "equivalence_classes_total": sum(int(r["equivalence_classes_total"]) for r in rows),
        "equivalence_classes_multi": sum(int(r["equivalence_classes_multi"]) for r in rows),
        "equivalence_nodes_multi": sum(int(r["equivalence_nodes_multi"]) for r in rows),
        "derivation_edges": sum(int(r["derivation_edges"]) for r in rows),
        "missing_blocks": sum(int(r["missing_blocks"]) for r in rows),
        "center_fingerprint_rows": sum(int(r["center_fingerprint_rows"]) for r in rows),
        "center_support_sufficient_rows": sum(int(r["center_support_sufficient_rows"]) for r in rows),
        "status": "complete",
    }
    rows.append(totals)
    write_csv(OUT / "Main_主表.csv", rows, list(rows[0]))
    INDEX.append(["01", "32 癌种字段双向结构主表",
                  str((OUT / "Main_主表.csv").relative_to(ROOT)), "—", "—", "complete"])
    print(f"wrote {(OUT / 'Main_主表.csv').relative_to(ROOT)}")

    # Strong bidirectional pairs (equivalence-class pairs), flattened.
    pairs = []
    for dataset in datasets:
        loaded = loaded_by_ds[dataset]
        seen = set()
        for kind in ("RR", "VV", "RV"):
            for unit in pair_units(loaded, kind)[0]:
                key = tuple(sorted((unit["a"], unit["b"])))
                if key in seen:
                    continue
                if unit["strict"]:
                    seen.add(key)
                    pairs.append({
                        "dataset": dataset,
                        "pair_type": kind,
                        "node_a": unit["a"], "node_b": unit["b"],
                        "support_n": unit["support_n"],
                        "coverage": unit["coverage"],
                        "s_a_to_b": unit["s_ab"], "s_b_to_a": unit["s_ba"],
                        "F_a_to_b": unit["f_ab"], "F_b_to_a": unit["f_ba"],
                        "equivalence_class": loaded["class_of"][unit["a"]],
                        "class_size": loaded["class_size"][unit["a"]],
                    })
    order = {"RR": 0, "RV": 1, "VV": 2}
    pairs.sort(key=lambda r: (r["dataset"], order[r["pair_type"]], r["node_a"], r["node_b"]))
    write_csv(OUT / "Main_强双向对_主表.csv", pairs,
              ["dataset", "pair_type", "node_a", "node_b", "support_n", "coverage",
               "s_a_to_b", "s_b_to_a", "F_a_to_b", "F_b_to_a",
               "equivalence_class", "class_size"])
    INDEX.append(["01", "严格等价（强双向）对主表",
                  str((OUT / "Main_强双向对_主表.csv").relative_to(ROOT)), "—", "—", "complete"])
    print(f"wrote {(OUT / 'Main_强双向对_主表.csv').relative_to(ROOT)}")
    return rows, pairs


def write_readme(summary_rows: list[dict], pairs: list[dict]) -> None:
    total = summary_rows[-1]
    lines = [
        "# 实验二 问题一：32 癌种字段/读出列两两结构（2026-12-12）",
        "",
        "## 结论式摘要",
        "",
        f"- 范围：32 个 TCGA 癌种（排除 PCPG），固定 split 共 {total['patients']:,} 名患者；"
        "24 OS + 8 PFI 端点随快照提供，本步不读结局、不训练模型。",
        f"- 研究单位：标量列 + 患者级语义读出列（一列＝一个组件×身份），共 {total['fields']:,} 列"
        "（850 标量＋780 读出列）；每列独立 R/V，R 节点与 V 节点各 "
        f"{total['nodes_R']:,} 个。",
        f"- 规模：全部有向边 {total['edges']:,} 条＝每癌种 4N(N−1) 条，覆盖 174,292 个无序节点对；"
        "每条边保留支持集 ID、支持人数与覆盖率。",
        f"- 结构读取：多节点等价类 {total['equivalence_classes_multi']:,} 个（覆盖 "
        f"{total['equivalence_nodes_multi']:,} 个节点；严格等价无序对 {len(pairs):,} 对）、"
        f"派生链边 {total['derivation_edges']:,} 条、缺失块 {total['missing_blocks']:,} 个；"
        f"中心指纹 {total['center_fingerprint_rows']:,} 行（31 个癌种有 TSS），"
        f"其中支持充分仅 {total['center_support_sufficient_rows']:,} 行。",
        "- 支持边界：V 节点只在有实值的患者上定义，跨边支持可为 0；9,692 条（2.8%）有向边支持人数为 0，"
        "83,690 条（24.0%）少于 20 人；s 可估 236,288 条（67.8%），支持充分边 79,436/348,584（22.8%）。"
        "TSS 多数癌种含 1 人中心，故中心指纹在“≥20 人且每状态≥5 人”规则下多为支持不足，仅作描述。",
        "- 边界声明：阈值（0.95、≥20 人、每状态≥5 人）只是展示规则，不删列、不改写 R 枚举；"
        "等价/派生是当前离散表示下的样本内关系，不是因果或总体规律；本结果不读结局，"
        "smoke（HNSC 61/14,640、SARC 43/7,224）已逐位复现但不冒充全量。",
        "",
        "## 文件",
        "",
        "- `Main_01_双向结构_VV分面.png` / `Main_01_双向结构_RR分面.png`：32 癌种双向平面总览。",
        "- `Main_01_双向结构_VV_全癌种着色.png` / `Main_01_双向结构_RR_全癌种着色.png`：按癌种着色叠加。",
        "- `Main_主表.csv`：逐癌种字段/边/节点/结构读取计数与支持范围；末行为合计。",
        "- `Main_强双向对_主表.csv`：全部严格等价（同支持集双向 F=1、双向 s≥0.95）无序对。",
        "- `逐癌种/01_<dataset>_VV_RR.png`：每癌种 VV（主）与 RR（补充）双向平面。",
        "- `补充材料/`：四通道叠加图、等价类/派生链/缺失块/中心指纹/节点支持/边通道统计全表、方法说明。",
        "- 数据源：`results/experiment2_structure_20261212/`（views、pairwise、structure_reads、validation.json、报告.md）。",
        "",
        "## 生成命令",
        "",
        "```bash",
        "PYTHONPATH=src <env_python> -m field_graph.cli --graph-stage structure "
        "--structure-mode pairwise --snapshot results/experiment2_structure_20261212/views/<dataset>/snapshot.json "
        "--out results/experiment2_structure_20261212/pairwise/<dataset>",
        "<env_python> results_display/scripts/字段研究_完整结果_20261212.py",
        "```",
    ]
    (OUT / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {(OUT / 'README.md').relative_to(ROOT)}")


def append_index() -> None:
    header = ["步骤", "问题", "图表路径", "模型", "癌种", "状态"]
    existing: list[list[str]] = []
    if INDEX_PATH.exists():
        with INDEX_PATH.open(encoding="utf-8-sig", newline="") as fh:
            existing = [row for row in csv.reader(fh) if row]
        if existing and existing[0] != header:
            raise ValueError(f"unexpected index header: {existing[0]}")
        existing = existing[1:] if existing else []
    known = {(row[0], row[2]) for row in existing}
    additions = [row for row in INDEX if (row[0], row[2]) not in known]
    INDEX_PATH.parent.mkdir(parents=True, exist_ok=True)
    with INDEX_PATH.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.writer(fh, lineterminator="\n")
        writer.writerow(header)
        for row in existing + additions:
            writer.writerow(row)
    print(f"index rows: existing {len(existing)}, added {len(additions)} -> {INDEX_PATH.relative_to(ROOT)}")


def main() -> int:
    setup_style()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "逐癌种").mkdir(exist_ok=True)
    (OUT / "补充材料").mkdir(exist_ok=True)
    datasets = sorted(p.name for p in (BASE / "views").iterdir()
                      if (p / "snapshot.json").exists())
    loaded_by_ds = {dataset: load_dataset(dataset) for dataset in datasets}
    step01(loaded_by_ds, datasets)
    supplement(loaded_by_ds, datasets)
    summary_rows, pairs = main_table(loaded_by_ds, datasets)
    write_readme(summary_rows, pairs)
    INDEX.append(["01", "实验二问题一展示说明（32 癌种）",
                  str((OUT / "README.md").relative_to(ROOT)), "—", "—", "complete"])
    append_index()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
