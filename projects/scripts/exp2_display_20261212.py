#!/usr/bin/env python3
"""Experiment 2 (problem 2) display layer: 02_单字段C / 03_R3R4单字段分析.

Reads ``--readout-root/<tag>/per_task_summary.csv`` (a new type-wise root;
``--allow-legacy-summary`` is required to display the historical three-state
root) and writes the classic white-background figures/tables under
``--out-root`` (default ``results_display/字段研究_完整结果_20261212/``).  The
old 20261205 directory is read-only reference (now ``..._20261205_backup``);
nothing there is modified.

02 单字段C: per-model single-column C (full view) faceted by cancer, labeled
per-cancer forests, M research-control forest, and the R-only table/material.
03 R3/R4: coverage x C, full vs R-only paired C, and v(R->O), per model.

Every figure is guarded: a failing panel is logged and the run continues, so a
single bad column cannot stall the post-run display stage.
"""

from __future__ import annotations

import argparse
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
OUT = ROOT / "results" / "experiment2_readout_20261212"
DISPLAY = ROOT / "results_display" / "字段研究_完整结果_20261212"
TASK_PROTOCOL = "legacy_clinical_v1_type_wise_r2_full_vocab"
TASK_ENCODING = "type_wise"
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK2 = "#52514e"
GRID = "#d9d8d4"
GRAY = "#b8b7b2"
BLUE = "#4a6fa5"
RED = "#a54a4a"
GREEN = "#4a7a5a"
PALETTE = (list(plt.get_cmap("tab20").colors)
           + list(plt.get_cmap("tab20b").colors)[:8])
MODELS = [
    ("mlp_clinic_flatten", "MLP"),
    ("snn_clinic_flatten", "SNN"),
    ("clinic_cox", "Cox"),
]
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
        "grid.color": GRID, "grid.linewidth": 0.7,
        "legend.frameon": False, "font.size": 9,
    })


def read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def fnum(value) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if np.isfinite(number) else None


def short(dataset: str) -> str:
    return dataset.replace("TCGA-", "").replace("TCGA_", "")


def clean_axes(ax) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.grid(True, alpha=0.55, linewidth=0.7, color=GRID)
    ax.tick_params(length=0)


def save(fig, path: Path, step: str, question: str,
         model: str = "—", cancer: str = "—") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps([step, question, str(path.relative_to(ROOT)), model, cancer])
    fig.savefig(path, dpi=170, bbox_inches="tight")
    plt.close(fig)
    INDEX.append([step, question, str(path.relative_to(ROOT)), model, cancer,
                  "complete"])
    print(f"wrote {path.relative_to(ROOT)}", flush=True)


def write_table(path: Path, rows: list[dict], columns: list[str],
                step: str, question: str, model: str = "—") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=columns, lineterminator="\n",
                                extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: "" if row.get(key) is None else row.get(key)
                             for key in columns})
    INDEX.append([step, question, str(path.relative_to(ROOT)), model, "全部", "complete"])
    print(f"wrote {path.relative_to(ROOT)} ({len(rows)} rows)", flush=True)


def _validate_summary_rows(raw: list[dict], fieldnames: list[str],
                           allow_legacy_summary: bool, path: Path) -> None:
    """Reject old/ambiguous summaries unless the caller explicitly opts in."""
    if ("protocol" not in fieldnames or "encoding" not in fieldnames
            or "vocab_scope" not in fieldnames):
        if not allow_legacy_summary:
            raise SystemExit(
                f"{path} has no protocol/encoding/vocab_scope metadata (historical "
                "summary). Pass --allow-legacy-summary only for an explicit "
                "historical display, or point --readout-root at a new type-wise root.")
        print(f"[display] WARNING: legacy summary without protocol/encoding/vocab_scope: "
              f"{path}", flush=True)
        return
    complete = [row for row in raw
                if row.get("status") == "complete"
                and row.get("C_mean") not in (None, "")]
    bad_protocol = sorted({str(row.get("protocol") or "") for row in complete}
                          - {TASK_PROTOCOL})
    bad_encoding = sorted({str(row.get("encoding") or "") for row in complete}
                          - {TASK_ENCODING})
    bad_scope = sorted({str(row.get("vocab_scope") or "") for row in complete}
                       - {"full_cohort"})
    if bad_protocol or bad_encoding or bad_scope:
        if not allow_legacy_summary:
            raise SystemExit(
                f"{path} contains non-type-wise results "
                f"(protocol={bad_protocol[:3]}, encoding={bad_encoding[:3]}, "
                f"vocab_scope={bad_scope[:3]}); use a new type-wise root or "
                "--allow-legacy-summary explicitly.")
        print(f"[display] WARNING: mixed/legacy protocol={bad_protocol[:3]} "
              f"encoding={bad_encoding[:3]} vocab_scope={bad_scope[:3]} in {path}",
              flush=True)


def load_rows(tag: str, allow_legacy_summary: bool = False) -> list[dict]:
    path = OUT / tag / "per_task_summary.csv"
    if not path.is_file():
        raise SystemExit(f"per-task summary missing: {path}")
    with path.open(encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        fieldnames = list(reader.fieldnames or [])
        raw_rows = list(reader)
    _validate_summary_rows(raw_rows, fieldnames, allow_legacy_summary, path)
    rows = []
    for raw in raw_rows:
        row = dict(raw)
        for key in ("coverage", "v_mode_ratio", "C_mean", "C_ci_low",
                    "C_ci_high", "nll_mean", "baseline_nll_mean",
                    "v_mean", "v_ci_low", "v_ci_high"):
            row[key] = fnum(raw.get(key))
        row["n_folds_complete"] = int(fnum(raw.get("n_folds_complete")) or 0)
        rows.append(row)
    return rows


def datasets_of(rows: list[dict]) -> list[str]:
    present = {row["dataset"] for row in rows}
    order = []
    for row in sorted(rows, key=lambda r: r["dataset"]):
        if row["dataset"] in present and row["dataset"] not in order:
            order.append(row["dataset"])
    return order


def forest_panel(ax, items: list[dict], labels: bool = False) -> None:
    items = sorted(items, key=lambda r: (r["C_mean"] if r["C_mean"] is not None else -1))
    for yi, row in enumerate(items):
        c = row["C_mean"]
        if c is None:
            continue
        low, high = row.get("C_ci_low"), row.get("C_ci_high")
        if low is not None and high is not None:
            xerr = [[c - low], [high - c]]
        else:
            # CI unavailable: draw the point only; never invent a zero-width interval.
            xerr = None
        color = RED if c > 0.5 else BLUE
        ax.errorbar(c, yi, xerr=xerr, fmt="o", color=color, mfc=color,
                    markersize=3.4, ecolor=INK2, elinewidth=0.6,
                    capsize=1.2, capthick=0.6, zorder=3)
    ax.axvline(0.5, color=INK2, linestyle=(0, (4, 4)), linewidth=0.8)
    if labels and items:
        ax.set_yticks(np.arange(len(items)))
        ax.set_yticklabels([row["field"] for row in items], fontsize=5.6)
    else:
        ax.set_yticks([])
    clean_axes(ax)


def step02(rows: list[dict], datasets: list[str]) -> None:
    d = DISPLAY / "02_单字段C"
    columns = ["dataset", "field", "column_type", "category", "is_management",
               "endpoint", "model", "view", "coverage", "C_mean",
               "C_ci_low", "C_ci_high", "n_folds_complete", "status"]
    for model, label in MODELS:
        sub = [row for row in rows if row["model"] == model]
        full = [row for row in sub if row["view"] == "full"]
        ronly = [row for row in sub if row["view"] == "r_only"]
        write_table(d / f"Main_02_单字段C表_{model}.csv",
                    [row for row in full if row["status"] == "complete" and row["C_mean"] is not None], columns,
                    "02", "单字段 C 表（仅正式可估计 C；D/P 与 M 单列标记）", label)
        write_table(d / "补充材料" / f"02_单字段C_Ronly表_{model}.csv", ronly,
                    columns, "02", "R-only 单字段 C 表", label)
        dp = [row for row in full if row["category"] in ("D", "P")
              and row["status"] == "complete" and row["C_mean"] is not None]
        management = [row for row in full if row["category"] == "M"
                      and row["status"] == "complete" and row["C_mean"] is not None]
        # 32-cancer faceted overview (D/P, full view)
        if dp:
            ncol = 6
            nrow = int(np.ceil(len(datasets) / ncol)) or 1
            fig, axes = plt.subplots(nrow, ncol, figsize=(20, 2.4 * nrow),
                                     squeeze=False)
            for ax, dataset in zip(axes.ravel(), datasets):
                items = [row for row in dp if row["dataset"] == dataset]
                forest_panel(ax, items)
                ax.set_title(f"{short(dataset)} (n={len(items)})",
                             fontsize=9, color=INK, loc="left")
                ax.set_xlim(0.28, 0.72)
            for ax in axes.ravel()[len(datasets):]:
                ax.axis("off")
            fig.suptitle(f"02 单字段 C（{label}，完整列，正式 D/P；点=5 折均值，线=95% CI）",
                         fontsize=13, color=INK, y=1.005)
            save(fig, d / f"Main_02_单字段C_逐癌种分面_{model}.png", "02",
                 "单字段 C 逐癌种分面（完整列，D/P）", label)
            # labeled per-cancer forests
            for dataset in datasets:
                items = [row for row in dp if row["dataset"] == dataset]
                if not items:
                    continue
                fig, ax = plt.subplots(figsize=(8.2, max(2.4, 0.28 * len(items) + 1.2)))
                forest_panel(ax, items, labels=True)
                ax.set_title(f"{short(dataset)} 单字段 C（{label}，D/P，n={len(items)}）",
                             fontsize=11, color=INK, loc="left")
                ax.set_xlabel("C-index（点=5 折等权均值，线=95% CI）")
                ax.set_xlim(0.28, 0.72)
                save(fig, d / "逐癌种" / dataset /
                     f"02_{model}_单字段C_带标签.png", "02",
                     "单字段 C 逐癌种带标签（D/P）", label, dataset)
        # M research control forest
        if management:
            fig, ax = plt.subplots(figsize=(9.5, max(2.2, 0.3 * len(management) + 1.2)))
            forest_panel(ax, management, labels=False)
            ax.set_yticks(np.arange(len(management)))
            ax.set_yticklabels([f"{short(r['dataset'])} {r['field']}"
                                for r in sorted(management, key=lambda r: r["C_mean"])],
                               fontsize=6)
            ax.set_title(f"M 研究对照单字段 C（{label}，完整列，n={len(management)}）",
                         fontsize=11, color=INK, loc="left")
            ax.set_xlabel("C-index（点=5 折均值，线=95% CI）")
            ax.set_xlim(0.28, 0.72)
            save(fig, d / f"Main_02_M研究对照_单字段C_{model}.png", "02",
                 "M 研究对照单字段 C", label)
    (d / "README.md").write_text(
        "# 02 单字段C\n\n"
        "数据：`results/experiment2_readout_20261212/summary/per_task_summary.csv`；"
        "单列臂 5 折外层评估，C 为逐折等权均值，95% CI 为患者 bootstrap 2000。\n"
        "Main_ 为逐模型主图主表：D/P 正式结果与 M 研究对照分开；"
        "`补充材料/` 放 R-only 表；`逐癌种/` 放带标签森林图。\n",
        encoding="utf-8")


def step03(rows: list[dict], datasets: list[str]) -> None:
    d = DISPLAY / "03_R3R4单字段分析"
    table_cols = ["dataset", "field", "model", "endpoint", "category", "coverage",
                  "v_mode_ratio", "C_mean", "C_ci_low", "C_ci_high", "status"]
    for model, label in MODELS:
        sub = [row for row in rows if row["model"] == model]
        dp_full = [row for row in sub if row["view"] == "full"
                   and row["category"] in ("D", "P")
                   and row["status"] == "complete" and row["C_mean"] is not None and row["coverage"] is not None]
        dp_r = [row for row in sub if row["view"] == "r_only"
                and row["category"] in ("D", "P")
                and row["status"] == "complete" and row["C_mean"] is not None and row["coverage"] is not None]
        write_table(d / f"Main_03_R3_覆盖率与完整列C_{model}.csv", dp_full,
                    table_cols, "03", "覆盖率 × 完整列 C 表", label)
        write_table(d / "补充材料" / f"03_R3_覆盖率与Ronly_C_{model}.csv", dp_r,
                    table_cols, "03", "覆盖率 × R-only C 表", label)
        # coverage x C, faceted by cancer, full view
        if dp_full:
            ncol = 6
            nrow = int(np.ceil(len(datasets) / ncol)) or 1
            fig, axes = plt.subplots(nrow, ncol, figsize=(20, 2.3 * nrow),
                                     squeeze=False)
            for ax, dataset in zip(axes.ravel(), datasets):
                items = [row for row in dp_full if row["dataset"] == dataset]
                if items:
                    xs = np.array([row["coverage"] for row in items])
                    ys = np.array([row["C_mean"] for row in items])
                    ax.scatter(xs, ys, s=12, color=BLUE, alpha=0.75,
                               linewidths=0)
                    ax.axhline(0.5, color=INK2, linestyle=(0, (4, 4)),
                               linewidth=0.7)
                    ax.axvline(0.30, color=GRAY, linestyle=(0, (2, 4)),
                               linewidth=0.7)
                ax.set_ylim(0.2, 0.8)
                ax.set_xlim(-0.02, 1.02)
                ax.set_title(f"{short(dataset)} (n={len(items)})", fontsize=9,
                             color=INK, loc="left")
                clean_axes(ax)
            for ax in axes.ravel()[len(datasets):]:
                ax.axis("off")
            fig.suptitle(f"03 R3 覆盖率×单字段 C（{label}，完整列，D/P；"
                         f"虚线=0.5 与 30% 历史线）", fontsize=13, color=INK, y=1.005)
            save(fig, d / f"Main_03_R3_覆盖率×完整列C_逐癌种_{model}.png", "03",
                 "覆盖率×完整列 C 逐癌种分面", label)
        if dp_r:
            ncol = 6
            nrow = int(np.ceil(len(datasets) / ncol)) or 1
            fig, axes = plt.subplots(nrow, ncol, figsize=(20, 2.3 * nrow),
                                     squeeze=False)
            for ax, dataset in zip(axes.ravel(), datasets):
                items = [row for row in dp_r if row["dataset"] == dataset]
                if items:
                    xs = np.array([row["coverage"] for row in items])
                    ys = np.array([row["C_mean"] for row in items])
                    ax.scatter(xs, ys, s=12, color=GREEN, alpha=0.75,
                               linewidths=0)
                    ax.axhline(0.5, color=INK2, linestyle=(0, (4, 4)),
                               linewidth=0.7)
                    ax.axvline(0.30, color=GRAY, linestyle=(0, (2, 4)),
                               linewidth=0.7)
                ax.set_ylim(0.2, 0.8)
                ax.set_xlim(-0.02, 1.02)
                ax.set_title(f"{short(dataset)} (n={len(items)})", fontsize=9,
                             color=INK, loc="left")
                clean_axes(ax)
            for ax in axes.ravel()[len(datasets):]:
                ax.axis("off")
            fig.suptitle(f"03 R3 覆盖率×单字段 C（{label}，R-only，D/P；"
                         f"虚线=0.5 与 30% 历史线）", fontsize=13, color=INK, y=1.005)
            save(fig, d / f"Main_03_R3_覆盖率×Ronly_C_逐癌种_{model}.png", "03",
                 "覆盖率×R-only C 逐癌种分面", label)
        # paired full vs R-only, per model
        full_map = {(row["dataset"], row["field"]): row for row in dp_full}
        pairs = []
        for row in dp_r:
            key = (row["dataset"], row["field"])
            other = full_map.get(key)
            if other is not None:
                pairs.append((other, row))
        if pairs:
            fig, ax = plt.subplots(figsize=(5.6, 5.4))
            xs = np.array([a["C_mean"] for a, _b in pairs])
            ys = np.array([b["C_mean"] for _a, b in pairs])
            ax.scatter(xs, ys, s=18, color=BLUE, alpha=0.75, linewidths=0)
            ax.plot([0.25, 0.8], [0.25, 0.8], color=INK2,
                    linestyle=(0, (5, 5)), linewidth=0.9)
            ax.axhline(0.5, color=GRAY, linestyle=(0, (3, 4)), linewidth=0.7)
            ax.axvline(0.5, color=GRAY, linestyle=(0, (3, 4)), linewidth=0.7)
            ax.set_xlim(0.25, 0.8)
            ax.set_ylim(0.25, 0.8)
            ax.set_xlabel("完整列 C（[R|V]）")
            ax.set_ylabel("R-only C（三态 R）")
            ax.set_title(f"03 完整列与 R-only 对照（{label}，D/P，n={len(pairs)}）",
                         fontsize=11, color=INK, loc="left")
            clean_axes(ax)
            save(fig, d / f"Main_03_完整列vs_Ronly_C_{model}.png", "03",
                 "完整列与 R-only 单字段 C 对照", label)
            write_table(d / "补充材料" / f"03_完整列vs_Ronly表_{model}.csv",
                        [{"dataset": a["dataset"], "field": a["field"],
                          "full_C": a["C_mean"], "ronly_C": b["C_mean"],
                          "delta_full_minus_ronly": a["C_mean"] - b["C_mean"],
                          "coverage": a["coverage"]} for a, b in pairs],
                        ["dataset", "field", "full_C", "ronly_C",
                         "delta_full_minus_ronly", "coverage"],
                        "03", "完整列与 R-only C 对照表", label)
        # v(R->O) versus coverage (R-only)
        vrows = [row for row in sub if row["view"] == "r_only"
                 and row["category"] in ("D", "P")
                 and row["v_mean"] is not None]
        write_table(d / f"Main_03_vR含O表_{model}.csv", vrows,
                    ["dataset", "field", "endpoint", "category", "coverage",
                     "v_mean", "v_ci_low", "v_ci_high", "v_status"],
                    "03", "v(R→O) 表", label)
        if vrows:
            fig, ax = plt.subplots(figsize=(6.4, 4.4))
            xs = np.array([row["coverage"] for row in vrows])
            ys = np.array([row["v_mean"] for row in vrows])
            ax.scatter(xs, ys, s=16, color=GREEN, alpha=0.8, linewidths=0)
            ax.axhline(0.0, color=INK2, linestyle=(0, (4, 4)), linewidth=0.8)
            ax.axvline(0.30, color=GRAY, linestyle=(0, (2, 4)), linewidth=0.7)
            ax.set_xlim(-0.02, 1.02)
            ax.set_title(f"03 R→O 可用度 v 与覆盖率（{label}，D/P，n={len(vrows)}）",
                         fontsize=11, color=INK, loc="left")
            ax.set_xlabel("实值覆盖率")
            ax.set_ylabel("v(R→O) = 1 − NLL_model/NLL_baseline（R-only）")
            clean_axes(ax)
            save(fig, d / f"Main_03_vR含O_覆盖率_{model}.png", "03",
                 "R→O 可用度 v 与覆盖率", label)
    (d / "README.md").write_text(
        "# 03 R3R4单字段分析\n\n"
        "复用 3a 的单列与 R-only 画像：横轴实值覆盖率、纵轴单字段 C；"
        "另列完整列与 R-only 对照及 R→O 可用度 v（训练侧冻结网格；测试时间超网格记 not_estimable）。\n"
        "30% 仅为历史参照线，不是删除阈值；低覆盖列全部保留。\n",
        encoding="utf-8")


def merge_root_index() -> None:
    path = DISPLAY / "结果索引.csv"
    existing = []
    if path.is_file():
        existing = read_csv(path)
    seen = {(row.get("step", ""), row.get("path", "")) for row in existing}
    with path.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.writer(fh, lineterminator="\n")
        writer.writerow(["step", "question", "path", "model", "cancer", "status"])
        for row in existing:
            writer.writerow([row.get("step", ""), row.get("question", ""),
                             row.get("path", ""), row.get("model", ""),
                             row.get("cancer", ""), row.get("status", "")])
        for step, question, rel, model, cancer, status in INDEX:
            if (step, rel) in seen:
                continue
            writer.writerow([step, question, rel, model, cancer, status])
            seen.add((step, rel))
    print(f"merged {path.relative_to(ROOT)}", flush=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", default="summary")
    parser.add_argument("--readout-root", type=Path, default=None,
                        help="results root containing <tag>/per_task_summary.csv; "
                             "required for a new type-wise root")
    parser.add_argument("--allow-legacy-summary", action="store_true",
                        help="explicitly allow a historical summary without "
                             "protocol/encoding metadata")
    parser.add_argument("--out-root", type=Path, default=None,
                        help="display root override (default: results_display/"
                             "字段研究_完整结果_20261212)")
    args = parser.parse_args(argv)
    global DISPLAY, OUT
    if args.out_root is not None:
        DISPLAY = args.out_root.resolve()
    if args.readout_root is not None:
        OUT = args.readout_root.resolve()
    setup_style()
    rows = load_rows(args.tag, args.allow_legacy_summary)
    datasets = datasets_of(rows)
    print(f"[display] rows={len(rows)} datasets={len(datasets)}", flush=True)
    errors = []
    for name, fn in (("02", lambda: step02(rows, datasets)),
                     ("03", lambda: step03(rows, datasets))):
        try:
            fn()
        except Exception as exc:  # keep the post-run stage from dying
            errors.append(f"{name}: {type(exc).__name__}: {exc}")
            print(f"[display] {name} failed: {errors[-1]}", flush=True)
    try:
        merge_root_index()
    except Exception as exc:
        errors.append(f"index: {type(exc).__name__}: {exc}")
        print(f"[display] index merge failed: {errors[-1]}", flush=True)
    (DISPLAY / "02_单字段C" / "display_status.json").write_text(
        json.dumps({"tag": args.tag, "readout_root": str(OUT),
                    "protocol": TASK_PROTOCOL, "encoding": TASK_ENCODING,
                    "vocab_scope": sorted({str(row.get("vocab_scope") or "")
                                           for row in rows}),
                    "allow_legacy_summary": bool(args.allow_legacy_summary),
                    "rows": len(rows), "datasets": datasets,
                    "errors": errors}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8")
    (DISPLAY / "03_R3R4单字段分析" / "display_status.json").write_text(
        json.dumps({"tag": args.tag, "readout_root": str(OUT),
                    "protocol": TASK_PROTOCOL, "encoding": TASK_ENCODING,
                    "vocab_scope": sorted({str(row.get("vocab_scope") or "")
                                           for row in rows}),
                    "allow_legacy_summary": bool(args.allow_legacy_summary),
                    "rows": len(rows), "datasets": datasets,
                    "errors": errors}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8")
    print(f"[display] done errors={len(errors)}", flush=True)
    return 0 if not errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
