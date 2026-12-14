#!/usr/bin/env python3
"""字段研究全套展示（2026-12-13 新口径重排）。

模板与层级：复制并适配
`results_display/scripts/字段研究_完整结果_20261205.py`（旧 12 癌种展示脚本），
保留其函数/章节/命名结构；只把 OUT 换到
`results_display/字段研究_完整结果_20261212/`，输入源换到 2026-12-12 新口径产物。

新输入（只读，不训练、不使用 GPU、不重算 summary）：
- results/experiment1_statistics_20261212/            （00 前置统计，保留原样）
- results/experiment2_structure_20261212/             （01 两两结构）
- results/experiment2_readout_20261212/<--summary-tag>/per_task_summary.csv
  （02/03/07 单列画像；默认 tag=summary_all_models_20261214；
  Cox 阶段刷新须显式 --summary-tag summary）
- results/experiment2_r5_groups_20261212/             （06 R5 组清单）
- results/exp3_paper_projection_20261212/             （08 论文方案投影表）

章节状态：
01 完整重排；00 为新增前置章节；02/03/07 当前只生成已完成 Cox（clinic_cox）的
图/表，MLP/SNN 未完成只建目录 + README pending；04/05/09/10 未运行，只保留旧
层级与 README/状态；06 放组清单/组臂作业；07 的 KM/TSS 未运行；
08 放方案投影表/热图（固定配置训练未运行）。

旧展示根 `results_display/字段研究_完整结果_20261205_backup/` 只读参考；
旧 12 癌种分数不并入任何新图/新表。
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import shutil
from itertools import combinations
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
OUT = ROOT / "results_display" / "字段研究_完整结果_20261212"
BACKUP = ROOT / "results_display" / "字段研究_完整结果_20261205_backup"
STRUCT = ROOT / "results" / "experiment2_structure_20261212"
SUMMARY_TAG_DEFAULT = "summary_all_models_20261214"
SUMMARY_TAG = SUMMARY_TAG_DEFAULT
READOUT_ROOT = ROOT / "results" / "experiment2_readout_20261212"
READOUT = READOUT_ROOT / SUMMARY_TAG_DEFAULT / "per_task_summary.csv"
READOUT_SOURCE_CURRENT = str(READOUT.relative_to(ROOT))
READOUT_IS_FINAL = True
TASK_PROTOCOL = "legacy_clinical_v1_type_wise_r2_full_vocab"
TASK_ENCODING = "type_wise"
ALLOW_LEGACY_SUMMARY = False
READOUT_IS_LEGACY = False


def configure_readout(tag: str, readout_root: Path | None = None,
                      allow_legacy_summary: bool = False) -> None:
    """Select the readout summary root/tag (read-only; no fallback)."""
    global SUMMARY_TAG, READOUT_ROOT, READOUT, READOUT_SOURCE_CURRENT
    global READOUT_IS_FINAL, ALLOW_LEGACY_SUMMARY, READOUT_IS_LEGACY
    SUMMARY_TAG = tag
    if readout_root is not None:
        READOUT_ROOT = Path(readout_root).resolve()
    path = READOUT_ROOT / tag / "per_task_summary.csv"
    if not path.is_file():
        raise SystemExit(
            f"per_task_summary.csv missing for --summary-tag {tag}: {path}\n"
            "Cox 阶段刷新请显式使用 --summary-tag summary；"
            f"最终刷新使用 --summary-tag {SUMMARY_TAG_DEFAULT}。")
    READOUT = path
    READOUT_SOURCE_CURRENT = str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)
    READOUT_IS_FINAL = tag == SUMMARY_TAG_DEFAULT
    ALLOW_LEGACY_SUMMARY = bool(allow_legacy_summary)
    READOUT_IS_LEGACY = False


def readout_source_text() -> str:
    """Actual tag/path used, with stage/final/legacy semantics."""
    if READOUT_IS_LEGACY:
        return (f"`{READOUT_SOURCE_CURRENT}`"
                f"（`--summary-tag {SUMMARY_TAG}`，legacy three-state；"
                "仅 --allow-legacy-summary 历史显示）")
    if READOUT_IS_FINAL:
        return (f"`{READOUT_SOURCE_CURRENT}`"
                f"（`--summary-tag {SUMMARY_TAG}`，最终全模型 tag）")
    return (f"`{READOUT_SOURCE_CURRENT}`"
            f"（`--summary-tag {SUMMARY_TAG}`，Cox 阶段产物；"
            f"最终刷新用 `--summary-tag {SUMMARY_TAG_DEFAULT}`）")


def readout_stage_note() -> str:
    if READOUT_IS_LEGACY:
        return (f"当前使用 `--summary-tag {SUMMARY_TAG}`（legacy three-state；"
                "仅 --allow-legacy-summary 历史显示）。")
    if READOUT_IS_FINAL:
        return f"当前使用 `--summary-tag {SUMMARY_TAG}`（最终全模型 tag）。"
    return (f"当前使用 `--summary-tag {SUMMARY_TAG}`（Cox 阶段产物）；"
            f"最终刷新使用 `--summary-tag {SUMMARY_TAG_DEFAULT}`。"
            "旧 `summary/` 仅阶段产物，不删不移。")
VALUE_VAR = (ROOT / "results" / "experiment1_statistics_20261212" / "tables"
             / "value_variation.csv")
R5 = ROOT / "results" / "experiment2_r5_groups_20261212"
PROJ = ROOT / "results" / "exp3_paper_projection_20261212"
THRESH = 0.95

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

# 32 个非 PCPG 癌种的稳定顺序（排序后 TCGA_LIHC 因下划线排在最后）
DATASET_ORDER = [
    "TCGA-ACC", "TCGA-BLCA", "TCGA-BRCA", "TCGA-CESC", "TCGA-CHOL",
    "TCGA-COAD", "TCGA-DLBC", "TCGA-ESCA", "TCGA-GBM", "TCGA-HNSC",
    "TCGA-KICH", "TCGA-KIRC", "TCGA-KIRP", "TCGA-LAML", "TCGA-LGG",
    "TCGA-LUAD", "TCGA-LUSC", "TCGA-MESO", "TCGA-OV", "TCGA-PAAD",
    "TCGA-PRAD", "TCGA-READ", "TCGA-SARC", "TCGA-SKCM", "TCGA-STAD",
    "TCGA-TGCT", "TCGA-THCA", "TCGA-THYM", "TCGA-UCEC", "TCGA-UCS",
    "TCGA-UVM", "TCGA_LIHC",
]
# 旧脚本的模型顺序原样保留（Cox / MLP / SNN）
MODELS = [("clinic_cox", "Cox"), ("mlp_clinic_flatten", "MLP"),
          ("snn_clinic_flatten", "SNN")]
MODEL_LABEL = dict(MODELS)

_PALETTE = (list(plt.get_cmap("tab20").colors)
            + list(plt.get_cmap("tab20b").colors)[:8]
            + list(plt.get_cmap("tab20c").colors)[:4])
CANCER_COLORS = dict(zip(DATASET_ORDER, _PALETTE))

INDEX: list[list[str]] = []
SURVEY_ROWS: list[dict[str, str]] = []
STRUCT_UNITS: dict[str, dict[str, list[dict]]] = {}
READOUT_ROWS: list[dict] = []
STATS_MAP: dict[tuple[str, str], dict[str, str]] = {}


# ================================================================ 基础工具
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


def fnum(value) -> float | None:
    try:
        number = float(value)
    except (ValueError, TypeError):
        return None
    return number if np.isfinite(number) else None


def fmt(value) -> str:
    if value is None:
        return ""
    if isinstance(value, float):
        if not np.isfinite(value):
            return ""
        return f"{value:.10g}"
    return str(value)


def save(fig, path: Path, step: str, question: str, model: str = "—",
         cancer: str = "—") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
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


def _grid(n: int, ncol: int = 4, figsize: tuple[float, float] | None = None):
    nrow = max(1, math.ceil(n / ncol))
    if figsize is None:
        figsize = (19, 3.15 * nrow)
    fig, axes = plt.subplots(nrow, ncol, figsize=figsize, squeeze=False)
    fig.subplots_adjust(top=0.955, bottom=0.035, left=0.06, right=0.99,
                         hspace=0.38, wspace=0.28)
    flat = axes.ravel()
    for ax in flat[n:]:
        ax.axis("off")
    return fig, flat


def _write_table(path: Path, fieldnames: list[str], rows: list[dict],
                 step: str, question: str, model: str = "—",
                 cancer: str = "—") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: fmt(row.get(key)) for key in fieldnames})
    INDEX.append([step, question, str(path.relative_to(ROOT)), model, cancer,
                  "complete"])
    print(f"wrote {path.relative_to(ROOT)} ({len(rows)} rows)")


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
                    encoding="utf-8")


# ================================================================ 输入加载
def _structure_dataset(dataset: str) -> dict[str, list[dict]]:
    target = STRUCT / "pairwise" / dataset / dataset
    edges = read_csv(target / "edges.csv")
    classes = read_csv(target / "equivalence_classes.csv")
    lookup = {(row["source"], row["target"]): row for row in edges}
    class_of: dict[str, str] = {}
    class_size: dict[str, int] = {}
    for row in classes:
        members = json.loads(row["nodes"])
        for member in members:
            class_of[member] = row["class_id"]
            class_size[member] = len(members)

    units: dict[str, list[dict]] = {"RR": [], "VV": [], "RV": []}
    for row in edges:
        source, target = row["source"], row["target"]
        sc = source.rsplit(":", 1)[1]
        tc = target.rsplit(":", 1)[1]
        if sc == "R" and tc == "R" and source < target:
            kind = "RR"
        elif sc == "V" and tc == "V" and source < target:
            kind = "VV"
        elif sc == "R" and tc == "V":
            kind = "RV"
        else:
            continue
        reverse = lookup.get((target, source))
        if reverse is None:
            continue
        x, y = fnum(row["s"]), fnum(reverse["s"])
        suff_ab = row["support_sufficient"] == "True"
        suff_ba = reverse["support_sufficient"] == "True"
        strict = (class_size.get(source, 0) > 1
                  and class_of.get(source) == class_of.get(target))
        strong_both = (not strict and x is not None and y is not None
                       and suff_ab and suff_ba and x >= THRESH and y >= THRESH)
        one_side = ((suff_ab and x is not None and x >= THRESH)
                    or (suff_ba and y is not None and y >= THRESH))
        unit = {
            "dataset": dataset,
            "field_a": source, "field_b": target,
            "node_a": source, "node_b": target,
            "pair_type": kind,
            "s_ab": row["s"], "s_ba": reverse["s"],
            "F_ab": row["F"], "F_ba": reverse["F"],
            "support_n": row["support_n"], "coverage": row["coverage"],
            "strict_eq": "True" if strict else "False",
            "strong_both": "True" if strong_both else "False",
            "one_sided_strong": "True" if one_side else "False",
            "support_sufficient_ab": "True" if suff_ab else "False",
            "support_sufficient_ba": "True" if suff_ba else "False",
            "equivalence_class": class_of.get(source, ""),
            "class_size": str(class_size.get(source, 0)),
        }
        units[kind].append(unit)
        if kind in ("RR", "VV"):
            SURVEY_ROWS.append(unit)
    return units


def load_structure() -> None:
    views = STRUCT / "views"
    datasets = sorted(p.name for p in views.iterdir()
                      if (p / "snapshot.json").is_file())
    global DATASET_ORDER
    DATASET_ORDER = datasets
    for key in list(CANCER_COLORS):
        del CANCER_COLORS[key]
    CANCER_COLORS.update(dict(zip(DATASET_ORDER, _PALETTE)))
    for dataset in datasets:
        STRUCT_UNITS[dataset] = _structure_dataset(dataset)
    log(f"结构输入：{len(datasets)} 癌种，RR/VV 无序对 "
        f"{len(SURVEY_ROWS)} 条（阈值 s≥{THRESH}）")


def _validate_readout_metadata(raw: list[dict], fieldnames: list[str]) -> None:
    """Reject old/ambiguous summary schemas unless legacy display was requested."""
    global READOUT_IS_LEGACY
    if ("protocol" not in fieldnames or "encoding" not in fieldnames
            or "vocab_scope" not in fieldnames):
        message = (
            f"readout summary has no protocol/encoding/vocab_scope metadata: {READOUT}\n"
            "This is a historical artifact. Pass --allow-legacy-summary for an "
            "explicit historical display, or --readout-root <new full-vocab root>.")
        if not ALLOW_LEGACY_SUMMARY:
            raise SystemExit(message)
        READOUT_IS_LEGACY = True
        log("WARNING: legacy summary without protocol/encoding/vocab_scope; "
            "--allow-legacy-summary was explicitly set")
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
        message = (
            f"readout summary contains non-current results: protocol="
            f"{bad_protocol[:3]}, encoding={bad_encoding[:3]}, "
            f"vocab_scope={bad_scope[:3]}; {READOUT}")
        if not ALLOW_LEGACY_SUMMARY:
            raise SystemExit(message + "\nUse a new full-vocab root or "
                                      "--allow-legacy-summary explicitly.")
        READOUT_IS_LEGACY = True
        log("WARNING: mixed/legacy readout metadata; "
            "--allow-legacy-summary was explicitly set")


def load_readout() -> None:
    global STATS_MAP
    READOUT_ROWS.clear()
    if not READOUT.is_file():
        log("02/03/07 无有效结果，待按已裁定协议重跑；不生成对应目录或图表。")
        return
    stats = read_csv(VALUE_VAR)
    STATS_MAP = {(row["dataset"], row["field"]): row for row in stats}
    with READOUT.open(encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        fieldnames = list(reader.fieldnames or [])
        raw = list(reader)
    _validate_readout_metadata(raw, fieldnames)
    full, ronly = {}, {}
    for row in raw:
        key = (row["dataset"], row["field"], row["model"])
        (full if row["view"] == "full" else ronly)[key] = row
    rows = []
    for key, row in full.items():
        ro = ronly.get(key, {})
        st = STATS_MAP.get((row["dataset"], row["field"]), {})
        rows.append({
            "dataset": row["dataset"], "field": row["field"],
            "model": row["model"],
            "column_type": row.get("column_type", ""),
            "category": row.get("category", ""),
            "endpoint": row.get("endpoint", ""),
            "is_management": row.get("is_management", ""),
            "formal_dp": row.get("formal_dp", ""),
            "coverage": fnum(row.get("coverage")),
            "c_full": fnum(row.get("C_mean")),
            "c_full_ci_low": fnum(row.get("C_ci_low")),
            "c_full_ci_high": fnum(row.get("C_ci_high")),
            "c_r_only": fnum(ro.get("C_mean")),
            "c_r_only_ci_low": fnum(ro.get("C_ci_low")),
            "c_r_only_ci_high": fnum(ro.get("C_ci_high")),
            "n_folds_complete": row.get("n_folds_complete", ""),
            "status": row.get("status", ""),
            "vocab_scope": row.get("vocab_scope", ""),
            "r_only_status": ro.get("status", ""),
            "c_status": row.get("c_status", ""),
            "v_mean": fnum(ro.get("v_mean")),
            "v_ci_low": fnum(ro.get("v_ci_low")),
            "v_ci_high": fnum(ro.get("v_ci_high")),
            "v_status": ro.get("v_status", ""),
            "run_dir": row.get("run_dir", ""),
            "support_flag": st.get("support_flag", ""),
            "v_observed": st.get("v_observed", ""),
            "v_mode_ratio": fnum(st.get("v_mode_ratio") or
                                 row.get("v_mode_ratio")),
            "v_unique_count": fnum(st.get("v_unique_count")),
            "v_constant": st.get("v_constant", ""),
        })
    rows.sort(key=lambda r: (DATASET_ORDER.index(r["dataset"]), r["field"]))
    READOUT_ROWS.extend(rows)
    log(f"单列画像输入：per_task {len(raw)} 行，full/r-only 配对 "
        f"{len(rows)} 个 dataset×field×model")


def _load_r3r4_rows(model: str) -> list[dict]:
    return [row for row in READOUT_ROWS if row["model"] == model]


def _available_models() -> set[str]:
    """Models with at least one estimable full-view C in per_task_summary."""
    return {row["model"] for row in READOUT_ROWS
            if row["c_full"] is not None and row["status"] != "failed"}


def _pending_model_readme(chapter: Path, model: str, label: str,
                          step: str) -> None:
    """Create a model directory with a pending README only (no fake scores)."""
    d = chapter / model
    d.mkdir(parents=True, exist_ok=True)
    _write_text(d / "README.md",
                f"# {step} {label}（pending）\n\n"
                "- 本模型训练尚未完成，目录暂不生成任何图/表/分数。\n"
                "- 不复制旧 12 癌种结果，也不以其他模型结果代替。\n"
                "- 训练完成后按同一展示脚本重跑即可生成。\n")
    INDEX.append([step, f"{step} {label} 目录 README（pending）",
                  str((d / "README.md").relative_to(ROOT)), label, "—",
                  "pending"])


# ================================================================ 01 字段双向结构
def _survey_rows(dataset: str, pair_type: str) -> list[dict[str, str]]:
    return [row for row in SURVEY_ROWS
            if row["dataset"] == dataset and row["pair_type"] == pair_type]


def _s_limits(dataset: str, pair_type: str = "VV") -> tuple[float, float]:
    vals = []
    for row in _survey_rows(dataset, pair_type):
        for key in ("s_ab", "s_ba"):
            value = fnum(row[key])
            if value is not None:
                vals.append(value)
    if not vals:
        return -0.1, 1.1
    lo, hi = min(vals), max(vals)
    pad = (hi - lo) * 0.04 or 0.01
    return lo - pad, hi + pad


def _plane_frame(ax, dataset: str, pair_type: str = "VV") -> tuple[float, float]:
    lo, hi = _s_limits(dataset, pair_type)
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
    return lo, hi


def _delta_norm(values: list[float]) -> tuple[float, object]:
    vmax = max([abs(v) for v in values], default=0.001) or 0.001
    return vmax, TwoSlopeNorm(vmin=-vmax, vcenter=0.0, vmax=vmax)


def _xy_rows(rows: list[dict]) -> tuple[list[dict], int]:
    """Split rows into estimable (both s numeric) and an undefined count."""
    estimable = []
    undefined = 0
    for row in rows:
        x, y = fnum(row["s_ab"]), fnum(row["s_ba"])
        if x is None or y is None:
            undefined += 1
            continue
        estimable.append({"row": row, "x": x, "y": y})
    return estimable, undefined


def _batch_scatter(ax, points: list[dict], size: float, color: str,
                   marker: str = "o", zorder: int = 3, alpha: float = 1.0,
                   filled: bool | None = None, linewidth: float = 0.0) -> None:
    if not points:
        return
    kwargs = dict(s=size, color=color, marker=marker, zorder=zorder,
                  alpha=alpha, linewidths=linewidth)
    if filled is not None:
        kwargs["facecolors"] = color if filled else "none"
    ax.scatter([p["x"] for p in points], [p["y"] for p in points], **kwargs)


def step01() -> None:
    d = OUT / "01_字段双向结构"
    for pair_type, suffix in (("VV", "VV分面"), ("RR", "RR分面")):
        fig, axes = _grid(len(DATASET_ORDER), ncol=8, figsize=(30, 15.6))
        for ax, dataset in zip(axes, DATASET_ORDER):
            _plane_frame(ax, dataset, pair_type)
            points, _ = _xy_rows(_survey_rows(dataset, pair_type))
            strong = [p for p in points
                      if p["row"]["strict_eq"] == "True"
                      or p["row"]["strong_both"] == "True"]
            one = [p for p in points if p["row"]["one_sided_strong"] == "True"
                   and p["row"]["strict_eq"] != "True"
                   and p["row"]["strong_both"] != "True"]
            chosen = {id(p) for p in strong + one}
            rest = [p for p in points if id(p) not in chosen]
            _batch_scatter(ax, strong, 26, INK, "s", 3)
            _batch_scatter(ax, one, 22, INK, "^", 3)
            _batch_scatter(ax, rest, 12, GRAY, "o", 2, 0.8)
            ax.set_title(f"{short(dataset)}（可估 {len(points)}）", fontsize=10.5,
                         color=INK)
            clean_axes(ax)
        kind_cn = "VV 内容关系" if pair_type == "VV" else "RR 记录关系"
        fig.suptitle(f"01 字段双向结构：{len(DATASET_ORDER)} 癌种 {kind_cn[:2]} "
                     f"总览（s≥{THRESH} 边带/角区为候选参照）",
                     fontsize=14, fontweight="bold", color=INK, y=1.0)
        fig.text(0.5, 0.005, "■=严格等价/强双向；▲=单向强依赖；灰=其余；"
                 "负 s 原样保留", ha="center", fontsize=9, color=INK2)
        save(fig, d / f"01_总览_{suffix}.png", "01",
             f"{len(DATASET_ORDER)} 癌种字段双向结构总览（{pair_type}）")
    # 逐癌种 VV/RR 并排（旧命名原样保留）
    for dataset in DATASET_ORDER:
        fig, axes = plt.subplots(1, 2, figsize=(13.5, 6.4))
        for ax, ptype, title in ((axes[0], "VV", "VV 内容关系（主）"),
                                 (axes[1], "RR", "RR 记录关系（并列补充）")):
            _plane_frame(ax, dataset, ptype)
            points, n_undef = _xy_rows(_survey_rows(dataset, ptype))
            for cls, marker, size, linewidth in (("strict", "s", 34, 1.0),
                                                 ("strong_both", "D", 30, 0.9),
                                                 ("one_sided_strong", "^", 26, 0.9),
                                                 ("rest", "o", 14, 0.6)):
                for supp_ok in (True, False):
                    pts = []
                    for p in points:
                        row = p["row"]
                        supp = (row["support_sufficient_ab"] == "True"
                                and row["support_sufficient_ba"] == "True")
                        if supp != supp_ok:
                            continue
                        if cls == "rest":
                            if (row["strict_eq"] == "True"
                                    or row["strong_both"] == "True"
                                    or row["one_sided_strong"] == "True"):
                                continue
                        elif cls == "one_sided_strong":
                            if (row["strict_eq"] == "True"
                                    or row["strong_both"] == "True"
                                    or row["one_sided_strong"] != "True"):
                                continue
                        elif cls == "strict":
                            if row["strict_eq"] != "True":
                                continue
                        elif row[cls] != "True":
                            continue
                        pts.append(p)
                    color = GRAY if cls == "rest" else INK
                    _batch_scatter(ax, pts, size, color, marker,
                                   2 if cls == "rest" else 3,
                                   0.8 if cls == "rest" else 1.0,
                                   filled=supp_ok, linewidth=linewidth)
            ax.set_title(f"{title}（{short(dataset)}；可估 {len(points)}，"
                         f"未定义 {n_undef}）", fontsize=11, color=INK,
                         loc="left", pad=8)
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
                      color=CANCER_COLORS[x], label=short(x))
               for x in datasets]
    fig.legend(handles=handles, loc="lower center", ncol=8,
               bbox_to_anchor=(0.5, 0.005), fontsize=7.5)


def step01_overlay() -> None:
    d = OUT / "01_字段双向结构"
    for ptype, title in (("VV", "VV 内容关系（主）"),
                         ("RR", "RR 记录关系（并列补充）")):
        fig, ax = plt.subplots(figsize=(9.2, 8.0))
        lo = min(_s_limits(x, ptype)[0] for x in DATASET_ORDER)
        hi = max(_s_limits(x, ptype)[1] for x in DATASET_ORDER)
        hi = max(hi, THRESH + 0.02)
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_aspect("equal")
        ax.axvspan(THRESH, hi, color=BAND, alpha=0.8, linewidth=0, zorder=0)
        ax.axhspan(THRESH, hi, color=BAND, alpha=0.8, linewidth=0, zorder=0)
        ax.axvspan(THRESH, hi, ymin=(THRESH - lo) / (hi - lo), ymax=1.0,
                   color=BAND_CORNER, alpha=0.8, linewidth=0, zorder=0)
        ax.plot([lo, hi], [lo, hi], color=INK2, linestyle=(0, (5, 5)),
                linewidth=0.8, zorder=1)
        ax.axvline(THRESH, color=INK2, linestyle=(0, (3, 4)), linewidth=0.8)
        ax.axhline(THRESH, color=INK2, linestyle=(0, (3, 4)), linewidth=0.8)
        ax.text((THRESH + hi) / 2, (THRESH + hi) / 2, "角区：\n双向强依赖候选",
                fontsize=8, color=INK2, ha="center", va="center")
        n_est = 0
        for dataset in DATASET_ORDER:
            points, _ = _xy_rows(_survey_rows(dataset, ptype))
            n_est += len(points)
            _batch_scatter(ax, points, 9, CANCER_COLORS[dataset], "o", 3, 0.75)
        ax.set_xlabel("s(A→B)")
        ax.set_ylabel("s(B→A)")
        ax.set_title(f"01 字段双向结构：{len(DATASET_ORDER)} 癌种叠加 {title}"
                     f"（可估 {n_est} 对；负 s 保留；颜色=癌种）",
                     fontsize=11.5, color=INK, loc="left", pad=8)
        clean_axes(ax)
        _cancer_legend(fig, DATASET_ORDER)
        fig.subplots_adjust(bottom=0.18)
        save(fig, d / f"01_总览_{ptype}_全癌种着色.png", "01",
             f"{len(DATASET_ORDER)} 癌种叠加双向结构（颜色=癌种）")


def _structure_summary_rows() -> list[dict]:
    summary = read_csv(STRUCT / "per_dataset_structure_summary.csv")
    rows = []
    for row in summary:
        rows.append(dict(row))
    totals = {"dataset": "合计"}
    numeric = ["patients", "fields", "edges", "nodes_R", "nodes_V",
               "equivalence_classes_total", "equivalence_classes_multi",
               "equivalence_nodes_multi", "derivation_edges", "missing_blocks",
               "center_fingerprint_rows", "center_support_sufficient_rows"]
    for key in numeric:
        totals[key] = sum(int(r[key]) for r in rows if fnum(r.get(key)) is not None)
    totals["edge_support_min"] = min(int(r["edge_support_min"]) for r in rows)
    totals["edge_support_max"] = max(int(r["edge_support_max"]) for r in rows)
    totals["status"] = "complete"
    rows.append(totals)
    return rows


def _strong_pairs() -> list[dict]:
    pairs = []
    for dataset in DATASET_ORDER:
        seen = set()
        for kind in ("RR", "VV", "RV"):
            for unit in STRUCT_UNITS[dataset][kind]:
                key = tuple(sorted((unit["node_a"], unit["node_b"])))
                if key in seen or unit["strict_eq"] != "True":
                    continue
                seen.add(key)
                pairs.append({
                    "dataset": dataset, "pair_type": kind,
                    "node_a": unit["node_a"], "node_b": unit["node_b"],
                    "support_n": unit["support_n"],
                    "coverage": unit["coverage"],
                    "s_a_to_b": unit["s_ab"], "s_b_to_a": unit["s_ba"],
                    "F_a_to_b": unit["F_ab"], "F_b_to_a": unit["F_ba"],
                    "equivalence_class": unit["equivalence_class"],
                    "class_size": unit["class_size"],
                })
    order = {"RR": 0, "RV": 1, "VV": 2}
    pairs.sort(key=lambda r: (DATASET_ORDER.index(r["dataset"]),
                              order[r["pair_type"]], r["node_a"], r["node_b"]))
    return pairs


def step01_supplement() -> None:
    d = OUT / "01_字段双向结构"
    summary_rows = _structure_summary_rows()
    _write_table(d / "01_逐癌种结构主表.csv", list(summary_rows[0].keys()),
                 summary_rows, "01", "32 癌种字段双向结构主表")
    pairs = _strong_pairs()
    _write_table(d / "01_强双向对_主表.csv",
                 ["dataset", "pair_type", "node_a", "node_b", "support_n",
                  "coverage", "s_a_to_b", "s_b_to_a", "F_a_to_b", "F_b_to_a",
                  "equivalence_class", "class_size"],
                 pairs, "01", "严格等价（强双向）无序对主表")

    # 旧展示根 01 没有 补充材料/ 层级：补充表/图与主图同层（用户 2026-12-13 裁定）。
    sd = d
    # 四通道叠加（RR / R→V / VV）
    fig, axes = plt.subplots(1, 3, figsize=(20, 6.4))
    panels = (("RR", "RR 记录关系"), ("RV", "R→V / V→R 跨通道"),
              ("VV", "VV 取值关系"))
    for ax, (kind, title) in zip(axes, panels):
        all_units = [unit for dataset in DATASET_ORDER
                     for unit in STRUCT_UNITS[dataset][kind]]
        values = [v for unit in all_units for v in
                  (fnum(unit["s_ab"]), fnum(unit["s_ba"])) if v is not None]
        if values:
            lo, hi = min(values), max(values)
            pad = (hi - lo) * 0.03 or 0.01
        else:
            lo, hi, pad = -0.1, 1.1, 0.01
        hi = max(hi + pad, THRESH + 0.02)
        _plane_frame_values(ax, lo - pad, hi)
        rest = [u for u in all_units
                if not (u["strict_eq"] == "True"
                        or u["strong_both"] == "True"
                        or u["one_sided_strong"] == "True")]
        strong = [u for u in all_units
                  if (u["strict_eq"] == "True" or u["strong_both"] == "True"
                      or u["one_sided_strong"] == "True")]
        ax.scatter([fnum(u["s_ab"]) for u in rest],
                   [fnum(u["s_ba"]) for u in rest], s=5, color=GRAY,
                   alpha=0.5, linewidths=0, zorder=2)
        ax.scatter([fnum(u["s_ab"]) for u in strong],
                   [fnum(u["s_ba"]) for u in strong], s=14, color=INK,
                   alpha=0.8, linewidths=0, zorder=3)
        n_strict = sum(u["strict_eq"] == "True" for u in all_units)
        n_both = sum(u["strong_both"] == "True" for u in all_units)
        ax.set_title(f"{title}（可估 {len(all_units)} 对；严格等价 {n_strict}，"
                     f"双向强依赖 {n_both}）", fontsize=10.5, color=INK,
                     loc="left", pad=8)
        clean_axes(ax)
    fig.suptitle(f"01 补充：{len(DATASET_ORDER)} 癌种四通道两两结构叠加"
                 f"（s≥{THRESH} 参照；负 s 保留）",
                 fontsize=13.5, fontweight="bold", color=INK, y=0.995)
    fig.legend(handles=[Line2D([0], [0], marker="o", linestyle="", color=GRAY,
                               label="其余"),
                        Line2D([0], [0], marker="o", linestyle="", color=INK,
                               label="严格等价/双向或单向强依赖")],
               loc="lower center", ncol=2, bbox_to_anchor=(0.5, 0.005),
               fontsize=9)
    save(fig, sd / "01_四通道双向结构_全癌种.png", "01",
         "四通道两两结构叠加（RR/RV/VV）")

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
        src = STRUCT / "structure_reads" / source
        if not src.is_file():
            log(f"01 补充表缺失，跳过：{source}")
            continue
        rows = read_csv(src)
        _write_table(sd / name, list(rows[0]) if rows else ["dataset"], rows,
                     "01", f"结构读取表（{source} 复用）")
    notes = (
        "# 01 补充表说明（字段双向结构）\n\n"
        "- 以下补充表/图直接放在 01 根目录（旧展示根 01 没有 `补充材料/` 层级）。\n"
        f"- 阈值：s≥{THRESH}；等价/派生/缺失块的展示准入≥20 人且每状态≥5。"
        "该阈值来自 `results/experiment2_structure_20261212/报告.md`，"
        "旧 20261205 展示的 0.9 边带仅为历史样式，不用于新口径判定。\n"
        "- `01_等价类_全表.csv` / `01_等价类节点_全表.csv`：相同支持集上双向 F=1、"
        "双向 s≥0.95、支持人数≥20 且每状态≥5；含单节点类，`class_size>1` 才是合并类。\n"
        "- `01_派生链_全表.csv`：相同支持集上正向 F=1 且 s≥0.95、反向 F<1；不是因果方向。\n"
        "- `01_缺失块_全表.csv`：按完全相同且非常数的 R 缺失掩码分组；互补缺失不叫一起缺失。\n"
        "- `01_中心指纹_全表.csv`：字段/列 R/V→TSS:V 的 `s` 与 "
        "TSS:V→字段/列 的 `s_tss_to_field`；支持不足行保留并标注。\n"
        "- `01_节点支持_全表.csv`：每列 R/V 节点的支持人数、状态数、最小状态人数与离散化表示。\n"
        "- `01_边通道统计_全表.csv`：每癌种 RR/RV/VR/VV 的有向边数、可估数、"
        "支持不足数与支持充分数。\n"
        "- 来源：`results/experiment2_structure_20261212/pairwise/<dataset>/<dataset>/`，"
        "按数据集拼接；本目录只复用，不重算。\n"
    )
    _write_text(sd / "01_方法说明.md", notes)
    INDEX.append(["01", "01 补充表说明",
                  str((sd / "01_方法说明.md").relative_to(ROOT)), "—", "—",
                  "complete"])


def _plane_frame_values(ax, lo: float, hi: float) -> tuple[float, float]:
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
    ax.set_xlabel("s(A→B)")
    ax.set_ylabel("s(B→A)")
    return lo, hi


# ================================================================ 02 单字段 C
def _ci_parts(row: dict, model: str) -> tuple[float | None, float | None]:
    # 新口径三模型统一提供 bootstrap 区间列；保留旧函数签名。
    if row.get("c_full_ci_low") is not None and row.get("c_full_ci_high") is not None:
        return row["c_full_ci_low"], row["c_full_ci_high"]
    return None, None


def _xerr(c: float, lo: float | None, hi: float | None):
    """Matplotlib needs a (2, 1) array for a scalar point; skip missing CI."""
    if lo is None or hi is None:
        return None
    return [[c - lo], [hi - c]]


def step02_labels() -> None:
    if not READOUT_ROWS:
        return
    d = OUT / "02_单字段C"
    available = _available_models()
    for model, label in MODELS:
        if model not in available:
            continue
        rows = _load_r3r4_rows(model)
        dp = [r for r in rows if r["category"] in ("D", "P")
              and r["c_full"] is not None]
        m_rows = [r for r in rows if r["category"] == "M"
                  and r["c_full"] is not None]
        all_deltas = [r["c_full"] - 0.5 for r in dp + m_rows]
        vmax, norm = _delta_norm(all_deltas)
        for dataset in DATASET_ORDER:
            sub = [r for r in dp if r["dataset"] == dataset]
            sub.sort(key=lambda r: r["c_full"] or 0)
            fig, ax = plt.subplots(figsize=(9.5, max(3.0, 0.30 * len(sub) + 1.2)))
            for yi, r in enumerate(sub):
                c = r["c_full"]
                lo, hi = _ci_parts(r, model)
                color = CMAP_DELTA(norm(c - 0.5))
                ax.errorbar(c, yi, xerr=_xerr(c, lo, hi),
                            fmt="o", color=color, mfc=color, markersize=5,
                            ecolor=INK2, elinewidth=0.7, capsize=1.6,
                            capthick=0.7)
            ax.axvline(0.5, color=INK2, linestyle=(0, (4, 4)), linewidth=0.9)
            ax.set_yticks(np.arange(len(sub)))
            ax.set_yticklabels([r["field"] for r in sub], fontsize=6.2)
            ax.set_xlabel("C-index（点=5 折等权均值，线=95% CI，色=C−0.5）")
            ax.set_title(f"{short(dataset)}（{label}，正式 D/P，n={len(sub)}）",
                         fontsize=11.5, color=INK, loc="left")
            clean_axes(ax, "x")
            save(fig, d / model / "逐癌种" /
                 f"02_{model}_DP_单字段C_{dataset}_带标签.png", "02",
                 "单字段 C 逐癌种完整标签版（D/P）", model=label, cancer=dataset)
        m_rows.sort(key=lambda r: (DATASET_ORDER.index(r["dataset"]),
                                   r["c_full"] or 0))
        fig, ax = plt.subplots(figsize=(10.5, max(4.0, 0.20 * len(m_rows) + 1.5)))
        for yi, r in enumerate(m_rows):
            c = r["c_full"]
            lo, hi = _ci_parts(r, model)
            color = CMAP_DELTA(norm(c - 0.5))
            ax.errorbar(c, yi, xerr=_xerr(c, lo, hi),
                        fmt="o", color=color, mfc=color, markersize=5,
                        ecolor=INK2, elinewidth=0.7, capsize=1.6, capthick=0.7)
        ax.axvline(0.5, color=INK2, linestyle=(0, (4, 4)), linewidth=0.9)
        ax.set_yticks(np.arange(len(m_rows)))
        ax.set_yticklabels(
            [f"{short(r['dataset'])} {r['field']}" for r in m_rows],
            fontsize=5.8)
        ax.set_xlabel("C-index（点=5 折等权均值，线=95% CI，色=C−0.5）")
        ax.set_title(f"{label} M 研究对照完整标签版（n={len(m_rows)}）",
                     fontsize=11.5, color=INK, loc="left")
        clean_axes(ax, "x")
        save(fig, d / model / f"02_{model}_M对照_单字段C_带标签.png", "02",
             "M 研究对照单字段 C 完整标签版", model=label)


def step02() -> None:
    if not READOUT_ROWS:
        return
    d = OUT / "02_单字段C"
    available = _available_models()
    for model, label in MODELS:
        if model not in available:
            _pending_model_readme(d, model, label, "02")
            continue
        rows = _load_r3r4_rows(model)
        dp = [r for r in rows if r["category"] in ("D", "P")
              and r["c_full"] is not None]
        m_rows = [r for r in rows if r["category"] == "M"
                  and r["c_full"] is not None]
        for subset, tag in ((dp, "DP"), (m_rows, "M对照")):
            fig, axes = _grid(len(DATASET_ORDER), ncol=4, figsize=(19, 25.2))
            vmax, norm = _delta_norm([r["c_full"] - 0.5 for r in subset])
            for ax, dataset in zip(axes, DATASET_ORDER):
                sub = [r for r in subset if r["dataset"] == dataset]
                sub.sort(key=lambda r: r["c_full"] or 0)
                for yi, r in enumerate(sub):
                    c = r["c_full"]
                    lo, hi = _ci_parts(r, model)
                    color = CMAP_DELTA(norm(c - 0.5))
                    ax.errorbar(c, yi, xerr=_xerr(c, lo, hi),
                                fmt="o", color=color, mfc=color, markersize=4,
                                ecolor=INK2, elinewidth=0.6, capsize=1.2,
                                capthick=0.6)
                ax.axvline(0.5, color=INK2, linestyle=(0, (4, 4)), linewidth=0.9)
                ax.set_yticks([])
                ax.set_title(f"{short(dataset)}（n={len(sub)}）", fontsize=10.5,
                             color=INK)
                clean_axes(ax, "x")
            fig.suptitle(f"02 单字段 C（{label}，"
                         f"{'正式 D/P' if tag == 'DP' else 'M 研究对照'}；"
                         f"点=5 折等权均值，线=95% CI，色=C−0.5）",
                         fontsize=14, fontweight="bold", color=INK, y=1.0)
            save(fig, d / model / f"02_{model}_{tag}_单字段C_逐癌种.png", "02",
                 f"单字段 C 逐癌种（{tag}）", model=label)
        cols = ["dataset", "field", "category", "column_type", "endpoint",
                "coverage", "support_flag", "c_full", "ci_low", "ci_high",
                "status", "c_status", "is_management", "run_dir"]
        out_rows = []
        for r in dp + m_rows:
            lo, hi = _ci_parts(r, model)
            out_rows.append({
                "dataset": r["dataset"], "field": r["field"],
                "category": r["category"],
                "column_type": r["column_type"],
                "endpoint": r["endpoint"],
                "coverage": r["coverage"],
                "support_flag": r["support_flag"],
                "c_full": r["c_full"], "ci_low": lo, "ci_high": hi,
                "status": r["status"], "c_status": r["c_status"],
                "is_management": r["is_management"],
                "run_dir": r["run_dir"],
            })
        out_rows.sort(key=lambda r: (DATASET_ORDER.index(r["dataset"]),
                                     r["field"]))
        _write_table(d / model / f"02_{model}_单字段C表.csv", cols, out_rows,
                     "02", "单字段 C 表（D/P 与 M 全部可估单元）", model=label)

        # 旧展示根 02 没有 补充材料/ 层级：R-only/全部单元表与模型主图同层。
        sd = d / model
        ronly_rows = [r for r in rows if r["c_r_only"] is not None]
        _write_table(sd / f"02_{model}_Ronly单字段C表.csv",
                     ["dataset", "field", "category", "column_type", "endpoint",
                      "coverage", "c_r_only", "ci_low", "ci_high",
                      "r_only_status", "status"],
                     [{"dataset": r["dataset"], "field": r["field"],
                       "category": r["category"],
                       "column_type": r["column_type"],
                       "endpoint": r["endpoint"], "coverage": r["coverage"],
                       "c_r_only": r["c_r_only"],
                       "ci_low": r["c_r_only_ci_low"],
                       "ci_high": r["c_r_only_ci_high"],
                       "r_only_status": r["r_only_status"],
                       "status": r["status"]} for r in ronly_rows],
                     "02", "R-only 单字段 C 表", model=label)
        _write_table(sd / f"02_{model}_全部单元表.csv",
                     ["dataset", "field", "category", "column_type", "endpoint",
                      "coverage", "c_full", "ci_low", "ci_high", "status",
                      "c_status", "run_dir"],
                     [{"dataset": r["dataset"], "field": r["field"],
                       "category": r["category"],
                       "column_type": r["column_type"],
                       "endpoint": r["endpoint"], "coverage": r["coverage"],
                       "c_full": r["c_full"],
                       "ci_low": r["c_full_ci_low"],
                       "ci_high": r["c_full_ci_high"],
                       "status": r["status"], "c_status": r["c_status"],
                       "run_dir": r["run_dir"]} for r in rows],
                     "02", "单列全部单元表（含 not_estimable）", model=label)
    missing = [label for model, label in MODELS if model not in available]
    notes = (
        "# 02 单字段C（新口径）\n\n"
        f"- 输入：{readout_source_text()}。\n"
        "- `Main` 语义沿用旧脚本：模型根放 D/P 分面、M 对照分面/带标签图与单字段 C 表；"
        "`逐癌种/` 放每个癌种的 D/P 带标签森林；R-only 表与全部单元表直接放在"
        "模型根（旧展示根 02 没有 `补充材料/` 层级）。\n"
        "- C 为 5 折外层等权均值；95% CI 为患者 bootstrap；CI 缺失时只画点，不补零宽区间。\n"
        "- 旧 20261205 的 12 癌种/5032 患者结果不并入，仅作历史对照。\n"
    )
    if missing:
        notes += (
            "- 当前只有可用模型结果；"
            f"{'、'.join(missing)} 训练未完成，对应模型目录仅 README 标 pending，"
            "不生成任何图/表/分数。\n"
        )
    _write_text(d / "README.md", notes)
    INDEX.append(["02", "02 目录 README",
                  str((d / "README.md").relative_to(ROOT)), "—", "—", "complete"])


# ================================================================ 03 R3/R4
def _r3_figure(rows: list[dict], title: str, path: Path, step: str,
               model: str, cancer: str, n_ci_missing: int) -> None:
    left = [(r, r["coverage"], r["c_full"]) for r in rows
            if r["c_full"] is not None and r["coverage"] is not None]
    right = [(r, r["coverage"], r["c_r_only"]) for r in rows
             if r["c_r_only"] is not None and r["coverage"] is not None]
    n_ronly_undef = sum(1 for r in rows
                        if r["c_r_only"] is None and r["c_full"] is not None)
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.9))
    for ax, pts, label in ((axes[0], left, "完整字段 C"),
                           (axes[1], right, "三态 R-only C")):
        deltas = [c - 0.5 for _, _, c in pts]
        vmax, norm = _delta_norm(deltas)
        for (r, cov, c) in pts:
            ax.scatter(cov, c, s=22, color=CMAP_DELTA(norm(c - 0.5)),
                       edgecolors=SURFACE, linewidths=0.5, zorder=3)
        ax.axhline(0.5, color=INK2, linestyle=(0, (4, 4)), linewidth=1.0)
        ax.axvline(0.30, color=GRAY, linestyle=(0, (2, 3)), linewidth=1.0)
        ax.set_ylim(min(0.5 - vmax, 0.35), max(0.5 + vmax, 0.65))
        ax.set_xlabel("实值覆盖率（30% 虚线=历史 R3 参照）")
        ax.set_ylabel("C-index")
        ax.set_title(f"{label}（n={len(pts)}）", fontsize=11, color=INK)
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
             "色=各面板自己的 C−0.5（蓝>0.5/红<0.5）；"
             "合法恒定预测 C=0.5 照实保留；不可估不补 0.5；"
             f"R-only 不可估 {n_ronly_undef} 单元不入右面板；"
             "未能形成完整置信区间的结果保留空 CI",
             ha="center", fontsize=8.5, color=INK2)
    save(fig, path, step, "R3 覆盖率×C（完整字段 / R-only）", model, cancer)


def _r4_figure(rows: list[dict], stats: dict, title: str, path: Path,
               step: str, model: str, cancer: str) -> None:
    pts = []
    for r in rows:
        c = r["c_full"]
        if c is None:
            continue
        s = stats.get((r["dataset"], r["field"]))
        if s is None:
            continue
        p = fnum(s.get("v_mode_ratio"))
        k = fnum(s.get("v_unique_count"))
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
             "色=完整字段 C−0.5；p 与 K 同取 experiment1 value_variation"
             "（v_mode_ratio/v_unique_count）；K=连续字段的不同数值数",
             ha="center", fontsize=8.5, color=INK2)
    save(fig, path, step, "R4 集中程度×取值种类×C", model, cancer)


def _stats_map() -> dict[tuple[str, str], dict[str, str]]:
    # 旧函数名保留；新口径直接复用 value_variation 的 (dataset, field) 映射。
    return STATS_MAP


# 旧 exp2_display_20261212 的配色/轴式：补回 V/覆盖率阅读入口时沿用，不改样式。
OLD_BLUE = "#4a6fa5"
OLD_GREEN = "#4a7a5a"


def _old_clean_axes(ax) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.grid(True, alpha=0.55, linewidth=0.7, color=GRID)
    ax.tick_params(length=0)


def _coverage_facets(rows: list[dict], c_key: str, datasets: list[str],
                     color: str, title: str, path: Path, step: str,
                     model: str, question: str) -> None:
    """旧 exp2_display 的 6 列逐癌种覆盖率×C 分面。"""
    ncol = 6
    nrow = max(1, math.ceil(len(datasets) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(20, 2.3 * nrow),
                             squeeze=False)
    for ax, dataset in zip(axes.ravel(), datasets):
        items = [r for r in rows if r["dataset"] == dataset]
        if items:
            xs = np.array([r["coverage"] for r in items])
            ys = np.array([r[c_key] for r in items])
            ax.scatter(xs, ys, s=12, color=color, alpha=0.75, linewidths=0)
            ax.axhline(0.5, color=INK2, linestyle=(0, (4, 4)), linewidth=0.7)
            ax.axvline(0.30, color=GRAY, linestyle=(0, (2, 4)),
                       linewidth=0.7)
        ax.set_ylim(0.2, 0.8)
        ax.set_xlim(-0.02, 1.02)
        ax.set_title(f"{short(dataset)} (n={len(items)})", fontsize=9,
                     color=INK, loc="left")
        _old_clean_axes(ax)
    for ax in axes.ravel()[len(datasets):]:
        ax.axis("off")
    fig.suptitle(title, fontsize=13, color=INK, y=1.005)
    save(fig, path, step, question, model)


def _paired_c_figure(pairs: list[tuple[dict, dict]], title: str, path: Path,
                     step: str, model: str, question: str) -> None:
    """旧 exp2_display 的完整列 vs R-only C 对照。"""
    fig, ax = plt.subplots(figsize=(5.6, 5.4))
    xs = np.array([a["c_full"] for a, _b in pairs])
    ys = np.array([b["c_r_only"] for _a, b in pairs])
    ax.scatter(xs, ys, s=18, color=OLD_BLUE, alpha=0.75, linewidths=0)
    ax.plot([0.25, 0.8], [0.25, 0.8], color=INK2,
            linestyle=(0, (5, 5)), linewidth=0.9)
    ax.axhline(0.5, color=GRAY, linestyle=(0, (3, 4)), linewidth=0.7)
    ax.axvline(0.5, color=GRAY, linestyle=(0, (3, 4)), linewidth=0.7)
    ax.set_xlim(0.25, 0.8)
    ax.set_ylim(0.25, 0.8)
    ax.set_xlabel("完整列 C（[R|V]）")
    ax.set_ylabel("R-only C（三态 R）")
    ax.set_title(title, fontsize=11, color=INK, loc="left")
    _old_clean_axes(ax)
    save(fig, path, step, question, model)


def step03() -> None:
    if not READOUT_ROWS:
        return
    d = OUT / "03_R3R4单字段分析"
    stats = _stats_map()
    available = _available_models()
    for model, label in MODELS:
        if model not in available:
            _pending_model_readme(d, model, label, "03")
            continue
        rows = [r for r in _load_r3r4_rows(model)
                if r["category"] in ("D", "P")]
        # 全 Cox 口径：有 C 但缺 C-CI 的 C 估计（full + r_only 两视图）。
        n_ci_missing = sum(
            int(r["c_full"] is not None
                and (r["c_full_ci_low"] is None or r["c_full_ci_high"] is None))
            + int(r["c_r_only"] is not None
                  and (r["c_r_only_ci_low"] is None
                       or r["c_r_only_ci_high"] is None))
            for r in _load_r3r4_rows(model))
        _r3_figure(rows, f"03 R3：实值覆盖率与单字段预测表现"
                         f"（{label}，全癌种 D/P 总览）",
                   d / model / f"03_{model}_R3_全癌种.png", "03", label,
                   "全部癌种", n_ci_missing)
        _r4_figure(rows, stats, f"03 R4：取值集中程度、取值种类与单字段预测表现"
                               f"（{label}，全癌种 D/P 总览）",
                   d / model / f"03_{model}_R4_全癌种.png", "03", label, "全部癌种")
        for dataset in DATASET_ORDER:
            sub = [r for r in rows if r["dataset"] == dataset]
            _r3_figure(sub, f"03 R3：{short(dataset)}（{label}）",
                       d / model / "逐癌种" / f"03_{model}_R3_{dataset}.png",
                       "03", label, dataset, n_ci_missing)
            _r4_figure(sub, stats, f"03 R4：{short(dataset)}（{label}）",
                       d / model / "逐癌种" / f"03_{model}_R4_{dataset}.png",
                       "03", label, dataset)
        # 全字段明细表（沿用旧 03 表列；缺列留空）
        table_rows = []
        for r in _load_r3r4_rows(model):
            reason = ""
            if r["c_full"] is None:
                reason = f"c_full 未估（c_status={r['c_status']}）"
            elif r["c_r_only"] is None:
                reason = f"R-only 未估（r_only_status={r['r_only_status']}）"
            table_rows.append({
                "dataset": r["dataset"], "field": r["field"],
                "category": r["category"], "coverage": r["coverage"],
                "v_observed": r["v_observed"],
                "v_mode_ratio_p": r["v_mode_ratio"],
                "v_unique_count_K": r["v_unique_count"],
                "minority_support": "", "minority_events": "",
                "v_constant": r["v_constant"],
                "c_full": r["c_full"],
                "c_full_ci_low": r["c_full_ci_low"],
                "c_full_ci_high": r["c_full_ci_high"],
                "c_r_only": r["c_r_only"],
                "c_r_only_ci_low": r["c_r_only_ci_low"],
                "c_r_only_ci_high": r["c_r_only_ci_high"],
                "c_status": r["c_status"],
                "r_only_status": r["r_only_status"],
                "v_status": r["v_status"],
                "not_estimable_reason": reason,
            })
        table_rows.sort(key=lambda r: (DATASET_ORDER.index(r["dataset"]),
                                       r["field"]))
        _write_table(d / model / f"03_{model}_全字段明细表.csv",
                     ["dataset", "field", "category", "coverage", "v_observed",
                      "v_mode_ratio_p", "v_unique_count_K", "minority_support",
                      "minority_events", "v_constant", "c_full",
                      "c_full_ci_low", "c_full_ci_high", "c_r_only",
                      "c_r_only_ci_low", "c_r_only_ci_high", "c_status",
                      "r_only_status", "v_status", "not_estimable_reason"],
                     table_rows, "03", "全字段明细表（完整列与 R-only）",
                     model=label)
        # 旧展示根 03 没有 补充材料/ 层级：补充表与模型主图同层。
        sd = d / model
        dp_full = [r for r in _load_r3r4_rows(model)
                   if r["category"] in ("D", "P") and r["c_full"] is not None]
        dp_r = {(r["dataset"], r["field"]): r for r in _load_r3r4_rows(model)
                if r["category"] in ("D", "P") and r["c_r_only"] is not None}
        _write_table(sd / f"03_{model}_R3_覆盖率与Ronly_C.csv",
                     ["dataset", "field", "coverage", "c_full", "c_r_only",
                      "delta_full_minus_ronly", "c_status", "r_only_status"],
                     [{"dataset": r["dataset"], "field": r["field"],
                       "coverage": r["coverage"], "c_full": r["c_full"],
                       "c_r_only": dp_r.get((r["dataset"], r["field"]),
                                            {}).get("c_r_only"),
                       "delta_full_minus_ronly":
                           (r["c_full"] - dp_r[(r["dataset"], r["field"])]
                            ["c_r_only"])
                           if (r["dataset"], r["field"]) in dp_r else None,
                       "c_status": r["c_status"],
                       "r_only_status":
                           dp_r.get((r["dataset"], r["field"]), {})
                           .get("r_only_status", "")}
                      for r in dp_full],
                     "03", "R3 覆盖率与完整列/R-only C", model=label)
        _write_table(sd / f"03_{model}_R4_pK表.csv",
                     ["dataset", "field", "v_mode_ratio_p",
                      "v_unique_count_K", "c_full", "category", "coverage"],
                     [{"dataset": r["dataset"], "field": r["field"],
                       "v_mode_ratio_p": r["v_mode_ratio"],
                       "v_unique_count_K": r["v_unique_count"],
                       "c_full": r["c_full"], "category": r["category"],
                       "coverage": r["coverage"]} for r in dp_full],
                     "03", "R4 p/K 与 C 明细", model=label)
        # 旧 exp2_display_20261212 阅读入口：R-only v(R→O) 表、覆盖率分面、
        # 完整列 vs R-only 对照、v×coverage；均放模型根（无 补充材料/ 层级）。
        dp_full_cov = [r for r in _load_r3r4_rows(model)
                       if r["category"] in ("D", "P")
                       and r["status"] == "complete"
                       and r["c_full"] is not None
                       and r["coverage"] is not None]
        dp_ronly_cov = [r for r in _load_r3r4_rows(model)
                        if r["category"] in ("D", "P")
                        and r["r_only_status"] == "complete"
                        and r["c_r_only"] is not None
                        and r["coverage"] is not None]
        vrows = [r for r in _load_r3r4_rows(model)
                 if r["category"] in ("D", "P") and r["v_mean"] is not None]
        _write_table(sd / f"Main_03_vR含O表_{model}.csv",
                     ["dataset", "field", "endpoint", "category", "coverage",
                      "v_mean", "v_ci_low", "v_ci_high", "v_status"],
                     vrows, "03", "v(R→O) 表", model=label)
        if dp_full_cov:
            _coverage_facets(
                dp_full_cov, "c_full", DATASET_ORDER, OLD_BLUE,
                f"03 R3 覆盖率×单字段 C（{label}，完整列，D/P；"
                f"虚线=0.5 与 30% 历史线）",
                sd / f"03_{model}_R3_覆盖率×完整列C_逐癌种.png",
                "03", label, "覆盖率×完整列 C 逐癌种分面")
        if dp_ronly_cov:
            _coverage_facets(
                dp_ronly_cov, "c_r_only", DATASET_ORDER, OLD_GREEN,
                f"03 R3 覆盖率×单字段 C（{label}，R-only，D/P；"
                f"虚线=0.5 与 30% 历史线）",
                sd / f"03_{model}_R3_覆盖率×Ronly_C_逐癌种.png",
                "03", label, "覆盖率×R-only C 逐癌种分面")
        full_map = {(r["dataset"], r["field"]): r for r in dp_full_cov}
        pairs = [(full_map[(r["dataset"], r["field"])], r)
                 for r in dp_ronly_cov
                 if (r["dataset"], r["field"]) in full_map]
        if pairs:
            _paired_c_figure(
                pairs,
                f"03 完整列与 R-only 对照（{label}，D/P，n={len(pairs)}）",
                sd / f"03_{model}_完整列vs_Ronly_C_{model}.png",
                "03", label, "完整列与 R-only 单字段 C 对照")
        if vrows:
            fig, ax = plt.subplots(figsize=(6.4, 4.4))
            xs = np.array([r["coverage"] for r in vrows])
            ys = np.array([r["v_mean"] for r in vrows])
            ax.scatter(xs, ys, s=16, color=OLD_GREEN, alpha=0.8,
                       linewidths=0)
            ax.axhline(0.0, color=INK2, linestyle=(0, (4, 4)), linewidth=0.8)
            ax.axvline(0.30, color=GRAY, linestyle=(0, (2, 4)),
                       linewidth=0.7)
            ax.set_xlim(-0.02, 1.02)
            ax.set_title(f"03 R→O 可用度 v 与覆盖率（{label}，D/P，"
                         f"n={len(vrows)}）", fontsize=11, color=INK,
                         loc="left")
            ax.set_xlabel("实值覆盖率")
            ax.set_ylabel("v(R→O) = 1 − NLL_model/NLL_baseline（R-only）")
            _old_clean_axes(ax)
            save(fig, sd / f"Main_03_vR含O_覆盖率_{model}.png", "03",
                 "R→O 可用度 v 与覆盖率", label)
    notes = (
        "# 03 R3R4单字段分析（新口径）\n\n"
        f"- 输入：{readout_source_text()}"
        "（完整列 full 与三态 R-only 两视图）+ "
        "`results/experiment1_statistics_20261212/tables/value_variation.csv`"
        "（p=v_mode_ratio，K=v_unique_count）。\n"
        "- 模型根放 R3/R4 全癌种图与全字段明细表；`逐癌种/` 放每癌种 R3/R4；"
        "R3 两视图表、R4 p/K 表直接放在模型根（旧展示根 03 没有 `补充材料/` 层级）。\n"
        "- 旧 `exp2_display_20261212` 阅读入口（均放模型根）："
        "`Main_03_vR含O表_<model>.csv`（R-only v 真实值）、"
        "`03_<model>_R3_覆盖率×完整列C_逐癌种.png`、"
        "`03_<model>_R3_覆盖率×Ronly_C_逐癌种.png`、"
        "`03_<model>_完整列vs_Ronly_C_<model>.png`、"
        "`Main_03_vR含O_覆盖率_<model>.png`。\n"
        "- R3 页脚口径：合法恒定预测 C=0.5 照实保留；不可估不补 0.5；"
        "未能形成完整置信区间的结果保留空 CI。\n"
        "- 30% 与 95% 仅为历史参照线，不是删除阈值；低覆盖列全部保留。\n"
        "- 旧 20261205 的 12 癌种结果不并入。\n"
    )
    missing = [label for model, label in MODELS if model not in available]
    if missing:
        notes += (
            "- 当前只有可用模型结果；"
            f"{'、'.join(missing)} 训练未完成，对应模型目录仅 README 标 pending，"
            "不生成任何图/表/分数。\n"
        )
    _write_text(d / "README.md", notes)
    INDEX.append(["03", "03 目录 README",
                  str((d / "README.md").relative_to(ROOT)), "—", "—", "complete"])


# ================================================================ 04/05 未运行
def _pending_chapter(path: Path, step: str, title: str, reason: str,
                     old_ref: str, planned: str) -> None:
    path.mkdir(parents=True, exist_ok=True)
    text = (
        f"# {step} {title}（{reason}）\n\n"
        f"- 旧展示口径：`{old_ref}`（只读历史参考，不复制旧分数/旧图）。\n"
        f"- 新口径输入：{planned}\n"
        f"- 状态：{reason}。本目录保留旧展示根对应层级"
        f"（模型子目录 / 逐癌种 / 补充材料，视章节而定），"
        f"但没有任何新图或新分数。\n"
        f"- 不伪造图/分数；待对应训练/汇总产物落盘后，用同一展示脚本补跑。\n"
    )
    _write_text(path / "README.md", text)
    _write_json(path / "display_status.json",
                {"step": step, "title": title, "status": reason,
                 "reason": planned, "old_reference": old_ref})
    INDEX.append([step, f"{title}（{reason}）",
                  str((path / "README.md").relative_to(ROOT)), "—", "—",
                  reason])


def _pair_rows(model: str) -> list[dict[str, str]]:
    # 旧函数名保留。新口径 32 癌种 pair 评估未运行；旧 12 癌种 pair 文件
    # （cox_pairs_all / mlp_snn pairs_all）只在 _backup/旧 results 中作历史参考，
    # 这里返回空列表，绝不把旧分数当作新口径输入。
    return []


def _pair_delta(row: dict[str, str], model: str) -> float | None:
    # 旧函数名保留；字段名兼容旧 pair 表，但新口径当前无输入。
    return fnum(row.get("Delta_max", row.get("delta_vs_best_single", "")))


def step04() -> None:
    d = OUT / "04_字段组合"
    for model, _label in MODELS:
        for sub in ("逐癌种", "补充材料"):
            (d / model / sub).mkdir(parents=True, exist_ok=True)
    # 旧根 04/多字段组 只有 补充材料/；不建空的 逐癌种/。
    (d / "多字段组" / "补充材料").mkdir(parents=True, exist_ok=True)
    _pending_chapter(
        d, "04", "字段组合", "pending",
        "results_display/字段研究_完整结果_20261205_backup/04_字段组合",
        "新口径双字段组合训练尚未运行（旧 cox_pairs_all 581 对 / "
        "mlp_snn pairs_all 721 对为 12 癌种旧结果，不冒充新口径）；"
        "新输入应为 32 癌种 pair 评估产物。")


def step05() -> None:
    d = OUT / "05_结构与正负组合收益"
    for model, _label in MODELS:
        for sub in ("逐癌种", "补充材料"):
            (d / model / sub).mkdir(parents=True, exist_ok=True)
    _pending_chapter(
        d, "05", "结构与正负组合收益", "pending",
        "results_display/字段研究_完整结果_20261205_backup/05_结构与正负组合收益",
        "新口径 pair Δ_pair 与正负组结构分布尚未运行；旧 05 的 ECDF/联合网格/"
        "逐癌种平面为 12 癌种旧结果，不复制。")


def step05_overlays() -> None:
    # 旧函数名保留。旧 05 的“12 癌种叠加正负并列”依赖 pair Δ_pair；
    # 新口径 pair 评估未运行，因此不生成任何叠加图（由 step05 统一写 pending）。
    if _pair_rows("clinic_cox"):
        return
    log("05 overlays skipped: 新口径 pair Δ_pair 未运行")


# ================================================================ 06 R5 重合组（新结构组清单）
def _group_units(dataset: str, fields: list[str]) -> list[dict]:
    lookup = {(u["node_a"], u["node_b"]): u
              for u in STRUCT_UNITS[dataset]["VV"]}
    out = []
    for field_a, field_b in combinations(fields, 2):
        node_a, node_b = f"{field_a}:V", f"{field_b}:V"
        key = (node_a, node_b) if node_a < node_b else (node_b, node_a)
        unit = lookup.get(key)
        if unit is not None:
            out.append(unit)
    return out


def step06() -> None:
    d = OUT / "06_R5重合组"
    groups = read_csv(R5 / "groups.csv")
    group_members = {}
    for g in groups:
        try:
            fields = json.loads(g["fields"])
        except Exception:
            fields = []
        group_members[g["group_id"]] = fields

    fig, axes = _grid(len(DATASET_ORDER), ncol=8, figsize=(30, 15.6))
    for ax, dataset in zip(axes, DATASET_ORDER):
        _plane_frame(ax, dataset, "VV")
        points, _ = _xy_rows(_survey_rows(dataset, "VV"))
        _batch_scatter(ax, points, 10, GRAY, "o", 2, 0.75)
        ds_groups = [g for g in groups if g["dataset"] == dataset]
        group_points = []
        for g in ds_groups:
            units = _group_units(dataset, group_members[g["group_id"]])
            group_points.extend(_xy_rows(units)[0])
        _batch_scatter(ax, group_points, 70, BLUE, "o", 4,
                       linewidth=1.5, filled=False)
        if ds_groups:
            ax.text(0.98, 0.03, f"{len(ds_groups)} 组", transform=ax.transAxes,
                    fontsize=9, color=INK, ha="right")
        ax.set_title(short(dataset), fontsize=10.5, color=INK)
        clean_axes(ax)
    fig.suptitle(f"06 R5：{len(DATASET_ORDER)} 癌种 VV 平面高重合区"
                 f"（蓝圈={len(groups)} 组候选边位置；"
                 f"s≥{THRESH} 边带/角区为候选参照）",
                 fontsize=14, fontweight="bold", color=INK, y=1.0)
    save(fig, d / f"06_平面_L区_{len(DATASET_ORDER)}癌种分面.png", "06",
         f"{len(DATASET_ORDER)} 癌种高重合区与候选组边位置")

    # 12 癌种叠加着色版（旧图名保留，数字改为新癌种数）
    fig, ax = plt.subplots(figsize=(9.6, 8.2))
    lo = min(_s_limits(x, "VV")[0] for x in DATASET_ORDER)
    hi = max(_s_limits(x, "VV")[1] for x in DATASET_ORDER)
    hi = max(hi, THRESH + 0.02)
    _plane_frame_values(ax, lo, hi)
    ax.text((THRESH + hi) / 2, (THRESH + hi) / 2, "角区：\n双向强依赖候选",
            fontsize=8, color=INK2, ha="center", va="center")
    for dataset in DATASET_ORDER:
        points, _ = _xy_rows(_survey_rows(dataset, "VV"))
        _batch_scatter(ax, points, 8, CANCER_COLORS[dataset], "o", 2, 0.7)
    group_points = []
    for g in groups:
        units = _group_units(g["dataset"], group_members[g["group_id"]])
        group_points.extend(_xy_rows(units)[0])
    _batch_scatter(ax, group_points, 70, INK, "o", 4,
                   linewidth=1.6, filled=False)
    ax.set_title(f"06 R5：{len(DATASET_ORDER)} 癌种叠加高重合区"
                 f"（黑圈={len(groups)} 组候选边；颜色=癌种）",
                 fontsize=11.5, color=INK, loc="left", pad=8)
    clean_axes(ax)
    _cancer_legend(fig, DATASET_ORDER)
    fig.subplots_adjust(bottom=0.18)
    save(fig, d / "06_平面_L区_32癌种叠加_癌种着色.png", "06",
         f"{len(DATASET_ORDER)} 癌种叠加高重合区（颜色=癌种）")

    for source, name, question in (
            ("groups.csv", "06_组清单.csv", "R5 连通分量组清单"),
            ("vv_maximal_groups.csv", "06_极大组清单.csv", "R5 极大组清单"),
            ("job_plan_groups.csv", "06_组臂作业清单.csv", "R5 组臂作业清单"),
            ("per_cancer_counts.csv", "06_逐癌种组计数.csv", "R5 逐癌种组计数"),
            ("legacy14_comparison.csv", "06_旧14组对照.csv", "旧 14 组到新列对照")):
        src = R5 / source
        if not src.is_file():
            continue
        rows = read_csv(src)
        _write_table(d / name, list(rows[0]) if rows else ["dataset"], rows,
                     "06", question)
    notes = (
        "# 06 R5重合组（2026-12-12 新结构，非训练）\n\n"
        "- 输入：`results/experiment2_r5_groups_20261212/`。\n"
        f"- 组（连通分量）{len(groups)} 个；极大组见 `06_极大组清单.csv`；"
        "组臂作业清单 312 行（×3 模型）全部 ready。\n"
        "- 本目录只放组清单/作业清单与 VV 平面位置图"
        "（`06_平面_L区_32癌种分面.png`、"
        "`06_平面_L区_32癌种叠加_癌种着色.png`）；**Δ_group 组效应未运行**，"
        "旧 06 的 14 组 Δ_group 区间图不复制。\n"
        "- 组臂作业尚需运行器把 `group_fields` JSON 列 ID 列表转换为多列入口后才能训练；"
        "本轮不训练。\n"
        "- 旧 14 组是 12 癌种、441 legal DP 字段、含 Cox 显著锚点的极大组；"
        "新组是 32 癌种、列级单位、无锚点筛选的极大团，二者不可直接比数"
        "（见 `06_旧14组对照.csv`）。\n"
    )
    _write_text(d / "README.md", notes)
    INDEX.append(["06", "06 目录 README",
                  str((d / "README.md").relative_to(ROOT)), "—", "—",
                  "partial（组清单/作业已备，Δ_group 与训练未运行）"])


# ================================================================ 07 管理字段扩展（M）
def _m_forest(rows: list[dict], label: str, path: Path, question: str) -> None:
    rows = sorted(rows, key=lambda r: (DATASET_ORDER.index(r["dataset"]),
                                       r["field"]))
    fig, ax = plt.subplots(figsize=(12.5, max(6.0, 0.20 * len(rows) + 2.0)))
    band_lo, band_hi = 0.5 - 0.005, 0.5 + 0.005
    ax.axvspan(band_lo, band_hi, color=LIGHT, alpha=0.85, linewidth=0, zorder=0)
    for yi, r in enumerate(rows):
        c = r["c_full"]
        lo, hi = r["c_full_ci_low"], r["c_full_ci_high"]
        if lo is not None and hi is not None:
            color = BLUE if lo > 0.5 else (RED if hi < 0.5 else GRAY)
            xerr = [[c - lo], [hi - c]]
            markerface, edge = color, color
        else:
            color = GRAY
            xerr = None
            markerface, edge = "none", INK2
        ax.errorbar(c, yi, xerr=xerr, fmt="o", color=color, mfc=markerface,
                    mec=edge, markersize=4.2, ecolor=INK2, elinewidth=0.7,
                    capsize=1.6, capthick=0.7, zorder=3)
    ax.axvline(0.5, color=INK2, linestyle=(0, (4, 4)), linewidth=0.9)
    values = [v for r in rows for v in
              (r["c_full"], r["c_full_ci_low"], r["c_full_ci_high"])
              if v is not None]
    lo_x = min(values) - 0.03 if values else 0.30
    hi_x = max(values) + 0.03 if values else 0.75
    ax.set_xlim(lo_x, hi_x)
    ax.set_yticks(np.arange(len(rows)))
    ax.set_yticklabels([f"{short(r['dataset'])} {r['field']}" for r in rows],
                       fontsize=5.8)
    ax.set_xlabel("C-index（点=5 折等权均值；线=95% CI；灰带=±0.005 中性区）")
    n_blue = sum(1 for r in rows if r["c_full_ci_low"] is not None
                 and r["c_full_ci_low"] > 0.5)
    n_red = sum(1 for r in rows if r["c_full_ci_high"] is not None
                and r["c_full_ci_high"] < 0.5)
    ax.set_title(f"07 管理字段扩展：M 单列 C（{label}，"
                 f"{len(rows)} 单元；蓝 {n_blue} / 红 {n_red} / 灰 "
                 f"{len(rows) - n_blue - n_red}）",
                 fontsize=12.5, fontweight="bold", color=INK, loc="left")
    clean_axes(ax, "x")
    handles = [Line2D([0], [0], marker="o", linestyle="", color=BLUE,
                      label=f"CI 下界>0.5（n={n_blue}）"),
               Line2D([0], [0], marker="o", linestyle="", color=RED,
                      label=f"CI 上界<0.5（n={n_red}）"),
               Line2D([0], [0], marker="o", linestyle="", color=GRAY,
                      label="不确定"),
               Line2D([0], [0], marker="o", linestyle="", color=INK2,
                      markerfacecolor="none", label="CI 缺失（只画点）")]
    ax.legend(handles=handles, loc="lower right", fontsize=8.5)
    save(fig, path, "07", question, model=label)


def step07() -> None:
    if not READOUT_ROWS:
        return
    d = OUT / "07_管理字段扩展"
    m_rows = [r for r in READOUT_ROWS if r["category"] == "M"
              and r["c_full"] is not None]
    available = _available_models()
    models_with_m = [model for model, _label in MODELS
                     if any(r["model"] == model for r in m_rows)]
    done_labels = [MODEL_LABEL[model] for model in models_with_m]
    missing = [label for model, label in MODELS if model not in available]
    # 主表：已完成模型的 M 单列 C（旧名 Main_管理字段_主表.csv）
    _write_table(d / "Main_管理字段_主表.csv",
                 ["dataset", "field", "model", "endpoint", "column_type",
                  "coverage", "c_full", "c_full_ci_low", "c_full_ci_high",
                  "n_folds_complete", "status", "c_status", "run_dir"],
                 [{"dataset": r["dataset"], "field": r["field"],
                   "model": r["model"], "endpoint": r["endpoint"],
                   "column_type": r["column_type"], "coverage": r["coverage"],
                   "c_full": r["c_full"],
                   "c_full_ci_low": r["c_full_ci_low"],
                   "c_full_ci_high": r["c_full_ci_high"],
                   "n_folds_complete": r["n_folds_complete"],
                   "status": r["status"], "c_status": r["c_status"],
                   "run_dir": r["run_dir"]} for r in m_rows],
                 "07", f"M 单变量主表（已完成模型：{'/'.join(done_labels)}）",
                 model="/".join(done_labels))
    # 主森林图：旧主模型 MLP 可用时沿用；否则用当前已完成的主模型（Cox）。
    primary_model = ("mlp_clinic_flatten" if "mlp_clinic_flatten" in models_with_m
                     else models_with_m[0])
    primary = [r for r in m_rows if r["model"] == primary_model]
    _m_forest(primary, MODEL_LABEL[primary_model], d / "Main_M_森林图.png",
              f"M 单字段森林图（{MODEL_LABEL[primary_model]}，全部 M 单元）")
    for model, label in MODELS:
        if model not in models_with_m:
            continue
        sub = [r for r in m_rows if r["model"] == model]
        _m_forest(sub, label, d / "补充材料" / f"Main_M_森林图_{model}.png",
                  f"M 单字段森林图（{label}）")
        _write_table(d / "补充材料" / f"07_M_单列C表_{model}.csv",
                     ["dataset", "field", "model", "endpoint", "coverage",
                      "c_full", "c_full_ci_low", "c_full_ci_high", "status"],
                     [{"dataset": r["dataset"], "field": r["field"],
                       "model": r["model"], "endpoint": r["endpoint"],
                       "coverage": r["coverage"], "c_full": r["c_full"],
                       "c_full_ci_low": r["c_full_ci_low"],
                       "c_full_ci_high": r["c_full_ci_high"],
                       "status": r["status"]} for r in sub],
                     "07", f"M 单列 C 表（{label}）", model=label)
    if len(models_with_m) == len(MODELS):
        _write_table(d / "补充材料" / "07_M_单列C表_全部模型.csv",
                     ["dataset", "field", "model", "endpoint", "coverage",
                      "c_full", "c_full_ci_low", "c_full_ci_high", "status"],
                     [{"dataset": r["dataset"], "field": r["field"],
                       "model": r["model"], "endpoint": r["endpoint"],
                       "coverage": r["coverage"], "c_full": r["c_full"],
                       "c_full_ci_low": r["c_full_ci_low"],
                       "c_full_ci_high": r["c_full_ci_high"],
                       "status": r["status"]} for r in m_rows],
                     "07", "M 单列 C 表（全部模型）", model="三模型")
    # KM / TSS 新口径未运行：只留状态，不复制旧 12 癌种图
    (d / "KM").mkdir(parents=True, exist_ok=True)
    _write_text(d / "KM" / "README.md",
                "# KM（新口径未运行）\n\n"
                "旧 `07_管理字段扩展/KM/` 的 28 项 KM 图为 12 癌种/旧 M 口径，"
                "不在新根重画或复制。新 32 癌种 KM 专题尚未运行；"
                "历史参考见 `results_display/字段研究_完整结果_20261205_backup/"
                "07_管理字段扩展/KM/`。\n")
    pending_note = (
        f"- {'、'.join(missing)}：pending（训练未完成，不生成图/表/分数）。\n"
        if missing else "")
    _write_text(d / "补充材料" / "07_状态.md",
                "# 07 状态说明\n\n"
                f"- M 单列 C：当前已完成 {'/'.join(done_labels)}"
                "（来自 per_task_summary 的 M 类单元）。\n"
                + pending_note +
                "- KM：未运行（新口径）。\n"
                "- TSS 中心整理/规模核查：未运行（新口径）；旧 11 单元表不复制。\n")
    notes = (
        "# 07 管理字段扩展（新口径）\n\n"
        f"- 已放入：`Main_管理字段_主表.csv`（{len(m_rows)} 行 M 单元，"
        f"{'/'.join(done_labels)}）、"
        f"`Main_M_森林图.png`（{MODEL_LABEL[primary_model]} 主图）、"
        "`补充材料/Main_M_森林图_<model>.png` 与 M 单列 C 表。\n"
        + pending_note +
        "- 未运行：KM、TSS（新口径均未出图/出表）；`KM/` 仅保留 README 状态，"
        "不复制旧 12 癌种图。\n"
        f"- M 的 C 来自 {readout_source_text()}；"
        "5 折外层均值与 95% CI；CI 缺失只画点。\n"
        "- 待审：TCGA-UCS `field_signal_03_tss_code`（M）输入 token 碰撞，"
        "研究结论未验收；数值保留、未伪记训练失败、未删除字段。\n"
        + f"- 数据源状态：{readout_stage_note()}\n"
    )
    _write_text(d / "README.md", notes)
    INDEX.append(["07", "07 目录 README",
                  str((d / "README.md").relative_to(ROOT)), "—", "—",
                  "partial（Cox only）" if missing
                  else "partial（M 完成；KM/TSS 未运行）"])


# ================================================================ 08 固定配置与双字段比较（投影表）
def step08() -> None:
    d = OUT / "08_固定配置与双字段比较"
    sd = d / "补充材料"
    sd.mkdir(parents=True, exist_ok=True)
    names = {
        "projection_report.csv": ("Main_08_论文方案投影报告.csv",
                                  "四方案×32 癌种投影报告"),
        "full_columns.csv": ("Main_08_FULL列清单.csv", "FULL 列清单"),
        "column_expansion.csv": ("Main_08_列展开表.csv", "模板字段列展开表"),
        "group_expansion_summary.csv": ("Main_08_组展开汇总.csv",
                                        "语义组多列展开汇总"),
    }
    for source, (name, question) in names.items():
        src = PROJ / source
        if not src.is_file():
            log(f"08 投影表缺失，跳过：{source}")
            continue
        rows = read_csv(src)
        _write_table(d / name, list(rows[0]) if rows else ["dataset"], rows,
                     "08", question, model="三模型")
    for source, name in (("projection_report.json", "08_投影报告.json"),
                         ("acceptance_checks.json", "08_验收检查.json")):
        src = PROJ / source
        if src.is_file():
            shutil.copyfile(src, sd / name)
            INDEX.append(["08", f"投影附文件（{source} 复用）",
                          str((sd / name).relative_to(ROOT)), "三模型", "—",
                          "complete"])
            print(f"wrote {(sd / name).relative_to(ROOT)}")

    # 投影保留输入列数热图（32×4）
    report = read_csv(PROJ / "projection_report.csv")
    works = ["MULTISURV", "SURVPGC", "MMSURV", "INTEGRATIVE_DNN"]
    matrix = np.full((len(DATASET_ORDER), len(works)), np.nan)
    for row in report:
        if row["dataset"] in DATASET_ORDER and row["work"] in works:
            matrix[DATASET_ORDER.index(row["dataset"]),
                   works.index(row["work"])] = fnum(row["n_input_columns"]) or 0
    fig, ax = plt.subplots(figsize=(7.8, 13.2))
    im = ax.imshow(matrix, aspect="auto", cmap="Blues", vmin=0,
                   vmax=np.nanmax(matrix) if np.isfinite(matrix).any() else 1)
    ax.set_xticks(np.arange(len(works)))
    ax.set_xticklabels(works, rotation=35, ha="right", fontsize=9)
    ax.set_yticks(np.arange(len(DATASET_ORDER)))
    ax.set_yticklabels([short(x) for x in DATASET_ORDER], fontsize=8)
    for i in range(len(DATASET_ORDER)):
        for j in range(len(works)):
            if np.isfinite(matrix[i, j]):
                ax.text(j, i, f"{int(matrix[i, j])}", ha="center", va="center",
                        fontsize=6.2,
                        color="#fff" if matrix[i, j] >= np.nanmax(matrix) * 0.6
                        else INK)
    ax.set_title("08 论文方案投影：实际输入列数（32 癌种 × 4 方案）",
                 fontsize=12.5, fontweight="bold", color=INK, loc="left")
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    save(fig, d / "Main_08_投影保留列数热图.png", "08",
         "四方案投影实际输入列数热图", model="三模型")
    notes = (
        "# 08 固定配置与双字段比较（投影已备，训练未运行）\n\n"
        "- 已放入（新口径 exp3 投影表）：`Main_08_论文方案投影报告.csv`、"
        "`Main_08_FULL列清单.csv`、`Main_08_列展开表.csv`、"
        "`Main_08_组展开汇总.csv`、`Main_08_投影保留列数热图.png`；"
        "`补充材料/` 放投影 JSON 与验收检查。\n"
        "- 未运行：固定配置训练、FULL vs 最佳双字段配对区间（旧 08 的 "
        "`Fixed_C_vs_pairs`、`forest_best_pair_vs_full` 等为 12 癌种旧结果，"
        "不复制、不冒充新口径）。\n"
        "- 投影口径：32 癌种、正式 D/P 池 843 单元、FULL 1502 列；"
        "4 方案×32 癌种=128 行全部 ready，not_applicable=0。\n"
    )
    _write_text(d / "README.md", notes)
    INDEX.append(["08", "08 目录 README",
                  str((d / "README.md").relative_to(ROOT)), "—", "—",
                  "partial（投影完成；固定配置/双字段训练未运行）"])


# ================================================================ 09/10 未运行
def step09() -> None:
    d = OUT / "09_多模态结构"
    (d / "逐癌种").mkdir(parents=True, exist_ok=True)
    (d / "补充材料").mkdir(parents=True, exist_ok=True)
    _pending_chapter(
        d, "09", "多模态结构", "not_run",
        "results_display/字段研究_完整结果_20261205_backup/09_多模态结构",
        "新设计的 P/G/PG 扩展关系、全部两两与最佳互补组尚未运行；"
        "旧 12 癌种/k=5 的 KIRC/LIHC/LUAD/LUSC 图只在 _backup 作历史参考，"
        "不复制到新根。")
    _write_table(d / "结果索引.csv", ["步骤", "问题", "图表路径", "模型",
                                      "癌种", "状态"],
                 [{"步骤": "09", "问题": "多模态结构新设计（未运行）",
                   "图表路径": str((d / "README.md").relative_to(ROOT)),
                   "模型": "—", "癌种": "—", "状态": "not_run"}],
                 "09", "09 子索引（仅状态）")


def step10() -> None:
    d = OUT / "_附录_新增章节" / "10_推荐字段集稳定性"
    _pending_chapter(
        d, "10", "推荐字段集稳定性", "not_run",
        "（旧展示根无 10 章；这是 2026-12 新规划章节）",
        "实验四推荐列集稳定性与迁移损失尚未运行。")


# ================================================================ 根索引 / README / 报告
def index_00() -> None:
    d = OUT / "_附录_新增章节" / "00_字段与数据统计"
    mapping = [
        ("Main_字段存在性热图.png", "字段存在性热图"),
        ("Main_覆盖率分布图.png", "覆盖率分布图"),
        ("Main_记录组成堆叠图.png", "记录组成堆叠图"),
        ("Main_常数与近常数计数图.png", "常数与近常数计数图"),
        ("Main_读出列组分布图.png", "读出列组分布图"),
        ("README.md", "00 目录 README（实验一统计）"),
        ("报告.md", "实验一统计报告"),
    ]
    for name, question in mapping:
        path = d / name
        if path.is_file():
            INDEX.append(["00", question, str(path.relative_to(ROOT)), "—",
                          "—", "complete（新增前置章节）"])
    sd = d / "补充材料"
    if sd.is_dir():
        for path in sorted(sd.glob("*.csv")):
            INDEX.append(["00", f"实验一统计补充表（{path.name}）",
                          str(path.relative_to(ROOT)), "—", "—",
                          "complete（新增前置章节）"])


def write_index() -> None:
    header = ["步骤", "问题", "图表路径", "模型", "癌种", "状态"]
    INDEX.append([
        "来源",
        f"readout 数据源（--summary-tag {SUMMARY_TAG}）",
        READOUT_SOURCE_CURRENT, "—", "—",
        "legacy three-state" if READOUT_IS_LEGACY
        else "final" if READOUT_IS_FINAL else "Cox 阶段产物"])
    cox_only = bool(READOUT_ROWS) and _available_models() <= {"clinic_cox"}
    seen, rows = set(), []
    for row in INDEX:
        key = (row[0], row[2])
        if key in seen:
            continue
        seen.add(key)
        if cox_only and row[0] in {"02", "03", "07"} and row[5] == "complete":
            row = [row[0], row[1], row[2], row[3], row[4],
                   "partial（Cox only）"]
        rows.append(row)
    rows.sort(key=lambda r: (r[0], r[2]))
    with (OUT / "结果索引.csv").open("w", encoding="utf-8-sig",
                                     newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(header)
        writer.writerows(rows)
    print(f"index: {len(rows)} rows -> 结果索引.csv")


def _readout_document(text: str) -> str:
    """Keep deleted readout results out of current documentation."""
    if READOUT_ROWS:
        return text
    text = text.replace(
        "- 02/03 的 C 为 5 折外层等权均值，95% CI 为患者 bootstrap；CI 缺失时只画点。",
        "- 02/03 无有效结果，待按已裁定协议重跑；旧图表已永久删除。")
    text = text.replace(
        "- 07 的 M 单列 C 来自新 readout summary；KM/TSS 未运行，不复制旧 12 癌种图。",
        "- 07 无有效结果，待重跑；KM/TSS 未运行，不复制旧图。")
    text = text.replace(
        "- 重排前快照：`_pre_reorg_20261213/`（不删除，供回溯）。",
        "- `_pre_reorg_20261213/` 仅保留未受影响部分；其中旧 02/03 已永久删除。")
    lines = []
    for line in text.splitlines():
        if line.startswith("|"):
            cells = line.split("|")
            label = cells[1].strip().strip("`")
            if label[:2] in {"02", "03", "07"}:
                if len(cells) == 6:  # Old/current directory comparison.
                    cells[3] = " 无有效结果，已永久删除 "
                    cells[4] = " blocked：待重跑 "
                elif len(cells) == 5 and label in {"02", "03", "07"}:
                    cells[2] = " blocked "
                    cells[3] = " 无有效结果，待按已裁定协议重跑 "
                elif len(cells) == 5:
                    cells[3] = " blocked（无有效结果，待重跑） "
                line = "|".join(cells)
        lines.append(line)
    return "\n".join(lines) + "\n"


def write_root_readme() -> None:
    cox_only = bool(READOUT_ROWS) and _available_models() <= {"clinic_cox"}
    s02 = ("partial（Cox only；MLP/SNN pending）" if cox_only
           else "complete" if READOUT_ROWS else "blocked（无有效结果，待重跑）")
    s07 = ("partial（Cox only；KM/TSS 未运行；MLP/SNN pending）" if cox_only
           else "partial" if READOUT_ROWS else "blocked（无有效结果，待重跑）")
    readout_note = (
        "当前 02/03/07 只有 Cox（clinic_cox）已完成结果；MLP/SNN 训练未完成，"
        "对应模型目录仅放 pending README，不生成图/表/分数。"
        if cox_only else
        "02/03 的 C 为 5 折外层等权均值，95% CI 为患者 bootstrap；CI 缺失时只画点。")
    readout07_note = (
        "07 的 M 单列 C 来自新 readout summary，当前仅 Cox；KM/TSS 未运行。"
        if cox_only else
        "07 的 M 单列 C 来自新 readout summary；KM/TSS 未运行，不复制旧 12 癌种图。")
    text = f"""# 字段研究 完整结果 20261212（2026-12-13 按旧展示根重排）

本根按旧展示根 `results_display/字段研究_完整结果_20261205_backup/` 的
**文件层级与命名方式**组织，脚本由旧展示脚本
`results_display/scripts/字段研究_完整结果_20261205.py` 复制并适配
（新脚本：`results_display/scripts/字段研究_完整结果_20261213.py`），
只把 OUT 换到本目录，输入源换成 2026-12-12 新口径产物。

## 章节与状态

章节编号沿用 **01–09**；02/03/07 只在对应模型结果可用时生成，未完成模型只建目录并放 pending README。

| 章节 | 内容 | 状态 |
|---|---|---|
| `01_字段双向结构` | 实验二问题一：1,630 列 RR/VV 两两结构、等价类、派生链、缺失块 | complete |
| `02_单字段C` | 实验二 3a：单列 C（full / R-only）与 M 研究对照 | {s02} |
| `03_R3R4单字段分析` | 实验二 3c：R3 覆盖率×C、R4 p/K×C、V(R→O) 与完整列/R-only 对照 | {s02} |
| `04_字段组合` | 旧 04 双字段组合（新口径未运行） | pending |
| `05_结构与正负组合收益` | 旧 05 结构×组合收益（新口径未运行） | pending |
| `06_R5重合组` | 新结构 R5 组清单/极大组/组臂作业 + VV 平面位置 | partial（Δ_group/训练未运行） |
| `07_管理字段扩展` | M 单列 C 表/森林图（新）；KM/TSS 未运行 | {s07} |
| `08_固定配置与双字段比较` | 论文方案投影表/热图（新）；固定配置训练未运行 | partial |
| `09_多模态结构` | 旧 09 新设计尚未运行 | not_run |

### 附录：新增章节

以下两章是 2026-12 新增、旧展示根没有对应编号章节，统一放在
`_附录_新增章节/`，不占用根下 01–09 编号：

| 附录章节 | 内容 | 状态 |
|---|---|---|
| `_附录_新增章节/00_字段与数据统计` | 实验一 32 癌种/10,494 患者字段统计 | complete |
| `_附录_新增章节/10_推荐字段集稳定性` | 实验四推荐列集稳定性与迁移损失 | not_run |

## 关键口径

- 新口径为 32 个 TCGA 癌种（排除 PCPG），固定 split 10,494 患者；
  旧 20261205_backup 为 12 癌种/5,032 患者历史口径，只读对照，不并入新结论。
- 01 的展示阈值用新结构报告口径 **s≥0.95**（旧脚本的 0.9 边带仅历史样式）。
- {readout_note}
- 06 的 R5 组是 32 癌种、列级单位、无 Cox 锚点筛选的极大团；旧 14 组不可直接比数。
- {readout07_note}
- 待审：TCGA-UCS `field_signal_03_tss_code`（M）输入 token 碰撞，研究结论未验收；
  数值保留，不伪记训练失败、不删除字段、不改图式；其他 M 字段不扩大。
- 08 只放 exp3 方案投影表/热图；旧 08 的固定配置/双字段比较为旧口径，未并入。
- 04/05/09 没有任何新图或新分数，只保留旧层级与 README/状态文件。
- 01/02/03 的补充表/图直接放在章节目录（01）或模型目录（02/03）下，
  不再有 `补充材料/` 层级，与旧展示根一致；07/08 的 `补充材料/` 保留。

## 数据来源

- 实际读取：{readout_source_text()}。
- {readout_stage_note()}
- 旧 `summary/` 仅阶段产物，不删不移；最终全模型刷新用
  `--summary-tag summary_all_models_20261214`。

## 入口

- 总索引：`结果索引.csv`（列：步骤,问题,图表路径,模型,癌种,状态）。
- 重排说明：`整理报告.md`；逐项映射：`整理映射.csv`。
- 运行记录：`日志.md`。
- 附录新增章节：`_附录_新增章节/`。
- 重排前快照：`_pre_reorg_20261213/`（不删除，供回溯）。

## 生成命令

```bash
/data/fangyuxuan/miniconda3/envs/SurvPGC/bin/python \\
  results_display/scripts/字段研究_完整结果_20261213.py \\
  --summary-tag {SUMMARY_TAG}
```
"""
    _write_text(OUT / "README.md", _readout_document(text))


def write_log() -> None:
    counts = {}
    for row in INDEX:
        counts[row[0]] = counts.get(row[0], 0) + 1
    cox_only = bool(READOUT_ROWS) and _available_models() <= {"clinic_cox"}
    lines = [
        "# 字段研究完整结果 2026-12-13 新口径重排",
        "",
        "- 模板：`results_display/scripts/字段研究_完整结果_20261205.py`（旧 12 癌种）。",
        "- 新脚本：`results_display/scripts/字段研究_完整结果_20261213.py`。",
        "- 输出根：`results_display/字段研究_完整结果_20261212/`。",
        "- 重排前快照：`_pre_reorg_20261213/`。",
        f"- readout 数据源：{readout_source_text()}。\n"
        f"- 输入：structure 32 癌种、readout full 视图记录 {len(READOUT_ROWS)} 行"
        f"（其中 C 可估 {sum(1 for r in READOUT_ROWS if r['c_full'] is not None)} 行；"
        f"{'当前仅 clinic_cox' if cox_only else '全部可用模型'}）、"
        f"R5 groups {len(read_csv(R5 / 'groups.csv'))} 组、"
        f"投影报告 {len(read_csv(PROJ / 'projection_report.csv'))} 行。",
        "- 不训练、不使用 GPU、不重算 summary；旧 12 癌种分数不并入。",
        "",
        "## 索引计数",
    ]
    for step in sorted(counts):
        lines.append(f"- {step}: {counts[step]} 项")
    lines += [
        "",
        "## 状态",
        "- 根下编号章节严格 01–09；00 与 10 为附录新增章节（`_附录_新增章节/`）。",
        ("- 02/03 仅生成 Cox（clinic_cox）；MLP/SNN 训练未完成，模型目录只放 pending README；补充表与主图同层。"
         if cox_only else
         "- 01/02/03 完整重排；补充表与主图同层。"
         if READOUT_ROWS else
         "- 01 保留；02/03/07 无有效结果，待重跑，不创建空目录。"),
        "- 04/05/09 未运行（只保留旧层级空位/README/状态）；10 为附录新增未运行。",
        "- 06 组清单/组臂作业已备，Δ_group 未运行；06 叠加图名为 32 癌种。",
        ("- 07 仅完成 Cox M 表/图；MLP/SNN pending；KM/TSS 未运行。"
         if cox_only else
         "- 07 M 完成，KM/TSS 未运行。"
         if READOUT_ROWS else
         "- 07 无有效结果，待重跑；KM/TSS 未运行。"),
        "- 08 投影完成，固定配置/双字段训练未运行。",
    ]
    _write_text(OUT / "日志.md", "\n".join(lines) + "\n")


def write_report_and_mapping() -> None:
    mapping = [
        # step, old_dir, old_func, old_input, new_input, actual_output, status, note
        ("00", "（旧根无 00 章）", "（无）",
         "results_display/RSTATE_20261203/ 等旧统计入口",
         "results/experiment1_statistics_20261212/",
         "_附录_新增章节/00_字段与数据统计/（保留 2026-12-12 已生成的 5 图 + 报告 + 21 张补充表）",
         "done", "附录新增章节；不占用根下 01–09 编号"),
        ("01", "01_字段双向结构/", "step01 / step01_overlay",
         "results/r5_relation_survey_20261203/bidirectional_pairs.csv",
         "results/experiment2_structure_20261212/pairwise/<dataset>/<dataset>/"
         "edges.csv + equivalence_classes.csv",
         "01_总览_VV分面.png / 01_总览_RR分面.png / "
         "01_总览_{VV,RR}_全癌种着色.png / 逐癌种/01_<dataset>_VV_RR.png / "
         "01_逐癌种结构主表.csv / 01_强双向对_主表.csv / "
         "01 根下 7 张补充表+四通道图+方法说明（无 补充材料/ 层级）",
         "done", "阈值 0.9→0.95（新结构口径）；网格 3×4→8 行×4 列；"
         "补充表按旧根放在 01 根"),
        ("02", "02_单字段C/<model>/{4 图+表, 逐癌种}", "step02 / step02_labels / "
         "_load_r3r4_rows",
         "results/cox_converged_recompute_20261203/r3r4_summary/ + "
         "results/r3r4_20261203/r3r4_summary_mlp_snn/",
         readout_source_text() + "（view=full；D/P 与 M）",
         "clinic_cox/ 全套（4 图+表、32 张逐癌种 D/P 森林、R-only/全部单元表，"
         "无 补充材料/ 层级）；mlp_clinic_flatten/、snn_clinic_flatten/ 仅 README pending",
         "partial（Cox only）", "旧根 02 无 补充材料；R-only/全部单元表与模型主图同层；"
         "MLP/SNN 训练未完成，不生成图/表/分数"),
        ("03", "03_R3R4单字段分析/<model>/{R3,R4 图+明细表, 逐癌种}", "step03 / _r3_figure / "
         "_r4_figure / _stats_map",
         "results/r3r4_20261203/stats/field_stats.csv + r3r4 summary",
         readout_source_text() + "（full + r_only）+ "
         "experiment1_statistics_20261212/tables/value_variation.csv（p/K）",
         "clinic_cox/ 全套（R3/R4 全癌种图、64 张逐癌种图、全字段明细表、"
         "R3/R4 表、Main_03_vR含O表、覆盖率×完整列/R-only 逐癌种分面、"
         "完整列vs_Ronly、v×覆盖率图，均在模型根；无 补充材料/ 层级）；"
         "mlp_clinic_flatten/、snn_clinic_flatten/ 仅 README pending",
         "partial（Cox only）", "旧根 03 无 补充材料；补充表与模型主图同层；"
         "MLP/SNN 训练未完成，不生成图/表/分数"),
        ("04", "04_字段组合/<model>/{逐癌种,补充材料} + 多字段组/", "step04 / "
         "_pair_rows / _pair_delta",
         "results/cox_significant_pairs_converged_20261204/ + "
         "results/mlp_snn_significant_pairs_20261204/",
         "（新口径 pair 评估未运行）",
         "目录层级 + README.md + display_status.json（无图/分数）",
         "pending", "旧 pair 结果为 12 癌种，不冒充新口径；step04 主体未执行"),
        ("05", "05_结构与正负组合收益/<model>/{逐癌种,补充材料}", "step05 / "
         "step05_overlays",
         "results/cox_significant_pairs_converged_20261204/ + 旧正负结构",
         "（新口径 pair 评估未运行）",
         "目录层级 + README.md + display_status.json（无图/分数）",
         "pending", "旧 05 ECDF/联合网格/逐癌种平面为 12 癌种，不复制"),
        ("06", "06_R5重合组/", "step06",
         "results/r5_maximal_groups_20261204/vv_maximal_groups.csv + "
         "r5_group_effects_20261204/group_effects.csv",
         "results/experiment2_r5_groups_20261212/{groups.csv,"
         "vv_maximal_groups.csv,job_plan_groups.csv,per_cancer_counts.csv,"
         "legacy14_comparison.csv}",
         "06_平面_L区_32癌种分面.png / 06_平面_L区_32癌种叠加_癌种着色.png / "
         "06_组清单.csv / 06_极大组清单.csv / "
         "06_组臂作业清单.csv / 06_逐癌种组计数.csv / 06_旧14组对照.csv",
         "partial", "新结构无 Δ_group 组效应；旧 06 的 Δ_group 区间图不复制；"
         "组臂 312 行 ready 但未训练"),
        ("07", "07_管理字段扩展/{KM,补充材料} + Main_M_*", "step07 + "
         "字段研究_物化0708_20261205.materialize_07",
         "results_display/RSTATE_20261203/.../管理字段/（70 单元）+ "
         "results/m_management_km_20261203/",
         readout_source_text() + "（category=M；当前仅 clinic_cox 可用）；"
         "KM/TSS 新口径未运行",
         "Main_管理字段_主表.csv（Cox M 单元）/ Main_M_森林图.png（Cox）/ "
         "补充材料/Main_M_森林图_clinic_cox.png / "
         "补充材料/07_M_单列C表_clinic_cox.csv / KM/README.md（未运行）",
         "partial（Cox only）", "旧 07 为 12 癌种 70 单元 M + KM28 + TSS11；"
         "新根只放已完成 Cox M，MLP/SNN pending，KM/TSS 标记未运行，不复制旧图"),
        ("08", "08_固定配置与双字段比较/补充材料", "字段研究_补三批_20261205 + "
         "字段研究_物化0708_20261205.materialize_08",
         "results/exp3_pair_distribution_20261205/ + "
         "results/exp3_fixed_vs_pairs_20261205/ + exp3_compare_20261204",
         "results/exp3_paper_projection_20261212/{projection_report.csv,"
         "full_columns.csv,column_expansion.csv,group_expansion_summary.csv,"
         "projection_report.json,acceptance_checks.json}",
         "Main_08_论文方案投影报告.csv / Main_08_FULL列清单.csv / "
         "Main_08_列展开表.csv / Main_08_组展开汇总.csv / "
         "Main_08_投影保留列数热图.png / 补充材料/2 JSON",
         "partial", "只放新投影；旧 08 固定配置/双字段比较为旧口径，未复制"),
        ("09", "09_多模态结构/{逐癌种,补充材料}", "09_多模态结构_20261207.py",
         "results/experiment5_quantized_structure_20261207/",
         "（新设计未运行）",
         "目录层级 + README.md + 结果索引.csv（仅状态）",
         "not_run", "旧 12 癌种 k=5 图仅 _backup 历史参考，不复制"),
        ("10", "（旧根无 10 章）", "（无）",
         "（无）", "实验四未运行",
         "_附录_新增章节/10_推荐字段集稳定性/README.md + display_status.json",
         "not_run", "附录新增规划章节；旧根无此章"),
        # 细粒度：逐图/表类型
        ("01a", "01_字段双向结构/（根图）", "step01",
         "旧 bidirectional_pairs survey",
         "experiment2_structure pairwise edges + equivalence_classes",
         "01_总览_VV分面.png / 01_总览_RR分面.png / "
         "01_总览_{VV,RR}_全癌种着色.png",
         "done", "8 列×4 行；阈值 s≥0.95"),
        ("01b", "01_字段双向结构/逐癌种/", "step01",
         "旧 survey 按 12 癌种", "experiment2_structure pairwise 按 32 癌种",
         "逐癌种/01_<dataset>_VV_RR.png（32 张）",
         "done", "文件命名规则与旧根一致"),
        ("01c", "01_字段双向结构/（主表）", "step01_supplement（新增）",
         "旧无本地主表", "per_dataset_structure_summary.csv + equivalence_classes.csv",
         "01_逐癌种结构主表.csv（33 行）/ 01_强双向对_主表.csv（328 行）",
         "done", "强双向对=同支持集双向 F=1、s≥0.95 的 328 个无序对"),
        ("01d", "01_字段双向结构/（补充表/图，同层）", "step01_supplement（新增）",
         "旧 01 引用外部 RSTATE 表", "experiment2_structure structure_reads/",
         "01_四通道双向结构_全癌种.png + 7 张全表 + 01_方法说明.md（均在 01 根）",
         "done", "旧根 01 无 补充材料/；收尾后直接放 01 根"),
        ("02a", "02_单字段C/<model>/（根图/表）", "step02",
         "旧 r3r4 summary（12 癌种）",
         readout_source_text() + "（view=full，D/P + M）",
         "02_<model>_DP_单字段C_逐癌种.png / "
         "02_<model>_M对照_单字段C_逐癌种.png / "
         "02_<model>_M对照_单字段C_带标签.png / 02_<model>_单字段C表.csv",
         "partial（Cox only）", "每模型 D/P 分面 + M 分面/带标签 + 单字段C表；"
         "当前仅 clinic_cox，MLP/SNN pending"),
        ("02b", "02_单字段C/<model>/逐癌种/", "step02_labels",
         "旧 12 癌种", readout_source_text() + "（view=full，D/P）",
         "逐癌种/02_<model>_DP_单字段C_<dataset>_带标签.png（32 张/模型）",
         "partial（Cox only）", "Cox 32 张；MLP/SNN pending"),
        ("02c", "02_单字段C/<model>/（补充表，同层）", "step02（新增）",
         "旧无", readout_source_text() + "（full + r_only）",
         "02_<model>_Ronly单字段C表.csv / 02_<model>_全部单元表.csv（模型根）",
         "partial（Cox only）", "旧根 02 无 补充材料/；收尾后直接放模型根；"
         "当前仅 Cox"),
        ("03a", "03_R3R4单字段分析/<model>/（根图）", "step03 / _r3_figure / _r4_figure",
         "旧 field_stats + r3r4 summary",
         readout_source_text() + " + value_variation.csv（p/K）",
         "03_<model>_R3_全癌种.png / 03_<model>_R4_全癌种.png",
         "partial（Cox only）", "R3 完整列/R-only 双面板；R4 p×C / p×K / K×C 三面板；"
         "当前仅 clinic_cox"),
        ("03b", "03_R3R4单字段分析/<model>/逐癌种/", "step03",
         "旧 12 癌种", readout_source_text() + " + value_variation.csv",
         "逐癌种/03_<model>_R3_<dataset>.png + R4_<dataset>.png（64 张/模型）",
         "partial（Cox only）", "Cox 64 张；MLP/SNN pending"),
        ("03c", "03_R3R4单字段分析/<model>/（明细表）",
         "_stats_map + 旧配套表逻辑",
         "旧 r3r4 stats/handoff", readout_source_text() + " + value_variation.csv",
         "03_<model>_全字段明细表.csv（1,630 行/模型）",
         "partial（Cox only）", "旧列保留；minority_support/minority_events "
         "新口径无对应列，留空；当前仅 Cox"),
        ("03d", "03_R3R4单字段分析/<model>/（补充表，同层）", "step03（新增）",
         "旧无", readout_source_text(),
         "03_<model>_R3_覆盖率与Ronly_C.csv / 03_<model>_R4_pK表.csv（模型根）",
         "partial（Cox only）", "旧根 03 无 补充材料/；收尾后直接放模型根；"
         "当前仅 Cox"),
        ("03e", "03_R3R4单字段分析/<model>/（V/覆盖率入口）",
         "旧 exp2_display_20261212 step03",
         "旧 v(R→O)/覆盖率阅读入口",
         readout_source_text() + "（R-only v 与 coverage）",
         "Main_03_vR含O表_<model>.csv / "
         "03_<model>_R3_覆盖率×完整列C_逐癌种.png / "
         "03_<model>_R3_覆盖率×Ronly_C_逐癌种.png / "
         "03_<model>_完整列vs_Ronly_C_<model>.png / "
         "Main_03_vR含O_覆盖率_<model>.png（均在模型根）",
         "partial（Cox only）", "沿用旧 exp2_display 图式/配色/轴/命名；"
         "当前仅 Cox，MLP/SNN pending"),
        ("06a", "06_R5重合组/（图）", "step06",
         "旧 12 癌种 survey + 旧 14 组",
         "experiment2_r5_groups groups.csv + experiment2_structure pairwise VV",
         "06_平面_L区_32癌种分面.png / "
         "06_平面_L区_32癌种叠加_癌种着色.png",
         "partial", "蓝圈/黑圈=97 组候选边；Δ_group 未运行"),
        ("06b", "06_R5重合组/（表）", "step06（新增）",
         "旧 group_effects/maximal_groups",
         "experiment2_r5_groups/*.csv",
         "06_组清单.csv / 06_极大组清单.csv / 06_组臂作业清单.csv / "
         "06_逐癌种组计数.csv / 06_旧14组对照.csv",
         "partial", "组臂 312 行 ready；无组效应分数"),
        ("07a", "07_管理字段扩展/Main_M_*", "step07 + _m_forest（新增）",
         "旧 RSTATE 管理字段 70 单元（12 癌种）",
         readout_source_text() + "（category=M；当前仅 clinic_cox 可用）",
         "Main_管理字段_主表.csv（Cox M 单元）/ Main_M_森林图.png（Cox）/ "
         "补充材料/Main_M_森林图_clinic_cox.png / "
         "补充材料/07_M_单列C表_clinic_cox.csv",
         "partial（Cox only）", "M 当前仅 Cox；MLP/SNN pending；CI 缺失只画点"),
        ("07b", "07_管理字段扩展/KM/", "旧 materialize_07 / KM重做",
         "旧 KM 28 项 + TSS 11 单元（12 癌种）",
         "（新 32 癌种 KM/TSS 未运行）",
         "KM/README.md + 补充材料/07_状态.md（无旧图副本）",
         "not_run", "不复制旧 12 癌种 KM/TSS 图"),
        ("08a", "08_固定配置与双字段比较/Main_08_*", "step08（新增）",
         "旧 exp3 pair/fixed 产物",
         "results/exp3_paper_projection_20261212/",
         "Main_08_论文方案投影报告.csv / Main_08_FULL列清单.csv / "
         "Main_08_列展开表.csv / Main_08_组展开汇总.csv / "
         "Main_08_投影保留列数热图.png / 补充材料/2 JSON",
         "partial", "投影完成；固定配置/双字段训练未运行"),
        ("08b", "08_固定配置与双字段比较/（Fixed/forest）", "旧补三批/物化08",
         "旧 Fixed_C_vs_pairs、forest_best_pair_vs_full 等",
         "（新口径未运行）",
         "无（未复制旧图）",
         "not_run", "旧 08 固定配置/双字段比较为 12 癌种旧口径"),
    ]
    header = ["章节", "旧目录", "旧脚本函数", "旧输入", "新输入", "实际输出",
              "状态", "备注"]
    if not READOUT_ROWS:
        mapping = [row for row in mapping if row[0][:2] not in {"02", "03", "07"}]
    with (OUT / "整理映射.csv").open("w", encoding="utf-8-sig",
                                    newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=header)
        writer.writeheader()
        for row in mapping:
            writer.writerow(dict(zip(header, row)))

    index_path = OUT / "结果索引.csv"
    if index_path.is_file():
        with index_path.open(encoding="utf-8-sig", newline="") as fh:
            n_index = max(0, sum(1 for row in csv.reader(fh) if row) - 1)
    else:
        n_index = len(INDEX)
    text = f"""# 整理报告：按旧展示根重排（2026-12-13）

## 1 任务与做法

- 模板：`results_display/scripts/字段研究_完整结果_20261205.py`（旧 12 癌种）。
- 新脚本：`results_display/scripts/字段研究_完整结果_20261213.py`
  （复制旧脚本，保留 `step01`–`step07`、`step01_overlay`、`step05_overlays`、
  `_plane_frame`、`_r3_figure`、`_r4_figure`、`_cancer_legend` 等函数名与章节结构；
  OUT 改为 `results_display/字段研究_完整结果_20261212/`，输入换成新口径产物）。
- 重排前快照：`_pre_reorg_20261213/`（原 00/01/02/03 + 根 README/日志/索引；
  01/02/03 为移动备份，00 为复制保留）。
- 2026-12-13 收尾（用户裁定）：01/02/03 的 `补充材料/` 文件上移到父目录并删除空
  目录；00/10 移入 `_附录_新增章节/`；04 多字段组空 `逐癌种/` 删除；
  06 叠加图更名为 `06_平面_L区_32癌种叠加_癌种着色.png`。
- 只读输入：`results/experiment1_statistics_20261212/`、
  `results/experiment2_structure_20261212/`、
  {readout_source_text()}、
  `results/experiment2_r5_groups_20261212/`、
  `results/exp3_paper_projection_20261212/`。
- 数据源状态：{readout_stage_note()}
- 不训练、不使用 GPU、不重算 summary；旧 12 癌种分数不并入任何新图/新表。

## 2 与 _backup 的层级对照

| 层级 | _backup（20261205） | 新根（20261212） | 对照 |
|---|---|---|---|
| 根 | README.md / 日志.md / 结果索引.csv | 同 + 整理报告.md / 整理映射.csv + _pre_reorg_20261213/ + _附录_新增章节/ | 多报告/映射/快照/附录 |
| 00 | 无 | `_附录_新增章节/00_字段与数据统计` | 附录新增（不占根下编号） |
| 01 | 4 张 01_总览图 + 逐癌种/ | 同 + 8 张补充表/图 + 2 张主表（均在 01 根） | 补充表/图同层，无 补充材料/ |
| 02 | <model>/{{4 图+表, 逐癌种/}} | clinic_cox/ 6 图+表 + 逐癌种/；MLP/SNN 仅 pending README | 补充表同层，无 补充材料/ |
| 03 | <model>/{{R3,R4 全癌种+明细表, 逐癌种/}} | clinic_cox/ 10 图+表 + 逐癌种/；MLP/SNN 仅 pending README | 补充表/V/覆盖率入口同层，无 补充材料/ |
| 04 | <model>/{{逐癌种,补充材料}} + 多字段组/补充材料/ | 同（仅空目录/README/状态） | pending；多字段组无 逐癌种/ |
| 05 | <model>/{{逐癌种,补充材料}} | 同（仅空目录/README/状态） | pending |
| 06 | 根图/表 | 根图/表（新组清单；32 癌种图名） | partial |
| 07 | Main_* + KM/ + 补充材料/ | 同（M 新，仅 Cox；KM 仅 README；补充材料 Cox 图） | partial（Cox only） |
| 08 | Main_* + 补充材料/ | 同（投影表/热图） | partial |
| 09 | 逐癌种/ + 补充材料/ + 结果索引.csv | 同（仅 README/状态索引） | not_run |
| 10 | 无 | `_附录_新增章节/10_推荐字段集稳定性` | 附录新增（不占根下编号） |

## 3 章节状态

| 章节 | 状态 | 说明 |
|---|---|---|
| 00（附录） | done | 附录新增；5 主图 + 报告 + 21 补充表，原样保留 |
| 01 | done | 32 癌种 RR/VV 分面、全癌种着色、32 张逐癌种；结构主表/强双向对/8 张补充表/图均在 01 根 |
| 02 | partial（Cox only） | clinic_cox 模型子目录：D/P 分面、M 分面/带标签、单字段C表、32 张逐癌种 D/P 森林、R-only/全部单元表同层；MLP/SNN pending |
| 03 | partial（Cox only） | clinic_cox R3/R4 全癌种图、64 张逐癌种图、全字段明细表、R3/R4 表、V(R→O) 表、覆盖率×完整列/R-only 与完整列vs_Ronly/v×覆盖率图（模型根）；MLP/SNN pending |
| 04 | pending | 旧层级保留；新 pair 评估未运行 |
| 05 | pending | 旧层级保留；新 pair 评估未运行 |
| 06 | partial | 97 组/104 极大组/312 组臂作业 + 2 张 VV 平面；Δ_group 未运行 |
| 07 | partial（Cox only） | Cox M 单元表 + 森林；MLP/SNN pending；KM/TSS 未运行；TCGA-UCS `field_signal_03_tss_code`（M）待审：输入 token 碰撞，研究结论未验收（数值保留，不伪记失败、不删字段） |
| 08 | partial | 4 张投影表 + 热图 + 2 JSON；固定配置/双字段训练未运行 |
| 09 | not_run | 新设计未运行；旧图不复制 |
| 10（附录） | not_run | 附录新增规划章节未运行 |

## 4 无法适配的旧脚本函数与原因

1. `_pair_rows` / `_pair_delta` / `step04` / `step05` / `step05_overlays`：
   依赖旧 12 癌种 `cox_significant_pairs_converged_20261204`、
   `mlp_snn_significant_pairs_20261204` 与正负结构产物；新口径 32 癌种
   pair 评估尚未运行。新脚本保留函数名与章节，但只写 pending 状态，不生成图/分数。
2. 旧 `step06` 的 `Δ_group` 部分：依赖旧 `r5_group_effects_20261204/group_effects.csv`；
   新结构只做了组清单/极大组/组臂作业，没有组效应结果。新脚本只保留
   平面位置图与组清单，`Δ_group` 区间图标为未运行。
3. 旧 `step07` 的 KM/TSS 物化：旧 KM 28 项、TSS 11 单元为 12 癌种/旧 M 口径；
   新 32 癌种 KM/TSS 未运行，按“不得复制旧图冒充新结果”只写 README 状态。
4. 旧 08 的固定配置/双字段比较（`Fixed_C_vs_pairs`、`forest_best_pair_vs_full`、
   `FULL_pair_percentile` 等）：训练与比较未在新口径运行；新 08 只放 exp3 投影表/热图。
5. 旧 09 的 `09_多模态结构_20261207.py`：新设计未运行；不复制旧 12 癌种
   KIRC/LIHC/LUAD/LUSC 图。

## 5 明确的口径/命名偏差

- **02/03/07 模型范围**：当前只有 Cox（clinic_cox）完成；MLP/SNN 训练未完成，
  02/03 仅建目录 + README pending，07 只出 Cox M 表/图；不生成空图/空表或假分数，
  索引状态为 `partial（Cox only）`。
- **阈值**：旧展示脚本用 0.9 边带/角区；新结构报告口径为 s≥0.95。
  01/06 新图统一用 0.95，并已在图题/README 标注；这是口径适配，不是样式改动。
- **癌种数**：旧 12 → 新 32（排除 PCPG）。所有逐癌种展开按 32 癌种；
  文件名保留旧规则 `01_<dataset>_VV_RR.png`、`02_<model>_DP_单字段C_<dataset>_带标签.png` 等。
- **00/10 附录**：旧根无 00/10；两章移入 `_附录_新增章节/`，根下编号章节
  严格为 01–09，不改变旧层级。
- **01/02/03 补充表**：旧根 01/02/03 都没有 `补充材料/` 层级；收尾后 01 的
  8 张补充表/图直接放 01 根，02/03 的 R-only/全部单元/R3/R4 补充表直接放
  各 `<model>/` 根，并删除空的 `补充材料/` 目录。
- **04 空占位**：`04_字段组合/多字段组/逐癌种/` 已删除（旧根多字段组只有
  `补充材料/`）；模型子目录下的 `逐癌种/补充材料/` 为空占位，等待新 pair 产物。
  无任何图/分数，仅保留层级。
- **07 KM**：新根 `07_管理字段扩展/KM/` 只保留 README 状态；旧根 28 个
  KM 字段子目录不复制（新口径未运行）。
- **06 文件名**：`06_平面_L区_12癌种叠加_癌种着色.png` 已收尾重命名为
  `06_平面_L区_32癌种叠加_癌种着色.png`，索引/README/映射/报告同步。
- **旧版/参考目录**：新根不复制旧 `补充材料/旧版/`；旧图只在 _backup。

## 6 运行与校验

- 运行命令：
  ```bash
  /data/fangyuxuan/miniconda3/envs/SurvPGC/bin/python \\
    results_display/scripts/字段研究_完整结果_20261213.py \\
    --summary-tag {SUMMARY_TAG}
  ```
- 产物：本根 `结果索引.csv` 共 {n_index} 项；按章节计数见 `日志.md`。
- 01 的现有图表与目录保留；02/03/07 只在有效 readout summary 存在时生成。
- 索引项数按当前实际输出统计；已删除结果不纳入索引。
- 树 diff（不含 `_pre_reorg_20261213/` 快照）：新-only 仅 `_附录_新增章节/`；
  old-only 仅 07 KM 旧字段子目录（57 个目录）与 04/05 的 `补充材料/旧版/`
  （6 个目录）；其余章节/模型/逐癌种层级一致。
- 所有新图沿用旧脚本白底、墨色、蓝正红负、Main_/01_/02_/03_ 命名与
  逐癌种展开；未改科学口径、未训练、未使用 GPU、未重算 summary。
"""
    _write_text(OUT / "整理报告.md", _readout_document(text))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--summary-tag", default=SUMMARY_TAG_DEFAULT,
        help="readout summary tag under --readout-root; "
             "Cox 阶段刷新用 summary，最终刷新用 summary_all_models_20261214")
    parser.add_argument(
        "--readout-root", type=Path, default=None,
        help="results root containing <tag>/per_task_summary.csv; required for a "
             "new type-wise root")
    parser.add_argument(
        "--allow-legacy-summary", action="store_true",
        help="explicitly allow a historical summary without protocol/encoding "
             "metadata (legacy three-state display only)")
    parser.add_argument(
        "--out-root", type=Path, default=None,
        help="display output root override (default: "
             "results_display/字段研究_完整结果_20261212)")
    args = parser.parse_args(argv)
    global OUT
    if args.out_root is not None:
        OUT = args.out_root.resolve()
    configure_readout(args.summary_tag, args.readout_root,
                      args.allow_legacy_summary)
    setup_style()
    OUT.mkdir(parents=True, exist_ok=True)
    for sub in ("01_字段双向结构", "04_字段组合",
                "05_结构与正负组合收益", "06_R5重合组",
                "08_固定配置与双字段比较", "09_多模态结构", "_附录_新增章节"):
        (OUT / sub).mkdir(parents=True, exist_ok=True)
    load_structure()
    load_readout()
    index_00()
    step01()
    step01_overlay()
    step01_supplement()
    step02()
    step02_labels()
    step03()
    step04()
    step05()
    step05_overlays()
    step06()
    step07()
    step08()
    step09()
    step10()
    write_index()
    write_log()
    write_root_readme()
    write_report_and_mapping()
    print(f"done: {len(INDEX)} index entries")


if __name__ == "__main__":
    main()
