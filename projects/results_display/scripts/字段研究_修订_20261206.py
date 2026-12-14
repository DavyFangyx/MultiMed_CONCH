#!/usr/bin/env python3
"""字段研究全套展示修订(2026-12-06 用户逐项修改,第一批):
任务1/2/3——163 组整理入 04/多字段组、正负组结构分布实放 05 结构分布、
05 平面主图重做(蓝正红负零灰)、01–06 目录按 总览/逐癌种/表格 整理。
移动已在交付目录内的展示文件(用户授权整理层级),旧版入 旧版/;原件不动。
索引随之重建(0 缺失);KM 重做在第二批脚本。
"""
from __future__ import annotations

import csv
import json
import os
import shutil
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path("/tmp") / "mplconfig"))
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.colors import TwoSlopeNorm
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results_display" / "字段研究_完整结果_20261205"
IDX = OUT / "结果索引.csv"
SURVEY = ROOT / "results" / "r5_relation_survey_20261203" / "bidirectional_pairs.csv"
PN = ROOT / "results" / "positive_negative_structure_20261204"
DG = ROOT / "results" / "deduplicated_compatibility_groups_20261205"

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK2 = "#52514e"
GRID = "#d9d8d4"
BLUE = "#2a78d6"
RED = "#e34948"
GRAY = "#b8b7b2"
LIGHT = "#f0efec"
BAND = "#eceae6"
BAND_CORNER = "#dedbd6"
CMAP_DELTA = None  # set after import of delivery module
DATASET_ORDER = ["TCGA-BLCA", "TCGA-GBM", "TCGA-HNSC", "TCGA-KIRC", "TCGA-LAML",
                 "TCGA-LUAD", "TCGA-LUSC", "TCGA-OV", "TCGA-PAAD", "TCGA-SKCM",
                 "TCGA-STAD", "TCGA_LIHC"]
MODELS = [("clinic_cox", "Cox"), ("mlp_clinic_flatten", "MLP"),
          ("snn_clinic_flatten", "SNN")]

MOVES: list[tuple[Path, Path]] = []
NEW_ROWS: list[dict[str, str]] = []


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


def fnum(value: str):
    try:
        return float(value)
    except (ValueError, TypeError):
        return None


def save(fig, path: Path) -> None:
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {path.relative_to(ROOT)}")


def clean_axes(ax, axis: str = "both") -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.grid(True, axis=axis, alpha=0.6, linewidth=0.8, color=GRID)
    ax.tick_params(length=0)


def short(dataset: str) -> str:
    return dataset.replace("TCGA-", "").replace("TCGA_", "")


def move(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if src.exists():
        shutil.move(str(src), str(dst))
        MOVES.append((src, dst))
        print(f"moved {src.name} -> {dst.relative_to(OUT)}")


def _pair_rows(model: str):
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "fd", ROOT / "results_display" / "scripts" / "字段研究_完整结果_20261205.py")
    fd = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fd)
    global CMAP_DELTA
    CMAP_DELTA = fd.CMAP_DELTA
    return fd._pair_rows(model), fd._pair_delta


# ---------------------------------------------------------------- 05 平面重做(仅配色)
ZERO = "#c9c7c1"


def _signed_color(delta: float | None):
    if delta is None or delta == 0:
        return ZERO
    return BLUE if delta > 0 else RED


def _size_of(delta: float, vmax: float) -> float:
    return 14 + 60 * min(abs(delta) / vmax, 1.0)


def _sf(path: str, n: int = 20) -> str:
    tail = path.rsplit(".", 1)[-1]
    return tail if len(tail) <= n else tail[:n - 2] + "…"


def _survey_loc(survey, key):
    direct = survey.get(key)
    if direct is not None:
        return direct, False
    rev = survey.get((key[1], key[0]))
    return rev, rev is not None


def _plane_frame(ax, dataset: str, ptype: str) -> tuple[float, float]:
    lo, hi = _slim(dataset, ptype)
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
    return lo, hi


def _draw_pt(ax, x, y, delta, supp_ok, r, vmax: float) -> None:
    color = _signed_color(delta)
    ax.scatter(x, y, s=_size_of(delta or 0.0, vmax), color=color, zorder=3,
               facecolors="none" if not supp_ok else color,
               edgecolors=color,
               linewidths=1.2 if not supp_ok else 0.0)
    lo_c = fnum(r.get("Delta_max_ci_low", ""))
    hi_c = fnum(r.get("Delta_max_ci_high", ""))
    if lo_c is not None and ((lo_c > 0) or (hi_c < 0)):
        ax.scatter(x, y, s=20, marker="*", color=INK,
                   edgecolors=SURFACE, linewidths=0.7, zorder=4)


def fig05_main(model: str, label: str) -> None:
    rows, pair_delta = _pair_rows(model)
    d = OUT / "05_结构与正负组合收益" / model
    d.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 7.6))
    for ax, ptype, title in ((axes[0], "VV", "VV（内容）"),
                             (axes[1], "RR", "RR（记录状态）")):
        lo = min(_slim(x, ptype)[0] for x in DATASET_ORDER)
        hi = max(_slim(x, ptype)[1] for x in DATASET_ORDER)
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
        survey = {(r["field_a"], r["field_b"]): r
                  for r in read_csv(SURVEY) if r["pair_type"] == ptype}
        n_pos = n_neg = n_zero = n_located = n_undef = n_low = 0
        for r in rows:
            delta = pair_delta(r, model)
            key = (r["field_a"], r["field_b"])
            sv, swapped = _survey_loc(survey, key)
            if not sv:
                continue
            x = fnum(sv["s_ba"] if swapped else sv["s_ab"])
            y = fnum(sv["s_ab"] if swapped else sv["s_ba"])
            if x is None or y is None:
                n_undef += 1
                continue
            n_located += 1
            supp_ok = sv["support_sufficient_ab"] == "True" \
                and sv["support_sufficient_ba"] == "True"
            if not supp_ok:
                n_low += 1
            if delta is None:
                continue
            if delta > 0:
                n_pos += 1
            elif delta < 0:
                n_neg += 1
            else:
                n_zero += 1
            _draw_pt(ax, x, y, delta, supp_ok, r, vmax=1e9)
        ax.set_xlabel("s(A→B)")
        ax.set_ylabel("s(B→A)")
        ax.set_title(f"{title}\n（可定位 {n_located}，未定义 {n_undef} 不入坐标；"
                     f"正 {n_pos} / 负 {n_neg} / 零 {n_zero}，低支持 {n_low}）",
                     fontsize=10.5, color=INK, loc="left", pad=8)
        clean_axes(ax)
    handles = [Line2D([0], [0], marker="o", linestyle="", color=BLUE,
                      label="Δ_pair>0"),
               Line2D([0], [0], marker="o", linestyle="", color=RED,
                      label="Δ_pair<0"),
               Line2D([0], [0], marker="o", linestyle="", color=ZERO,
                      markerfacecolor=ZERO, label="Δ_pair=0"),
               Line2D([0], [0], marker="o", linestyle="",
                      markerfacecolor="none", markeredgecolor=BLUE,
                      color="none", label="支持不足（同色空心 1.2pt）"),
               Line2D([0], [0], marker="*", linestyle="", color=INK,
                      markerfacecolor=INK, label="Δ 配对区间不含 0")]
    fig.legend(handles=handles, loc="lower center", ncol=5,
               bbox_to_anchor=(0.5, 0.005), fontsize=8.5)
    fig.suptitle(f"05 哪些结构位置出现组合增益/损失（{label}，全癌种叠加；"
                 f"每点=一个癌种内的字段对；蓝正红负零灰，同符号颜色固定；"
                 f"总览点大小固定，逐癌种图按局部归一化面积映射）",
                 fontsize=12.5, fontweight="bold", color=INK, y=1.0)
    save(fig, d / f"05_{model}_主图_VV_RR_正负零.png")
    NEW_ROWS.append({"步骤": "05", "问题": "哪些结构位置出现组合增益/损失"
                                           "(主图,固定蓝正红负零灰)",
                     "图表路径": str((d / f"05_{model}_主图_VV_RR_正负零.png")
                                     .relative_to(ROOT)),
                     "模型": label, "癌种": "全癌种叠加", "状态": "complete"})


def fig05_per_cancer(model: str, label: str) -> None:
    rows, pair_delta = _pair_rows(model)
    d = OUT / "05_结构与正负组合收益" / model / "逐癌种"
    d.mkdir(parents=True, exist_ok=True)
    for dataset in DATASET_ORDER:
        sub = [r for r in rows if r["dataset"] == dataset]
        if not sub:
            continue
        deltas_here = [abs(pair_delta(r, model)) for r in sub
                       if pair_delta(r, model) is not None]
        vmax_ds = max(deltas_here, default=0.001)
        fig, axes = plt.subplots(1, 2, figsize=(13.5, 6.4))
        for ax, ptype, title in ((axes[0], "VV", "VV（内容）"),
                                 (axes[1], "RR", "RR（记录状态）")):
            lo, hi = _plane_frame(ax, dataset, ptype)
            survey = {(r["field_a"], r["field_b"]): r
                      for r in read_csv(SURVEY)
                      if r["dataset"] == dataset and r["pair_type"] == ptype}
            n_located = n_undef = n_pos = n_neg = n_zero = n_low = 0
            for r in sub:
                delta = pair_delta(r, model)
                key = (r["field_a"], r["field_b"])
                sv, swapped = _survey_loc(survey, key)
                if sv is None:
                    continue
                x = fnum(sv["s_ba"] if swapped else sv["s_ab"])
                y = fnum(sv["s_ab"] if swapped else sv["s_ba"])
                if x is None or y is None:
                    n_undef += 1
                    continue
                n_located += 1
                supp_ok = sv["support_sufficient_ab"] == "True" \
                    and sv["support_sufficient_ba"] == "True"
                if not supp_ok:
                    n_low += 1
                if delta is not None:
                    if delta > 0:
                        n_pos += 1
                    elif delta < 0:
                        n_neg += 1
                    else:
                        n_zero += 1
                _draw_pt(ax, x, y, delta, supp_ok, r, vmax_ds)
            ax.set_xlabel("s(A→B)")
            ax.set_ylabel("s(B→A)")
            ax.set_title(f"{title}\n（{short(dataset)}；可定位 {n_located}，"
                         f"未定义 {n_undef} 不入坐标；正 {n_pos} / 负 {n_neg} "
                         f"/ 零 {n_zero}，低支持 {n_low}）",
                         fontsize=10.5, color=INK, loc="left", pad=8)
            clean_axes(ax)
            # GBM 对少:短 ID+Δ 标注(重合点编号列表,不抖动)
            if dataset == "TCGA-GBM" and ptype == "VV":
                located = []
                for r in sub:
                    delta = pair_delta(r, model)
                    key = (r["field_a"], r["field_b"])
                    sv, swapped = _survey_loc(survey, key)
                    if sv is None:
                        continue
                    x = fnum(sv["s_ba"] if swapped else sv["s_ab"])
                    y = fnum(sv["s_ab"] if swapped else sv["s_ba"])
                    if x is None or y is None:
                        continue
                    located.append((x, y, r, delta))
                offs = [0.035, -0.035, 0.07, -0.07, 0.105, -0.105]
                texts = []
                for i, (x, y, r, delta) in enumerate(located):
                    ax.annotate(str(i + 1), xy=(x, y),
                                xytext=(x, y + offs[i % 6] * (hi - lo)),
                                fontsize=8, color=INK, ha="center",
                                arrowprops=dict(arrowstyle="-", color=INK2,
                                                linewidth=0.5))
                    texts.append(
                        f"{i + 1} {_sf(r['field_a'], 14)}+"
                        f"{_sf(r['field_b'], 14)}"
                        f" Δ={delta:+.4f}" if delta is not None else
                        f"{i + 1} {_sf(r['field_a'], 14)}+"
                        f"{_sf(r['field_b'], 14)}")
                ax.text(0.03, 0.03, "\n".join(texts), transform=ax.transAxes,
                        va="bottom", ha="left", fontsize=6.8, color=INK2,
                        bbox=dict(facecolor=SURFACE, alpha=0.85,
                                  edgecolor=GRID, linewidth=0.5, pad=1.5))
        handles = [Line2D([0], [0], marker="o", linestyle="", color=BLUE,
                          label="Δ_pair>0"),
                   Line2D([0], [0], marker="o", linestyle="", color=RED,
                          label="Δ_pair<0"),
                   Line2D([0], [0], marker="o", linestyle="", color=LIGHT,
                          markerfacecolor=LIGHT, label="Δ_pair=0"),
                   Line2D([0], [0], marker="o", linestyle="",
                          markerfacecolor="none", markeredgecolor=BLUE,
                          color="none", label="支持不足（同色空心 1.2pt）"),
                   Line2D([0], [0], marker="*", linestyle="", color=INK,
                          markerfacecolor=INK, label="Δ 配对区间不含 0")]
        fig.legend(handles=handles, loc="lower center", ncol=5,
                   bbox_to_anchor=(0.5, 0.005), fontsize=8.5)
        fig.suptitle(f"05 {short(dataset)}（{label}）：哪些结构位置出现组合"
                     f"增益/损失（蓝正红负零灰，同符号颜色固定；"
                     f"点大小=14+60·|Δ|/该癌种max|Δ|，局部归一化；"
                     f"0.9 分区为候选参照）", fontsize=12.5, fontweight="bold",
                     color=INK, y=1.0)
        save(fig, d / f"05_{model}_{dataset}_VV_RR平面.png")


def _slim(dataset: str, ptype: str) -> tuple[float, float]:
    rows = [r for r in read_csv(SURVEY)
            if r["dataset"] == dataset and r["pair_type"] == ptype]
    vals = [v for r in rows for k in ("s_ab", "s_ba")
            if (v := fnum(r[k])) is not None]
    lo, hi = min(vals), max(vals)
    pad = (hi - lo) * 0.04 or 0.01
    return lo - pad, hi + pad


# ---------------------------------------------------------------- 正负组结构分布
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


def _auc_ks(pos, neg):
    if not pos or not neg:
        return None, None
    pos, neg = np.asarray(pos), np.asarray(neg)
    auc = np.mean([(pos > n).mean() for n in neg]) if len(neg) else None
    xs = np.linspace(min(pos.min(), neg.min()), max(pos.max(), neg.max()), 400)
    pos_ecdf = np.array([(pos <= x).mean() for x in xs])
    neg_ecdf = np.array([(neg <= x).mean() for x in xs])
    ks = float(np.max(np.abs(pos_ecdf - neg_ecdf)))
    return auc, ks


def fig_structure_distribution(model: str, label: str) -> None:
    rows, pair_delta = _pair_rows(model)
    d = OUT / "05_结构与正负组合收益" / model
    d.mkdir(parents=True, exist_ok=True)
    summary = []
    for ptype, ch in (("VV", "vv"), ("RR", "rr")):
        survey = {(r["field_a"], r["field_b"]): r for r in read_csv(SURVEY)
                  if r["pair_type"] == ptype}
        all_p = {"min": [], "diff": []}
        all_n = {"min": [], "diff": []}
        suff_p = {"min": [], "diff": []}
        suff_n = {"min": [], "diff": []}
        for r in rows:
            delta = pair_delta(r, model)
            if delta is None:
                continue
            key = (r["field_a"], r["field_b"])
            direct = survey.get(key)
            sv = direct if direct is not None else survey.get((key[1], key[0]))
            if sv is None:
                continue
            swapped = direct is None
            s_ab = fnum(sv["s_ba"] if swapped else sv["s_ab"])
            s_ba = fnum(sv["s_ab"] if swapped else sv["s_ba"])
            if s_ab is None or s_ba is None:
                continue
            m, dif = min(s_ab, s_ba), abs(s_ab - s_ba)
            suff = sv["support_sufficient_ab"] == "True" \
                and sv["support_sufficient_ba"] == "True"
            (suff_p if suff else all_p if delta > 0 else None)
            if delta > 0:
                all_p["min"].append(m)
                all_p["diff"].append(dif)
                if suff:
                    suff_p["min"].append(m)
                    suff_p["diff"].append(dif)
            elif delta < 0:
                all_n["min"].append(m)
                all_n["diff"].append(dif)
                if suff:
                    suff_n["min"].append(m)
                    suff_n["diff"].append(dif)
        fig, axes = plt.subplots(2, 2, figsize=(13.5, 10.4))
        xlabels = {"min": "较弱方向包含度 min(s(A→B), s(B→A))",
                   "diff": "双向不对称度 |s(A→B) − s(B→A)|"}
        for col, (metric, xlabel) in enumerate(xlabels.items()):
            for row_idx, (src, tag) in enumerate(
                    (({"p": all_p, "n": all_n}, "全体可估"),
                     ({"p": suff_p, "n": suff_n}, "双向支持充分"))):
                ax = axes[row_idx, col]
                _step_ecdf(ax, src["p"][metric], BLUE,
                           f"正增益（n={len(src['p'][metric])}）")
                _step_ecdf(ax, src["n"][metric], RED,
                           f"负增益（n={len(src['n'][metric])}）")
                auc, ks = _auc_ks(src["p"][metric], src["n"][metric])
                if auc is not None:
                    ax.text(0.98, 0.03,
                            f"AUC(正>负)={auc:.3f}，KS={ks:.3f}",
                            transform=ax.transAxes, ha="right", va="bottom",
                            fontsize=8.5, color=INK2)
                ax.set_title(tag, fontsize=10.5, color=INK)
                ax.set_xlabel(xlabel, fontsize=9)
                ax.set_ylabel("组内累计比例", fontsize=9)
                ax.legend(fontsize=8.5, loc="center right")
                clean_axes(ax)
        fig.suptitle(f"05 正负组的结构分布（{label}，{ptype}）",
                     fontsize=13, fontweight="bold", color=INK, y=1.0)
        fig.text(0.5, 0.005,
                 "结构分数排序，非 Δ 幅度分布；AUC/KS 为描述量，无显著性检验",
                 ha="center", fontsize=8.5, color=INK2)
        save(fig, d / f"05_{model}_{ptype}_正负组结构分布.png")
        NEW_ROWS.append({"步骤": "05",
                         "问题": f"正负组的结构分布({ptype},结构分数排序)",
                         "图表路径": str((d / f"05_{model}_{ptype}_正负组结构分布.png")
                                         .relative_to(ROOT)),
                         "模型": label, "癌种": "全癌种", "状态": "complete"})
        for dataset in DATASET_ORDER:
            pos = [r for r in rows if r["dataset"] == dataset
                   and (pair_delta(r, model) or 0) > 0]
            neg = [r for r in rows if r["dataset"] == dataset
                   and (pair_delta(r, model) or 0) < 0]
            summary.append({"dataset": dataset, "pair_type": ptype,
                            "n_pos": len(pos), "n_neg": len(neg)})
    with (d / f"05_{model}_正负组计数.csv").open("w", encoding="utf-8-sig",
                                                 newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["dataset", "pair_type", "n_pos",
                                           "n_neg"])
        w.writeheader()
        w.writerows(summary)
    NEW_ROWS.append({"步骤": "05", "问题": "正负组计数(逐癌种×VV/RR)",
                     "图表路径": str((d / f"05_{model}_正负组计数.csv")
                                     .relative_to(ROOT)),
                     "模型": label, "癌种": "全癌种", "状态": "complete"})


# ---------------------------------------------------------------- 主流程
def organize_dirs() -> None:
    # 01
    d = OUT / "01_字段双向结构"
    for name in ("01_总览_VV分面.png", "01_总览_RR分面.png",
                 "01_总览_VV_全癌种着色.png", "01_总览_RR_全癌种着色.png"):
        move(d / name, d / "总览" / name)
    for dataset in DATASET_ORDER:
        move(d / f"01_{dataset}_VV_RR.png", d / "逐癌种" / f"01_{dataset}_VV_RR.png")
    # 02
    d = OUT / "02_单字段C"
    for model, label in MODELS:
        md = d / model
        move(d / f"02_{model}_DP_单字段C_逐癌种.png",
             md / "总览" / f"02_{model}_DP_单字段C_逐癌种.png")
        move(d / f"02_{model}_M对照_单字段C_逐癌种.png",
             md / "附图" / f"02_{model}_M对照_单字段C_逐癌种.png")
        move(d / f"02_{model}_M对照_单字段C_带标签.png",
             md / "附图" / f"02_{model}_M对照_单字段C_带标签.png")
        move(d / f"02_{model}_单字段C表.csv",
             md / "表格" / f"02_{model}_单字段C表.csv")
        for dataset in DATASET_ORDER:
            move(d / f"02_{model}_DP_单字段C_{dataset}_带标签.png",
                 md / "逐癌种" / f"02_{model}_DP_单字段C_{dataset}_带标签.png")
    # 03
    d = OUT / "03_R3R4单字段分析"
    for model, label in MODELS:
        md = d / model
        for name in (f"03_{model}_R3_全癌种.png", f"03_{model}_R4_全癌种.png"):
            move(d / name, md / "总览" / name)
        move(d / f"03_{model}_全字段明细表.csv",
             md / "表格" / f"03_{model}_全字段明细表.csv")
        for dataset in DATASET_ORDER:
            for kind in ("R3", "R4"):
                move(d / f"03_{model}_{kind}_{dataset}.png",
                     md / "逐癌种" / f"03_{model}_{kind}_{dataset}.png")
    # 04
    d = OUT / "04_字段组合"
    for model, label in MODELS:
        md = d / model
        move(md / f"04_{model}_增益分布_逐癌种比例.png",
             md / "总览" / f"04_{model}_增益分布_逐癌种比例.png")
        move(d / f"04_{model}_增益分布_逐癌种比例.png",
             md / "总览" / f"04_{model}_增益分布_逐癌种比例.png")
        move(d / f"04_{model}_逐癌种最佳组合表.csv",
             md / "表格" / f"04_{model}_逐癌种最佳组合表.csv")
        move(d / f"04_{model}_全部组合明细表.csv",
             md / "表格" / f"04_{model}_全部组合明细表.csv")
        for dataset in DATASET_ORDER:
            for name in (f"04_{model}_{dataset}_组合C方形热图.png",
                         f"04_{model}_{dataset}_附图_前10对逐折.png"):
                move(d / name, md / "逐癌种" / name)
    # 05
    d = OUT / "05_结构与正负组合收益"
    for model, label in MODELS:
        md = d / model
        move(md / f"05_{model}_增益分布_逐癌种比例.png",
             md / "总览" / "增益幅度" / f"05_{model}_增益分布_逐癌种比例.png")
        move(d / f"05_{model}_增益分布_逐癌种比例.png",
             md / "总览" / "增益幅度" / f"05_{model}_增益分布_逐癌种比例.png")
        move(d / f"05_{model}_逐癌种计数汇总.csv",
             md / "表格" / f"05_{model}_逐癌种计数汇总.csv")
        for name in (f"05_{model}_总览_VV_正负并列_癌种着色.png",
                     f"05_{model}_总览_RR_正负并列_癌种着色.png"):
            move(d / name, md / "附图" / name)
        for dataset in DATASET_ORDER:
            move(d / f"05_{model}_{dataset}_VV_RR平面.png",
                 md / "逐癌种" / f"05_{model}_{dataset}_VV_RR平面.png")
    # 06
    d = OUT / "06_R5重合组"
    for name in ("06_平面_L区_12癌种分面.png", "06_GBM_三字段组_成员边对应.png",
                 "06_平面_L区_12癌种叠加_癌种着色.png"):
        move(d / name, d / "总览" / name)
    move(d / "06_组效应表.csv", d / "表格" / "06_组效应表.csv")


def copy_163_groups() -> None:
    d = OUT / "04_字段组合" / "多字段组"
    fig_src = DG / "figures"
    for name in ("Main_group_delta_vs_best_pair_forest_all.png",
                 "Main_group_delta_vs_best_pair_forest.png",
                 "Main_group_delta_vs_best_single_forest.png",
                 "Main_group_C_vs_reference.png",
                 "Main_group_delta_distribution.png",
                 "Main_best_vs_papers_full.png",
                 "Main_group_delta_vs_best_pair_forest_all.pdf",
                 "Main_best_vs_papers_full.pdf"):
        dst = d / "总览" / name
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(fig_src / name, dst)
        print(f"copied {name}")
        NEW_ROWS.append({"步骤": "04", "问题": "多字段组(163=72+43+48):"
                                           f"{name}", "图表路径":
                         str(dst.relative_to(ROOT)), "模型": "三模型",
                         "癌种": "全癌种", "状态": "complete"})
    for name in ("group_effects.csv", "group_effects_Cox.csv",
                 "group_effects_MLP.csv", "group_effects_SNN.csv",
                 "member_effects.csv", "member_effects_Cox.csv",
                 "member_effects_MLP.csv", "member_effects_SNN.csv",
                 "fold_cindex.csv", "fold_cindex_Cox.csv",
                 "fold_cindex_MLP.csv", "fold_cindex_SNN.csv",
                 "best_observed_by_dataset_model.csv",
                 "best_including_fixed_by_dataset_model.csv",
                 "best_vs_papers_full.csv", "maximal_groups_by_layer.csv",
                 "report.md"):
        dst = d / "表格" / name
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(DG / name, dst)
        print(f"copied {name}")
        NEW_ROWS.append({"步骤": "04", "问题": f"多字段组:{name}",
                         "图表路径": str(dst.relative_to(ROOT)),
                         "模型": "三模型", "癌种": "全癌种",
                         "状态": "complete"})
    (d / "README.md").write_text(
        "# 04 多字段组(163 个去同质化兼容组)\n"
        "Δ_group_vs_pair=C(多字段组)−max 组内已评估双字段 C,CI 用每次重抽重取 "
        "max 的列(per_draw_max);与原 R5 的 14 组(Δ vs 单字段)不是同一实验。\n",
        encoding="utf-8")


def copy_cox_structure() -> None:
    d = OUT / "05_结构与正负组合收益" / "clinic_cox" / "总览" / "结构分布"
    d.mkdir(parents=True, exist_ok=True)
    for name in ("VV_ECDF_positive_negative.png", "RR_ECDF_positive_negative.png",
                 "AUC_by_cancer_VV_RR.png", "VV_joint_normalized_grid.png",
                 "RR_joint_normalized_grid.png", "overall_metrics.csv",
                 "per_cancer_metrics.csv", "equal_cancer_auc.csv",
                 "joint_mmd2.csv", "coverage_counts.csv", "report.md"):
        dst = d / name
        shutil.copy2(PN / name, dst)
        print(f"copied {name}")
        NEW_ROWS.append({"步骤": "05",
                         "问题": f"正负组结构分布(Cox,原图):{name}",
                         "图表路径": str(dst.relative_to(ROOT)),
                         "模型": "Cox", "癌种": "全癌种",
                         "状态": "complete"})


def _find_by_basename(rel: str) -> str | None:
    name = Path(rel).name
    hits = [p for p in OUT.rglob(name) if p.is_file()]
    if len(hits) == 1:
        return str(hits[0].relative_to(ROOT))
    return None


def update_index() -> None:
    rows = list(csv.DictReader(IDX.open(encoding="utf-8-sig")))
    move_map = {str(s.relative_to(ROOT)): str(t.relative_to(ROOT))
                for s, t in MOVES}
    kept = []
    for r in rows:
        new_path = move_map.get(r["图表路径"])
        if new_path:
            r["图表路径"] = new_path
            kept.append(r)
        elif (ROOT / r["图表路径"]).exists():
            kept.append(r)
        else:
            fallback = _find_by_basename(r["图表路径"])
            if fallback:
                r["图表路径"] = fallback
                kept.append(r)
            else:
                print(f"DROP missing row: {r['图表路径']}")
    seen = {r["图表路径"] for r in kept}
    for row in NEW_ROWS:
        if row["图表路径"] not in seen:
            kept.append(row)
            seen.add(row["图表路径"])
    # 恢复扫描:01–06/08 目录内所有未登记文件按文件名派生行(07/KM 保持人工行)
    def _derive(rel: str) -> dict[str, str] | None:
        p = Path(rel)
        parts = p.parts
        step = parts[2][:2] if len(parts) > 2 else ""
        name = p.stem
        model = "—"
        for m, lab in (("clinic_cox", "Cox"), ("mlp_clinic_flatten", "MLP"),
                       ("snn_clinic_flatten", "SNN")):
            if m in rel:
                model = lab
                break
        cancer = "—"
        for ds in DATASET_ORDER:
            if ds in name:
                cancer = ds
                break
        question = name
        if name.startswith("02_") and "_DP_单字段C_" in name and "带标签" in name:
            question = "单字段 C 逐癌种完整标签版（正式 D/P）"
        elif name.startswith("02_") and "_DP_单字段C_" in name:
            question = "单字段 C 逐癌种（正式 D/P，总览）"
        elif name.startswith("02_") and "_M对照" in name:
            question = "M 研究对照单字段 C"
        elif name.startswith("02_") and "单字段C表" in name:
            question = "单字段 C 表（D/P 与 M 全部单元）"
        elif name.startswith("03_") and "_R3_" in name and "全癌种" in name:
            question = "R3 覆盖率×C（完整字段 / R-only，总览）"
        elif name.startswith("03_") and "_R4_" in name and "全癌种" in name:
            question = "R4 集中程度×取值种类×C（总览）"
        elif name.startswith("03_") and "_R3_" in name:
            question = "R3 覆盖率×C（逐癌种）"
        elif name.startswith("03_") and "_R4_" in name:
            question = "R4 集中程度×取值种类×C（逐癌种）"
        elif name.startswith("03_") and "明细表" in name:
            question = "R3/R4 全字段明细表（511 单元）"
        elif name.startswith("01_") and "总览" in name:
            question = "12 癌种字段双向结构总览"
        elif name.startswith("01_"):
            question = "字段双向结构（VV 主 / RR 补充）"
        if "07_管理字段扩展/" in rel and "/KM/" not in rel:
            name = Path(rel).name
            kind = {"Main_M_森林图": "M 单变量森林图（主图）",
                    "Main_管理字段_主表": "M 单变量主表 70 单元（主表）",
                    "Main_TSS_中心规模与核查": "TSS 中心规模与核查（主图）",
                    "Main_TSS_中心整理": "TSS 中心整理 11 单元（主表）",
                    "Main_KM_索引": "KM 索引（28 已出图/2 待分组，主表）",
                    "README": "07 目录说明"}.get(name.rsplit(".", 1)[0], name)
            status = "partial（2 项待分组）" if "Main_KM_索引" in name \
                else "complete"
            return {"步骤": "07", "问题": kind, "图表路径": rel,
                    "模型": "MLP", "癌种": "—", "状态": status}
        if "07_管理字段扩展/KM/" in rel and "/_旧版扁平/" not in rel:
            rest = rel.split("07_管理字段扩展/KM/")[1]
            seg = rest.split("/")
            if len(seg) >= 2:
                kind = {"主图": "KM 主图(同坐标多组比较)",
                        "附图": "KM 附图",
                        "表格": "KM 表格"}.get(seg[1], "KM 文件")
                return {"步骤": "07", "问题": f"KM {seg[0]} {kind}:{seg[-1]}",
                        "图表路径": rel, "模型": "MLP",
                        "癌种": seg[0].split("_", 1)[0],
                        "状态": "complete（本地副本）"}
        if step not in ("01", "02", "03", "04", "05", "06", "08"):
            return None
        if "07_管理字段扩展" in rel:
            return None
        return {"步骤": step, "问题": question, "图表路径": rel,
                "模型": model, "癌种": cancer, "状态": "complete"}
    for p in sorted(OUT.rglob("*")):
        if not p.is_file():
            continue
        rel = str(p.relative_to(ROOT))
        if rel in seen or p.name in ("README.md", "日志.md", "结果索引.csv"):
            continue
        row = _derive(rel)
        if row:
            kept.append(row)
            seen.add(rel)
    kept.sort(key=lambda r: (r["步骤"], r["图表路径"]))
    keys = list(kept[0].keys())
    with IDX.open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(kept)
    missing = [r["图表路径"] for r in kept
               if not (ROOT / r["图表路径"]).exists()]
    print(f"index: {len(kept)} rows, missing {len(missing)}")
    if missing:
        for m in missing[:10]:
            print("  MISSING", m)


def main() -> None:
    setup_style()
    organize_dirs()
    for model, label in MODELS:
        fig05_main(model, label)
        fig05_per_cancer(model, label)
    for model, label in (("mlp_clinic_flatten", "MLP"),
                         ("snn_clinic_flatten", "SNN")):
        fig_structure_distribution(model, label)
    copy_cox_structure()
    copy_163_groups()
    update_index()
    with (OUT / "日志.md").open("a", encoding="utf-8") as fh:
        fh.write("\n# 修订第一批 2026-12-06\n"
                 "05 主图重做(蓝正红负零灰/大小=Δ/空心低支持/星号区间/中性分区/计数);"
                 "163 组入 04/多字段组;正负组结构分布入 05 结构分布"
                 "(Cox 原图+MLP/SNN 同法生成);01–06 目录改 总览/逐癌种/表格。\n")


if __name__ == "__main__":
    main()
