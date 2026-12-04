#!/usr/bin/env python3
"""实验五 5.1 展示图与表：单字段 V 与 P/G/PG 的表示关联。

读取 `results/experiment5_5.1_real_20261203/postprocess/` 的合并表与
`results/experiment5_5.1_real_20261203/<dataset>/build/support_summary.csv`，
输出到 `results_display/RSTATE_20261203/实验五_多模态/`。

只做展示层派生：不重算 HSIC/CKA/置换，不读结局，不训练。
"""
from __future__ import annotations

import csv
import os
import shutil
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path("/tmp") / "mplconfig"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "results" / "experiment5_5.1_real_20261203"
POST = RAW / "postprocess"
BASE = ROOT / "results_display" / "RSTATE_20261203" / "实验五_多模态"
DATASETS = ["TCGA-KIRC", "TCGA_LIHC", "TCGA-LUAD", "TCGA-LUSC"]
MODALITIES = ["P", "G", "PG"]

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK2 = "#52514e"
GRID = "#d9d8d4"
BLUE = "#2a78d6"
ORANGE = "#eb6834"
AQUA = "#1baf7a"
GRAY = "#b8b7b2"
MOD_COLOR = {"P": BLUE, "G": ORANGE, "PG": AQUA}
MOD_LABEL = {"P": "P（WSI UNI v1 均值）", "G": "G（scFoundation 展平）",
             "PG": "PG（乘积联合核）"}
SEQ = LinearSegmentedColormap.from_list(
    "exp5_blue", ["#f4f7fb", "#c9ddf3", "#7fb1e3", "#2a78d6", "#173f73"]
)


def setup_style() -> None:
    cache = Path("/tmp/NotoSansCJKsc-Regular.ttf")
    if not cache.exists():
        from fontTools.ttLib import TTCollection

        collection = TTCollection("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
        collection.fonts[2].save(str(cache))  # face 2 = Noto Sans CJK SC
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


def save(fig, name: str) -> None:
    path = BASE / name
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {path.relative_to(ROOT)}")


PREFIXES = [
    ("follow_ups[].other_clinical_attributes[].", "临床属性."),
    ("follow_ups[].molecular_tests[].", "分子检测."),
    ("diagnoses[].pathology_details[].", "病理."),
    ("diagnoses[].treatments[].", "治疗."),
    ("family_histories[].", "家族史."),
    ("diagnoses[].", "诊断."),
    ("demographic.", "人口."),
    ("exposures[].", "暴露."),
    ("follow_ups[].", "随访."),
]


def short_field(field: str, limit: int = 34) -> str:
    text = field
    for prefix, replacement in PREFIXES:
        if text.startswith(prefix):
            text = replacement + text[len(prefix):]
            break
    text = text.replace("other_clinical_attributes", "临床属性")
    if len(text) > limit:
        text = text[: limit - 1] + "…"
    return text


def read_support(dataset: str) -> pd.DataFrame:
    path = RAW / dataset / "build" / "support_summary.csv"
    return pd.read_csv(path)


def copy_tables() -> None:
    BASE.mkdir(parents=True, exist_ok=True)
    for name in ("relations_combined.csv", "summary_dataset.csv", "summary_modality.csv",
                 "summary_family.csv", "summary_field.csv", "top_associations.csv",
                 "top_hsic.csv", "status_counts.csv"):
        source = POST / name
        if source.is_file():
            shutil.copyfile(source, BASE / name)


def fig_main(df: pd.DataFrame) -> None:
    ok = df[df["status"] == "ok"].copy()
    top_k = 12
    fig, axes = plt.subplots(2, 2, figsize=(16.5, 13.2))
    for ax, dataset, letter in zip(axes.ravel(), DATASETS, "abcd"):
        group = ok[ok["dataset"] == dataset]
        ranking = (group.groupby("field")
                   .agg(min_q=("q", "min"), max_hsic=("hsic", "max"))
                   .sort_values(["min_q", "max_hsic"], ascending=[True, False]))
        order = ranking.index.tolist()[:top_k]
        matrix = np.full((len(order), len(MODALITIES)), np.nan)
        qmat = np.full((len(order), len(MODALITIES)), np.nan)
        nmat = np.full((len(order), len(MODALITIES)), np.nan)
        for i, field in enumerate(order):
            for j, modality in enumerate(MODALITIES):
                row = group[(group["field"] == field) & (group["modality"] == modality)]
                if len(row):
                    matrix[i, j] = float(row.iloc[0]["cka"])
                    qmat[i, j] = float(row.iloc[0]["q"])
                    nmat[i, j] = float(row.iloc[0]["n"])
        image = ax.imshow(matrix, cmap=SEQ, vmin=0.0, vmax=0.40, aspect="auto",
                          interpolation="nearest")
        ax.set_xticks(np.arange(len(MODALITIES)))
        ax.set_xticklabels(MODALITIES, fontsize=10, fontweight="bold")
        labels = []
        for field in order:
            ns = group[group["field"] == field]["n"]
            labels.append(f"{short_field(field, 29)}（n={int(ns.iloc[0])}）")
        ax.set_yticks(np.arange(len(order)))
        ax.set_yticklabels(labels, fontsize=8.2)
        ax.tick_params(length=0)
        for side in ax.spines.values():
            side.set_visible(False)
        ax.set_xticks(np.arange(-0.5, len(MODALITIES), 1), minor=True)
        ax.set_yticks(np.arange(-0.5, len(order), 1), minor=True)
        ax.grid(which="minor", color=SURFACE, linewidth=2.0)
        ax.tick_params(which="minor", length=0)
        for i in range(len(order)):
            for j in range(len(MODALITIES)):
                if np.isfinite(qmat[i, j]) and qmat[i, j] < 0.05:
                    ax.scatter(j, i, s=18, color=INK, edgecolor=SURFACE,
                               linewidth=0.7, zorder=4)
                if not np.isfinite(matrix[i, j]):
                    ax.text(j, i, "n/e", ha="center", va="center", fontsize=7, color=INK2)
        support = read_support(dataset)
        n_patients = int(support["n"].iloc[0])
        total_fields = int((support["role"] == "field_V").sum())
        estimable_fields = len(group["field"].unique())
        sig = int((group["q"] < 0.05).sum())
        ax.set_title(
            f"{letter}  {dataset}（患者 {n_patients}；可估字段 {estimable_fields}/{total_fields}；"
            f"q<0.05 {sig}/{len(group)}）",
            fontsize=11, fontweight="bold", color=INK, loc="left", pad=8,
        )
    cbar_ax = fig.add_axes([0.92, 0.16, 0.015, 0.68])
    colorbar = fig.colorbar(image, cax=cbar_ax)
    colorbar.set_label("CKA（中心化 Gram 的归一化内积）", color=INK2)
    colorbar.outline.set_visible(False)
    dot = Line2D([0], [0], marker="o", color="none", markerfacecolor=INK,
                 markeredgecolor=SURFACE, markersize=6, label="BH q < 0.05")
    fig.legend(handles=[dot], loc="lower center", ncol=1, bbox_to_anchor=(0.5, 0.005))
    fig.suptitle(
        "实验五 5.1：单字段 V 表示与 P/G/PG 的 CKA（每数据集取最小 q 的前 12 字段）\n"
        "颜色为描述性 CKA；黑点表示该 pair 的 HSIC 患者置换 BH q<0.05（B=2000, seed=0）",
        fontsize=13, fontweight="bold", color=INK, y=0.995,
    )
    fig.subplots_adjust(left=0.24, right=0.90, top=0.92, bottom=0.06,
                        wspace=0.88, hspace=0.28)
    save(fig, "Main_field_modality_association.png")


def fig_support() -> None:
    fig, axes = plt.subplots(2, 2, figsize=(14.2, 10.2))
    for ax, dataset, letter in zip(axes.ravel(), DATASETS, "abcd"):
        support = read_support(dataset)
        fields = support[support["role"] == "field_V"].copy()
        fields["n"] = fields["n"].astype(int)
        fields["raw"] = fields["raw_v_support_all_bank"].astype(int)
        fields = fields.sort_values(["n", "raw"], kind="mergesort").reset_index(drop=True)
        x = np.arange(1, len(fields) + 1)
        n_patients = int(support["n"].iloc[0])
        ax.plot(x, fields["raw"], color=GRAY, linewidth=3.0, alpha=0.55,
                label="prompt bank 中 V 有值的患者")
        ax.plot(x, fields["n"], color=BLUE, linewidth=1.6,
                label="冻结支持（∩snapshot∩P∩G）")
        ax.axhline(n_patients, color=BLUE, linestyle="--", linewidth=1.0, alpha=0.75,
                   label="manifest 患者数（各面板虚线）")
        zero = int((fields["n"] == 0).sum())
        ax.set_title(f"{letter}  {dataset}（患者 {n_patients}；{len(fields)} 字段；零支持 {zero}）",
                     fontsize=11, fontweight="bold", color=INK, loc="left", pad=8)
        ax.set_xlabel("字段排名（按冻结支持数升序）")
        ax.set_ylabel("患者数")
        ax.set_ylim(-0.03 * max(fields["raw"].max(), n_patients),
                    1.08 * max(fields["raw"].max(), n_patients))
        clean_axes(ax, axis="y")
        ax.tick_params(axis="x", length=0)
    handles, labels = axes.ravel()[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, bbox_to_anchor=(0.5, 0.005))
    fig.suptitle("实验五 5.1：各数据集/字段的支持数（V 观测 vs 冻结支持）",
                 fontsize=13, fontweight="bold", color=INK, y=0.995)
    fig.subplots_adjust(left=0.08, right=0.98, top=0.92, bottom=0.10,
                        wspace=0.22, hspace=0.28)
    save(fig, "Appx_support_coverage.png")


def fig_top(df: pd.DataFrame) -> None:
    ok = df[df["status"] == "ok"].copy()
    ok["neglogq"] = -np.log10(ok["q"].clip(lower=1e-300))
    fig = plt.figure(figsize=(16.2, 11.2))
    grid = fig.add_gridspec(2, 2, width_ratios=[1.18, 1.0], height_ratios=[1, 1],
                            wspace=0.42, hspace=0.30)
    ax_bar = fig.add_subplot(grid[:, 0])
    ax_cka = fig.add_subplot(grid[0, 1])
    ax_hsic = fig.add_subplot(grid[1, 1])

    # a: top 8 fields per dataset by q (dedupe field, keep its best pair)
    best_per_field = (ok.sort_values(["q", "hsic"], ascending=[True, False])
                      .groupby(["dataset", "field"], sort=False).head(1))
    y_positions = []
    y_labels = []
    bar_values = []
    bar_colors = []
    block_spans = []
    cursor = 0.0
    for dataset in DATASETS:
        group = (best_per_field[best_per_field["dataset"] == dataset]
                 .sort_values(["q", "hsic"], ascending=[True, False]).head(8))
        block_start = cursor
        for _, row in group.iterrows():
            y_positions.append(cursor)
            y_labels.append(f"{short_field(row['field'], 27)} · {row['modality']}")
            bar_values.append(row["neglogq"])
            bar_colors.append(MOD_COLOR[row["modality"]])
            cursor += 1.0
        block_spans.append((dataset, block_start, cursor - 1.0))
        cursor += 1.2
    ax_bar.barh(y_positions, bar_values, color=bar_colors, height=0.74)
    ax_bar.set_yticks(y_positions)
    ax_bar.set_yticklabels(y_labels, fontsize=8)
    ax_bar.invert_yaxis()
    ax_bar.set_xlabel("−log10(BH q)")
    ax_bar.axvline(-np.log10(0.05), color=INK2, linestyle="--", linewidth=1.0)
    ax_bar.text(-np.log10(0.05) + 0.03, min(y_positions) - 0.8, "q=0.05",
                fontsize=8, color=INK2, va="bottom")
    for dataset, start, end in block_spans:
        ax_bar.text(0.012, start - 0.55, dataset, transform=ax_bar.get_yaxis_transform(),
                    fontsize=9.5, fontweight="bold", color=INK, va="bottom")
    clean_axes(ax_bar, axis="x")
    ax_bar.set_title("a  每数据集 q 值最小的 8 个字段关联", fontsize=11,
                     fontweight="bold", loc="left", color=INK)

    def scatter(ax, ycol: str, title: str, log_y: bool = False) -> None:
        sizes = 10 + 48 * (ok["n"].astype(float) / ok["n"].max())
        for modality in MODALITIES:
            subset = ok[ok["modality"] == modality]
            ax.scatter(subset["neglogq"], subset[ycol], s=sizes[subset.index],
                       color=MOD_COLOR[modality], alpha=0.62, edgecolor=SURFACE,
                       linewidth=0.45, label=MOD_LABEL[modality], zorder=3)
        ax.axvline(-np.log10(0.05), color=INK2, linestyle="--", linewidth=1.0, zorder=1)
        ax.set_xlabel("−log10(BH q)")
        ax.set_ylabel("CKA" if ycol == "cka" else "HSIC")
        ax.set_title(title, fontsize=11, fontweight="bold", loc="left", color=INK)
        clean_axes(ax, axis="both")
        if log_y:
            ax.set_yscale("log")
            ax.set_ylim(1e-6, 0.2)
        else:
            ax.set_ylim(0, 1.0)

    scatter(ax_cka, "cka", "b  CKA 与证据强度（点大小 ∝ 支持 n）")
    scatter(ax_hsic, "hsic", "c  HSIC 与证据强度（对数 y；点大小 ∝ 支持 n）", log_y=True)
    # Call out the high-CKA / tiny-support / non-significant trap.
    trap = ok[(ok["n"] < 50) & (ok["cka"] > 0.6)].sort_values("cka", ascending=False)
    if len(trap):
        target = trap.iloc[0]
        ax_cka.annotate(
            f"{short_field(target['field'], 20)}\nn={int(target['n'])}，q={target['q']:.2f}",
            xy=(target["neglogq"], target["cka"]), xytext=(0.15, 0.78),
            textcoords="axes fraction", fontsize=7.5, color=INK2,
            arrowprops=dict(arrowstyle="-", color=INK2, linewidth=0.8),
        )
    handles = [Patch(facecolor=MOD_COLOR[m], label=MOD_LABEL[m]) for m in MODALITIES]
    size_handles = [Line2D([0], [0], marker="o", linestyle="none", color=GRAY,
                           markerfacecolor=GRAY, markersize=np.sqrt(10 + 48 * n / 468))
                    for n in (50, 250, 450)]
    fig.legend(handles=handles + size_handles,
               labels=[MOD_LABEL[m] for m in MODALITIES] + ["n=50", "n=250", "n=450"],
               loc="lower center", ncol=6, bbox_to_anchor=(0.5, 0.005), fontsize=8.5)
    fig.suptitle("实验五 5.1：关联强度与置换证据（显著不等于强 CKA；小支持高 CKA 不可作为证据）",
                 fontsize=13, fontweight="bold", color=INK, y=0.995)
    fig.subplots_adjust(left=0.24, right=0.98, top=0.92, bottom=0.10)
    save(fig, "Appx_top_associations.png")


def main() -> None:
    setup_style()
    BASE.mkdir(parents=True, exist_ok=True)
    copy_tables()
    df = pd.read_csv(POST / "relations_combined.csv")
    fig_main(df)
    fig_support()
    fig_top(df)
    print(f"display dir: {BASE}")


if __name__ == "__main__":
    main()
