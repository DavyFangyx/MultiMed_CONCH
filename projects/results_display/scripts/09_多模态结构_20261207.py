#!/usr/bin/env python3
"""实验五 5.1 第二条路线：P/G 量化结构展示（2026-12-07）。

输入：results/experiment5_quantized_structure_20261207/<dataset>/{k5,k3,k10}/ 与
build/。输出：results_display/字段研究_完整结果_20261205/09_多模态结构/。

布局：入口放 Main 主图与主表；逐癌种进 逐癌种/；k=3/10 敏感性与详细数据进
补充材料/。视觉沿用项目经典图式：方形双向平面 + 0.9 边带 + 角区提示 +
灰点与重点点；P 蓝、G 橙，图例与量纲各自明确。
只读结果源；不重算分数、不覆盖原始 results。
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

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "results" / "experiment5_quantized_structure_20261207"
OUT = ROOT / "results_display" / "字段研究_完整结果_20261205" / "09_多模态结构"
DISPLAYS = ["TCGA-KIRC", "TCGA_LIHC", "TCGA-LUAD", "TCGA-LUSC"]
KS = ("5", "3", "10")

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK2 = "#52514e"
GRID = "#d9d8d4"
BLUE = "#2a78d6"
ORANGE = "#d29a4a"
GRAY = "#b8b7b2"
BAND = "#e3ecf7"
BAND_CORNER = "#c9dcf2"
MOD_COLORS = {"P": BLUE, "G": ORANGE}
MOD_LABELS = {"P": "P（WSI UNI v1 均值）", "G": "G（scFoundation 展平）"}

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


def save(fig, path: Path, question: str, cancer: str = "—") -> None:
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    rel = str(path.relative_to(ROOT))
    INDEX.append(["09", question, rel, cancer, "complete"])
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


def modality_of(node: str) -> str | None:
    for modality in ("P", "G"):
        if node.startswith(f"{modality}_k"):
            return modality
    return None


def sufficient(edge: dict) -> bool:
    return edge.get("status") == "ok" and edge.get("support_sufficient") == "True"


def plane_points(dataset: str, k: str, modality: str) -> list[tuple[float, float, bool]]:
    """(s(临床→模态), s(模态→临床), V通道) for sufficient edges of one modality.

    Only edges whose source is exactly the current modality node and whose
    target is a clinical node are taken; the modality↔modality pair and any
    other-k nodes never appear as clinical points.
    """
    node = f"{modality}_k{k}"
    edges = read_csv(SRC / dataset / f"k{k}" / "edges.csv")
    lookup = {(r["source"], r["target"]): r for r in edges}
    points = []
    for edge in edges:
        if edge["source"] != node or modality_of(edge["target"]) is not None:
            continue
        if not sufficient(edge):
            continue
        reverse = lookup.get((edge["target"], edge["source"]), {})
        y = fnum(edge["s"])           # modality -> clinical
        x = fnum(reverse.get("s"))    # clinical -> modality
        if x is None or y is None:
            continue
        is_v = edge["target"].endswith(":V")
        points.append((x, y, is_v))
    return points


def plane_frame(ax, points: list[tuple[float, float, bool]], xlabel: str, ylabel: str):
    values = [v for p in points for v in (p[0], p[1])]
    if not values:
        lo, hi = -0.05, 1.05
    else:
        lo, hi = min(values), max(values)
        pad = (hi - lo) * 0.06 or 0.05
        lo, hi = lo - pad, hi + pad
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_aspect("equal")
    ax.plot([lo, hi], [lo, hi], color=INK2, linestyle=(0, (5, 5)),
            linewidth=0.8, zorder=1)
    # The 0.9 band is a display reference only (never a decision threshold);
    # it is drawn only when it lies inside the visible range, and the axis
    # limits are never expanded to fit it.
    if 0.9 < hi:
        ax.axvspan(0.9, hi, color=BAND, alpha=0.8, linewidth=0, zorder=0)
        ax.axhspan(0.9, hi, color=BAND, alpha=0.8, linewidth=0, zorder=0)
        ax.axvspan(0.9, hi, ymin=(0.9 - lo) / (hi - lo), ymax=1.0,
                   color=BAND_CORNER, alpha=0.8, linewidth=0, zorder=0)
        ax.axvline(0.9, color=INK2, linestyle=(0, (3, 4)), linewidth=0.8, zorder=1)
        ax.axhline(0.9, color=INK2, linestyle=(0, (3, 4)), linewidth=0.8, zorder=1)
        ax.text((0.9 + hi) / 2, (0.9 + hi) / 2, "角区：\n双向强依赖候选",
                fontsize=8, color=INK2, ha="center", va="center")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    return lo, hi


def main_plane() -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 13.0))
    fig.subplots_adjust(bottom=0.10, top=0.93, hspace=0.30, wspace=0.28)
    for ax, dataset in zip(axes.ravel(), DISPLAYS):
        p_points = plane_points(dataset, "5", "P")
        g_points = plane_points(dataset, "5", "G")
        lo, hi = plane_frame(ax, p_points + g_points, "s(临床节点 → 模态)",
                             "s(模态 → 临床节点)")
        for x, y, _ in p_points:
            ax.scatter(x, y, s=14, color=BLUE, zorder=3, alpha=0.75)
        for x, y, _ in g_points:
            ax.scatter(x, y, s=14, color=ORANGE, zorder=3, alpha=0.75)
        ax.set_title(f"{short(dataset)}（P 临床节点 n={len(p_points)}，"
                     f"G 临床节点 n={len(g_points)}）", fontsize=11, color=INK)
        clean_axes(ax)
    handles = [plt.Line2D([], [], marker="o", linestyle="", color=BLUE,
                          label="P_k5（WSI UNI v1 均值）"),
               plt.Line2D([], [], marker="o", linestyle="", color=ORANGE,
                          label="G_k5（scFoundation 展平）")]
    fig.suptitle("09 多模态结构：4 癌种临床 R/V 与 P_k5 / G_k5 双向结构（k=5；0.9 边带为展示候选参照，非判定阈值）",
                 fontsize=14, fontweight="bold", color=INK, y=0.985)
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.030),
               ncol=2, fontsize=10)
    fig.text(0.5, 0.006, "s = F − 精确固定边际置换期望（负值原样保留）；只画 support≥20 且每边际状态≥5 的边；n 为临床节点点数，不是患者数",
             ha="center", fontsize=9, color=INK2)
    save(fig, OUT / "Main_量化结构_双向平面.png", "4 癌种量化结构主图")


def main_table() -> None:
    rows = []
    for dataset in DISPLAYS:
        meta = json.loads((SRC / dataset / "build" / "build_meta.json").read_text())
        pca = json.loads((SRC / dataset / "build" / "pca_kmeans.json").read_text())
        edges = read_csv(SRC / dataset / "k5" / "edges.csv")
        clinical_edges = [r for r in edges if r.get("scope") == "clinical"]
        modality_edges = [r for r in edges if r.get("scope") == "modality"]
        ok = [r for r in edges if r["status"] == "ok"]
        eq = read_csv(SRC / dataset / "k5" / "equivalence_classes.csv")
        der = read_csv(SRC / dataset / "k5" / "derivation_edges.csv")
        cen = read_csv(SRC / dataset / "k5" / "center_fingerprints.csv")
        anomalies = list(meta["anomalies"])
        if any(r.get("support_sufficient") != "True" for r in cen):
            anomalies.append("TSS:V 含少于5人的状态；中心指纹支持不足，仅作描述")
        def cen_s(modality):
            row = next((r for r in cen if r["source"] == f"{modality}_k5"), {})
            return row.get("s")
        non_singleton = sum(1 for r in eq if len(json.loads(r["nodes"])) > 1)
        with_modality = sum(
            1 for r in eq
            if len(json.loads(r["nodes"])) > 1
            and any(n.startswith(("P_k", "G_k")) for n in json.loads(r["nodes"])))
        rows.append({
            "dataset": dataset,
            "patients": meta["cohort_patients"],
            "clinical_fields": meta["fields"],
            "clinical_nodes_k5": len(read_csv(SRC / dataset / "k5" / "nodes.csv")) - 2,
            "edges_k5_total": len(edges),
            "clinical_edges": len(clinical_edges),
            "modality_edges": len(modality_edges),
            "modality_edges_ok": sum(1 for r in modality_edges if r["status"] == "ok"),
            "modality_edges_sufficient": sum(1 for r in modality_edges
                                             if r["status"] == "ok"
                                             and r["support_sufficient"] == "True"),
            "equivalence_classes": len(eq),
            "equivalence_non_singleton": non_singleton,
            "equivalence_with_modality": with_modality,
            "derivation_edges": len(der),
            "center_s_P_k5": cen_s("P"),
            "center_s_G_k5": cen_s("G"),
            "pca_P_components": pca["P"]["pca"]["n_components"],
            "pca_P_cumvar": round(pca["P"]["pca"]["cumulative_explained_variance_ratio"], 4),
            "pca_G_components": pca["G"]["pca"]["n_components"],
            "pca_G_cumvar": round(pca["G"]["pca"]["cumulative_explained_variance_ratio"], 4),
            "anomalies": "; ".join(anomalies) or "",
        })
    columns = ["dataset", "patients", "clinical_fields", "clinical_nodes_k5",
               "edges_k5_total", "clinical_edges", "modality_edges",
               "modality_edges_ok", "modality_edges_sufficient",
               "equivalence_classes", "equivalence_non_singleton",
               "equivalence_with_modality", "derivation_edges",
               "center_s_P_k5", "center_s_G_k5",
               "pca_P_components", "pca_P_cumvar", "pca_G_components", "pca_G_cumvar",
               "anomalies"]
    with (OUT / "Main_主表.csv").open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    INDEX.append(["09", "4 癌种 k=5 主表（整图=临床边+模态边）",
                  str((OUT / "Main_主表.csv").relative_to(ROOT)), "—", "complete"])
    print("wrote", OUT / "Main_主表.csv")


def per_cancer_planes() -> None:
    target = OUT / "逐癌种"
    for dataset in DISPLAYS:
        for modality, color, label in (("P", BLUE, "P"), ("G", ORANGE, "G")):
            points = plane_points(dataset, "5", modality)
            fig, ax = plt.subplots(figsize=(7.6, 7.2))
            lo, hi = plane_frame(ax, points, "s(临床节点 → 模态)", "s(模态 → 临床节点)")
            n_strong = sum(1 for x, y, _ in points if x >= 0.9 and y >= 0.9)
            for x, y, is_v in points:
                if is_v:
                    ax.scatter(x, y, s=16, color=color, zorder=3, alpha=0.8)
                else:
                    ax.scatter(x, y, s=16, facecolors="none", edgecolors=color,
                               linewidths=1.0, zorder=3, alpha=0.8)
            ax.set_title(f"{short(dataset)} | {label}_k5 双向结构（实心 V、空心 R；"
                         f"临床节点 n={len(points)}，角区 n={n_strong}）",
                         fontsize=12, color=INK)
            clean_axes(ax)
            handles = [plt.Line2D([], [], marker="o", linestyle="", color=color, label="V 通道"),
                       plt.Line2D([], [], marker="o", linestyle="", markerfacecolor="none",
                                  markeredgecolor=color, label="R 通道")]
            ax.legend(handles=handles, loc="lower right", fontsize=9)
            save(fig, target / f"{short(dataset)}_{label}_k5_双向平面.png",
                 f"{label}_k5 双向平面", dataset)


def per_cancer_clusters() -> None:
    target = OUT / "逐癌种"
    for dataset in DISPLAYS:
        pca = json.loads((SRC / dataset / "build" / "pca_kmeans.json").read_text())
        fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
        for ax, modality, color in zip(axes, ("P", "G"), (BLUE, ORANGE)):
            kmeans = pca[modality]["kmeans"]["5"]
            sizes = kmeans["cluster_sizes"]
            labels = [f"C{i + 1}" for i in range(len(sizes))]
            ax.bar(labels, sizes, color=color, alpha=0.85)
            for i, size in enumerate(sizes):
                ax.text(i, size + max(sizes) * 0.015, str(size), ha="center",
                        fontsize=8, color=INK2)
            ax.set_title(f"{modality}_k5（n_iter={kmeans['n_iter']}，收敛={'是' if kmeans['converged'] else '否'}）",
                         fontsize=11, color=INK)
            ax.set_ylabel("簇人数")
            clean_axes(ax)
        fig.suptitle(f"{short(dataset)} | P/G k=5 簇人数（k-means++，n_init=50，lloyd）",
                     fontsize=13, fontweight="bold", color=INK, y=1.02)
        save(fig, target / f"{short(dataset)}_簇大小_k5.png", "k=5 簇人数", dataset)


def per_cancer_pca() -> None:
    target = OUT / "逐癌种"
    for dataset in DISPLAYS:
        pca = json.loads((SRC / dataset / "build" / "pca_kmeans.json").read_text())
        fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
        for ax, modality, color in zip(axes, ("P", "G"), (BLUE, ORANGE)):
            info = pca[modality]["pca"]
            cum = np.cumsum(info["explained_variance_ratio"])
            ax.plot(np.arange(1, len(cum) + 1), cum, color=color, linewidth=1.2)
            ax.axhline(0.95, color=INK2, linestyle=(0, (3, 4)), linewidth=0.8)
            ax.axvline(info["n_components"], color=INK2, linestyle=(0, (1, 3)),
                       linewidth=0.8)
            ax.scatter([info["n_components"]], [info["cumulative_explained_variance_ratio"]],
                       color=color, zorder=3, s=22)
            ax.text(info["n_components"], info["cumulative_explained_variance_ratio"] + 0.04,
                    f"d={info['n_components']}\n{info['cumulative_explained_variance_ratio']:.3f}",
                    fontsize=8, color=INK2)
            ax.set_xlim(0, max(len(cum) * 1.02, info["n_components"] * 1.6))
            ax.set_ylim(0, 1.05)
            ax.set_title(f"{modality}（原始维度 {info['dim']}）", fontsize=11, color=INK)
            ax.set_xlabel("主成分数")
            ax.set_ylabel("累计解释方差")
            clean_axes(ax)
        fig.suptitle(f"{short(dataset)} | PCA 累计解释方差与 95% 门槛（中心化 full SVD，不缩放不白化）",
                     fontsize=13, fontweight="bold", color=INK, y=1.02)
        save(fig, target / f"{short(dataset)}_PCA方差.png", "PCA 方差曲线", dataset)


def per_cancer_center() -> None:
    target = OUT / "逐癌种"
    for dataset in DISPLAYS:
        rows = read_csv(SRC / dataset / "k5" / "center_fingerprints.csv")
        shown = [r for r in rows if r.get("s") is not None and r.get("s_tss_to_field") is not None]
        fig, ax = plt.subplots(figsize=(7.6, max(3, len(shown) * 0.9 + 1.8)))
        if shown:
            yy = np.arange(len(shown))
            ax.barh(yy - 0.16, [fnum(r["s"]) for r in shown], height=0.3,
                    label="模态 → TSS:V", color=[MOD_COLORS[modality_of(r["source"])]
                                                 for r in shown])
            ax.barh(yy + 0.16, [fnum(r["s_tss_to_field"]) for r in shown], height=0.3,
                    label="TSS:V → 模态", color="#9aa4ae")
            ax.set_yticks(yy, [f"{r['source']}  (n={r['support_n']})" for r in shown],
                          fontsize=9)
            ax.invert_yaxis()
            ax.legend()
        else:
            ax.text(.05, .5, "TSS 缺席或常数；中心指纹不可估。")
        ax.axvline(0, color="#9aa4ae", linewidth=0.6)
        ax.set_xlabel("机会校正定向信息 s（描述性关联，非因果）")
        title = f"{short(dataset)} | 中心指纹（TSS:V 与 P_k5 / G_k5）"
        if any(r.get("support_sufficient") != "True" for r in shown):
            title += "\n中心含少于5人的状态；未通过支持阈值，仅作描述"
        ax.set_title(title, fontsize=12, color=INK)
        clean_axes(ax)
        save(fig, target / f"{short(dataset)}_中心指纹.png", "中心指纹", dataset)


def per_cancer_missing() -> None:
    target = OUT / "逐癌种"
    for dataset in DISPLAYS:
        pairs = read_csv(SRC / dataset / "k5" / "missing_pairs.csv")
        variable = sorted({r["left"] for r in pairs if r["variable_left"] == "True"}
                          | {r["right"] for r in pairs if r["variable_right"] == "True"})
        if not variable:
            continue
        matrix = np.full((len(variable), len(variable)), np.nan)
        index = {f: i for i, f in enumerate(variable)}
        for r in pairs:
            if r["left"] in index and r["right"] in index:
                i, j = index[r["left"]], index[r["right"]]
                value = fnum(r["jaccard"])
                matrix[i, j] = matrix[j, i] = value
        np.fill_diagonal(matrix, 1)
        fig, ax = plt.subplots(figsize=(max(8, len(variable) * 0.25 + 4),
                                        max(5, len(variable) * 0.24 + 3)))
        im = ax.imshow(matrix, cmap="Blues", vmin=0, vmax=1)
        short_names = [f"{i + 1:02d}" for i in range(len(variable))]
        ax.set_xticks(range(len(variable)), short_names, rotation=90, fontsize=6)
        ax.set_yticks(range(len(variable)),
                      [f"{i + 1:02d} " + name.rsplit('.', 1)[-1][:20] for i, name in enumerate(variable)],
                      fontsize=6)
        fig.colorbar(im, ax=ax, label="共缺失 Jaccard（相反缺失为 0）")
        ax.set_title(f"{short(dataset)} | 临床 R 共缺失（模态节点在共同队列上恒定，不参与）",
                     fontsize=12, color=INK)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.tick_params(length=0)
        save(fig, target / f"{short(dataset)}_共缺失块.png", "共缺失块", dataset)


def supplementary() -> None:
    target = OUT / "补充材料"
    for k in ("3", "10"):
        fig, axes = plt.subplots(2, 2, figsize=(13.5, 12.5))
        for ax, dataset in zip(axes.ravel(), DISPLAYS):
            p_points = plane_points(dataset, k, "P")
            g_points = plane_points(dataset, k, "G")
            lo, hi = plane_frame(ax, p_points + g_points, "s(临床节点 → 模态)",
                                 "s(模态 → 临床节点)")
            for x, y, _ in p_points:
                ax.scatter(x, y, s=13, color=BLUE, zorder=3, alpha=0.75)
            for x, y, _ in g_points:
                ax.scatter(x, y, s=13, color=ORANGE, zorder=3, alpha=0.75)
            ax.set_title(f"{short(dataset)}（P 临床节点 n={len(p_points)}，"
                         f"G 临床节点 n={len(g_points)}）", fontsize=11, color=INK)
            clean_axes(ax)
        fig.suptitle(f"敏感性 k={k}：临床 R/V 与 P_k / G_k 双向结构（0.9 边带为展示候选参照，非判定阈值）",
                     fontsize=14, fontweight="bold", color=INK, y=0.995)
        fig.text(0.5, 0.012, "s = F − 精确固定边际置换期望（负值原样保留）；只画 support≥20 且每边际状态≥5 的边；n 为临床节点点数，不是患者数",
                 ha="center", fontsize=9, color=INK2)
        save(fig, target / f"敏感性_k{k}_双向平面_4癌种.png", f"k={k} 敏感性平面")
    rows = []
    for dataset in DISPLAYS:
        for k in KS:
            edges = read_csv(SRC / dataset / f"k{k}" / "edges.csv")
            modality_edges = [r for r in edges if r.get("scope") == "modality"]
            ok = [r for r in modality_edges if r["status"] == "ok"]
            eq = read_csv(SRC / dataset / f"k{k}" / "equivalence_classes.csv")
            der = read_csv(SRC / dataset / f"k{k}" / "derivation_edges.csv")
            rows.append({
                "dataset": dataset, "k": k,
                "edges_total": len(edges),
                "modality_edges": len(modality_edges),
                "modality_ok": len(ok),
                "modality_sufficient": sum(1 for r in ok
                                           if r["support_sufficient"] == "True"),
                "equivalence_non_singleton": sum(1 for r in eq if len(json.loads(r["nodes"])) > 1),
                "equivalence_with_modality": sum(
                    1 for r in eq
                    if len(json.loads(r["nodes"])) > 1
                    and any(n.startswith(("P_k", "G_k")) for n in json.loads(r["nodes"]))),
                "derivation_edges": len(der),
            })
    columns = ["dataset", "k", "edges_total", "modality_edges", "modality_ok",
               "modality_sufficient", "equivalence_non_singleton",
               "equivalence_with_modality", "derivation_edges"]
    with (target / "敏感性_逐癌种_k对比.csv").open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    INDEX.append(["09", "k=3/10 敏感性对比表",
                  str((target / "敏感性_逐癌种_k对比.csv").relative_to(ROOT)), "—", "complete"])
    print("wrote", target / "敏感性_逐癌种_k对比.csv")


def main() -> None:
    setup_style()
    for sub in (OUT, OUT / "逐癌种", OUT / "补充材料"):
        sub.mkdir(parents=True, exist_ok=True)
    main_plane()
    main_table()
    per_cancer_planes()
    per_cancer_clusters()
    per_cancer_pca()
    per_cancer_center()
    per_cancer_missing()
    supplementary()
    with (OUT / "结果索引.csv").open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.writer(fh, lineterminator="\n")
        writer.writerow(["step", "question", "path", "cancer", "status"])
        writer.writerows(INDEX)
    (OUT / "README.md").write_text(
        "```bash\npython results_display/scripts/09_多模态结构_20261207.py\n```\n\n"
        "生成四癌种量化结构的 Main 主图主表、逐癌种展开与 k=3/10 敏感性结果；"
        "PCA 保留至少 95% 方差，主分析 k=5，判据沿用实验二。\n",
        encoding="utf-8",
    )
    print(f"done: {len(INDEX)} artifacts")


if __name__ == "__main__":
    main()
