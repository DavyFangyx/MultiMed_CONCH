#!/usr/bin/env python3
"""KM 展示重做(2026-12-06 用户要求):07/KM 按 癌种_字段短ID/{主图,附图,表格}。

主图=同坐标多组比较:类别字段复用已有比较 KM 图;TSS 生成按样本量前 6 中心
同轴叠加(标 6/总数与覆盖患者,仅阅读选择,不改分组/检验/原始分类);
附图=其余图(TSS 全部中心分页 6–8 条同轴、原 facets/at_risk_table 图);
表格=groups/group_stats/km_data/at_risk CSV。
旧扁平文件移入 _旧版扁平/;07 副本内指针列重写;原件不动。
"""
from __future__ import annotations

import csv
import os
import re
import shutil
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path("/tmp") / "mplconfig"))
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results_display" / "字段研究_完整结果_20261205"
D07 = OUT / "07_管理字段扩展"
KMROOT = D07 / "KM"
MGMT = ROOT / "results_display" / "RSTATE_20261203" \
    / "实验二_字段信息结构与预后作用" / "管理字段"
KM_SRC = ROOT / "results" / "m_management_km_20261203"

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK2 = "#52514e"
GRID = "#d9d8d4"
TAB10 = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b",
         "#e377c2", "#7f7f7f"]
PATH_MAP: dict[str, str] = {}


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


def short(dataset: str) -> str:
    return dataset.replace("TCGA-", "").replace("TCGA_", "")


def short_id(row: dict[str, str]) -> str:
    tail = row["field_path"].rsplit(".", 1)[-1]
    tail = re.sub(r"[^0-9A-Za-z_]+", "_", tail).strip("_")
    return f"{short(row['dataset'])}_{tail}"


def _step_curve(ax, data, g, color, label, censored_pts=None):
    pts = sorted((float(r["time"]), float(r["survival"])) for r in data
                 if r["group"] == g)
    ax.step([p[0] for p in pts], [p[1] for p in pts], where="post",
            color=color, linewidth=1.6, label=label, zorder=3)
    if censored_pts:
        surv_by_t = {p[0]: p[1] for p in pts}
        times = sorted(surv_by_t)
        for t in sorted(censored_pts):
            s = next((surv_by_t[x] for x in reversed(times) if x <= t), 1.0)
            ax.scatter(t, s, marker="+", color=color, s=46, linewidths=1.2,
                       zorder=4)


def _censored_times(row: dict[str, str], groups_of_interest: list[str]):
    groups_path = row["groups_csv"].split(";")[0].strip()
    if not groups_path:
        return {}
    out = {}
    for r in read_csv(Path(groups_path)):
        if r["group"] in groups_of_interest and r["censorship"] in ("1", "1.0",
                                                                    "True"):
            out.setdefault(r["group"], []).append(float(r["time"]))
    return out


def tss_main(row: dict[str, str], out: Path) -> str:
    base = row["km_data_csv"].split(";")[0].strip()
    if not base:
        return ""
    data = read_csv(Path(base))
    stats = read_csv(Path(row["group_stats_csv"].split(";")[0].strip()))
    n_by_group = {r["group"]: int(r["n"]) for r in stats
                  if r["is_record_state"] == "False"}
    ev_by_group = {r["group"]: int(r["events"]) for r in stats
                   if r["is_record_state"] == "False"}
    groups = sorted(n_by_group, key=lambda g: -n_by_group[g])
    top = groups[:6]
    total_n = sum(n_by_group.values())
    covered = sum(n_by_group[g] for g in top)
    cens = _censored_times(row, top)
    fig, ax = plt.subplots(figsize=(10.5, 6.2))
    for i, g in enumerate(top):
        _step_curve(ax, data, g, TAB10[i % 8],
                    f"{g}（n={n_by_group[g]}，事件={ev_by_group.get(g, 0)}）",
                    cens.get(g))
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("时间（月）")
    ax.set_ylabel("OS 生存概率")
    ax.set_title(f"TSS {short(row['dataset'])}：按样本量前 6/{len(groups)} 中心"
                 f"同坐标叠加（覆盖 {covered}/{total_n} 患者；全部中心见表格"
                 f"与附图；CI 见表格 km_data.csv；删失 + 标记；仅阅读选择）",
                 fontsize=10.5, color=INK, loc="left", pad=8)
    ax.legend(loc="center left", bbox_to_anchor=(1.005, 0.5), fontsize=8.5,
              title="组（n，事件）", title_fontsize=8.5)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.grid(True, alpha=0.6, linewidth=0.8, color=GRID)
    ax.tick_params(length=0)
    path = out / "主图_TSS前6中心叠加.png"
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {path.relative_to(ROOT)}")
    return str(path.relative_to(ROOT))


def tss_pages(row: dict[str, str], out: Path) -> list[str]:
    base = row["km_data_csv"].split(";")[0].strip()
    data = read_csv(Path(base))
    stats = read_csv(Path(row["group_stats_csv"].split(";")[0].strip()))
    n_by_group = {r["group"]: int(r["n"]) for r in stats
                  if r["is_record_state"] == "False"}
    ev_by_group = {r["group"]: int(r["events"]) for r in stats
                   if r["is_record_state"] == "False"}
    groups = sorted(n_by_group, key=lambda g: -n_by_group[g])
    cens = _censored_times(row, groups)
    paths = []
    for page, start in enumerate(range(0, len(groups), 8), start=1):
        fig, ax = plt.subplots(figsize=(10.5, 6.4))
        for i, g in enumerate(groups[start:start + 8]):
            _step_curve(ax, data, g, TAB10[i % 8],
                        f"{g}（n={n_by_group[g]}，事件={ev_by_group.get(g, 0)}）",
                        cens.get(g))
        ax.set_ylim(0, 1.02)
        ax.set_xlabel("时间（月）")
        ax.set_ylabel("OS 生存概率")
        ax.set_title(f"TSS {short(row['dataset'])}：全部中心按样本量第 {page} 页"
                     f"（{start + 1}–{min(start + 8, len(groups))}/"
                     f"{len(groups)}；同轴叠加；CI 见表格 km_data.csv；"
                     f"删失 + 标记）",
                     fontsize=10.5, color=INK, loc="left", pad=8)
        ax.legend(loc="center left", bbox_to_anchor=(1.005, 0.5), fontsize=7.5)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.grid(True, alpha=0.6, linewidth=0.8, color=GRID)
        ax.tick_params(length=0)
        path = out / f"附图_TSS全部中心_第{page}页.png"
        out.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=180, bbox_inches="tight")
        plt.close(fig)
        paths.append(str(path.relative_to(ROOT)))
        print(f"wrote {path.relative_to(ROOT)}")
    return paths


def _copy(src: Path, dst: Path) -> str:
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    print(f"copied {src.name} -> {dst.relative_to(ROOT)}")
    return str(dst.relative_to(ROOT))


def process_row(row: dict[str, str]) -> dict[str, str]:
    sid = short_id(row)
    d = KMROOT / sid
    is_tss = row["field_path"] == "field_signal_03_tss_code"
    main_rel = ""
    figs_rel: list[str] = []
    if is_tss:
        main_rel = tss_main(row, d)
        figs_rel = tss_pages(row, d / "补充材料")
        for p in row["km_files"].split(";"):
            p = p.strip()
            if not p:
                continue
            src = Path(p)
            if "at_risk_table" in src.name or "facets" in src.name \
                    or "overview" in src.name:
                figs_rel.append(_copy(src, d / "补充材料" / f"旧版_{src.name}"))
    else:
        for p in row["km_files"].split(";"):
            p = p.strip()
            if not p:
                continue
            src = Path(p)
            if "at_risk_table" in src.name:
                figs_rel.append(_copy(src, d / "补充材料" / f"旧版_{src.name}"))
            elif not main_rel:
                main_rel = _copy(src, d / "主图_多组比较.png")
            else:
                figs_rel.append(_copy(src, d / "补充材料" / f"旧版_{src.name}"))
    pdf_rel = ""
    for p in row["pdf"].split(";"):
        p = p.strip()
        if p:
            pdf_rel = _copy(Path(p), d / "补充材料" / f"完整PDF_{Path(p).name}")
    tables: dict[str, str] = {}
    for col, tag in (("groups_csv", "groups"), ("group_stats_csv", "group_stats"),
                     ("km_data_csv", "km_data"), ("at_risk_csv", "at_risk")):
        p = row[col].split(";")[0].strip()
        if p:
            tables[col] = _copy(Path(p), d / "补充材料" / f"{tag}.csv")
    return {"sid": sid, "main": main_rel, "pdf": pdf_rel,
            "tables": tables, "figs": figs_rel}


def main() -> None:
    setup_style()
    km = list(csv.DictReader((MGMT / "KM_索引.csv").open(encoding="utf-8-sig")))
    (KMROOT / "_旧版扁平").mkdir(parents=True, exist_ok=True)
    for f in KMROOT.iterdir():
        if f.is_file():
            shutil.move(str(f), str(KMROOT / "_旧版扁平" / f.name))
            print(f"moved {f.name} -> _旧版扁平/")
    new_rows = []
    for row in km:
        if not row["km_files"]:
            continue
        info = process_row(row)
        if info["main"]:
            row["km_files"] = info["main"] + (";" + ";".join(info["figs"])
                                               if info["figs"] else "")
            row["pdf"] = info["pdf"]
            for col, rel in info["tables"].items():
                row[col] = rel
            new_rows.append(row)
            print(f"processed {info['sid']}: main={info['main']}")
    # 重写 07/KM_索引.csv 与主表指针
    with (D07 / "Main_KM_索引.csv").open("w", encoding="utf-8-sig",
                                              newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(km[0].keys()))
        w.writeheader()
        w.writerows(km)
    main_tbl = list(csv.DictReader((D07 / "Main_管理字段_主表.csv")
                                   .open(encoding="utf-8-sig")))
    km_by_key = {(r["dataset"], r["field_path"]): r for r in km}
    for r in main_tbl:
        k = km_by_key.get((r["dataset"], r["field_path"]))
        if k and k["km_files"]:
            r["km_files"] = k["km_files"]
            r["km_pdf"] = k["pdf"]
    with (D07 / "Main_管理字段_主表.csv").open("w", encoding="utf-8-sig",
                                         newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(main_tbl[0].keys()))
        w.writeheader()
        w.writerows(main_tbl)
    (KMROOT / "README.md").write_text(
        "# KM 配套(重做 2026-12-06)\n"
        "按 癌种_字段短ID/{主图,附图,表格}:主图=同坐标多组比较(TSS=样本量"
        "前6中心叠加,仅阅读选择);附图=TSS 全部中心分页、旧 facets/at_risk 图;"
        "表格=groups/group_stats/km_data/at_risk;旧扁平文件在 _旧版扁平/。\n",
        encoding="utf-8")
    with (OUT / "日志.md").open("a", encoding="utf-8") as fh:
        fh.write(f"\n# KM 重做 2026-12-06:28 项处理完成"
                 f"(TSS 11 主图+分页,类别字段主图复用)\n")


if __name__ == "__main__":
    main()
