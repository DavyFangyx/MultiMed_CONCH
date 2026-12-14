#!/usr/bin/env python3
"""实验一:rare5 vs rare1 单字段 C 对照 Main 森林图(只读 bootstrap 表)。"""
from __future__ import annotations

import csv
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
        open(PILOT / "Main_rare5_rare1_bootstrap.csv", encoding="utf-8-sig")))
    rows.sort(key=lambda r: (r["dataset"], r["field"]))
    fig, ax = plt.subplots(figsize=(11.5, 6.4))
    y = np.arange(len(rows))
    for yi, r in enumerate(rows):
        d = fnum(r["Delta"])
        lo, hi = fnum(r["ci_low"]), fnum(r["ci_high"])
        color = BLUE if d > 0 else (RED if d < 0 else GRAY)
        ax.errorbar(d, yi, xerr=[[d - lo], [hi - d]], fmt="o",
                    color=color, mfc=color, markersize=6, ecolor=INK2,
                    elinewidth=0.9, capsize=2.5, capthick=0.9)
    ax.axvline(0, color=INK2, linewidth=0.9)
    ax.axvspan(-0.005, 0.005, color="#f0efec", alpha=0.8, linewidth=0)
    ax.set_yticks(y)
    ax.set_yticklabels(
        [f"{r['dataset'].replace('TCGA-', '').replace('TCGA_', '')} "
         f"{r['field'].rsplit('.', 1)[-1][:30]}" for r in rows],
        fontsize=8)
    ax.set_xlabel("Δ=rare1 C − rare5 C（2000 次同折同患者配对 bootstrap，"
                  "事件/删失分层，rng0；阴影=±0.005）")
    ax.set_title("实验一 类别合并对单字段 C 的对照（Cox，D/P 每癌种 1 字段，"
                 "5 折等权；蓝=正、红=负）", fontsize=12.5, fontweight="bold",
                 color=INK, loc="left")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.grid(True, axis="x", alpha=0.6, linewidth=0.8, color=GRID)
    ax.tick_params(length=0)
    path = PILOT / "Main_rare5_rare1_forest.png"
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
