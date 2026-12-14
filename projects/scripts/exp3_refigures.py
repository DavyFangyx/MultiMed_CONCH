#!/usr/bin/env python3
"""从 comparison_rows.csv 纯重渲染实验三面板图(不重算任何统计)。

原图中文缺字(默认字体无 CJK);本脚本仅换字体重画,数据与数值不变。
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for _path in (ROOT, ROOT / "src"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from common.run_record import run_record  # noqa: E402

MODEL_COLORS = {
    "mlp_clinic_flatten": "#2a78d6",
    "snn_clinic_flatten": "#eb6834",
    "clinic_cox": "#1baf7a",
}
MODEL_LABELS = {
    "mlp_clinic_flatten": "MLP",
    "snn_clinic_flatten": "SNN",
    "clinic_cox": "Cox",
}
INK = "#0b0b0b"
MUTED = "#898781"
GRID = "#e1e0d9"
SURFACE = "#fcfcfb"
BASELINE = "#c3c2b7"
EPS = 0.005
WORKS = ("MULTISURV", "SURVPGC", "MMSURV", "INTEGRATIVE_DNN")


def _setup_matplotlib():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.font_manager as fm
    for candidate in ("Noto Sans CJK SC", "Noto Sans CJK JP", "Noto Sans CJK HK"):
        try:
            fm.findfont(candidate, fallback_to_default=False)
            matplotlib.rcParams["font.family"] = [candidate, "DejaVu Sans"]
            return
        except Exception:
            continue


def _setup_axes(ax):
    ax.set_facecolor(SURFACE)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color(BASELINE)
    ax.tick_params(colors=MUTED)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def render_panels(rows: list[dict], out: Path) -> dict:
    import matplotlib.pyplot as plt

    datasets = sorted({row["dataset"] for row in rows})
    produced = {}
    for dataset in datasets:
        fig, ax = plt.subplots(figsize=(9, 5))
        _setup_axes(ax)
        configs = list(WORKS) + ["FULL"]
        positions = list(range(len(configs)))
        offsets = {"mlp_clinic_flatten": -0.12, "snn_clinic_flatten": 0.0, "clinic_cox": 0.12}
        for model in MODEL_LABELS:
            color = MODEL_COLORS[model]
            by_arm = {r["arm"]: r for r in rows
                      if r["dataset"] == dataset and r["model"] == model}
            xs, ys, yerrs = [], [], []
            for config in configs:
                row = by_arm.get(config)
                if row is None or not row.get("c_fixed"):
                    continue
                xs.append(positions[configs.index(config)] + offsets[model])
                ys.append(float(row["c_fixed"]))
                ci = row.get("c_fixed_ci")
                if ci and ci != "null":
                    low, high = json.loads(ci)
                    yerrs.append((float(row["c_fixed"]) - low, high - float(row["c_fixed"])))
                else:
                    yerrs.append(0.0)
            if xs:
                lower, upper = zip(*yerrs) if yerrs else ([], [])
                ax.errorbar(xs, ys, yerr=[list(lower), list(upper)], fmt="o", ms=6,
                            color=color, ecolor=color, elinewidth=1.2, capsize=0,
                            label=f"{MODEL_LABELS[model]} C固定", zorder=3)
            nested_rows = [r for r in rows if r["dataset"] == dataset and r["model"] == model
                           and r.get("c_nested")]
            if nested_rows:
                r = nested_rows[0]
                x = positions[-1] + 0.26
                ci = r.get("c_nested_ci")
                yerr = [0.0, 0.0]
                if ci and ci != "null":
                    low, high = json.loads(ci)
                    yerr = [float(r["c_nested"]) - low, high - float(r["c_nested"])]
                ax.errorbar([x], [float(r["c_nested"])], yerr=[[yerr[0]], [yerr[1]]],
                            fmt="D", ms=6, color=color, elinewidth=1.2, capsize=0, zorder=3)
            ap_rows = [r for r in rows if r["dataset"] == dataset and r["model"] == model
                       and r.get("c_apparent")]
            if ap_rows:
                ax.plot([positions[-1] + 0.40], [float(ap_rows[0]["c_apparent"])],
                        "o", ms=8, mfc="none", mec=color, mew=1.4, zorder=3)
        has_nested = any(r.get("c_nested") for r in rows if r["dataset"] == dataset)
        tick_positions = list(positions)
        tick_labels = list(configs)
        if has_nested:
            tick_positions.append(positions[-1] + 0.26)
            tick_labels.append("C验证")
            ax.axvline(positions[-1] + 0.08, color=BASELINE, linewidth=0.8)
        ax.set_xticks(tick_positions)
        ax.set_xticklabels(tick_labels)
        ax.set_ylabel("C-index", color=INK)
        ax.set_title(f"{dataset}: 固定配置 / 表观 / 嵌套验证", color=INK, fontsize=11)
        from matplotlib.lines import Line2D
        handles = [Line2D([], [], marker="o", ms=6, linestyle="", color=c,
                          label=f"{MODEL_LABELS[m]}") for m, c in MODEL_COLORS.items()]
        handles += [Line2D([], [], marker="o", ms=8, linestyle="", color=INK,
                           mfc="none", mec=INK, label="C表观(空心)")]
        ax.legend(handles=handles, frameon=False, fontsize=8)
        path = out / "figures" / f"panel_{dataset}.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        produced[dataset] = str(path)
    return produced


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path,
                        default=ROOT / "results" / "exp3_compare_20261204" / "comparison_rows.csv")
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "exp3_compare_20261204")
    args = parser.parse_args(argv)
    _setup_matplotlib()
    with open(args.csv, encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    with run_record(args.out / "refigures", stage="exp3.refigures", config={
        "csv": str(args.csv), "note": "仅重渲染,统计数值不变",
    }) as record:
        produced = render_panels(rows, args.out)
        record["summary"] = {"n_panels": len(produced), "figures": produced}
        print(json.dumps(record["summary"], ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
