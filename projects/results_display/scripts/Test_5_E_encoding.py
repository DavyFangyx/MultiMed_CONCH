#!/usr/bin/env python3
"""Test_5 E 轴报表:编码不变性(链 Δ 基线 prompt×mlp vs 换轴 onehot×mlp)。

问题(spec §8bis):换编码后两条链的结论是否不变?检验对象 = 链 Δ 配对
(基线轴链 Δ vs 换轴链 Δ),逐 (dataset, work) 一点;对角线 = 完全不变。
链 Δ 口径与统计量见 Test_5_chains.py。

臂数据源:
  ΔT 基线 = paper_raw(report)/ paper_lm0(deleak) × prompt×mlp;换轴 = E_time 表 × onehot×mlp
  ΔF 基线 = two_arm(B/C)/ paper_lm0 × prompt×mlp;换轴 = E_field(reach) + E_time(deleak) × onehot
  ΔR 基线 = paper_raw(greedy_raw)/ two_arm(C_c) × prompt×mlp;换轴 = E_time/E_field × onehot
  (reach_raw×onehot 训练完成后 ΔR 换轴自动出现;缺臂时该链记 pending 不中断)

输出:results_display/Test_5_invariance/E/
  Main_time_chain.png / Main_field_chain.png / Main_reach_chain.png(头条图)
  Main_chain_pairs.csv(头条表:三链全行)/ Main_topk_overlap.csv / Main_stats.csv
  Appx_level_scatter.png(附录:原"分布样式"水平对照,降级保留)
  Meta_sources.csv(数据源审计)/ README.md

幂等:同输入重跑 diff=0(固定行列序,无随机)。
用法:python3 results_display/scripts/Test_5_E_encoding.py
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from Test_5_chains import (
    CHAIN_LABELS,
    PAPER_LM0,
    PAPER_RAW,
    ROOT,
    TWO_ARM,
    arm_rows,
    build_chain,
    chain_scatter,
    chain_stats,
    paper_tables,
    sub_tables,
    topk_overlap,
    trend_cells_frame,
    trend_grid,
    write_pairs_csv,
    write_stats_csv,
)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT_DIR = Path(__file__).resolve().parents[2] / "results_display" / "Test_5_invariance" / "E"


def reach_from_two_arm() -> pd.DataFrame:
    """reach 臂(prompt×mlp)的每数据集 c = two_arm.csv C_c(Test_3/Test_4 同口径)。"""
    df = pd.read_csv(TWO_ARM)
    out = df[["dataset"]].drop_duplicates().copy()
    out["val_c_index_mean"] = out["dataset"].map(dict(zip(df["dataset"], df["C_c"])))
    out["val_c_index_std"] = pd.to_numeric(out["dataset"].map(
        dict(zip(df["dataset"], df["C_std"]))), errors="coerce")
    out["arm"], out["t"], out["work"] = "greedy", "lm0", ""
    return out


def base_arms() -> dict:
    report = arm_rows(paper_tables(PAPER_RAW), encoding="prompt", modality="mlp_clinic_flatten")
    deleak = arm_rows(paper_tables(PAPER_LM0), encoding="prompt", modality="mlp_clinic_flatten")
    reach = reach_from_two_arm()
    reach_raw = arm_rows(paper_tables(PAPER_RAW), encoding="prompt", modality="mlp_clinic_flatten")
    reach_raw = reach_raw[reach_raw["arm"] == "greedy"]
    return {"report": report, "deleak": deleak, "reach": reach, "reach_raw": reach_raw}


def swap_arms() -> dict:
    e_time = arm_rows(sub_tables("E_time"), encoding="onehot", modality="mlp_clinic_flatten")
    e_field = arm_rows(sub_tables("E_field"), encoding="onehot", modality="mlp_clinic_flatten")
    report = e_time[e_time["t"] == "raw"]
    deleak = e_time[e_time["t"] == "lm0"]
    reach = e_field[(e_field["arm"] == "greedy") & (e_field["t"] == "lm0")]
    reach_raw = e_time[(e_time["arm"] == "greedy") & (e_time["t"] == "raw")]
    return {"report": report, "deleak": deleak, "reach": reach, "reach_raw": reach_raw}


def level_scatter(rows: list[dict], out_dir: Path) -> Path:
    """附录图:原"分布样式"——x = prompt 基线 c,y = onehot c(水平敏感性)。"""
    SURFACE = "#fcfcfb"
    fig, ax = plt.subplots(figsize=(8.0, 6.0))
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#c3c2b7")
    ax.tick_params(colors="#898781", labelsize=8.5)
    ax.set_xlabel("c-index(prompt 基线)", color="#898781")
    ax.set_ylabel("c-index(onehot_ordinary)", color="#898781")
    for arm, color, label in (("raw", "#2a78d6", "raw(mask 关)"), ("landmark_0", "#e34948", "landmark_0")):
        sub = [r for r in rows if r["arm"] == arm]
        if not sub:
            continue
        ax.scatter([r["c_prompt"] for r in sub], [r["c_onehot"] for r in sub],
                   s=26, c=color, alpha=0.75, edgecolors="none", label=f"{label}(n={len(sub)})")
    lo = min(min(r["c_prompt"], r["c_onehot"]) for r in rows)
    hi = max(max(r["c_prompt"], r["c_onehot"]) for r in rows)
    pad = 0.03
    ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad], ls="--", lw=1.0, color="#e1e0d9")
    ax.set_xlim(lo - pad, hi + pad)
    ax.set_ylim(lo - pad, hi + pad)
    mean_delta = sum(r["delta"] for r in rows) / len(rows)
    ax.set_title("附录:换编码后 c-index 水平配对(水平敏感性,非链结论)", color="#0b0b0b", fontsize=11)
    ax.text(0.03, 0.97, f"mean Δc_E = {mean_delta:+.4f}  (n={len(rows)})",
            transform=ax.transAxes, va="top", ha="left", fontsize=9, color="#0b0b0b")
    ax.legend(frameon=False, fontsize=8.5, loc="lower right")
    path = out_dir / "Appx_level_scatter.png"
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)
    return path


def level_rows(base: dict, swap: dict) -> list[dict]:
    """水平配对行(旧口径,仅供附录):同 scheme 的 c(onehot) vs c(prompt)。"""
    b = pd.concat([base["report"], base["deleak"]], ignore_index=True)
    s = pd.concat([swap["report"], swap["deleak"]], ignore_index=True)
    merged = b.merge(s, on=["dataset", "scheme"], suffixes=("_p", "_o"))
    rows = [{"dataset": r.dataset, "scheme": r.scheme,
             "arm": "landmark_0" if r.t_p == "lm0" else "raw",
             "c_prompt": r.val_c_index_mean_p, "c_onehot": r.val_c_index_mean_o,
             "delta": r.val_c_index_mean_o - r.val_c_index_mean_p}
            for r in merged.itertuples()]
    rows.sort(key=lambda r: (r["dataset"], r["scheme"]))
    return rows


def field_trend(base: dict, swap: dict, out_dir: Path) -> Path:
    """头条图(2026-10-16 起;2026-10-18 拍板:T 轴拆图):横轴 = 字段组合,系列 = 编码;
    lm0 与 lm 关(raw)各一张图(不合并),线形一致 = 编码对字段轴结论无影响。"""
    def add(rows, df, series_base):
        for _, r in df.iterrows():
            rows.append({"panel": r.dataset, "x_label": r.work if r.work else "greedy",
                         "series": series_base, "t": r.t, "mean": r.val_c_index_mean,
                         "std": r.val_c_index_std})

    rows = []
    for enc, delk, rep, reach, rr in (("prompt", base["deleak"], base["report"],
                                       base["reach"], base["reach_raw"]),
                                      ("onehot", swap["deleak"], swap["report"],
                                       swap["reach"], swap["reach_raw"])):
        add(rows, delk, enc)
        add(rows, rep, enc)
        add(rows, reach, enc)
        add(rows, rr, enc)
    cells = trend_cells_frame(rows)
    series_spec = {
        "prompt": {"color": "#2a78d6", "marker": "o", "linestyle": "-", "label": "prompt(基线)"},
        "onehot": {"color": "#e34948", "marker": "s", "linestyle": "-", "label": "onehot_ordinary"},
    }
    written = []
    for t, fname, title in (("lm0", "Main_field_trend_lm0.png",
                             "E 轴:字段组合趋势(lm0 口径;线形一致 = 编码无影响)"),
                            ("raw", "Main_field_trend_lmnone.png",
                             "E 轴:字段组合趋势(lm 关/raw 口径;线形一致 = 编码无影响)")):
        sub = cells[cells["t"] == t]
        if sub.empty:
            continue
        written.append(trend_grid(sub, title=title, out_path=out_dir / fname,
                                  series_spec=series_spec, ylabel="c-index"))
    return written[0] if written else (out_dir / "Main_field_trend_lm0.png")


def main() -> None:
    parser = argparse.ArgumentParser(description="Test_5 E 轴报表(链 Δ 配对)")
    parser.add_argument("--out", default=str(OUT_DIR))
    args = parser.parse_args()
    out_dir = Path(args.out)
    if not out_dir.is_absolute():
        out_dir = ROOT / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    base = base_arms()
    swap = swap_arms()
    pairs = {}
    for kind in ("time", "field", "reach"):
        pairs[kind] = build_chain(kind, base, swap)
        print(f"[E][{kind}] 配对 {len(pairs[kind])} 行")
    if sum(len(v) for v in pairs.values()) == 0:
        raise SystemExit("[E] 无配对行:先跑 Test_5 E 臂训练 + summarize")

    written = []
    stats_rows = []
    for kind, df in pairs.items():
        if df.empty:
            continue
        xlabel = f"{CHAIN_LABELS[kind]}(基线 prompt×mlp)"
        ylabel = f"{CHAIN_LABELS[kind]}(onehot×mlp)"
        written.append(chain_scatter(df, title=f"E 轴:{CHAIN_LABELS[kind]}(对角线 = 不变)",
                                     out_path=out_dir / f"Main_{kind}_chain.png",
                                     xlabel=xlabel, ylabel=ylabel))
        st = chain_stats(df)
        st.update({"chain": kind, "axis": "E", "swap": "onehot×mlp"})
        stats_rows.append(st)

    all_pairs = pd.concat([pairs[k] for k in ("time", "field", "reach") if not pairs[k].empty],
                          ignore_index=True)
    written.append(write_pairs_csv(all_pairs, out_dir / "Main_chain_pairs.csv"))

    topk_rows = []
    for kind, df in pairs.items():
        if df.empty:
            continue
        for k, rate in topk_overlap(df).items():
            topk_rows.append({"chain": kind, "k": k, "overlap": rate,
                              "n_pairs": len(df), "axis": "E"})
    written.append(write_stats_csv(topk_rows, out_dir / "Main_topk_overlap.csv"))
    written.append(write_stats_csv(stats_rows, out_dir / "Main_stats.csv"))

    lv = level_rows(base, swap)
    written.append(level_scatter(lv, out_dir))
    written.append(field_trend(base, swap, out_dir))

    meta = [{"source": "results/paper_raw/*/cindex.csv", "rows": len(base["report"]),
             "use": "report 臂基线(prompt×mlp) + greedy_raw"},
            {"source": "results/paper_lm0/*/cindex.csv", "rows": len(base["deleak"]),
             "use": "deleak 臂基线(prompt×mlp)"},
            {"source": "results/greedy_lm0/two_arm.csv", "rows": len(base["reach"]),
             "use": "reach 臂基线 C_c(prompt×mlp)"},
            {"source": "results/Test_5_invariance/E_time/*/cindex.csv",
             "rows": len(swap["report"]) + len(swap["deleak"]),
             "use": "report/deleak 换轴(onehot×mlp) + reach_raw"},
            {"source": "results/Test_5_invariance/E_field/*/cindex.csv", "rows": len(swap["reach"]),
             "use": "reach 换轴(onehot×mlp)"}]
    write_stats_csv(meta, out_dir / "Meta_sources.csv")

    readme = """# Test_5 E 轴:编码不变性(链 Δ 配对,基线 prompt×mlp vs onehot×mlp)

**问题**:换编码后两条链的结论是否不变?检验对象 = **链 Δ 配对**(基线轴链 Δ vs 换轴链 Δ),
逐 (dataset, work) 一点,对角线 = 完全不变。链 Δ 定义:
时间轴链 ΔT = report − deleak;字段轴链 ΔF = reach − deleak;
第三臂对 ΔR = reach_raw − reach(2026-10-15 拍板补,Test_4 Δ4 的保护)。

**文件角色**:`Main_` = 头条(回答命题)、`Appx_` = 附录、`Meta_` = 数据源审计。

| 文件 | 角色 | 含义 |
|---|---|---|
| `Main_time_chain.png` | 头条图 | ΔT(prompt×mlp) vs ΔT(onehot×mlp),60 点;蓝 = 同向(结论不变)、红 = 反向 |
| `Main_field_chain.png` | 头条图 | ΔF(prompt×mlp) vs ΔF(onehot×mlp),56 点;回答"换编码后 F' 对 F 的领先是否仍在" |
| `Main_reach_chain.png` | 头条图 | ΔR 配对,14 点(缺 reach_raw×onehot 训练时该链记 pending) |
| `Main_chain_pairs.csv` | 头条表 | 三链全行:逐对 Δ_base / Δ_swap / ΔΔ / agree |
| `Main_stats.csv` | 头条表 | 每链方向一致率 / mean ΔΔ / Wilcoxon p / top-k 重合 |
| `Main_topk_overlap.csv` | 头条表 | 链 Δ 降序排名的 top-k 集合重合(k=5/10/20,交叠数/k) |
| `Main_field_trend_lm0.png` / `Main_field_trend_lmnone.png` | 头条图 | 横轴 = 字段组合、每条编码一条线;lm0 与 lm 关(raw)各一张(2026-10-18 拍板拆图);线形一致 = 编码对字段轴结论无影响 |
| `Appx_level_scatter.png` | 附录 | 原"分布样式"水平对照(水平敏感性,非链结论) |
| `Meta_sources.csv` | 元数据 | 每臂数据源文件与行数审计 |

**口径**:基线 = prompt×mlp;换轴 = onehot×mlp。ΔT/ΔF 逐 (dataset, work) 配对;
ΔR 逐 dataset。reach_raw×onehot 训练完成前 ΔR 换轴侧缺臂,脚本自动跳过不中断。
"""
    (out_dir / "README.md").write_text(readme, encoding="utf-8")
    written.append(out_dir / "README.md")
    print(f"[E] 产物 {len(written)} 件 -> {out_dir}")


if __name__ == "__main__":
    main()
