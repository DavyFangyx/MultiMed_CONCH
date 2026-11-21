#!/usr/bin/env python3
"""Test_5 M 轴报表:模型不变性(链 Δ 基线 mlp vs 换分析器)。

问题(spec §8bis):换分析器后两条链的结论是否不变?检验对象 = 链 Δ 配对
(基线 mlp 链 Δ vs 换分析器链 Δ),逐 (dataset, work) 一点;对角线 = 完全不变。

换轴分析器与链:
  时间轴链 ΔT:snn_clinic_flatten(M_time 表)/ clinic_cox(Test_2b paper 表已有)/
              survgc_f / survpc_f / survpgc_f(M_time 表,registry 多模态 5 集,缺臂跳过)
  字段轴链 ΔF:clinic_cox(M_field 表)
  第三臂对 ΔR:clinic_cox(M_field 表;reach_raw×cox 训练完成后自动出现)

输出:results_display/Test_5_invariance/M/
  Main_time_chain.png(每分析器一色)/ Main_field_chain.png / Main_reach_chain.png
  Main_chain_pairs.csv / Main_stats.csv / Main_topk_overlap.csv
  Appx_level_scatter.png / Meta_sources.csv / README.md

幂等:同输入重跑 diff=0(固定行列序,无随机)。
用法:python3 results_display/scripts/Test_5_M_models.py
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from Test_5_chains import (
    CHAIN_LABELS,
    MODALITY_LABELS,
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

OUT_DIR = Path(__file__).resolve().parents[2] / "results_display" / "Test_5_invariance" / "M"

MODALITY_COLORS = {
    "mlp_clinic_flatten": "#0b0b0b",
    "snn_clinic_flatten": "#2a78d6",
    "clinic_cox": "#e34948",
    "survgc_f": "#eb6834",
    "survpc_f": "#3f8f5f",
    "survpgc_f": "#8a6fc7",
}
TIME_SWAP_MODALITIES = ("snn_clinic_flatten", "clinic_cox", "survgc_f", "survpc_f", "survpgc_f")
FIELD_SWAP_MODALITIES = ("clinic_cox",)


def reach_from_two_arm() -> pd.DataFrame:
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


def m_arm_rows(sub: str, modality: str) -> pd.DataFrame:
    """换分析器臂(Test_5 M_* 表);clinic_cox 的 deleak/report 复用 Test_2b paper 表。"""
    rows = arm_rows(sub_tables(sub), modality=modality)
    if modality == "clinic_cox":
        extra = pd.concat([
            arm_rows(paper_tables(PAPER_RAW), encoding="prompt", modality="clinic_cox"),
            arm_rows(paper_tables(PAPER_LM0), encoding="prompt", modality="clinic_cox"),
        ], ignore_index=True)
        rows = pd.concat([rows, extra], ignore_index=True).drop_duplicates(
            subset=["dataset", "scheme"], keep="first")
    return rows


def swap_arms_time(modality: str) -> dict:
    rows = m_arm_rows("M_time", modality)
    return {"report": rows[rows["t"] == "raw"], "deleak": rows[rows["t"] == "lm0"],
            "reach": rows[(rows["arm"] == "greedy") & (rows["t"] == "lm0")],
            "reach_raw": rows[(rows["arm"] == "greedy") & (rows["t"] == "raw")]}


def swap_arms_field(modality: str) -> dict:
    rows = m_arm_rows("M_field", modality)
    return {"report": rows[rows["t"] == "raw"], "deleak": rows[rows["t"] == "lm0"],
            "reach": rows[(rows["arm"] == "greedy") & (rows["t"] == "lm0")],
            "reach_raw": rows[(rows["arm"] == "greedy") & (rows["t"] == "raw")]}


def multi_scatter(pairs: dict[str, pd.DataFrame], out_path: Path) -> Path:
    """多头条例图:每分析器一色,x = ΔT(mlp 基线),y = ΔT(该分析器)。"""
    SURFACE = "#fcfcfb"
    fig, ax = plt.subplots(figsize=(8.6, 6.4))
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#c3c2b7")
    ax.tick_params(colors="#898781", labelsize=8.5)
    ax.axhline(0, color="#e1e0d9", lw=1.0)
    ax.axvline(0, color="#e1e0d9", lw=1.0)
    for modality, df in pairs.items():
        if df.empty:
            continue
        st = chain_stats(df)
        ax.scatter(df["delta_base"], df["delta_swap"], s=24, c=MODALITY_COLORS[modality],
                   alpha=0.75, edgecolors="none",
                   label=f"{MODALITY_LABELS[modality]}(n={st['n_pairs']}, 一致 {st['agree']}/{st['n_pairs']})")
    all_dfs = [df for df in pairs.values() if not df.empty]
    lo = min(df["delta_base"].min() for df in all_dfs)
    hi = max(df["delta_base"].max() for df in all_dfs)
    pad = (hi - lo) * 0.08 + 1e-6
    ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad], ls="--", lw=1.0, color="#e1e0d9",
            label="对角线(完全不变)")
    ax.set_xlim(lo - pad, hi + pad)
    ax.set_ylim(lo - pad, hi + pad)
    ax.set_xlabel("ΔT(基线 mlp_clinic_flatten)", color="#898781")
    ax.set_ylabel("ΔT(换后的分析器)", color="#898781")
    ax.set_title("M 轴:时间轴链 ΔT 配对(对角线 = 不变)", color="#0b0b0b", fontsize=11)
    ax.legend(frameon=False, fontsize=7.5, loc="lower right")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)
    return out_path


def level_scatter(rows: list[dict], out_dir: Path) -> Path:
    """附录图:原"分布样式"——x = 基线 mlp c,y = 换后分析器 c(水平敏感性)。"""
    SURFACE = "#fcfcfb"
    fig, ax = plt.subplots(figsize=(8.6, 6.4))
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#c3c2b7")
    ax.tick_params(colors="#898781", labelsize=8.5)
    ax.set_xlabel("c-index(基线 mlp_clinic_flatten)", color="#898781")
    ax.set_ylabel("c-index(换后的分析器)", color="#898781")
    for modality in sorted(MODALITY_COLORS):
        sub = [r for r in rows if r["modality"] == modality]
        if not sub:
            continue
        ax.scatter([r["c_baseline"] for r in sub], [r["c_model"] for r in sub],
                   s=24, c=MODALITY_COLORS[modality], alpha=0.75, edgecolors="none",
                   label=f"{MODALITY_LABELS[modality]}(n={len(sub)})")
    lo = min(min(r["c_baseline"], r["c_model"]) for r in rows)
    hi = max(max(r["c_baseline"], r["c_model"]) for r in rows)
    pad = 0.03
    ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad], ls="--", lw=1.0, color="#e1e0d9")
    ax.set_xlim(lo - pad, hi + pad)
    ax.set_ylim(lo - pad, hi + pad)
    ax.set_title("附录:换分析器后 c-index 水平配对(水平敏感性,非链结论)",
                 color="#0b0b0b", fontsize=11)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    path = out_dir / "Appx_level_scatter.png"
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)
    return path


def level_rows(base: dict, time_pairs: dict[str, pd.DataFrame]) -> list[dict]:
    """水平配对行(旧口径,仅供附录):同 scheme 的 c(模型) vs c(mlp 基线)。"""
    b = pd.concat([base["report"], base["deleak"]], ignore_index=True)
    rows = []
    for modality, _ in time_pairs.items():
        sw = swap_arms_time(modality)
        s = pd.concat([sw["report"], sw["deleak"]], ignore_index=True)
        merged = b.merge(s, on=["dataset", "scheme"], suffixes=("_p", "_m"))
        rows += [{"dataset": r.dataset, "scheme": r.scheme, "modality": modality,
                  "c_baseline": r.val_c_index_mean_p, "c_model": r.val_c_index_mean_m}
                 for r in merged.itertuples()]
    rows.sort(key=lambda r: (r["modality"], r["dataset"], r["scheme"]))
    return rows


def field_trend(base: dict, out_dir: Path) -> Path:
    """头条图(2026-10-16 起;2026-10-18 拍板:T 轴拆图):横轴 = 字段组合,系列 = 模型;
    lm0 与 lm 关(raw)各一张图(不合并),线形一致 = 分析器对字段轴结论无影响。
    格子口径 = 全模型 × 全 F(论文+greedy) × 全 T,缺臂格跳过。"""
    def add(rows, df, series_base):
        for _, r in df.iterrows():
            rows.append({"panel": r.dataset, "x_label": r.work if r.work else "greedy",
                         "series": series_base, "t": r.t, "mean": r.val_c_index_mean,
                         "std": r.val_c_index_std})

    rows = []
    add(rows, base["deleak"], "mlp_clinic_flatten")
    add(rows, base["report"], "mlp_clinic_flatten")
    add(rows, base["reach"], "mlp_clinic_flatten")
    for _, r in base["reach_raw"].iterrows():
        rows.append({"panel": r.dataset, "x_label": "greedy", "series": "mlp_clinic_flatten",
                     "t": "raw", "mean": r.val_c_index_mean, "std": r.val_c_index_std})
    for modality in ("snn_clinic_flatten", "clinic_cox", "survgc_f", "survpc_f", "survpgc_f"):
        add(rows, m_arm_rows("M_time", modality), modality)
        if modality == "clinic_cox":
            mf = m_arm_rows("M_field", "clinic_cox")
            add(rows, mf[(mf["arm"] == "greedy")], modality)
    cells = trend_cells_frame(rows)

    def short(m):
        return {"mlp_clinic_flatten": "mlp", "snn_clinic_flatten": "snn",
                "clinic_cox": "cox", "survgc_f": "survgc", "survpc_f": "survpc",
                "survpgc_f": "survpgc"}[m]

    series_spec = {m: {"color": MODALITY_COLORS[m], "marker": mk, "linestyle": "-",
                       "label": short(m)}
                   for m, mk in (("mlp_clinic_flatten", "o"), ("snn_clinic_flatten", "s"),
                                 ("clinic_cox", "^"), ("survgc_f", "D"),
                                 ("survpc_f", "P"), ("survpgc_f", "v"))}
    written = []
    for t, fname, title in (("lm0", "Main_field_trend_lm0.png",
                             "M 轴:字段组合趋势(lm0 口径;线形一致 = 分析器无影响)"),
                            ("raw", "Main_field_trend_lmnone.png",
                             "M 轴:字段组合趋势(lm 关/raw 口径;线形一致 = 分析器无影响)")):
        sub = cells[cells["t"] == t]
        if sub.empty:
            continue
        written.append(trend_grid(sub, title=title, out_path=out_dir / fname,
                                  series_spec=series_spec, ylabel="c-index"))
    return written[0] if written else (out_dir / "Main_field_trend_lm0.png")


def main() -> None:
    parser = argparse.ArgumentParser(description="Test_5 M 轴报表(链 Δ 配对)")
    parser.add_argument("--out", default=str(OUT_DIR))
    args = parser.parse_args()
    out_dir = Path(args.out)
    if not out_dir.is_absolute():
        out_dir = ROOT / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    base = base_arms()
    time_pairs: dict[str, pd.DataFrame] = {}
    for modality in TIME_SWAP_MODALITIES:
        time_pairs[modality] = build_chain("time", base, swap_arms_time(modality))
        print(f"[M][time][{modality}] 配对 {len(time_pairs[modality])} 行")
    field_pairs: dict[str, pd.DataFrame] = {}
    reach_pairs: dict[str, pd.DataFrame] = {}
    for modality in FIELD_SWAP_MODALITIES:
        field_pairs[modality] = build_chain("field", base, swap_arms_field(modality))
        reach_pairs[modality] = build_chain("reach", base, swap_arms_field(modality))
        print(f"[M][field][{modality}] 配对 {len(field_pairs[modality])} 行;"
              f"[M][reach][{modality}] 配对 {len(reach_pairs[modality])} 行")

    written = []
    written.append(multi_scatter(time_pairs, out_dir / "Main_time_chain.png"))
    for modality, df in field_pairs.items():
        if not df.empty:
            written.append(chain_scatter(
                df, title=f"M 轴:{CHAIN_LABELS['field']}({MODALITY_LABELS[modality]},对角线 = 不变)",
                out_path=out_dir / f"Main_field_chain_{modality}.png",
                xlabel=f"{CHAIN_LABELS['field']}(基线 mlp)",
                ylabel=f"{CHAIN_LABELS['field']}({MODALITY_LABELS[modality]})"))
    for modality, df in reach_pairs.items():
        if not df.empty:
            written.append(chain_scatter(
                df, title=f"M 轴:{CHAIN_LABELS['reach']}({MODALITY_LABELS[modality]},对角线 = 不变)",
                out_path=out_dir / f"Main_reach_chain_{modality}.png",
                xlabel=f"{CHAIN_LABELS['reach']}(基线 mlp)",
                ylabel=f"{CHAIN_LABELS['reach']}({MODALITY_LABELS[modality]})"))

    all_pairs = [df for df in list(time_pairs.values()) + list(field_pairs.values())
                 + list(reach_pairs.values()) if not df.empty]
    if not all_pairs:
        raise SystemExit("[M] 无配对行:先跑 Test_5 M 臂训练 + summarize")
    written.append(write_pairs_csv(pd.concat(all_pairs, ignore_index=True),
                                   out_dir / "Main_chain_pairs.csv"))

    stats_rows = []
    for modality, df in time_pairs.items():
        if df.empty:
            continue
        st = chain_stats(df)
        st.update({"chain": "time", "axis": "M", "swap": modality})
        stats_rows.append(st)
    for modality, df in field_pairs.items():
        if df.empty:
            continue
        st = chain_stats(df)
        st.update({"chain": "field", "axis": "M", "swap": modality})
        stats_rows.append(st)
    for modality, df in reach_pairs.items():
        if df.empty:
            continue
        st = chain_stats(df)
        st.update({"chain": "reach", "axis": "M", "swap": modality})
        stats_rows.append(st)
    written.append(write_stats_csv(stats_rows, out_dir / "Main_stats.csv"))

    topk_rows = []
    for modality, df in time_pairs.items():
        if df.empty:
            continue
        for k, rate in topk_overlap(df).items():
            topk_rows.append({"chain": "time", "swap": modality, "k": k,
                              "overlap": rate, "n_pairs": len(df), "axis": "M"})
    for kind, pairs in (("field", field_pairs), ("reach", reach_pairs)):
        for modality, df in pairs.items():
            if df.empty:
                continue
            for k, rate in topk_overlap(df).items():
                topk_rows.append({"chain": kind, "swap": modality, "k": k,
                                  "overlap": rate, "n_pairs": len(df), "axis": "M"})
    written.append(write_stats_csv(topk_rows, out_dir / "Main_topk_overlap.csv"))

    written.append(level_scatter(level_rows(base, time_pairs), out_dir))
    written.append(field_trend(base, out_dir))

    meta = [{"source": "results/paper_raw|paper_lm0/*/cindex.csv", "rows": len(base["report"]) + len(base["deleak"]),
             "use": "report/deleak 基线(prompt×mlp) + cox 时间轴链(Test_2b 既有)"},
            {"source": "results/greedy_lm0/two_arm.csv", "rows": len(base["reach"]),
             "use": "reach 基线 C_c(prompt×mlp)"},
            {"source": "results/Test_5_invariance/M_time/*/cindex.csv", "rows": None,
             "use": "snn / survgc_f / survpc_f / survpgc_f 时间轴链(registry 5 集,缺臂跳过)"},
            {"source": "results/Test_5_invariance/M_field/*/cindex.csv", "rows": None,
             "use": "clinic_cox 字段轴链 + 第三臂对"}]
    write_stats_csv(meta, out_dir / "Meta_sources.csv")

    readme = """# Test_5 M 轴:模型不变性(链 Δ 配对,基线 mlp vs 换分析器)

**问题**:换分析器后两条链的结论是否不变?检验对象 = **链 Δ 配对**(基线 mlp 链 Δ vs
换分析器链 Δ),逐 (dataset, work) 一点,对角线 = 完全不变。链 Δ 定义:
时间轴链 ΔT = report − deleak;字段轴链 ΔF = reach − deleak;
第三臂对 ΔR = reach_raw − reach(2026-10-15 拍板补,Test_4 Δ4 的保护)。

**文件角色**:`Main_` = 头条(回答命题)、`Appx_` = 附录、`Meta_` = 数据源审计。

| 文件 | 角色 | 含义 |
|---|---|---|
| `Main_time_chain.png` | 头条图 | ΔT(mlp) vs ΔT(snn/cox/survgc_f/survpc_f/survpgc_f),每分析器一色;图例带方向一致率 |
| `Main_field_chain_{m}.png` | 头条图 | ΔF(mlp) vs ΔF(cox);回答"换分析器后 F' 对 F 的领先是否仍在" |
| `Main_reach_chain_{m}.png` | 头条图 | ΔR 配对(缺 reach_raw×cox 训练时跳过) |
| `Main_chain_pairs.csv` | 头条表 | 全部分析器 × 链的全行:逐对 Δ_base / Δ_swap / ΔΔ / agree |
| `Main_stats.csv` | 头条表 | 每 (链 × 分析器) 方向一致率 / mean ΔΔ / Wilcoxon p / top-k 重合 |
| `Main_topk_overlap.csv` | 头条表 | 链 Δ 降序排名的 top-k 集合重合(k=5/10/20,交叠数/k) |
| `Main_field_trend_lm0.png` / `Main_field_trend_lmnone.png` | 头条图 | 横轴 = 字段组合、每个分析器一条线;lm0 与 lm 关(raw)各一张(2026-10-18 拍板拆图);线形一致 = 分析器对字段轴结论无影响 |
| `Appx_level_scatter.png` | 附录 | 原"分布样式"水平对照(水平敏感性,非链结论) |
| `Meta_sources.csv` | 元数据 | 每臂数据源文件与行数审计 |

**口径**:基线 = prompt×mlp;换轴 = 各分析器 × prompt 编码(复用 Test_2b/Test_3 编码产物,
零新编码)。多模态(survgc_f/survpc_f/survpgc_f)仅 registry 5 集(BRCA/COAD/KIRC/KIRP/LIHC),
缺臂的 (dataset, work) 行自动缺失、不中断;clinic_cox 的时间轴链由 Test_2b 既有 cox 行提供。
"""
    (out_dir / "README.md").write_text(readme, encoding="utf-8")
    written.append(out_dir / "README.md")
    print(f"[M] 产物 {len(written)} 件 -> {out_dir}")


if __name__ == "__main__":
    main()
