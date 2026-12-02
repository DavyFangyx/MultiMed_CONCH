#!/usr/bin/env python3
"""Test_5 EM 交叉报表:编码 × 预测器 2×2 交互(字段轴链 ΔF = reach − deleak)。

命题:换编码的字段收益方向一致率在 MLP 下为 95%(E 轴,既有);换预测器后
(Cox)编码不变性是否仍成立?即 2×2 四格:

             prompt          onehot
  mlp       p_mlp(基线)     o_mlp(E 轴既有)
  cox       p_cox(M 轴既有) o_cox(EM_field 新跑)

本脚本不重训:o_cox 读 results/Test_5_invariance/EM_field 表(先跑训练 +
Test_5_summarize --sub EM_field);其余三格复用既有表。

输出(results_display/Exp03_context_dependence/EM/):
  Main_field_chain.png   ΔF(prompt×cox) vs ΔF(onehot×cox) 配对散点(头条图)
  Main_stats.csv         两条编码轴(field 链)的一致率/ΔΔ/Wilcoxon/top-k + 交互行
  Main_chain_pairs.csv   逐 (dataset, work) 四格 ΔF 与逐对编码效应
  Meta_sources.csv       各格数据源审计
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for _p in (ROOT, ROOT / "src", ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

from Test_5_chains import (  # noqa: E402
    PAPER_LM0,
    CHAIN_LABELS,
    arm_rows,
    chain_scatter,
    paper_tables,
    sub_tables,
)

OUT_DIR = ROOT / "results_display" / "Exp03_context_dependence" / "EM"
TWO_ARM = ROOT / "results" / "greedy_lm0" / "two_arm.csv"


def reach_from_two_arm() -> pd.DataFrame:
    df = pd.read_csv(TWO_ARM)
    out = df[["dataset"]].drop_duplicates().copy()
    out["val_c_index_mean"] = out["dataset"].map(dict(zip(df["dataset"], df["C_c"])))
    out["arm"], out["t"], out["work"] = "greedy", "lm0", ""
    return out


def cell_prompt_mlp() -> dict:
    deleak = arm_rows(paper_tables(PAPER_LM0), encoding="prompt", modality="mlp_clinic_flatten")
    return {"deleak": deleak, "reach": reach_from_two_arm()}


def cell_onehot_mlp() -> dict:
    e_time = arm_rows(sub_tables("E_time"), encoding="onehot", modality="mlp_clinic_flatten")
    e_field = arm_rows(sub_tables("E_field"), encoding="onehot", modality="mlp_clinic_flatten")
    return {"deleak": e_time[e_time["t"] == "lm0"],
            "reach": e_field[(e_field["arm"] == "greedy") & (e_field["t"] == "lm0")]}


def cell_prompt_cox() -> dict:
    rows = arm_rows(sub_tables("M_field"), modality="clinic_cox")
    # M_field 表只含 reach/reach_raw 新跑行;deleak 复用 Test_2b paper 表(与 M 轴脚本同口径)
    if "encoding" in rows.columns:
        rows = rows[rows["encoding"] == "prompt"]
    deleak = arm_rows(paper_tables(PAPER_LM0), encoding="prompt", modality="clinic_cox")
    return {"deleak": deleak, "reach": rows[(rows["arm"] == "greedy") & (rows["t"] == "lm0")]}


def cell_onehot_cox() -> dict:
    rows = arm_rows(sub_tables("EM_field"), encoding="onehot", modality="clinic_cox")
    return {"deleak": rows[rows["t"] == "lm0"],
            "reach": rows[(rows["arm"] == "greedy") & (rows["t"] == "lm0")]}


def field_delta(cell: dict) -> pd.DataFrame:
    """逐 (dataset, work) 的 ΔF = reach − deleak。"""
    reach_by_ds = cell["reach"].groupby("dataset")["val_c_index_mean"].first().rename("c_reach")
    merged = cell["deleak"].merge(reach_by_ds, on="dataset")
    merged["delta"] = merged["c_reach"] - merged["val_c_index_mean"]
    return merged.rename(columns={"val_c_index_mean": "c_deleak"})[
        ["dataset", "work", "c_deleak", "c_reach", "delta"]]


def agreement(df: pd.DataFrame, col_a: str, col_b: str) -> dict:
    v = df[[col_a, col_b]].dropna()
    n = len(v)
    if n == 0:
        return {"n": 0, "agree": 0, "rate": float("nan"),
                "mean_diff": float("nan"), "wilcoxon_p": float("nan")}
    diff = v[col_b] - v[col_a]
    agree = int((v[col_a].map(lambda x: 1 if x > 0 else (-1 if x < 0 else 0))
                 == v[col_b].map(lambda x: 1 if x > 0 else (-1 if x < 0 else 0))).sum())
    try:
        p = stats.wilcoxon(v[col_a], v[col_b], alternative="two-sided").pvalue
    except ValueError:
        p = float("nan")
    return {"n": n, "agree": agree, "rate": agree / n,
            "mean_diff": float(diff.mean()), "wilcoxon_p": float(p)}


def main() -> None:
    ap = argparse.ArgumentParser(description="Test_5 EM 交叉(2×2 编码×预测器)报表")
    ap.add_argument("--out", default=str(OUT_DIR))
    args = ap.parse_args()
    out_dir = Path(args.out)
    if not out_dir.is_absolute():
        out_dir = ROOT / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    cells = {
        "prompt×mlp": cell_prompt_mlp(),
        "onehot×mlp": cell_onehot_mlp(),
        "prompt×cox": cell_prompt_cox(),
        "onehot×cox": cell_onehot_cox(),
    }
    deltas = {k: field_delta(v) for k, v in cells.items()}
    for k, df in deltas.items():
        print(f"[EM] ΔF({k}) {len(df)} 行")

    four = (deltas["prompt×mlp"][["dataset", "work", "delta"]].rename(columns={"delta": "df_pmlp"})
            .merge(deltas["onehot×mlp"][["dataset", "work", "delta"]].rename(columns={"delta": "df_omlp"}),
                   on=["dataset", "work"])
            .merge(deltas["prompt×cox"][["dataset", "work", "delta"]].rename(columns={"delta": "df_pcox"}),
                   on=["dataset", "work"])
            .merge(deltas["onehot×cox"][["dataset", "work", "delta"]].rename(columns={"delta": "df_ocox"}),
                   on=["dataset", "work"]))
    four["d_enc_mlp"] = four["df_omlp"] - four["df_pmlp"]
    four["d_enc_cox"] = four["df_ocox"] - four["df_pcox"]
    four = four.sort_values("df_pmlp", ascending=False).reset_index(drop=True)
    print(f"[EM] 四格齐全配对 {len(four)} 行")
    four.to_csv(out_dir / "Main_chain_pairs.csv", index=False)

    # 两条编码轴各自的"换编码方向一致率"(预测器固定)
    stats_rows = []
    for pred, a, b, swap_tag in (
            ("mlp", "df_pmlp", "df_omlp", "onehot×mlp"),
            ("cox", "df_pcox", "df_ocox", "onehot×cox")):
        st = agreement(four, a, b)
        stats_rows.append({"chain": "field", "axis": "EM", "predictor": pred,
                           "swap": swap_tag, "n_pairs": st["n"], "agree": st["agree"],
                           "agree_rate": st["rate"], "mean_delta_delta": st["mean_diff"],
                           "wilcoxon_p": st["wilcoxon_p"]})
    # 交互:换编码效应在两种预测器下的配对比较(特异性检验)
    d = four[["d_enc_mlp", "d_enc_cox"]].dropna()
    try:
        p_int = stats.wilcoxon(d["d_enc_mlp"], d["d_enc_cox"], alternative="two-sided").pvalue
    except ValueError:
        p_int = float("nan")
    stats_rows.append({"chain": "field", "axis": "EM", "predictor": "interaction",
                       "swap": "d_enc(mlp) vs d_enc(cox)", "n_pairs": len(d),
                       "agree": "", "agree_rate": "",
                       "mean_delta_delta": float((d["d_enc_mlp"] - d["d_enc_cox"]).mean()),
                       "wilcoxon_p": float(p_int)})
    pd.DataFrame(stats_rows).to_csv(out_dir / "Main_stats.csv", index=False)
    print("[EM] Main_stats.csv:")
    print(pd.DataFrame(stats_rows).to_string(index=False))

    # 头条图:ΔF(prompt×cox) vs ΔF(onehot×cox)(对角线 = 编码完全不变)
    fig_df = four[["dataset", "work", "df_pcox", "df_ocox"]].rename(
        columns={"df_pcox": "delta_base", "df_ocox": "delta_swap"})
    fig_df["delta_delta"] = fig_df["delta_swap"] - fig_df["delta_base"]
    fig_df["agree"] = (fig_df["delta_base"].map(lambda x: 1 if x > 0 else (-1 if x < 0 else 0))
                       == fig_df["delta_swap"].map(lambda x: 1 if x > 0 else (-1 if x < 0 else 0)))
    st = agreement(fig_df, "delta_base", "delta_swap")
    chain_scatter(
        fig_df,
        title=(f"EM 交叉:{CHAIN_LABELS['field']}(cox 下换编码 onehot,"
               f"方向一致 {st['agree']}/{st['n']},对角线 = 完全不变)"),
        out_path=out_dir / "Main_field_chain.png",
        xlabel=f"{CHAIN_LABELS['field']}(prompt×clinic_cox)",
        ylabel=f"{CHAIN_LABELS['field']}(onehot×clinic_cox)")
    print(f"[EM] 头条图 -> {out_dir / 'Main_field_chain.png'}")

    with open(out_dir / "Meta_sources.csv", "w", encoding="utf-8") as f:
        f.write("cell,source,rows\n")
        f.write("prompt×mlp deleak,results/paper_lm0/*/cindex.csv,"
                f"{len(cells['prompt×mlp']['deleak'])}\n")
        f.write("prompt×mlp reach,results/greedy_lm0/two_arm.csv,"
                f"{len(cells['prompt×mlp']['reach'])}\n")
        f.write("onehot×mlp deleak,results/Test_5_invariance/E_time/*/cindex.csv,"
                f"{len(cells['onehot×mlp']['deleak'])}\n")
        f.write("onehot×mlp reach,results/Test_5_invariance/E_field/*/cindex.csv,"
                f"{len(cells['onehot×mlp']['reach'])}\n")
        f.write("prompt×cox deleak,results/paper_lm0/*/cindex.csv(cox 行),"
                f"{len(cells['prompt×cox']['deleak'])}\n")
        f.write("prompt×cox reach,results/Test_5_invariance/M_field/*/cindex.csv,"
                f"{len(cells['prompt×cox']['reach'])}\n")
        f.write("onehot×cox deleak,results/Test_5_invariance/EM_field/*/cindex.csv,"
                f"{len(cells['onehot×cox']['deleak'])}\n")
        f.write("onehot×cox reach,results/Test_5_invariance/EM_field/*/cindex.csv,"
                f"{len(cells['onehot×cox']['reach'])}\n")
    print(f"[EM] Meta_sources.csv -> {out_dir / 'Meta_sources.csv'}")


if __name__ == "__main__":
    main()
