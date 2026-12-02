#!/usr/bin/env python3
"""Test_5 不变性矩阵收口:3 链 × 3 轴,每格 = 方向一致率 + top-k 重合 + Wilcoxon p。

命题(spec §8bis / T28):两条链(时间轴链 / 字段轴链)+ 第三臂对(贪婪字段时间效应,
2026-10-15 拍板补)的结论在换 E/M/Q 轴后依然成立。矩阵行 = 链,列 = 轴,
每格三个统计量:方向一致率 n/N、top-10 重合、paired Wilcoxon p(均逐对配对)。

各轴换轴值:
  E = onehot×mlp;M = 时间链 snn/cox(多模态缺臂跳过)、字段链 cox;Q = IBS / AUC24 / AUC60
  (方向对齐后与 c-index 链 Δ 比)。基线一律 = prompt × mlp_clinic_flatten。

数据源与链 Δ 构建:复用 Test_5_chains.py(与 E/M/Q 分轴脚本同一实现,不读它们的产物)。
缺臂(pending)的格记 pending,不中断。

输出:results_display/Exp03_context_dependence/
  Main_invariance_matrix.csv(头条表)/ Main_invariance_matrix.png(头条图)
  Main_topk_overlap.csv(头条表:全部子检查 × k 汇总)/ README.md

幂等:同输入重跑 diff=0(固定行列序,无随机)。
用法:python3 results_display/scripts/Test_5_matrix.py
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from Test_5_chains import (
    CHAIN_LABELS,
    INV,
    MODALITY_LABELS,
    METRIC_DIR,
    PAPER_LM0,
    PAPER_RAW,
    ROOT,
    TWO_ARM,
    arm_rows,
    build_chain,
    chain_stats,
    paper_tables,
    sub_tables,
    topk_overlap,
    write_pairs_csv,
    write_stats_csv,
)

from manual_pipeline.arm_names import parse_arm_scheme

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT_DIR = ROOT / "results_display" / 'Exp03_context_dependence'
Q_CSV = OUT_DIR / "q_metrics.csv"

E_SWAP = {"encoding": "onehot", "sub_time": "E_time", "sub_field": "E_field"}
M_TIME_SWAPS = ("snn_clinic_flatten", "clinic_cox", "survgc_f", "survpc_f", "survpgc_f")
M_FIELD_SWAPS = ("clinic_cox",)
Q_METRICS = ("ibs", "auc24", "auc60")

from common.patient_set import STUDY_BY_DISPLAY  # noqa: E402
DISPLAY_BY_STUDY = {v: k for k, v in STUDY_BY_DISPLAY.items()}


def reach_from_two_arm() -> pd.DataFrame:
    df = pd.read_csv(TWO_ARM)
    out = df[["dataset"]].drop_duplicates().copy()
    out["val_c_index_mean"] = out["dataset"].map(dict(zip(df["dataset"], df["C_c"])))
    out["arm"], out["t"], out["work"] = "greedy", "lm0", ""
    return out


def base_arms() -> dict:
    report = arm_rows(paper_tables(PAPER_RAW), encoding="prompt", modality="mlp_clinic_flatten")
    deleak = arm_rows(paper_tables(PAPER_LM0), encoding="prompt", modality="mlp_clinic_flatten")
    reach = reach_from_two_arm()
    reach_raw = arm_rows(paper_tables(PAPER_RAW), encoding="prompt", modality="mlp_clinic_flatten")
    reach_raw = reach_raw[reach_raw["arm"] == "greedy"]
    return {"report": report, "deleak": deleak, "reach": reach, "reach_raw": reach_raw}


def sub_swap(subs: tuple[str, ...], *, encoding: str | None = None, modality: str | None = None) -> dict:
    csvs = [csv for sub in subs for csv in sub_tables(sub)]
    rows = arm_rows(csvs, encoding=encoding, modality=modality)
    if modality == "clinic_cox":
        extra = pd.concat([
            arm_rows(paper_tables(PAPER_RAW), encoding="prompt", modality="clinic_cox"),
            arm_rows(paper_tables(PAPER_LM0), encoding="prompt", modality="clinic_cox"),
        ], ignore_index=True)
        rows = pd.concat([rows, extra], ignore_index=True).drop_duplicates(
            subset=["dataset", "scheme"], keep="first")
    return {"report": rows[rows["t"] == "raw"], "deleak": rows[rows["t"] == "lm0"],
            "reach": rows[(rows["arm"] == "greedy") & (rows["t"] == "lm0")],
            "reach_raw": rows[(rows["arm"] == "greedy") & (rows["t"] == "raw")]}


def build_q_pairs(kind: str) -> dict[str, pd.DataFrame]:
    """Q 轴:q_metrics.csv 每指标 vs c-index 链 Δ(基线 prompt×mlp 臂)。"""
    if not Q_CSV.is_file():
        return {}
    df = pd.read_csv(Q_CSV)
    df = df[df["source"] == "metrics_input_dump"]
    if "encoding" not in df.columns:
        df["encoding"] = "prompt"
    df = df[(df["encoding"] == "prompt") & (df["modality"] == "mlp_clinic_flatten")]
    df["scheme"] = df["scheme"].str.replace("__landmark_0", "", regex=False)
    df["dataset"] = df["study"].map(lambda s: DISPLAY_BY_STUDY.get(s, str(s).upper().replace("_", "-")))

    def arm_metric(arm: str, metric: str) -> dict:
        col = "cindex_recomputed" if metric == "cindex" else metric
        want_kind = "greedy" if arm in ("reach", "reach_raw") else "work"
        want_t = "raw" if arm in ("report", "reach_raw") else "lm0"
        out: dict = {}
        for (ds, scheme), grp in df.dropna(subset=[col]).groupby(["dataset", "scheme"]):
            parsed = parse_arm_scheme(scheme)
            if parsed is None or parsed["kind"] != want_kind or parsed["t"] != want_t:
                continue
            key = (ds, parsed["work"]) if parsed["kind"] == "work" else ds
            out[key] = float(grp[col].mean())
        return out

    def q_chain(arm_metric_dict: dict, metric: str) -> pd.DataFrame:
        d = METRIC_DIR[metric]
        rows = []
        if kind == "time":
            for key, rep in arm_metric_dict["report"].items():
                if key in arm_metric_dict["deleak"]:
                    rows.append({"dataset": key[0], "work": key[1],
                                 "delta": d * (rep - arm_metric_dict["deleak"][key])})
        elif kind == "field":
            for key, delk in arm_metric_dict["deleak"].items():
                if key[0] in arm_metric_dict["reach"]:
                    rows.append({"dataset": key[0], "work": key[1],
                                 "delta": d * (arm_metric_dict["reach"][key[0]] - delk)})
        elif kind == "reach":
            for ds, rr in arm_metric_dict["reach_raw"].items():
                if ds in arm_metric_dict["reach"]:
                    rows.append({"dataset": ds, "delta": d * (rr - arm_metric_dict["reach"][ds])})
        cols = ["dataset", "work"] if kind != "reach" else ["dataset"]
        return pd.DataFrame(rows, columns=cols + ["delta"])

    arms_c = {arm: arm_metric(arm, "cindex") for arm in ("report", "deleak", "reach", "reach_raw")}
    base = q_chain(arms_c, "cindex").rename(columns={"delta": "delta_base"})
    pairs = {}
    for metric in Q_METRICS:
        arms_m = {arm: arm_metric(arm, metric) for arm in ("report", "deleak", "reach", "reach_raw")}
        sw = q_chain(arms_m, metric)
        if base.empty or sw.empty:
            pairs[metric] = pd.DataFrame()
            continue
        merged = base.merge(sw, on=["dataset"] + (["work"] if kind != "reach" else []))
        merged["delta_swap"] = merged["delta"]
        merged["delta_delta"] = merged["delta_swap"] - merged["delta_base"]
        import numpy as np
        merged["agree"] = np.sign(merged["delta_base"]) == np.sign(merged["delta_swap"])
        merged["chain"] = kind
        pairs[metric] = merged
    return pairs


def cell_rows(base: dict) -> list[dict]:
    """矩阵全部格:一行一格(链 × 轴 × 换轴值 × 统计量)。"""
    rows: list[dict] = []
    # E 轴:deleak 行落 E_time、reach 行落 E_field → 两表并池后统一切臂
    e_swap = sub_swap(("E_time", "E_field"), encoding="onehot", modality="mlp_clinic_flatten")
    for kind in ("time", "field", "reach"):
        swap = e_swap
        df = build_chain(kind, base, swap)
        if df.empty:
            rows.append({"chain": kind, "axis": "E", "swap": "onehot×mlp", "n_pairs": 0,
                         "status": "pending"})
            continue
        st = chain_stats(df)
        rows.append({"chain": kind, "axis": "E", "swap": "onehot×mlp", **st, "status": "ok"})
    # M 轴
    for kind, swaps, sub in (("time", M_TIME_SWAPS, "M_time"), ("field", M_FIELD_SWAPS, "M_field"),
                             ("reach", M_FIELD_SWAPS, "M_field")):
        for modality in swaps:
            df = build_chain(kind, base, sub_swap((sub,), modality=modality))
            if df.empty:
                rows.append({"chain": kind, "axis": "M", "swap": modality, "n_pairs": 0,
                             "status": "pending"})
                continue
            st = chain_stats(df)
            rows.append({"chain": kind, "axis": "M", "swap": modality, **st, "status": "ok"})
    # Q 轴
    for kind in ("time", "field", "reach"):
        for metric, df in build_q_pairs(kind).items():
            if df.empty:
                rows.append({"chain": kind, "axis": "Q", "swap": metric, "n_pairs": 0,
                             "status": "pending"})
                continue
            st = chain_stats(df)
            rows.append({"chain": kind, "axis": "Q", "swap": metric, **st, "status": "ok"})
    return rows


def matrix_figure(rows: list[dict], out_dir: Path) -> Path:
    """3 链 × 3 轴格:格内 = 方向一致率 / top-10 重合 / Wilcoxon p(pending 置灰)。"""
    chains = ("time", "field", "reach")
    axes = ("E", "M", "Q")
    SURFACE = "#fcfcfb"
    fig, ax = plt.subplots(figsize=(9.6, 6.0))
    ax.set_facecolor(SURFACE)
    fig.patch.set_facecolor(SURFACE)
    ax.axis("off")
    cell_w, cell_h = 0.25, 0.22
    x0, y0 = 0.12, 0.18
    for ci, chain in enumerate(chains):
        for ai, axis in enumerate(axes):
            x = x0 + ai * cell_w * 1.05
            y = y0 + (2 - ci) * cell_h * 1.08
            sub = [r for r in rows if r["chain"] == chain and r["axis"] == axis
                   and r["status"] == "ok"]
            best = None
            for r in sub:  # M/Q 多换轴值:取方向一致率最高者作为矩阵格(明细在 CSV)
                if best is None or r["agree_rate"] > best["agree_rate"]:
                    best = r
            if best is None:
                txt = f"pending\n(n_pairs=0)"
                color = "#c3c2b7"
            else:
                agree = best["agree"]
                n = best["n_pairs"]
                top10 = best.get("top10")
                top10_txt = f"{top10:.2f}" if top10 == top10 else "—"
                p = best.get("wilcoxon_p")
                p_txt = f"{p:.2g}" if p == p else "—"
                swap = best["swap"]
                txt = f"方向一致 {agree}/{n} ({best['agree_rate']*100:.0f}%)\n" \
                      f"top-10 重合 {top10_txt}  |  p {p_txt}\n[{swap}]"
                color = "#0b0b0b"
            ax.add_patch(plt.Rectangle((x - cell_w / 2, y - cell_h / 2), cell_w, cell_h,
                                       fc=SURFACE, ec="#e1e0d9", lw=1.0))
            ax.text(x, y, txt, ha="center", va="center", fontsize=8.2, color=color)
    for ai, axis in enumerate(axes):
        ax.text(x0 + ai * cell_w * 1.05, y0 + 2 * cell_h * 1.08 + 0.05, axis, ha="center",
                va="bottom", fontsize=12, color="#0b0b0b", weight="bold")
    for ci, chain in enumerate(chains):
        ax.text(x0 - cell_w / 2 - 0.02, y0 + (2 - ci) * cell_h * 1.08,
                f"{CHAIN_LABELS[chain]}", ha="right", va="center", fontsize=8.8, color="#898781")
    ax.set_title("Test_5 不变性矩阵(行 = 链,列 = 轴;格 = 基线 prompt×mlp 链 Δ vs 换轴链 Δ)",
                 color="#0b0b0b", fontsize=12)
    path = out_dir / "Main_invariance_matrix.png"
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description="Test_5 不变性矩阵收口")
    parser.add_argument("--out", default=str(OUT_DIR))
    args = parser.parse_args()
    out_dir = Path(args.out)
    if not out_dir.is_absolute():
        out_dir = ROOT / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    base = base_arms()
    rows = cell_rows(base)
    written = []
    written.append(write_stats_csv(rows, out_dir / "Main_invariance_matrix.csv"))

    topk_rows = []
    e_time = sub_swap("E_time", encoding="onehot", modality="mlp_clinic_flatten")
    e_field = sub_swap("E_field", encoding="onehot", modality="mlp_clinic_flatten")
    for kind, swap, axis in (("time", e_time, "E"), ("field", e_field, "E"), ("reach", e_field, "E")):
        df = build_chain(kind, base, swap)
        for k, rate in topk_overlap(df).items():
            topk_rows.append({"chain": kind, "axis": axis, "swap": "onehot×mlp", "k": k,
                              "overlap": rate, "n_pairs": len(df)})
    for kind, swaps, sub in (("time", M_TIME_SWAPS, "M_time"), ("field", M_FIELD_SWAPS, "M_field"),
                             ("reach", M_FIELD_SWAPS, "M_field")):
        for modality in swaps:
            df = build_chain(kind, base, sub_swap((sub,), modality=modality))
            for k, rate in topk_overlap(df).items():
                topk_rows.append({"chain": kind, "axis": "M", "swap": modality, "k": k,
                                  "overlap": rate, "n_pairs": len(df)})
    for kind in ("time", "field", "reach"):
        for metric, df in build_q_pairs(kind).items():
            for k, rate in topk_overlap(df).items():
                topk_rows.append({"chain": kind, "axis": "Q", "swap": metric, "k": k,
                                  "overlap": rate, "n_pairs": len(df)})
    written.append(write_stats_csv(topk_rows, out_dir / "Main_topk_overlap.csv"))
    written.append(matrix_figure(rows, out_dir))

    readme = """# Test_5 不变性(链 Δ 配对收口目录)

**命题**:两条链(时间轴链 / 字段轴链)+ 第三臂对(贪婪字段时间效应)的结论在换
E(编码)/ M(分析器)/ Q(指标)轴后依然成立。检验对象 = **链 Δ 配对**——基线轴
(prompt × mlp_clinic_flatten)的链 Δ vs 换轴后的链 Δ,逐 (dataset, work) 一点,
对角线 = 完全不变。链 Δ 定义与统计量口径见 `results_display/scripts/Test_5_chains.py`。

**子目录**:E/ = 编码不变性(onehot)、M/ = 模型不变性(snn/cox/多模态)、
Q/ = 指标不变性(IBS/AUC@24/AUC@60,离线重算零新训练)。

**文件角色**:`Main_` = 头条(回答命题)、`Appx_` = 附录、`Meta_` = 元数据与审计。

| 文件 | 角色 | 含义 |
|---|---|---|
| `Main_invariance_matrix.csv` | 头条表 | 全格明细:每 (链 × 轴 × 换轴值) 一行,方向一致率 / mean ΔΔ / Wilcoxon p / top-k 重合 |
| `Main_invariance_matrix.png` | 头条图 | 3 链 × 3 轴矩阵收口(spec T28);M/Q 列取方向一致率最优的换轴值,明细看 CSV |
| `Main_topk_overlap.csv` | 头条表 | 全部子检查 × k∈{5,10,20} 的 top-k 重合(链 Δ 降序排名的集合交叠数/k) |
| `q_metrics.csv` | 原始数据 | Q 轴离线重算产物(Test_5_q_recompute.py,encoding 列区分 prompt/onehot) |
| `E/ M/ Q/` | 分轴目录 | 各轴头条图/表 + 附录(水平对照)+ Meta(数据源审计),逐文件含义见各目录 README |

**解读口径**:时间轴链的 |ΔT| 多为噪声级(基线 85% 配对 |Δ| < 0.005,与 Test_2b
"无系统性高估"一致),此时方向一致率受符号噪声支配,时间链的主统计 = mean ΔT 与
paired Wilcoxon p(无移位 = 结论不变);字段轴链 / 第三臂对的 Δ 有物质量级,方向一致率
+ top-k 重合是主统计。

**缺臂哲学**:换轴臂未训练完的格记 `pending`,脚本跳过不中断;训练完成后重跑
汇总 + 各轴脚本即可补全(幂等,重跑 diff=0)。
"""
    (out_dir / "README.md").write_text(readme, encoding="utf-8")
    written.append(out_dir / "README.md")
    print(f"[T5-matrix] 产物 {len(written)} 件 -> {out_dir}")


if __name__ == "__main__":
    main()
