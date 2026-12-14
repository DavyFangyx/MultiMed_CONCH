#!/usr/bin/env python3
"""字段研究全套展示：配套结果表补齐（2026-12-05 用户指令「继续」）。

生成 03 全字段明细表（每模型 511 行）、04/05 组合明细表（581/385/336）与
05 逐癌种计数汇总；并把 01/06/07 已有合格表直接登记进总索引
（results_display/字段研究_完整结果_20261205/结果索引.csv，保留既有行）。
只读结果源；不改分数、不新增科研指标、不复制大文件。
"""
from __future__ import annotations

import csv
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results_display" / "字段研究_完整结果_20261205"
COX_R3R4 = ROOT / "results" / "cox_converged_recompute_20261203" / "r3r4_summary" \
    / "cox_r3r4_summary_all.csv"
R3R4_STATS = ROOT / "results" / "r3r4_20261203" / "stats" / "field_stats.csv"
HANDOFF = ROOT / "results" / "r3r4_20261203" / "r3r4_summary_mlp_snn"
REL_TABLES = ROOT / "results_display" / "RSTATE_20261203" \
    / "实验二_字段信息结构与预后作用" / "字段关系"
MGMT_TABLES = ROOT / "results_display" / "RSTATE_20261203" \
    / "实验二_字段信息结构与预后作用" / "管理字段"
SURVEY = ROOT / "results" / "r5_relation_survey_20261203" / "bidirectional_pairs.csv"
GROUP_DIR = ROOT / "results" / "r5_group_effects_20261204"
MAXG_DIR = ROOT / "results" / "r5_maximal_groups_20261204"
DATASET_ORDER = ["TCGA-BLCA", "TCGA-GBM", "TCGA-HNSC", "TCGA-KIRC", "TCGA-LAML",
                 "TCGA-LUAD", "TCGA-LUSC", "TCGA-OV", "TCGA-PAAD", "TCGA-SKCM",
                 "TCGA-STAD", "TCGA_LIHC"]
MODELS = [("clinic_cox", "Cox"), ("mlp_clinic_flatten", "MLP"),
          ("snn_clinic_flatten", "SNN")]


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def fnum(value: str):
    try:
        return float(value)
    except (ValueError, TypeError):
        return None


def write_table(path: Path, fieldnames: list[str], rows: list[dict[str, str]]):
    with path.open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {path.relative_to(ROOT)} ({len(rows)} rows)")


def _ci_json(raw: str) -> tuple[str, str]:
    try:
        lo, hi = json.loads(raw)
        return f"{lo}", f"{hi}"
    except Exception:
        return "", ""


def step03_tables() -> None:
    stats = {(r["dataset"], r["field"]): r for r in read_csv(R3R4_STATS)}
    d = OUT / "03_R3R4单字段分析"
    for model, label in MODELS:
        rows = []
        if model == "clinic_cox":
            src = [r for r in read_csv(COX_R3R4) if r["model"] == "clinic_cox"]
            for r in src:
                s = stats.get((r["dataset"], r["field"]), {})
                lo, hi = _ci_json(r["c_full_ci"])
                r_lo, r_hi = _ci_json(r["c_r_only_ci"])
                reason = ""
                if fnum(r["c_full"]) is None:
                    reason = f"c_full 未估（v_status={r['v_status']}）"
                elif fnum(r["c_r_only"]) is None:
                    reason = f"R-only 未估（r_only_status={r['r_only_status']}）"
                rows.append({
                    "dataset": r["dataset"], "field": r["field"],
                    "category": r["category"], "coverage": r["coverage"],
                    "v_observed": r["v_observed"],
                    "v_mode_ratio_p": s.get("v_mode_ratio", ""),
                    "v_unique_count_K": s.get("v_unique_count", ""),
                    "minority_support": r["minority_support"],
                    "minority_events": r["minority_events"],
                    "v_constant": r["v_constant"],
                    "c_full": r["c_full"], "c_full_ci_low": lo,
                    "c_full_ci_high": hi,
                    "c_r_only": r["c_r_only"], "c_r_only_ci_low": r_lo,
                    "c_r_only_ci_high": r_hi,
                    "c_status": r["c_status"],
                    "r_only_status": r["r_only_status"],
                    "v_status": r["v_status"],
                    "not_estimable_reason": reason,
                })
        else:
            src = read_csv(HANDOFF / f"handoff_all_{model}.csv")
            for r in src:
                s = stats.get((r["dataset"], r["field"]), {})
                reason = ""
                if fnum(r["c_full"]) is None:
                    reason = f"c_full 未估（status={r['status']}）"
                elif fnum(r["c_r_only"]) is None:
                    reason = "R-only 未估"
                rows.append({
                    "dataset": r["dataset"], "field": r["field"],
                    "category": r["category"], "coverage": r["coverage"],
                    "v_observed": r["v_observed"],
                    "v_mode_ratio_p": s.get("v_mode_ratio", ""),
                    "v_unique_count_K": s.get("v_unique_count", ""),
                    "minority_support": r["minority_support"],
                    "minority_events": r["minority_events"],
                    "v_constant": r["v_constant"],
                    "c_full": r["c_full"],
                    "c_full_ci_low": r["c_full_ci_low"],
                    "c_full_ci_high": r["c_full_ci_high"],
                    "c_r_only": r["c_r_only"],
                    "c_r_only_ci_low": r["c_r_only_ci_low"],
                    "c_r_only_ci_high": r["c_r_only_ci_high"],
                    "c_status": r["status"],
                    "r_only_status": "",
                    "v_status": "",
                    "not_estimable_reason": reason,
                })
        rows.sort(key=lambda r: (DATASET_ORDER.index(r["dataset"]), r["field"]))
        write_table(d / f"03_{model}_全字段明细表.csv",
                    ["dataset", "field", "category", "coverage", "v_observed",
                     "v_mode_ratio_p", "v_unique_count_K", "minority_support",
                     "minority_events", "v_constant", "c_full",
                     "c_full_ci_low", "c_full_ci_high", "c_r_only",
                     "c_r_only_ci_low", "c_r_only_ci_high", "c_status",
                     "r_only_status", "v_status", "not_estimable_reason"],
                    rows)


def step04_05_tables() -> None:
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "fd", ROOT / "results_display" / "scripts" / "字段研究_完整结果_20261205.py")
    fd = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fd)
    d4 = OUT / "04_字段组合"
    d5 = OUT / "05_结构与正负组合收益"
    survey = read_csv(SURVEY)
    for model, label in MODELS:
        rows = fd._pair_rows(model)
        out = []
        for r in rows:
            out.append({
                "dataset": r["dataset"], "field_a": r["field_a"],
                "field_b": r["field_b"],
                "category_a": r.get("category_a", ""),
                "category_b": r.get("category_b", ""),
                "C_A": r.get("single_a_mean_c", r.get("C_A", "")),
                "C_B": r.get("single_b_mean_c", r.get("C_B", "")),
                "C_AB": r.get("mean_c", r.get("C_AB", "")),
                "Delta_pair": fd._pair_delta(r, model) is not None
                and f"{fd._pair_delta(r, model):.6f}" or "",
                "C_AB_ci_low": r.get("ci_low", ""),
                "C_AB_ci_high": r.get("ci_high", ""),
                "Delta_ci_low": r.get("Delta_max_ci_low", ""),
                "Delta_ci_high": r.get("Delta_max_ci_high", ""),
                "vv_s_ab": r.get("s_ab", ""), "vv_s_ba": r.get("s_ba", ""),
                "vv_support_n": r.get("support_n",
                                      r.get("n_patients", "")),
                "vv_support_sufficient": r.get("support_sufficient", ""),
                "status": r.get("status", ""),
            })
        out.sort(key=lambda r: (DATASET_ORDER.index(r["dataset"]),
                                r["field_a"], r["field_b"]))
        cols = ["dataset", "field_a", "field_b", "category_a", "category_b",
                "C_A", "C_B", "C_AB", "Delta_pair", "C_AB_ci_low",
                "C_AB_ci_high", "Delta_ci_low", "Delta_ci_high", "vv_s_ab",
                "vv_s_ba", "vv_support_n", "vv_support_sufficient", "status"]
        write_table(d4 / f"04_{model}_全部组合明细表.csv", cols, out)
        # 05 逐癌种计数汇总
        summary = []
        for dataset in DATASET_ORDER:
            sub = [r for r in out if r["dataset"] == dataset]
            if not sub:
                continue
            n_pos = sum(1 for r in sub
                        if r["Delta_pair"] and float(r["Delta_pair"]) > 0)
            n_neg = sum(1 for r in sub
                        if r["Delta_pair"] and float(r["Delta_pair"]) < 0)
            n_zero = len(sub) - n_pos - n_neg
            vv_map = {(r["field_a"], r["field_b"]): r for r in survey
                      if r["dataset"] == dataset and r["pair_type"] == "VV"}
            rr_map = {(r["field_a"], r["field_b"]): r for r in survey
                      if r["dataset"] == dataset and r["pair_type"] == "RR"}
            vv_loc = rr_loc = 0
            vv_undef = rr_undef = 0
            for r in sub:
                for mp, loc, undef in ((vv_map, "vv", None), (rr_map, "rr", None)):
                    pass
                key = (r["field_a"], r["field_b"])
                sv = vv_map.get(key) or vv_map.get((key[1], key[0]))
                if sv is None:
                    vv_undef += 1
                elif fnum(sv["s_ab"]) is None or fnum(sv["s_ba"]) is None:
                    vv_undef += 1
                else:
                    vv_loc += 1
                sv = rr_map.get(key) or rr_map.get((key[1], key[0]))
                if sv is None:
                    rr_undef += 1
                elif fnum(sv["s_ab"]) is None or fnum(sv["s_ba"]) is None:
                    rr_undef += 1
                else:
                    rr_loc += 1
            summary.append({
                "dataset": dataset, "n_pairs": len(sub), "n_pos": n_pos,
                "n_neg": n_neg, "n_zero": n_zero,
                "vv_located": vv_loc, "vv_undefined": vv_undef,
                "rr_located": rr_loc, "rr_undefined": rr_undef,
                "undefined_note": "该通道 s 未定义（支持/状态见字段关系表）",
            })
        write_table(d5 / f"05_{model}_逐癌种计数汇总.csv",
                    ["dataset", "n_pairs", "n_pos", "n_neg", "n_zero",
                     "vv_located", "vv_undefined", "rr_located",
                     "rr_undefined", "undefined_note"], summary)


def register_index() -> None:
    idx_path = OUT / "结果索引.csv"
    existing = read_csv(idx_path)
    new_rows = []
    # 01 关系完整表(已有结果入口)
    for name in ("nodes", "edges", "equal", "equivalence_classes",
                 "derivation", "co_missing", "center"):
        p = REL_TABLES / f"{name}.csv"
        new_rows.append(["01", f"字段关系完整表 {name}(已有结果入口)",
                         str(p.relative_to(ROOT)), "—", "—",
                         "complete（已有结果入口）"])
    new_rows.append(["01", "survey 概览计数(已有结果入口)",
                     "results/r5_relation_survey_20261203/survey_counts.json",
                     "—", "—", "complete（已有结果入口）"])
    # 03 明细表
    for model, label in MODELS:
        new_rows.append(["03", f"R3/R4 全字段明细表({label},511 单元)",
                         f"results_display/字段研究_完整结果_20261205/03_R3R4单字段分析/03_{model}_全字段明细表.csv",
                         label, "全部癌种", "complete"])
    # 04/05 明细与汇总
    for model, label in MODELS:
        new_rows.append(["04", f"全部组合明细表({label})",
                         f"results_display/字段研究_完整结果_20261205/04_字段组合/04_{model}_全部组合明细表.csv",
                         label, "全部癌种", "complete"])
        new_rows.append(["05", f"逐癌种正负零与定位计数({label})",
                         f"results_display/字段研究_完整结果_20261205/05_结构与正负组合收益/05_{model}_逐癌种计数汇总.csv",
                         label, "全部癌种", "complete"])
    # 06 成员/组关系表(已有结果入口)
    for name, q in (("member_effects.csv", "组成员效应"),
                    ("group_pairwise_relations.csv", "组内两两关系"),
                    ("fold_cindex.csv", "组逐折 C")):
        new_rows.append(["06", f"{q}(已有结果入口)",
                         f"results/r5_group_effects_20261204/{name}",
                         "—", "—", "complete（已有结果入口）"])
    for name, q in (("vv_maximal_groups.csv", "VV 极大组"),
                    ("rr_maximal_groups.csv", "RR 极大组")):
        new_rows.append(["06", f"{q}(已有结果入口)",
                         f"results/r5_maximal_groups_20261204/{name}",
                         "—", "—", "complete（已有结果入口）"])
    # 07 管理字段表(已有结果入口)
    for name, q in (("管理字段_主表.csv", "M 单变量主表 70 单元"),
                    ("KM_索引.csv", "KM 索引 30 项"),
                    ("TSS_中心整理.csv", "TSS 中心整理 11 单元")):
        new_rows.append(["07", f"{q}(已有结果入口)",
                         str((MGMT_TABLES / name).relative_to(ROOT)),
                         "MLP", "—", "complete（已有结果入口）"])
    keys = list(existing[0].keys())
    existing_valid = [r for r in existing
                      if (ROOT / r["图表路径"]).exists()]
    merged_raw = existing_valid + [dict(zip(keys, row)) for row in new_rows]
    dedup: dict[str, dict[str, str]] = {}
    for r in merged_raw:
        dedup.setdefault(r["图表路径"], r)
    merged = list(dedup.values())
    merged.sort(key=lambda r: (r["步骤"], r["图表路径"]))
    with idx_path.open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(existing[0].keys()))
        w.writeheader()
        w.writerows(merged)
    print(f"index updated: {len(existing)} + {len(new_rows)} = {len(merged)} rows")
    log_lines = [
        "# 配套表补齐 2026-12-05",
        f"03 明细表:每模型 511 行(p/K 同源 r3r4 stats)",
        f"04/05 明细表:Cox 581 / MLP 385 / SNN 336 行;05 逐癌种计数汇总每模型 12 行",
        f"索引新增 {len(new_rows)} 行(01 关系表 8、03 明细 3、04 明细 3、"
        f"05 汇总 3、06 成员/组表 5、07 管理表 3)",
    ]
    with (OUT / "日志.md").open("a", encoding="utf-8") as fh:
        fh.write("\n".join(log_lines) + "\n")


def main() -> None:
    step03_tables()
    step04_05_tables()
    register_index()


if __name__ == "__main__":
    main()
