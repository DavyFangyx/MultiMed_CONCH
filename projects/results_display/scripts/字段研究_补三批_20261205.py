#!/usr/bin/env python3
"""字段研究全套展示：补入三批更新结果索引（2026-12-05 用户授权）。

1) 正负增益组的结构分布(positive_negative_structure_20261204)→ 05 步骤,
   直接登记原文件入口(原图红=正/蓝=负,索引注明,不重画);
2) 四种论文配置与 FULL 在双字段分布中的位置(exp3_pair_distribution_20261205)
   → 新建 08_固定配置与双字段比较;
3) 最佳双字段与 FULL 配对区间(exp3_fixed_vs_pairs_20261205)→ 同 08,
   与分布位置比较分开标注。
只更新 结果索引.csv;不重画、不重算、不迁移历史。
"""
from __future__ import annotations

import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results_display" / "字段研究_完整结果_20261205"
IDX = OUT / "结果索引.csv"
PN = ROOT / "results" / "positive_negative_structure_20261204"
PD = ROOT / "results" / "exp3_pair_distribution_20261205"
FP = ROOT / "results" / "exp3_fixed_vs_pairs_20261205"
CMP = ROOT / "results" / "exp3_compare_20261204" / "comparison_rows.csv"
PROJ = ROOT / "results" / "exp3_paper_projection_20261204_v2" / "projection_report.csv"

NEW: list[list[str]] = []


def add(step: str, question: str, path: Path, model: str, cancer: str,
        status: str) -> None:
    rel = str(path.relative_to(ROOT))
    if not path.exists():
        print(f"MISSING {rel}")
        return
    NEW.append([step, question, rel, model, cancer, status])


def main() -> None:
    (OUT / "08_固定配置与双字段比较").mkdir(parents=True, exist_ok=True)
    # 批1:正负组结构分布 → 05
    note = "（原图图例红=正/蓝=负,与主线蓝正红负口径相反,以原图图例为准）"
    for name, q in (("VV_ECDF_positive_negative.png", "VV 正负组 ECDF"),
                    ("RR_ECDF_positive_negative.png", "RR 正负组 ECDF"),
                    ("AUC_by_cancer_VV_RR.png", "逐癌种 AUC(VV/RR)"),
                    ("VV_joint_normalized_grid.png", "VV 联合归一化网格"),
                    ("RR_joint_normalized_grid.png", "RR 联合归一化网格")):
        add("05", f"正负组结构分布:{q}{note}", PN / name, "Cox", "—",
            "complete（已有结果入口）")
    for name, q in (("overall_metrics.csv", "总体指标"),
                    ("per_cancer_metrics.csv", "逐癌种指标"),
                    ("equal_cancer_auc.csv", "等癌种 AUC"),
                    ("joint_mmd2.csv", "联合 MMD²"),
                    ("coverage_counts.csv", "覆盖计数")):
        add("05", f"正负组结构分布:{q}", PN / name, "Cox", "—",
            "complete（已有结果入口）")
    add("05", "正负组结构分布:报告", PN / "report.md", "Cox", "—",
        "complete（已有结果入口）")
    # 批2:四种配置与 FULL 位置 → 08
    add("08", "四论文配置与 FULL 在双字段分布中的位置:Fixed 配置 vs 双字段",
        PD / "Fixed_C_vs_pairs.png", "三模型", "12 癌种",
        "complete（文件已整理）")
    add("08", "四论文配置与 FULL 在双字段分布中的位置:FULL 百分位",
        PD / "FULL_pair_percentile.png", "三模型", "12 癌种",
        "complete（文件已整理）")
    add("08", "四论文配置与双字段分布明细(180 行=12癌种×3模型×5配置,165 可比/15 无组合)",
        PD / "fixed_arms_pair_distribution.csv", "三模型", "12 癌种",
        "complete（文件已整理）")
    add("08", "参考:配置比较行(含 nested_pending,实验未执行)",
        CMP, "三模型", "12 癌种",
        "文件已整理(nested_pending 实验未执行)")
    add("08", "参考:论文投影报告", PROJ, "三模型", "—",
        "complete（已有结果入口）")
    # 批3:最佳双字段 vs FULL 配对区间 → 08
    add("08", "最佳双字段与 FULL 配对区间(主图,清晰版)",
        FP / "figures" / "forest_best_pair_vs_full_readable.png",
        "三模型", "36 场景",
        "complete（文件已整理;探索性比较,区间条件于已选最佳组合）")
    add("08", "最佳双字段与 FULL 配对区间(附:原图)",
        FP / "figures" / "forest_best_pair_vs_full.png",
        "三模型", "36 场景",
        "complete（文件已整理）")
    add("08", "最佳双字段 vs FULL 配对区间明细(36 场景:33 complete/3 not_applicable)",
        FP / "full_vs_best_pair.csv", "三模型", "36 场景",
        "complete（文件已整理）")
    # 合并索引(按路径去重,保留既有)
    existing = list(csv.DictReader(IDX.open(encoding="utf-8-sig")))
    keys = list(existing[0].keys())
    merged: dict[str, dict[str, str]] = {
        r["图表路径"]: r for r in existing}
    for row in NEW:
        merged.setdefault(row[2], dict(zip(keys, row)))
    out = sorted(merged.values(), key=lambda r: (r["步骤"], r["图表路径"]))
    with IDX.open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(out)
    print(f"index updated: {len(existing)} -> {len(out)} rows "
          f"(+{len(out) - len(existing)} new)")
    with (OUT / "日志.md").open("a", encoding="utf-8") as fh:
        fh.write("\n# 补三批更新结果 2026-12-05\n"
                 "批1 正负组结构分布(05,11 项,Cox 581=448正/116负/17零;"
                 "VV可估515=正397/负110/零8;支持充分167=正122/负37/零8)\n"
                 "批2 四配置×双字段(08,180行,165可比/15无组合;"
                 "FULL低于双字段中位数 Cox8/MLP5/SNN7,最佳双字段高于FULL Cox11/MLP9/SNN10)\n"
                 "批3 最佳双字段vs FULL配对区间(08,36场景=33complete/3not_applicable;"
                 "8组CI下界>.005=Cox2/MLP1/SNN5,25不确定,0组上界<-.005)\n")


if __name__ == "__main__":
    main()
