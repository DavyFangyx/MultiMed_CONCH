#!/usr/bin/env python3
"""字段研究全套展示:07/08 目录物化(2026-12-05 用户要求,第二轮)。

07:复制管理字段 3 表+3 图+provenance,并把 28 项已出图 KM 的全部指针文件
复制到 07/KM/,重写 07 副本内 KM_索引/管理字段_主表 的指针列为本地路径
(2 项待分组保持);3 张 PNG 登记总索引;07_入口.md 改指当前目录。
08:复制分布/区间图表与参考表(第一轮已做,保持幂等)。
状态:KM 28/30+2 待分组标 partial;nested_pending 标「文件已整理(实验未执行)」。
原件不动;重跑幂等(每次从原件重建)。
"""
from __future__ import annotations

import csv
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results_display" / "字段研究_完整结果_20261205"
IDX = OUT / "结果索引.csv"
MGMT = ROOT / "results_display" / "RSTATE_20261203" \
    / "实验二_字段信息结构与预后作用" / "管理字段"
PD = ROOT / "results" / "exp3_pair_distribution_20261205"
FP = ROOT / "results" / "exp3_fixed_vs_pairs_20261205"
D07 = OUT / "07_管理字段扩展"
D07KM = D07 / "KM"
D08 = OUT / "08_固定配置与双字段比较"
PATH_MAP: dict[str, str] = {}


def cp(src: Path, dst: Path) -> str:
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    PATH_MAP[str(src)] = str(dst.relative_to(ROOT))
    return str(dst.relative_to(ROOT))


def _localize(value: str) -> str:
    parts = []
    for p in value.split(";"):
        p = p.strip()
        if not p:
            continue
        mapped = PATH_MAP.get(p)
        parts.append(mapped if mapped else p)
    return ";".join(parts)


def materialize_07() -> None:
    pairs07 = [("管理字段_主表.csv", "Main_管理字段_主表.csv"),
               ("KM_索引.csv", "Main_KM_索引.csv"),
               ("TSS_中心整理.csv", "Main_TSS_中心整理.csv"),
               ("Main_M_森林图.png", "Main_M_森林图.png"),
               ("TSS_中心规模与核查.png", "Main_TSS_中心规模与核查.png"),
               ("Appx_M_逐折热图.png", "补充材料/Appx_M_逐折热图.png"),
               ("provenance.json", "补充材料/provenance.json")]
    for src_name, dst_name in pairs07:
        cp(MGMT / src_name, D07 / dst_name)
    # KM 指针文件(28 项已出图;2 项待分组无指针)
    km = list(csv.DictReader((MGMT / "KM_索引.csv").open(encoding="utf-8-sig")))
    used_names: dict[str, int] = {}
    for r in km:
        for col in ("km_files", "pdf", "groups_csv", "group_stats_csv",
                    "km_data_csv", "at_risk_csv"):
            for p in r[col].split(";"):
                p = p.strip()
                if not p:
                    continue
                src = Path(p)
                if not src.exists():
                    print(f"MISSING KM pointer {p}")
                    continue
                base = src.name
                if base in used_names:
                    used_names[base] += 1
                    base = f"{src.stem}_{used_names[base]}{src.suffix}"
                else:
                    used_names[base] = 0
                cp(src, D07KM / base)
    # 重写 07 副本内的指针列
    km_local = list(csv.DictReader((MGMT / "KM_索引.csv").open(encoding="utf-8-sig")))
    for r in km_local:
        for col in ("km_files", "pdf", "groups_csv", "group_stats_csv",
                    "km_data_csv", "at_risk_csv"):
            r[col] = _localize(r[col])
    with (D07 / "Main_KM_索引.csv").open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(km_local[0].keys()))
        w.writeheader()
        w.writerows(km_local)
    main_local = list(csv.DictReader(
        (MGMT / "管理字段_主表.csv").open(encoding="utf-8-sig")))
    for r in main_local:
        r["km_files"] = _localize(r["km_files"])
        r["km_pdf"] = _localize(r["km_pdf"])
    with (D07 / "Main_管理字段_主表.csv").open("w", encoding="utf-8-sig",
                                          newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(main_local[0].keys()))
        w.writeheader()
        w.writerows(main_local)
    (D07 / "KM" / "README.md").write_text(
        "# KM 配套文件(本地副本)\n"
        "28 项已出图的 PNG/PDF 与 groups/group_stats/km_data/at_risk 数据;"
        "2 项 LIHC 待分组保持 pending。原件见 results/m_management_km_20261203/。\n",
        encoding="utf-8")
    (D07 / "07_入口.md").write_text(
        "# 07 管理字段扩展(本目录)\n"
        "M 单变量 70 单元(管理字段_主表.csv)、KM 28 已出图/2 待分组(KM_索引.csv "
        "与 KM/ 配套)、TSS 中心整理 11 单元(TSS_中心整理.csv)及 3 张图。\n",
        encoding="utf-8")
    (D07 / "README.md").write_text(
        "# 07 管理字段扩展\n"
        "M/KM/TSS 合并专题本地副本;原件与生成脚本见 RSTATE_20261203 管理字段目录。\n",
        encoding="utf-8")


def materialize_08() -> None:
    cp(PD / "Fixed_C_vs_pairs.png", D08 / "Fixed_C_vs_pairs.png")
    cp(PD / "FULL_pair_percentile.png", D08 / "FULL_pair_percentile.png")
    cp(PD / "fixed_arms_pair_distribution.csv",
       D08 / "fixed_arms_pair_distribution.csv")
    cp(FP / "figures" / "forest_best_pair_vs_full_readable.png",
       D08 / "forest_best_pair_vs_full_readable.png")
    cp(FP / "figures" / "forest_best_pair_vs_full.png",
       D08 / "forest_best_pair_vs_full.png")
    cp(FP / "full_vs_best_pair.csv", D08 / "full_vs_best_pair.csv")
    cp(ROOT / "results" / "exp3_compare_20261204" / "comparison_rows.csv",
       D08 / "参考_比较行.csv")
    cp(ROOT / "results" / "exp3_paper_projection_20261204_v2"
       / "projection_report.csv", D08 / "参考_论文投影报告.csv")
    (D08 / "README.md").write_text(
        "# 08 固定配置与双字段比较\n"
        "四种论文配置与 FULL 在双字段分布中的位置 + 最佳双字段 vs FULL "
        "配对区间(探索性);原件见 results/exp3_*_20261205。\n", encoding="utf-8")


def _clean_question(q: str) -> str:
    for suffix in ("(本地副本)(本地副本)", "(本地副本)", "(已有结果入口)"):
        while q.endswith(suffix):
            q = q[: -len(suffix)]
    return q


def update_index() -> None:
    rows = list(csv.DictReader(IDX.open(encoding="utf-8-sig")))
    for r in rows:
        r["问题"] = _clean_question(r["问题"])
        new_path = PATH_MAP.get(r["图表路径"])
        if new_path:
            r["图表路径"] = new_path
    # 07 本地表/图登记
    present = {r["图表路径"] for r in rows}
    adds = []
    for name, q, status in (
            ("Main_管理字段_主表.csv", "M 单变量主表(70 单元)", "complete"),
            ("Main_KM_索引.csv", "KM 索引(28 已出图/2 待分组)", "partial"),
            ("TSS_中心整理.csv", "TSS 中心整理(11 单元,70 子集)",
             "complete"),
            ("Main_M_森林图.png", "M 单字段森林图(70 单元)", "complete"),
            ("Appx_M_逐折热图.png", "M 单字段逐折热图", "complete"),
            ("TSS_中心规模与核查.png", "TSS 中心规模与核查图", "complete"),
            ("07_入口.md", "07 目录说明", "complete"),
            ("README.md", "07 目录 README", "complete"),
            ("KM/README.md", "KM 配套说明", "complete")):
        rel = str((D07 / name).relative_to(ROOT))
        if rel not in present:
            adds.append({"步骤": "07", "问题": q, "图表路径": rel,
                         "模型": "MLP", "癌种": "—", "状态": status})
    for name, q, status in (
            ("Fixed_C_vs_pairs.png", "四配置与 FULL 在双字段分布中的位置",
             "complete（文件已整理）"),
            ("FULL_pair_percentile.png", "FULL 在双字段分布中的百分位",
             "complete（文件已整理）"),
            ("fixed_arms_pair_distribution.csv",
             "四配置×双字段明细(180 行)", "complete（文件已整理）"),
            ("forest_best_pair_vs_full_readable.png",
             "最佳双字段 vs FULL 配对区间(主图)",
             "complete（文件已整理;探索性,条件于已选最佳组合）"),
            ("forest_best_pair_vs_full.png",
             "最佳双字段 vs FULL 配对区间(附:原图)", "complete（文件已整理）"),
            ("full_vs_best_pair.csv",
             "最佳双字段 vs FULL 配对区间明细(36 场景)",
             "complete（文件已整理）"),
            ("参考_比较行.csv",
             "参考:配置比较行(nested_pending 实验未执行)",
             "文件已整理(nested_pending 实验未执行)"),
            ("参考_论文投影报告.csv", "参考:论文投影报告",
             "complete（已有结果入口）"),
            ("README.md", "08 目录 README", "complete")):
        rel = str((D08 / name).relative_to(ROOT))
        if rel not in present:
            adds.append({"步骤": "08", "问题": q, "图表路径": rel,
                         "模型": "三模型", "癌种": "—", "状态": status})
    rows.extend(adds)
    for r in rows:
        path = r["图表路径"]
        if path.endswith("07_管理字段扩展/KM_索引.csv"):
            r["问题"] = "KM 索引(28 已出图/2 待分组)"
            r["状态"] = "partial（2 项待分组）"
        elif path.endswith("07_管理字段扩展/07_入口.md"):
            r["状态"] = "partial（KM 2 项待分组）"
        elif path.endswith("08_固定配置与双字段比较/参考_比较行.csv"):
            r["状态"] = "文件已整理(nested_pending 实验未执行)"
        elif path.endswith("07_管理字段扩展/管理字段_主表.csv"):
            r["问题"] = "M 单变量主表(70 单元,km 指针本地化)"
        elif path.endswith("07_管理字段扩展/TSS_中心整理.csv"):
            r["问题"] = "TSS 中心整理(11 单元,70 子集)"
    rows.sort(key=lambda r: (r["步骤"], r["图表路径"]))
    keys = list(rows[0].keys())
    with IDX.open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print(f"index: {len(rows)} rows (+{len(adds)} new)")


def main() -> None:
    materialize_07()
    materialize_08()
    update_index()
    with (OUT / "日志.md").open("a", encoding="utf-8") as fh:
        fh.write("\n# 07/08 物化第二轮 2026-12-05\n"
                 "07/KM 复制 28 项已出图 KM 全部指针文件,副本内 km 指针列改本地路径;"
                 "3 张 PNG 登记索引;KM 状态 partial(2 项待分组)。\n")


if __name__ == "__main__":
    main()
