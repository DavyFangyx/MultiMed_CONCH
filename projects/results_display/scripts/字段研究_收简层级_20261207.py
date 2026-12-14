#!/usr/bin/env python3
"""字段研究展示:收简阅读层级(2026-12-07 用户裁定)。

主图主表同目录直接可见;仅 补充材料 与 逐癌种/逐数据集 两个附加层。
只移动展示文件与更新索引,不改图表内容、不重画、不训练。
"""
from __future__ import annotations

import csv
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results_display" / "字段研究_完整结果_20261205"
IDX = OUT / "结果索引.csv"
DATASET_ORDER = ["TCGA-BLCA", "TCGA-GBM", "TCGA-HNSC", "TCGA-KIRC", "TCGA-LAML",
                 "TCGA-LUAD", "TCGA-LUSC", "TCGA-OV", "TCGA-PAAD", "TCGA-SKCM",
                 "TCGA-STAD", "TCGA_LIHC"]
MODELS = ["clinic_cox", "mlp_clinic_flatten", "snn_clinic_flatten"]
MOVES: list[tuple[Path, Path]] = []


def mv(src: Path, dst: Path) -> None:
    if src.exists() and not dst.exists():
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(src), str(dst))
        MOVES.append((src, dst))
        print(f"moved {src.name} -> {dst.relative_to(OUT)}")
    elif dst.exists() and src.exists():
        print(f"skip(已存在) {dst.name}")


def main() -> None:
    # 01:总览文件提到 01 根,逐癌种保留
    d = OUT / "01_字段双向结构"
    for f in sorted((d / "总览").glob("*")):
        mv(f, d / f.name)
    # 02:DP 总图、单字段C总表、M 对照两张 → 模型根;逐癌种保留
    d = OUT / "02_单字段C"
    for model in MODELS:
        md = d / model
        for f in sorted((md / "总览").glob("*")):
            mv(f, md / f.name)
        for f in sorted((md / "表格").glob("*")):
            mv(f, md / f.name)
        for f in sorted((md / "附图").glob("*")):
            mv(f, md / f.name)
    # 03:R3/R4 全癌种图与明细表 → 模型根;逐癌种保留
    d = OUT / "03_R3R4单字段分析"
    for model in MODELS:
        md = d / model
        for f in sorted((md / "总览").glob("*")):
            mv(f, md / f.name)
        for f in sorted((md / "表格").glob("*")):
            mv(f, md / f.name)
    # 04:模型根=增益分布图+两表;逐癌种保留
    d = OUT / "04_字段组合"
    for model in MODELS:
        md = d / model
        for f in sorted((md / "总览").glob("*")):
            mv(f, md / f.name)
        for f in sorted((md / "表格").glob("*")):
            mv(f, md / f.name)
    # 04 多字段组:主图主表在主题根,细表进补充材料
    t = d / "多字段组"
    for f in sorted((t / "总览").glob("*")):
        mv(f, t / f.name)
    detail = ("fold_cindex.csv", "fold_cindex_Cox.csv", "fold_cindex_MLP.csv",
              "fold_cindex_SNN.csv", "member_effects_Cox.csv",
              "member_effects_MLP.csv", "member_effects_SNN.csv")
    for name in detail:
        mv(t / "表格" / name, t / "补充材料" / name)
    for f in sorted((t / "表格").glob("*")):
        mv(f, t / f.name)
    # 05:主图/结构分布/增益幅度/计数汇总 → 模型根;12色定位 → 补充材料;逐癌种保留
    d = OUT / "05_结构与正负组合收益"
    for model in MODELS:
        md = d / model
        for f in sorted((md / "总览").glob("*")):
            mv(f, md / f.name)
        for f in sorted((md / "总览" / "结构分布").glob("*")):
            mv(f, md / f.name)
        for f in sorted((md / "总览" / "增益幅度").glob("*")):
            mv(f, md / f.name)
        for f in sorted((md / "表格").glob("*")):
            mv(f, md / f.name)
        for f in sorted((md / "附图").glob("*")):
            mv(f, md / "补充材料" / f.name)
    # 06:总览/表格提到根
    d = OUT / "06_R5重合组"
    for sub in ("总览", "表格"):
        for f in sorted((d / sub).glob("*")):
            mv(f, d / f.name)
    # 07 KM:主图 → 字段根;附图/表格 → 补充材料
    km = OUT / "07_管理字段扩展" / "KM"
    for fd in sorted(km.iterdir()):
        if not fd.is_dir() or fd.name == "_旧版扁平":
            continue
        for f in sorted((fd / "主图").glob("*")):
            mv(f, fd / f.name)
        for sub in ("附图", "表格"):
            sp = fd / sub
            if not sp.exists():
                continue
            for f in sorted(sp.glob("*")):
                mv(f, fd / "补充材料" / f.name)
    # ---- 修正:05/04 模型根内残留子目录包装与旧版回流
    d5 = OUT / "05_结构与正负组合收益"
    d4 = OUT / "04_字段组合"
    for model in MODELS:
        md = d5 / model
        for sub in ("结构分布", "增益幅度", "表格"):
            sp = md / sub
            if not sp.exists():
                continue
            for f in sorted(sp.glob("*")):
                mv(f, md / f.name)
        old_dir = md / "补充材料" / "旧版"
        for f in sorted(md.glob("05_*_VV_RR平面.png")):
            mv(f, old_dir / f"旧版_{f.name}")
        for f in sorted(md.glob("05_*_正负并列_癌种着色.png")):
            mv(f, old_dir / f"旧版_{f.name}")
        md4 = d4 / model
        old_dir4 = md4 / "补充材料" / "旧版"
        for f in sorted(md4.glob("04_*_组合C热图.png")):
            mv(f, old_dir4 / f"旧版_{f.name}")
        for f in sorted(md4.glob("04_*_组合C方形热图.png")):
            dst = md4 / "逐癌种" / f.name
            if not dst.exists():
                mv(f, dst)
            else:
                mv(f, old_dir4 / f"旧版_{f.name}")
        for f in sorted(md4.glob("04_*_附图_前10对逐折.png")):
            dst = md4 / "逐癌种" / f.name
            if not dst.exists():
                mv(f, dst)
            else:
                mv(f, old_dir4 / f"旧版_{f.name}")
    # 索引更新:move_map + basename 回退 + 恢复扫描(复用修订脚本逻辑)
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "rev", ROOT / "results_display" / "scripts" / "字段研究_修订_20261206.py")
    rev = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rev)
    rev.MOVES = MOVES
    rev.NEW_ROWS = []
    rev.update_index()
    with (OUT / "日志.md").open("a", encoding="utf-8") as fh:
        fh.write("\n# 收简阅读层级 2026-12-07\n"
                 "主图主表同目录直接可见;仅保留 补充材料 与 逐癌种 两层;"
                 "只移动未改内容。\n")


if __name__ == "__main__":
    main()
