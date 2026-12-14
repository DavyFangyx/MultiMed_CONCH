#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""实验一：字段与数据统计（2026-12-12 新口径重跑）。

范围：32 个 TCGA 癌种（排除 PCPG）、固定 split 10,494 患者、24 OS/8 PFI。
研究单位：直接字段＝标量列；对象族＝患者级语义读出列（一列＝一个组件×身份）。
只读统计与图表，不训练模型、不使用 GPU、不覆盖旧结果。

输入
- results/main_pipeline_32cancers_20261211/inventory_content_fix2/
- results/main_pipeline_32cancers_20261211/snapshots/research_content_fix2/
- results/main_pipeline_reconnect_20261212/r3r4_readout_no_parent/
输出
- results/experiment1_statistics_20261212/
- results_display/字段研究_完整结果_20261212/00_字段与数据统计/（展示层）
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import shutil
import statistics
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mplconfig")

import numpy as np

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

# --------------------------------------------------------------------------- #
# 路径与常量
# --------------------------------------------------------------------------- #
ROOT = Path(__file__).resolve().parents[1]  # .../CONCH-main/projects
INV = ROOT / "results/main_pipeline_32cancers_20261211/inventory_content_fix2"
SNAP = ROOT / "results/main_pipeline_32cancers_20261211/snapshots/research_content_fix2"
READOUT = ROOT / "results/main_pipeline_reconnect_20261212/r3r4_readout_no_parent"
CLASSIFICATION = ROOT / "ClinicDatasets/field_classification/csv/gdc_portal_field_classification.csv"

OUT = ROOT / "results/experiment1_statistics_20261212"
TABLES = OUT / "tables"
FIGS = OUT / "figures"
POOL_LISTS = TABLES / "pool_lists"

DISPLAY_ROOT = ROOT / "results_display/字段研究_完整结果_20261212"
DISPLAY_STEP = DISPLAY_ROOT / "00_字段与数据统计"
DISPLAY_SUPP = DISPLAY_STEP / "补充材料"

GROUP_NAMES = [
    "pathology_detail",
    "treatment_event",
    "molecular_marker",
    "molecular_lab",
    "oca_record",
    "family_pedigree",
    "family_summary",
    "exposure",
]
GROUP_LABELS = {
    "pathology_detail": "pathology_detail（病理）",
    "treatment_event": "treatment_event（治疗）",
    "molecular_marker": "molecular_marker（分子标志物）",
    "molecular_lab": "molecular_lab（分子化验）",
    "oca_record": "oca_record（其他临床属性）",
    "family_pedigree": "family_pedigree（家族谱系）",
    "family_summary": "family_summary（家族汇总）",
    "exposure": "exposure（暴露）",
    "(scalar)": "(scalar)（标量字段）",
}
CATEGORY_ORDER = ["D", "P", "M", "O", ""]
CATEGORY_LABELS = {"D": "D", "P": "P", "M": "M", "O": "O", "": "未分类"}
CATEGORY_COLORS = {
    "D": "#2a78d6",
    "P": "#e0a33a",
    "M": "#7a5ea8",
    "O": "#b8b7b2",
    "": "#d9d8d4",
}

# 经典白底图式
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK2 = "#52514e"
GRID = "#d9d8d4"
BLUE = "#2a78d6"
BLUE_LIGHT = "#9dc3ea"
AMBER = "#e0a33a"
RED = "#c8372f"
GRAY = "#b8b7b2"
LIGHT = "#f0efec"

# 期望值（用户给定 / inventory 文档）
EXPECT = {
    "datasets": 32,
    "patients": 10494,
    "formation_units": 843,
    "research_units": 971,
    "research_columns": 1630,
    "scalar_columns": 850,
    "readout_columns": 780,
    "unique_paths": 333,
    "local_path_units": 4779,
    "registry_units": 5067,
    "alias_rows": 64,
    "formal_alias_units": 32,
}


# --------------------------------------------------------------------------- #
# 通用工具
# --------------------------------------------------------------------------- #
def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def write_csv(path: Path, rows: list[dict], fieldnames: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        if not rows:
            raise ValueError(f"empty table without fieldnames: {path}")
        fieldnames = list(rows[0].keys())
    with path.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def to_int(value, default: int = 0) -> int:
    try:
        if value is None or value == "":
            return default
        return int(float(value))
    except (TypeError, ValueError):
        return default


def to_float(value, default: float | None = None) -> float | None:
    try:
        if value is None or value == "":
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def fmt(value: float | None, ndigits: int = 6) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return ""
    return f"{value:.{ndigits}f}".rstrip("0").rstrip(".")


def bool_str(value: bool) -> str:
    return "True" if value else "False"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def json_load(path: Path):
    with path.open(encoding="utf-8") as fh:
        return json.load(fh)


def setup_style() -> None:
    cache = Path("/tmp/NotoSansCJKsc-Regular.ttf")
    if not cache.exists():
        from fontTools.ttLib import TTCollection

        tc = TTCollection("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
        tc.fonts[2].save(str(cache))
    font_manager.fontManager.addfont(str(cache))
    family = font_manager.FontProperties(fname=str(cache)).get_name()
    plt.rcParams.update(
        {
            "font.family": family,
            "axes.unicode_minus": False,
            "figure.facecolor": SURFACE,
            "axes.facecolor": SURFACE,
            "savefig.facecolor": SURFACE,
            "text.color": INK,
            "axes.labelcolor": INK2,
            "xtick.color": INK2,
            "ytick.color": INK2,
            "axes.edgecolor": GRID,
            "axes.linewidth": 0.8,
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "legend.frameon": False,
            "font.size": 10,
        }
    )


def clean_axes(ax, axis: str = "both") -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.grid(True, axis=axis, alpha=0.6, linewidth=0.8, color=GRID)
    ax.tick_params(length=0)


def save_fig(fig, path: Path) -> None:
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {path.relative_to(ROOT)}")


# --------------------------------------------------------------------------- #
# 读入输入
# --------------------------------------------------------------------------- #
def load_inputs() -> dict:
    print("loading inventory ...")
    registry = read_csv(INV / "field_registry.csv")
    formal = read_csv(INV / "formal_dp_pool.csv")
    research = read_csv(INV / "research_pool.csv")
    pool_diff = read_csv(INV / "pool_diff.csv")
    alias = read_csv(INV / "alias_registry.csv")
    scale = read_csv(INV / "field_scale_summary.csv")
    inventory = json_load(INV / "inventory.json")
    classification = read_csv(CLASSIFICATION)

    datasets = sorted({row["dataset"] for row in registry})
    print(f"  registry units={len(registry)} datasets={len(datasets)}")

    print("loading snapshot metadata ...")
    snap_meta: dict[str, dict] = {}
    for dataset in datasets:
        path = SNAP / dataset / "snapshot.json"
        if not path.is_file():
            raise FileNotFoundError(f"missing snapshot: {path}")
        snap = json_load(path)
        labels = snap["labels"]
        events = sum(1 for v in labels.values() if to_int(v.get("event")) == 1)
        folds = snap.get("folds", [])
        fold_sizes = []
        fold_test_union: list[str] = []
        for fold in folds:
            test = fold.get("test") or fold.get("test_patients") or []
            fold_sizes.append(len(test))
            fold_test_union.extend(test)
        snap_meta[dataset] = {
            "patients": len(snap["patients"]),
            "labels": labels,
            "events": events,
            "endpoint": snap.get("provenance", {}).get("endpoint", ""),
            "folds": len(folds),
            "fold_sizes": fold_sizes,
            "fold_test_union": fold_test_union,
            "nodes": len(snap.get("nodes", {})),
            "fields": len(snap.get("fields", {})),
            "groups": sorted(snap.get("groups", {}).keys()),
            "pending_C_fields": snap.get("pending_C_fields", []),
        }
    print(f"  snapshots={len(snap_meta)} patients={sum(m['patients'] for m in snap_meta.values())}")

    print("loading r3r4 readout stats ...")
    stats_rows: list[dict] = []
    stats_summary: dict[str, dict] = {}
    for dataset in datasets:
        stats_path = READOUT / dataset / "stats/field_stats.csv"
        if not stats_path.is_file():
            raise FileNotFoundError(f"missing stats: {stats_path}")
        for row in read_csv(stats_path):
            row = dict(row)
            row["dataset"] = dataset
            row["column_kind"] = "readout" if "::" in row["field"] else "scalar"
            row["readout_group"] = row["field"].split("::", 1)[0] if "::" in row["field"] else ""
            stats_rows.append(row)
        summary_path = READOUT / dataset / "stats/summary.json"
        if summary_path.is_file():
            stats_summary[dataset] = json_load(summary_path)
    root_summary = json_load(READOUT / "summary.json")
    root_summary_by_dataset = {item["dataset"]: item.get("payload", {}) for item in root_summary}
    print(f"  stats rows={len(stats_rows)}")

    return {
        "registry": registry,
        "formal": formal,
        "research": research,
        "pool_diff": pool_diff,
        "alias": alias,
        "scale": scale,
        "inventory": inventory,
        "classification": classification,
        "datasets": datasets,
        "snap_meta": snap_meta,
        "stats_rows": stats_rows,
        "stats_summary": stats_summary,
        "root_summary": root_summary_by_dataset,
    }


# --------------------------------------------------------------------------- #
# 校验与交叉核对
# --------------------------------------------------------------------------- #
def build_validation(data: dict) -> dict:
    registry = data["registry"]
    formal = data["formal"]
    research = data["research"]
    pool_diff = data["pool_diff"]
    alias = data["alias"]
    scale = data["scale"]
    inventory = data["inventory"]
    snap_meta = data["snap_meta"]
    stats_rows = data["stats_rows"]
    datasets = data["datasets"]

    scalars = [r for r in stats_rows if r["column_kind"] == "scalar"]
    readouts = [r for r in stats_rows if r["column_kind"] == "readout"]
    inv_totals = inventory["totals"]

    def count_by(rows, key):
        return Counter(row[key] for row in rows)

    checks: list[dict] = []

    def jsonable(value):
        if isinstance(value, set):
            return sorted(value)
        if isinstance(value, tuple):
            return list(value)
        return value

    def check(name: str, expected, actual, source: str) -> None:
        ok = expected == actual
        checks.append(
            {
                "name": name,
                "expected": jsonable(expected),
                "actual": jsonable(actual),
                "pass": ok,
                "source": source,
            }
        )

    check("datasets", EXPECT["datasets"], len(datasets), "registry + snapshot")
    check(
        "patients",
        EXPECT["patients"],
        sum(meta["patients"] for meta in snap_meta.values()),
        "snapshots/research_content_fix2 patients",
    )
    check("formation_units", EXPECT["formation_units"], len(formal), "formal_dp_pool.csv")
    formal_cat = count_by(formal, "category")
    check("formal_D", 754, formal_cat.get("D", 0), "formal_dp_pool.csv")
    check("formal_P", 89, formal_cat.get("P", 0), "formal_dp_pool.csv")
    check("research_units", EXPECT["research_units"], len(research), "research_pool.csv")
    research_cat = count_by(research, "category")
    check("research_D", 754, research_cat.get("D", 0), "research_pool.csv")
    check("research_P", 89, research_cat.get("P", 0), "research_pool.csv")
    check("research_M", 128, research_cat.get("M", 0), "research_pool.csv")
    check("pool_diff_rows", 128, len(pool_diff), "pool_diff.csv")
    check("pool_diff_all_M", {"M": 128}, dict(count_by(pool_diff, "category")), "pool_diff.csv")
    check("research_columns", EXPECT["research_columns"], len(stats_rows), "r3r4 stats")
    check("scalar_columns", EXPECT["scalar_columns"], len(scalars), "r3r4 stats")
    check("readout_columns", EXPECT["readout_columns"], len(readouts), "r3r4 stats")
    check("registry_units", EXPECT["registry_units"], len(registry), "field_registry.csv")
    check(
        "unique_paths",
        EXPECT["unique_paths"],
        len({r["field_path"] for r in registry if r["role"] == "field"}),
        "field_registry.csv role=field",
    )
    check(
        "local_path_units",
        EXPECT["local_path_units"],
        sum(to_int(r["local_field_paths"]) for r in scale),
        "field_scale_summary.csv",
    )
    check("alias_rows", EXPECT["alias_rows"], len(alias), "alias_registry.csv")
    check(
        "formal_alias_units",
        EXPECT["formal_alias_units"],
        sum(1 for r in formal if r["alias_of"]),
        "formal_dp_pool.csv alias_of",
    )
    check("classification_rows", 542, len(data["classification"]), "classification csv")
    check(
        "registry_category_values",
        {"D", "P", "M", "O", ""},
        set(count_by(registry, "category")),
        "field_registry.csv",
    )
    check(
        "registry_blank_category_roles",
        {"container": 269, "alignment": 32},
        dict(count_by([r for r in registry if r["category"] == ""], "role")),
        "field_registry.csv",
    )
    check(
        "stats_category_values",
        {"D", "P", "M"},
        set(count_by(stats_rows, "category")),
        "r3r4 stats",
    )

    # inventory totals（按 inventory 的定义复算）
    def state_only(row: dict) -> bool:
        return row["v_available"] == "False"

    def low_support(row: dict) -> bool:
        return row["support_flag"] in ("low", "insufficient")

    computed_inventory = {
        "datasets": len(datasets),
        "split_patients_total": sum(meta["patients"] for meta in snap_meta.values()),
        "local_field_paths_total": sum(to_int(r["local_field_paths"]) for r in scale),
        "unique_field_paths_union": len({r["field_path"] for r in registry if r["role"] == "field"}),
        "formal_dp_units": len(formal),
        "formal_state_only_units": sum(1 for r in formal if state_only(r)),
        "formal_alias_units": sum(1 for r in formal if r["alias_of"]),
        "research_units": len(research),
        "research_dp_units": sum(1 for r in research if r["category"] in ("D", "P")),
        "research_m_units": sum(1 for r in research if r["category"] == "M"),
        "low_support_formal_units": sum(1 for r in formal if low_support(r)),
        "mixed_value_placeholder_units": sum(
            1 for r in registry if to_int(r["mixed_real_placeholder_patients"]) > 0
        ),
        "r_state_multi_units": sum(
            1 for r in registry if r["role"] == "field" and to_int(r["r_state_count"]) > 1
        ),
        "v_post_landmark_only_units": sum(1 for r in registry if r["v_post_landmark_only"] == "True"),
        "r_usable_v_post_landmark_units": sum(
            1
            for r in registry
            if r["v_post_landmark_only"] == "True"
            and r["r_available"] == "True"
            and r["in_formal_dp_pool"] == "True"
        ),
        "old_kept_units": sum(1 for r in registry if r["old_filter_status"] == "kept"),
        "old_excluded_units": sum(1 for r in registry if r["old_filter_status"].startswith("excluded")),
        "alias_rows": len(alias),
        "aliases_missing": sum(1 for r in alias if r["current_use"] == "not_present"),
    }
    for key, actual in computed_inventory.items():
        if key in inv_totals:
            check(f"inventory.{key}", inv_totals[key], actual, "inventory.json vs 复算")

    # r3r4 汇总核对
    for dataset in datasets:
        payload = data["stats_summary"].get(dataset, {})
        rows = [r for r in stats_rows if r["dataset"] == dataset]
        check(
            f"stats.{dataset}.fields",
            to_int(payload.get("fields")),
            len(rows),
            "stats/summary.json vs field_stats.csv",
        )
        check(
            f"stats.{dataset}.v_empty",
            to_int(payload.get("v_empty")),
            sum(1 for r in rows if to_int(r["v_observed"]) == 0),
            "stats/summary.json vs field_stats.csv",
        )
        check(
            f"stats.{dataset}.v_constant",
            to_int(payload.get("v_constant")),
            sum(1 for r in rows if r["v_constant"] == "True"),
            "stats/summary.json vs field_stats.csv",
        )
        check(
            f"stats.{dataset}.snapshot_fields",
            to_int(payload.get("snapshot_fields")),
            len(rows),
            "stats/summary.json vs field_stats.csv",
        )
        root_payload = data["root_summary"].get(dataset, {})
        check(
            f"root_summary.{dataset}.stats_fields",
            to_int(root_payload.get("stats_fields")),
            len(rows),
            "r3r4 summary.json",
        )
        check(
            f"root_summary.{dataset}.readout_columns",
            to_int(root_payload.get("readout_columns")),
            sum(1 for r in rows if r["column_kind"] == "readout"),
            "r3r4 summary.json",
        )

    # 快照 fold 覆盖与事件数
    for dataset in datasets:
        meta = snap_meta[dataset]
        check(
            f"snapshot.{dataset}.fold_test_union",
            "each patient exactly once",
            "each patient exactly once"
            if sorted(meta["fold_test_union"]) == sorted(meta["labels"].keys())
            else "mismatch",
            "snapshot folds",
        )
        scale_row = next(r for r in scale if r["dataset"] == dataset)
        check(f"snapshot.{dataset}.events", to_int(scale_row["split_events"]), meta["events"], "snapshot labels")
        check(f"snapshot.{dataset}.endpoint", scale_row["endpoint"], meta["endpoint"], "snapshot provenance")
        check(f"snapshot.{dataset}.nodes", len([r for r in scalars if r["dataset"] == dataset]), meta["nodes"], "snapshot nodes vs stats")

    # 研究池组逻辑单元与 stats 读出组一致
    research_groups = {(r["dataset"], r["field_path"]) for r in research if r["field_path"] in GROUP_NAMES}
    stats_groups = {(r["dataset"], r["readout_group"]) for r in readouts}
    check(
        "research_group_units",
        len(research_groups),
        len(stats_groups),
        "research_pool group rows vs stats readout groups",
    )
    check(
        "research_group_units_symmetric_diff",
        [],
        sorted(research_groups ^ stats_groups),
        "research_pool vs stats groups",
    )

    # alias 正式池
    check(
        "formal_alias_by_type",
        {"demographic.age_at_index": 32},
        dict(Counter(r["alias_of"] for r in formal if r["alias_of"])),
        "formal pool alias_of",
    )

    # 总体事件与端点
    events = sum(meta["events"] for meta in snap_meta.values())
    endpoints = Counter(meta["endpoint"] for meta in snap_meta.values())
    check("events_total", 3706, events, "snapshot labels")
    check("endpoints", {"OS": 24, "PFI": 8}, dict(endpoints), "snapshot provenance")

    passed = all(c["pass"] for c in checks)
    failed = [c for c in checks if not c["pass"]]
    return {"checks": checks, "passed": passed, "failed": failed, "events": events, "endpoints": dict(endpoints)}


# --------------------------------------------------------------------------- #
# 表 1：每癌种注册汇总
# --------------------------------------------------------------------------- #
def build_per_cancer_summary(data: dict) -> list[dict]:
    registry = data["registry"]
    formal = data["formal"]
    research = data["research"]
    stats_rows = data["stats_rows"]
    datasets = data["datasets"]

    reg_by_ds = defaultdict(list)
    for row in registry:
        reg_by_ds[row["dataset"]].append(row)
    formal_by_ds = defaultdict(list)
    for row in formal:
        formal_by_ds[row["dataset"]].append(row)
    research_by_ds = defaultdict(list)
    for row in research:
        research_by_ds[row["dataset"]].append(row)
    stats_by_ds = defaultdict(list)
    for row in stats_rows:
        stats_by_ds[row["dataset"]].append(row)

    rows: list[dict] = []
    for dataset in datasets:
        reg = reg_by_ds[dataset]
        form = formal_by_ds[dataset]
        res = research_by_ds[dataset]
        stats = stats_by_ds[dataset]
        meta = data["snap_meta"][dataset]
        field_rows = [r for r in reg if r["role"] == "field"]
        group_units = [r for r in res if r["field_path"] in GROUP_NAMES]
        scalars = [r for r in stats if r["column_kind"] == "scalar"]
        readouts = [r for r in stats if r["column_kind"] == "readout"]
        rows.append(
            {
                "dataset": dataset,
                "endpoint": meta["endpoint"],
                "split_patients": meta["patients"],
                "split_events": meta["events"],
                "n_folds": meta["folds"],
                "registry_units": len(reg),
                "distinct_field_paths": len({r["field_path"] for r in reg}),
                "category_D": sum(1 for r in reg if r["category"] == "D"),
                "category_P": sum(1 for r in reg if r["category"] == "P"),
                "category_M": sum(1 for r in reg if r["category"] == "M"),
                "category_O": sum(1 for r in reg if r["category"] == "O"),
                "category_unclassified": sum(1 for r in reg if r["category"] == ""),
                "role_field": sum(1 for r in reg if r["role"] == "field"),
                "role_audit_metadata": sum(1 for r in reg if r["role"] == "audit_metadata"),
                "role_alignment": sum(1 for r in reg if r["role"] == "alignment"),
                "role_container": sum(1 for r in reg if r["role"] == "container"),
                "field_category_D": sum(1 for r in field_rows if r["category"] == "D"),
                "field_category_P": sum(1 for r in field_rows if r["category"] == "P"),
                "field_category_M": sum(1 for r in field_rows if r["category"] == "M"),
                "field_category_O": sum(1 for r in field_rows if r["category"] == "O"),
                "formal_dp_units": len(form),
                "formal_D": sum(1 for r in form if r["category"] == "D"),
                "formal_P": sum(1 for r in form if r["category"] == "P"),
                "research_units": len(res),
                "research_D": sum(1 for r in res if r["category"] == "D"),
                "research_P": sum(1 for r in res if r["category"] == "P"),
                "research_M": sum(1 for r in res if r["category"] == "M"),
                "research_group_units": len(group_units),
                "research_scalar_units": len(res) - len(group_units),
                "snapshot_scalar_nodes": meta["nodes"],
                "readout_columns": len(readouts),
                "expanded_research_columns": len(scalars) + len(readouts),
                "groups_with_readout": len({r["readout_group"] for r in readouts}),
                "v_post_landmark_only_units": sum(
                    1 for r in reg if r["v_post_landmark_only"] == "True"
                ),
                "not_estimable_units": sum(1 for r in reg if r["support_flag"] == "not_estimable"),
            }
        )

    # 合计行
    total = {
        "dataset": "ALL",
        "endpoint": "24 OS + 8 PFI",
        "split_patients": sum(r["split_patients"] for r in rows),
        "split_events": sum(r["split_events"] for r in rows),
        "n_folds": 5,
        "registry_units": sum(r["registry_units"] for r in rows),
        "distinct_field_paths": len({r["field_path"] for r in registry if r["role"] == "field"}),
        "category_D": sum(r["category_D"] for r in rows),
        "category_P": sum(r["category_P"] for r in rows),
        "category_M": sum(r["category_M"] for r in rows),
        "category_O": sum(r["category_O"] for r in rows),
        "category_unclassified": sum(r["category_unclassified"] for r in rows),
        "role_field": sum(r["role_field"] for r in rows),
        "role_audit_metadata": sum(r["role_audit_metadata"] for r in rows),
        "role_alignment": sum(r["role_alignment"] for r in rows),
        "role_container": sum(r["role_container"] for r in rows),
        "field_category_D": sum(r["field_category_D"] for r in rows),
        "field_category_P": sum(r["field_category_P"] for r in rows),
        "field_category_M": sum(r["field_category_M"] for r in rows),
        "field_category_O": sum(r["field_category_O"] for r in rows),
        "formal_dp_units": sum(r["formal_dp_units"] for r in rows),
        "formal_D": sum(r["formal_D"] for r in rows),
        "formal_P": sum(r["formal_P"] for r in rows),
        "research_units": sum(r["research_units"] for r in rows),
        "research_D": sum(r["research_D"] for r in rows),
        "research_P": sum(r["research_P"] for r in rows),
        "research_M": sum(r["research_M"] for r in rows),
        "research_group_units": sum(r["research_group_units"] for r in rows),
        "research_scalar_units": sum(r["research_scalar_units"] for r in rows),
        "snapshot_scalar_nodes": sum(r["snapshot_scalar_nodes"] for r in rows),
        "readout_columns": sum(r["readout_columns"] for r in rows),
        "expanded_research_columns": sum(r["expanded_research_columns"] for r in rows),
        "groups_with_readout": len(
            {(r["dataset"], g) for r in stats_rows for g in [r.get("readout_group")] if g}
        ),
        "v_post_landmark_only_units": sum(r["v_post_landmark_only_units"] for r in rows),
        "not_estimable_units": sum(r["not_estimable_units"] for r in rows),
    }
    rows.append(total)
    return rows


# --------------------------------------------------------------------------- #
# 表 2：覆盖率与记录组成（注册全集，附快照核对）
# --------------------------------------------------------------------------- #
def build_coverage_composition(data: dict) -> tuple[list[dict], list[dict], list[dict]]:
    registry = data["registry"]
    stats_scalar = {
        (r["dataset"], r["field"]): r for r in data["stats_rows"] if r["column_kind"] == "scalar"
    }
    rows: list[dict] = []
    cross_rows: list[dict] = []
    mismatches: list[dict] = []
    for reg in registry:
        dataset = reg["dataset"]
        field = reg["field_path"]
        split = to_int(reg["split_patients"])
        obs = to_int(reg["observed_patients"])
        ph = to_int(reg["placeholder_patients"])
        miss = to_int(reg["missing_patients"])
        cov = to_float(reg["coverage"])
        cov_calc = obs / split if split else None
        cov_match = cov is not None and cov_calc is not None and abs(cov - cov_calc) < 1e-12

        snapshot_obs = snapshot_ph = snapshot_miss = None
        snapshot_cov = None
        state_match = ""
        state_note = ""
        stats_row = stats_scalar.get((dataset, field))
        if stats_row is not None:
            freq = json.loads(stats_row["r_three_state_frequency"])
            snapshot_obs = to_int(freq.get("observed"))
            snapshot_ph = to_int(freq.get("placeholder"))
            snapshot_miss = to_int(freq.get("missing"))
            snapshot_cov = snapshot_obs / split if split else None
            state_match = bool_str((snapshot_obs, snapshot_ph, snapshot_miss) == (obs, ph, miss))
            if state_match == "False":
                state_note = (
                    "inventory 与 snapshot 三态计数不同；"
                    "snapshot/r3r4 为当前内容口径（如 MX/TX/NX 记为 observed），见 state_crosscheck"
                )
            cross = {
                "dataset": dataset,
                "field_path": field,
                "category": reg["category"],
                "in_formal_dp_pool": reg["in_formal_dp_pool"],
                "in_research_pool": reg["in_research_pool"],
                "split_patients": split,
                "registry_observed": obs,
                "registry_placeholder": ph,
                "registry_missing": miss,
                "snapshot_observed": snapshot_obs,
                "snapshot_placeholder": snapshot_ph,
                "snapshot_missing": snapshot_miss,
                "delta_observed": snapshot_obs - obs,
                "delta_placeholder": snapshot_ph - ph,
                "delta_missing": snapshot_miss - miss,
                "state_match": state_match,
                "note": state_note,
            }
            cross_rows.append(cross)
            if state_match == "False":
                mismatches.append(cross)

        if stats_row is not None:
            content_obs, content_ph, content_miss = snapshot_obs, snapshot_ph, snapshot_miss
            composition_source = "snapshot_r3r4"
        else:
            content_obs, content_ph, content_miss = obs, ph, miss
            composition_source = "field_registry"

        content_support_n = snapshot_obs if stats_row is not None else to_int(reg["support_n"])
        rows.append(
            {
                "dataset": dataset,
                "field_path": field,
                "role": reg["role"],
                "category": reg["category"],
                "subcategory": reg["subcategory"],
                "in_formal_dp_pool": reg["in_formal_dp_pool"],
                "in_research_pool": reg["in_research_pool"],
                "composition_source": composition_source,
                "split_patients": split,
                "observed_patients": content_obs,
                "placeholder_patients": content_ph,
                "missing_patients": content_miss,
                "masked_patients": reg["masked_patients"],
                "observed_ratio": fmt(content_obs / split if split else None),
                "placeholder_ratio": fmt(content_ph / split if split else None),
                "missing_ratio": fmt(content_miss / split if split else None),
                "coverage": fmt(content_obs / split if split else None),
                "support_basis": reg["support_basis"],
                "support_n": content_support_n,
                "support_flag": reg["support_flag"],
                "registry_observed_patients": obs,
                "registry_placeholder_patients": ph,
                "registry_missing_patients": miss,
                "registry_observed_ratio": fmt(obs / split if split else None),
                "registry_placeholder_ratio": fmt(ph / split if split else None),
                "registry_missing_ratio": fmt(miss / split if split else None),
                "coverage_registry": reg["coverage"],
                "coverage_recomputed_registry": fmt(cov_calc),
                "coverage_registry_match": bool_str(cov_match),
                "r_state_frequency": reg["r_state_frequency"],
                "r_variable": reg["r_variable"],
                "v_available": reg["v_available"],
                "v_variable": reg["v_variable"],
                "raw_observed_patients": reg["raw_observed_patients"],
                "raw_placeholder_patients": reg["raw_placeholder_patients"],
                "raw_missing_patients": reg["raw_missing_patients"],
                "mixed_real_placeholder_patients": reg["mixed_real_placeholder_patients"],
                "temporal_status": reg["temporal_status"],
                "v_post_landmark_only": reg["v_post_landmark_only"],
                "snapshot_observed": snapshot_obs if snapshot_obs is not None else "",
                "snapshot_placeholder": snapshot_ph if snapshot_ph is not None else "",
                "snapshot_missing": snapshot_miss if snapshot_miss is not None else "",
                "snapshot_coverage": fmt(snapshot_cov),
                "registry_snapshot_state_match": state_match,
                "state_source_note": state_note,
            }
        )
    return rows, cross_rows, mismatches


# --------------------------------------------------------------------------- #
# 表 3：取值变异（研究池 1,630 列）
# --------------------------------------------------------------------------- #
def build_value_variation(data: dict) -> tuple[list[dict], list[dict]]:
    registry = {(r["dataset"], r["field_path"]): r for r in data["registry"]}
    pool_group = {
        (r["dataset"], r["field_path"]): r
        for r in data["research"]
        if r["field_path"] in GROUP_NAMES
    }
    rows: list[dict] = []
    for stats in data["stats_rows"]:
        dataset = stats["dataset"]
        field = stats["field"]
        kind = stats["column_kind"]
        if kind == "scalar":
            ref = registry.get((dataset, field))
            group = ""
        else:
            group = stats["readout_group"]
            ref = pool_group.get((dataset, group))
        if ref is None:
            raise KeyError(f"no pool reference for {dataset} {field}")
        v_obs = to_int(stats["v_observed"])
        v_unique = to_int(stats["v_unique_count"])
        mode_ratio = to_float(stats["v_mode_ratio"])
        mode_available = mode_ratio is not None and v_obs > 0
        v_constant = stats["v_constant"] == "True"
        r_var_three = stats["r_variable_three"] == "True"
        near = bool(mode_available and mode_ratio is not None and mode_ratio > 0.95)
        v_empty = v_obs == 0
        rows.append(
            {
                "dataset": dataset,
                "field": field,
                "column_kind": kind,
                "group": group,
                "group_label": GROUP_LABELS.get(group, ""),
                "category": stats["category"],
                "support_flag": stats["support_flag"],
                "in_formal_dp_pool": ref["in_formal_dp_pool"],
                "in_research_pool": ref["in_research_pool"],
                "n_patients": to_int(stats["n_patients"]),
                "v_observed": v_obs,
                "v_unique_count": v_unique,
                "v_mode": stats["v_mode"],
                "v_mode_count": stats["v_mode_count"],
                "v_mode_ratio": fmt(mode_ratio),
                "v_mode_tie": stats["v_mode_tie"],
                "v_mode_available": bool_str(mode_available),
                "v_empty": bool_str(v_empty),
                "v_unique_lt2": bool_str(v_unique < 2),
                "v_constant": bool_str(v_constant),
                "near_constant_95": bool_str(near),
                "v_constant_r_variable": bool_str(v_constant and r_var_three),
                "v_r_both_constant": bool_str(v_constant and not r_var_three),
                "r_variable_three": stats["r_variable_three"],
                "r_variable_raw": stats["r_variable_raw"],
                "r_three_state_frequency": stats["r_three_state_frequency"],
                "r_state_frequency": stats["r_state_frequency"],
                "numeric_all": stats["numeric_all"],
                "numeric_count": stats["numeric_count"],
                "numeric_min": stats["numeric_min"],
                "numeric_p25": stats["numeric_p25"],
                "numeric_median": stats["numeric_median"],
                "numeric_p75": stats["numeric_p75"],
                "numeric_max": stats["numeric_max"],
                "numeric_mean": stats["numeric_mean"],
                "numeric_std": stats["numeric_std"],
                "example_values": stats["example_values"],
            }
        )

    # 汇总
    summary: list[dict] = []
    for kind in ("scalar", "readout"):
        sub = [r for r in rows if r["column_kind"] == kind]
        for category in CATEGORY_ORDER:
            cat = [r for r in sub if r["category"] == category]
            if not cat:
                continue
            summary.append(
                {
                    "column_kind": kind,
                    "category": category,
                    "n_columns": len(cat),
                    "v_empty": sum(1 for r in cat if r["v_empty"] == "True"),
                    "v_unique_lt2": sum(1 for r in cat if r["v_unique_lt2"] == "True"),
                    "v_constant": sum(1 for r in cat if r["v_constant"] == "True"),
                    "near_constant_95": sum(1 for r in cat if r["near_constant_95"] == "True"),
                    "v_constant_r_variable": sum(
                        1 for r in cat if r["v_constant_r_variable"] == "True"
                    ),
                    "v_r_both_constant": sum(1 for r in cat if r["v_r_both_constant"] == "True"),
                    "v_observed_sum": sum(r["v_observed"] for r in cat),
                }
            )
    for kind in ("scalar", "readout"):
        sub = [r for r in rows if r["column_kind"] == kind]
        summary.append(
            {
                "column_kind": kind,
                "category": "ALL",
                "n_columns": len(sub),
                "v_empty": sum(1 for r in sub if r["v_empty"] == "True"),
                "v_unique_lt2": sum(1 for r in sub if r["v_unique_lt2"] == "True"),
                "v_constant": sum(1 for r in sub if r["v_constant"] == "True"),
                "near_constant_95": sum(1 for r in sub if r["near_constant_95"] == "True"),
                "v_constant_r_variable": sum(1 for r in sub if r["v_constant_r_variable"] == "True"),
                "v_r_both_constant": sum(1 for r in sub if r["v_r_both_constant"] == "True"),
                "v_observed_sum": sum(r["v_observed"] for r in sub),
            }
        )
    return rows, summary


def build_constant_list(value_rows: list[dict]) -> list[dict]:
    out: list[dict] = []
    for row in value_rows:
        reasons = []
        if row["v_empty"] == "True":
            reasons.append("V空(unique=0)")
        if row["v_unique_lt2"] == "True" and row["v_empty"] != "True":
            reasons.append("V唯一数<2")
        if row["near_constant_95"] == "True":
            reasons.append("众数比例>0.95")
        if row["v_constant_r_variable"] == "True":
            reasons.append("V恒定且R变化")
        if row["v_r_both_constant"] == "True":
            reasons.append("V与R均恒定")
        if not reasons:
            continue
        out.append(
            {
                "dataset": row["dataset"],
                "field": row["field"],
                "column_kind": row["column_kind"],
                "group": row["group"],
                "category": row["category"],
                "in_formal_dp_pool": row["in_formal_dp_pool"],
                "in_research_pool": row["in_research_pool"],
                "n_patients": row["n_patients"],
                "v_observed": row["v_observed"],
                "v_unique_count": row["v_unique_count"],
                "v_mode": row["v_mode"],
                "v_mode_count": row["v_mode_count"],
                "v_mode_ratio": row["v_mode_ratio"],
                "v_empty": row["v_empty"],
                "v_constant": row["v_constant"],
                "near_constant_95": row["near_constant_95"],
                "v_constant_r_variable": row["v_constant_r_variable"],
                "v_r_both_constant": row["v_r_both_constant"],
                "r_variable_three": row["r_variable_three"],
                "reasons": ";".join(reasons),
                "note": "描述清单，不是删除阈值",
            }
        )
    return out


# --------------------------------------------------------------------------- #
# 表 4：时间可得性
# --------------------------------------------------------------------------- #
def build_temporal(data: dict) -> tuple[list[dict], list[dict]]:
    registry = data["registry"]
    rows: list[dict] = []
    for reg in registry:
        split = to_int(reg["split_patients"])
        obs = to_int(reg["observed_patients"])
        ph = to_int(reg["placeholder_patients"])
        miss = to_int(reg["missing_patients"])
        v_post = reg["v_post_landmark_only"] == "True"
        r_usable = v_post and reg["r_available"] == "True"
        rows.append(
            {
                "dataset": reg["dataset"],
                "field_path": reg["field_path"],
                "role": reg["role"],
                "category": reg["category"],
                "in_formal_dp_pool": reg["in_formal_dp_pool"],
                "in_research_pool": reg["in_research_pool"],
                "split_patients": split,
                "observed_patients": obs,
                "placeholder_patients": ph,
                "missing_patients": miss,
                "observed_ratio": fmt(obs / split if split else None),
                "placeholder_ratio": fmt(ph / split if split else None),
                "missing_ratio": fmt(miss / split if split else None),
                "support_basis": reg["support_basis"],
                "support_n": reg["support_n"],
                "temporal_status": reg["temporal_status"],
                "r_temporal_status": reg["r_temporal_status"],
                "v_post_landmark_only": reg["v_post_landmark_only"],
                "r_post_landmark_only": bool_str(reg["temporal_status"] == "post_landmark_only"),
                "r_post_landmark_only_is_derived": "True",
                "r_post_landmark_only_source_column": "不存在（派生）",
                "r_available": reg["r_available"],
                "v_available": reg["v_available"],
                "r_usable_with_v_post_landmark_only": bool_str(r_usable),
                "r_state_frequency": reg["r_state_frequency"],
                "note": (
                    "来源无 r_post_landmark_only 列；派生值=temporal_status==post_landmark_only。"
                    if reg["temporal_status"] == "post_landmark_only"
                    else ""
                ),
            }
        )

    summary: list[dict] = []

    def add_summary(scope: str, label: str, sub: list[dict]) -> None:
        split = sum(r["split_patients"] for r in sub)
        obs = sum(r["observed_patients"] for r in sub)
        ph = sum(r["placeholder_patients"] for r in sub)
        miss = sum(r["missing_patients"] for r in sub)
        summary.append(
            {
                "scope": scope,
                "label": label,
                "n_units": len(sub),
                "patient_cells": split,
                "observed_patients": obs,
                "placeholder_patients": ph,
                "missing_patients": miss,
                "observed_ratio": fmt(obs / split if split else None),
                "placeholder_ratio": fmt(ph / split if split else None),
                "missing_ratio": fmt(miss / split if split else None),
                "v_post_landmark_only_units": sum(
                    1 for r in sub if r["v_post_landmark_only"] == "True"
                ),
                "r_usable_with_v_post_landmark_only_units": sum(
                    1 for r in sub if r["r_usable_with_v_post_landmark_only"] == "True"
                ),
            }
        )

    for dataset in data["datasets"]:
        sub = [r for r in rows if r["dataset"] == dataset]
        add_summary("dataset", dataset, sub)
        for status in sorted({r["temporal_status"] for r in sub}):
            add_summary("dataset_temporal", f"{dataset}|{status}", [r for r in sub if r["temporal_status"] == status])
    add_summary("all", "ALL", rows)
    for status in sorted({r["temporal_status"] for r in rows}):
        add_summary("all_temporal", status, [r for r in rows if r["temporal_status"] == status])
    return rows, summary


# --------------------------------------------------------------------------- #
# 表 5：别名登记视图
# --------------------------------------------------------------------------- #
def build_alias_view(data: dict) -> list[dict]:
    formal_keys = {(r["dataset"], r["field_path"]) for r in data["formal"]}
    research_keys = {(r["dataset"], r["field_path"]) for r in data["research"]}
    registry = {(r["dataset"], r["field_path"]): r for r in data["registry"]}
    rows: list[dict] = []
    for alias in data["alias"]:
        dataset = alias["dataset"]
        canonical_path = alias["canonical_paths"]
        alias_path = alias["alias_paths"]
        canonical_in_formal = bool(canonical_path) and (dataset, canonical_path) in formal_keys
        canonical_in_research = bool(canonical_path) and (dataset, canonical_path) in research_keys
        alias_in_formal = bool(alias_path) and (dataset, alias_path) in formal_keys
        alias_in_research = bool(alias_path) and (dataset, alias_path) in research_keys
        alias_reg = registry.get((dataset, alias_path)) if alias_path else None
        if alias["current_use"] == "not_present":
            copy_status = "not_present_not_copied"
        elif alias_in_formal or alias_in_research:
            copy_status = "kept_as_own_field_not_merged"
        else:
            copy_status = "not_in_pool"
        rows.append(
            {
                "dataset": dataset,
                "canonical": alias["canonical"],
                "alias": alias["alias"],
                "canonical_local": alias["canonical_local"],
                "canonical_paths": canonical_path,
                "alias_local": alias["alias_local"],
                "alias_paths": alias_path,
                "alias_category": alias["alias_category"],
                "current_use": alias["current_use"],
                "canonical_in_formal_dp_pool": bool_str(canonical_in_formal),
                "canonical_in_research_pool": bool_str(canonical_in_research),
                "alias_in_formal_dp_pool": bool_str(alias_in_formal),
                "alias_in_research_pool": bool_str(alias_in_research),
                "formal_alias_unit": bool_str(alias_in_formal),
                "alias_of_registry": alias_reg["alias_of"] if alias_reg else "",
                "alias_copy_status": copy_status,
                "note": alias["note"],
            }
        )
    return rows


# --------------------------------------------------------------------------- #
# 表 6：池清单整理
# --------------------------------------------------------------------------- #
def build_pool_lists(data: dict) -> tuple[list[dict], list[dict]]:
    groups = set(GROUP_NAMES)

    def unit_kind(row: dict) -> str:
        return "group_logical" if row["field_path"] in groups else "scalar"

    out_dir = POOL_LISTS
    out_dir.mkdir(parents=True, exist_ok=True)
    for name in ("formal_dp_pool.csv", "research_pool.csv", "pool_diff.csv"):
        shutil.copyfile(INV / name, out_dir / name)

    summary: list[dict] = []
    for pool_name, rows in (
        ("formal_dp_pool", data["formal"]),
        ("research_pool", data["research"]),
        ("pool_diff", data["pool_diff"]),
    ):
        for dataset in data["datasets"]:
            sub = [r for r in rows if r["dataset"] == dataset]
            for category in ("D", "P", "M"):
                for kind in ("scalar", "group_logical"):
                    n = sum(1 for r in sub if r["category"] == category and unit_kind(r) == kind)
                    if n:
                        summary.append(
                            {
                                "pool": pool_name,
                                "scope": "dataset",
                                "dataset": dataset,
                                "category": category,
                                "unit_kind": kind,
                                "n_units": n,
                            }
                        )
        for category in ("D", "P", "M"):
            for kind in ("scalar", "group_logical"):
                n = sum(1 for r in rows if r["category"] == category and unit_kind(r) == kind)
                if n:
                    summary.append(
                        {
                            "pool": pool_name,
                            "scope": "ALL",
                            "dataset": "ALL",
                            "category": category,
                            "unit_kind": kind,
                            "n_units": n,
                        }
                    )

    # 成员并集视图
    membership: list[dict] = []
    for reg in data["registry"]:
        key = (reg["dataset"], reg["field_path"])
        diff_row = next(
            (
                r
                for r in data["pool_diff"]
                if r["dataset"] == reg["dataset"] and r["field_path"] == reg["field_path"]
            ),
            None,
        )
        membership.append(
            {
                "dataset": reg["dataset"],
                "field_path": reg["field_path"],
                "role": reg["role"],
                "category": reg["category"],
                "subcategory": reg["subcategory"],
                "unit_kind": unit_kind(reg),
                "in_formal_dp_pool": reg["in_formal_dp_pool"],
                "in_research_pool": reg["in_research_pool"],
                "in_pool_diff": bool_str(diff_row is not None),
                "pool_diff_reason": diff_row["pool_diff_reason"] if diff_row else "",
            }
        )
    return summary, membership


# --------------------------------------------------------------------------- #
# 表 7：读出列按组统计
# --------------------------------------------------------------------------- #
def _support_stats(values: list[int]) -> dict:
    if not values:
        return {
            "support_min": "",
            "support_p25": "",
            "support_median": "",
            "support_p75": "",
            "support_max": "",
            "support_mean": "",
            "n_support_ge5": 0,
            "n_support_ge20": 0,
        }
    arr = np.asarray(values, dtype=float)
    return {
        "support_min": fmt(float(np.min(arr)), 3),
        "support_p25": fmt(float(np.percentile(arr, 25)), 3),
        "support_median": fmt(float(np.median(arr)), 3),
        "support_p75": fmt(float(np.percentile(arr, 75)), 3),
        "support_max": fmt(float(np.max(arr)), 3),
        "support_mean": fmt(float(np.mean(arr)), 3),
        "n_support_ge5": int(np.sum(arr >= 5)),
        "n_support_ge20": int(np.sum(arr >= 20)),
    }


def build_readout_by_group(data: dict) -> list[dict]:
    rows: list[dict] = []

    def add_row(scope: str, dataset: str, kind: str, group: str, sub: list[dict], n_patients: int) -> None:
        supports = [to_int(r["v_observed"]) for r in sub]
        stat = _support_stats(supports)
        n_supported = sum(1 for v in supports if v > 0)
        rows.append(
            {
                "scope": scope,
                "dataset": dataset,
                "column_kind": kind,
                "group": group,
                "group_label": GROUP_LABELS.get(group, ""),
                "n_columns": len(sub),
                "n_supported_columns": n_supported,
                "n_unsupported_columns": len(sub) - n_supported,
                "supported_ratio": fmt(n_supported / len(sub) if sub else None),
                "support_min": stat["support_min"],
                "support_p25": stat["support_p25"],
                "support_median": stat["support_median"],
                "support_p75": stat["support_p75"],
                "support_max": stat["support_max"],
                "support_mean": stat["support_mean"],
                "n_support_ge5": stat["n_support_ge5"],
                "n_support_ge20": stat["n_support_ge20"],
                "v_observed_sum": sum(supports),
                "n_patients": n_patients,
            }
        )

    for dataset in data["datasets"]:
        sub = [r for r in data["stats_rows"] if r["dataset"] == dataset]
        n_patients = data["snap_meta"][dataset]["patients"]
        add_row("dataset", dataset, "scalar", "(scalar)", [r for r in sub if r["column_kind"] == "scalar"], n_patients)
        for group in GROUP_NAMES:
            grp = [r for r in sub if r["column_kind"] == "readout" and r["readout_group"] == group]
            if grp:
                add_row("dataset", dataset, "readout", group, grp, n_patients)

    n_patients = sum(meta["patients"] for meta in data["snap_meta"].values())
    add_row(
        "ALL",
        "ALL",
        "scalar",
        "(scalar)",
        [r for r in data["stats_rows"] if r["column_kind"] == "scalar"],
        n_patients,
    )
    for group in GROUP_NAMES:
        grp = [r for r in data["stats_rows"] if r["column_kind"] == "readout" and r["readout_group"] == group]
        if grp:
            add_row("ALL", "ALL", "readout", group, grp, n_patients)
    return rows


# --------------------------------------------------------------------------- #
# 图
# --------------------------------------------------------------------------- #
def fig_field_presence(data: dict) -> list[dict]:
    registry = data["registry"]
    datasets = data["datasets"]
    field_rows = [r for r in registry if r["role"] == "field"]
    presence: dict[str, set] = defaultdict(set)
    category: dict[str, str] = {}
    for row in field_rows:
        presence[row["field_path"]].add(row["dataset"])
        category[row["field_path"]] = row["category"]
    paths = sorted(
        presence,
        key=lambda p: (
            CATEGORY_ORDER.index(category[p]) if category[p] in CATEGORY_ORDER else 99,
            -len(presence[p]),
            p,
        ),
    )
    rows: list[dict] = []
    matrix = np.zeros((len(paths), len(datasets)), dtype=int)
    for i, path in enumerate(paths):
        row = {
            "field_path": path,
            "category": category[path],
            "presence_count": len(presence[path]),
        }
        for j, dataset in enumerate(datasets):
            present = 1 if dataset in presence[path] else 0
            matrix[i, j] = present
            row[dataset] = present
        rows.append(row)
    write_csv(FIGS / "fig_field_presence_heatmap.csv", rows)

    fig = plt.figure(figsize=(15, 24))
    gs = fig.add_gridspec(1, 3, width_ratios=[0.18, 10, 0.55], wspace=0.015)
    ax_cat = fig.add_subplot(gs[0, 0])
    ax = fig.add_subplot(gs[0, 1])
    ax_cnt = fig.add_subplot(gs[0, 2])

    cat_codes = np.array([[CATEGORY_ORDER.index(category[p]) if category[p] in CATEGORY_ORDER else 4] for p in paths])
    cat_cmap = ListedColormap([CATEGORY_COLORS[c] for c in CATEGORY_ORDER])
    ax_cat.imshow(cat_codes, aspect="auto", cmap=cat_cmap, vmin=-0.5, vmax=len(CATEGORY_ORDER) - 0.5, interpolation="nearest")
    ax_cat.set_xticks([])
    ax_cat.set_yticks([])
    for spine in ax_cat.spines.values():
        spine.set_visible(False)
    for i in range(1, len(paths)):
        if category[paths[i]] != category[paths[i - 1]]:
            ax_cat.axhline(i - 0.5, color=SURFACE, linewidth=1.5)
            ax.axhline(i - 0.5, color=SURFACE, linewidth=1.5)

    ax.imshow(matrix, aspect="auto", cmap=ListedColormap([LIGHT, BLUE]), interpolation="nearest")
    ax.set_yticks(range(len(paths)))
    labels = []
    for path in paths:
        label = path if len(path) <= 58 else path[:55] + "…"
        labels.append(label)
    ax.set_yticklabels(labels, fontsize=4.6)
    ax.set_xticks(range(len(datasets)))
    ax.set_xticklabels(datasets, rotation=90, fontsize=7)
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_title(
        f"字段路径在 {len(datasets)} 个 TCGA 癌种中的存在性（role=field，{len(paths)} 条去重路径）",
        fontsize=14,
        loc="left",
        pad=12,
    )

    counts = [len(presence[p]) for p in paths]
    ax_cnt.barh(range(len(paths)), counts, color=BLUE_LIGHT, height=0.85)
    ax_cnt.set_ylim(len(paths) - 0.5, -0.5)
    ax_cnt.set_xlim(0, len(datasets))
    ax_cnt.set_yticks([])
    ax_cnt.set_xticks([0, 16, 32])
    ax_cnt.tick_params(labelsize=7, length=0)
    for side in ("top", "right", "left"):
        ax_cnt.spines[side].set_visible(False)
    ax_cnt.set_xlabel("出现癌种数", fontsize=8)
    ax_cnt.set_title("计数", fontsize=9, loc="left")

    # 图例（类别色带）放到整图底部，避免与数据集标签重叠
    handles = [Patch(color=CATEGORY_COLORS[c], label=CATEGORY_LABELS[c]) for c in CATEGORY_ORDER if c]
    ax.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.028),
        ncol=4,
        fontsize=10,
        handlelength=1.0,
    )
    save_fig(fig, FIGS / "fig_field_presence_heatmap.png")
    return rows


def fig_coverage_distribution(data: dict) -> None:
    registry = data["registry"]
    stats_cov = {
        (r["dataset"], r["field"]): float(r["coverage"])
        for r in data["stats_rows"]
        if r["column_kind"] == "scalar"
    }

    def cov_value(row: dict) -> float:
        return stats_cov.get((row["dataset"], row["field_path"]), float(row["coverage"]))

    scalar_fields = [
        r
        for r in registry
        if r["role"] == "field" and r["field_path"] not in GROUP_NAMES and r["category"] != ""
    ]
    series = {
        "formal_dp": [cov_value(r) for r in scalar_fields if r["in_formal_dp_pool"] == "True"],
        "research_M_only": [
            cov_value(r)
            for r in scalar_fields
            if r["in_research_pool"] == "True" and r["in_formal_dp_pool"] == "False"
        ],
        "outside_pool": [cov_value(r) for r in scalar_fields if r["in_research_pool"] == "False"],
    }
    bins = np.linspace(0, 1, 41)
    hist_rows: list[dict] = []
    for name, values in series.items():
        counts, edges = np.histogram(values, bins=bins)
        for left, right, count in zip(edges[:-1], edges[1:], counts):
            hist_rows.append(
                {
                    "series": name,
                    "coverage_source": "snapshot_r3r4_where_available_else_registry",
                    "bin_left": fmt(float(left), 4),
                    "bin_right": fmt(float(right), 4),
                    "count": int(count),
                }
            )
    write_csv(FIGS / "fig_coverage_distribution_hist.csv", hist_rows)

    by_cancer: list[dict] = []
    for dataset in data["datasets"]:
        cov = [
            cov_value(r)
            for r in scalar_fields
            if r["dataset"] == dataset and r["in_formal_dp_pool"] == "True"
        ]
        if not cov:
            continue
        by_cancer.append(
            {
                "dataset": dataset,
                "coverage_source": "snapshot_r3r4",
                "n_units": len(cov),
                "median": fmt(float(np.median(cov))),
                "p25": fmt(float(np.percentile(cov, 25))),
                "p75": fmt(float(np.percentile(cov, 75))),
                "mean": fmt(float(np.mean(cov))),
            }
        )
    by_cancer.sort(key=lambda r: float(r["median"]))
    write_csv(FIGS / "fig_coverage_distribution_by_cancer.csv", by_cancer)

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(15, 6.2), gridspec_kw={"width_ratios": [1.05, 1.25]}
    )
    colors = {"formal_dp": BLUE, "research_M_only": AMBER, "outside_pool": GRAY}
    labels = {
        "formal_dp": f"正式 D/P 标量（n={len(series['formal_dp'])}）",
        "research_M_only": f"研究 M 标量（n={len(series['research_M_only'])}）",
        "outside_pool": f"池外标量（n={len(series['outside_pool'])}）",
    }
    for name in ("outside_pool", "research_M_only", "formal_dp"):
        ax1.hist(
            series[name],
            bins=bins,
            histtype="stepfilled",
            alpha=0.55 if name != "formal_dp" else 0.75,
            color=colors[name],
            label=labels[name],
            linewidth=1.2,
        )
    ax1.set_xlim(0, 1)
    ax1.set_xlabel("实值覆盖率 observed / split_patients")
    ax1.set_ylabel("字段单元数")
    ax1.set_title("覆盖率分布", loc="left", fontsize=11)
    ax1.legend(fontsize=8)
    clean_axes(ax1, "y")

    y = np.arange(len(by_cancer))
    med = np.array([float(r["median"]) for r in by_cancer])
    lo = np.array([float(r["p25"]) for r in by_cancer])
    hi = np.array([float(r["p75"]) for r in by_cancer])
    ax2.hlines(y, lo, hi, color=GRID, linewidth=3)
    ax2.scatter(med, y, color=BLUE, s=22, zorder=3)
    ax2.set_yticks(y)
    ax2.set_yticklabels([r["dataset"] for r in by_cancer], fontsize=7)
    ax2.set_xlim(0, 1.02)
    ax2.set_xlabel("每癌种正式池标量覆盖率（点=中位，线=P25–P75）")
    ax2.set_title("逐癌种正式池覆盖率", loc="left", fontsize=11)
    overall = np.median([cov_value(r) for r in scalar_fields if r["in_formal_dp_pool"] == "True"])
    ax2.axvline(overall, color=RED, linewidth=1.0, linestyle="--", alpha=0.8)
    ax2.text(overall, len(by_cancer) - 0.2, f" 合计中位 {overall:.2%}", color=RED, fontsize=8, va="top")
    clean_axes(ax2, "x")

    fig.suptitle(
        "正式池标量字段覆盖率整体较高，注册全集与池外字段呈长尾分布",
        fontsize=13,
        x=0.01,
        ha="left",
        y=1.02,
    )
    save_fig(fig, FIGS / "fig_coverage_distribution.png")


def fig_record_composition(data: dict) -> None:
    registry = data["registry"]
    stats_rows = data["stats_rows"]
    rows: list[dict] = []

    def add(scope: str, dataset: str, obs: int, ph: int, miss: int) -> None:
        total = obs + ph + miss
        rows.append(
            {
                "scope": scope,
                "dataset": dataset,
                "observed": obs,
                "placeholder": ph,
                "missing": miss,
                "total_cells": total,
                "observed_ratio": fmt(obs / total if total else None),
                "placeholder_ratio": fmt(ph / total if total else None),
                "missing_ratio": fmt(miss / total if total else None),
            }
        )

    for dataset in data["datasets"]:
        sub = [
            r
            for r in registry
            if r["dataset"] == dataset
            and r["role"] == "field"
            and r["field_path"] not in GROUP_NAMES
            and r["category"] != ""
        ]
        add(
            "registry_scalar_fields",
            dataset,
            sum(to_int(r["observed_patients"]) for r in sub),
            sum(to_int(r["placeholder_patients"]) for r in sub),
            sum(to_int(r["missing_patients"]) for r in sub),
        )
        sub_stats = [r for r in stats_rows if r["dataset"] == dataset]
        obs = ph = miss = 0
        for r in sub_stats:
            freq = json.loads(r["r_three_state_frequency"])
            obs += to_int(freq.get("observed"))
            ph += to_int(freq.get("placeholder"))
            miss += to_int(freq.get("missing"))
        add("research_columns", dataset, obs, ph, miss)
    write_csv(FIGS / "fig_record_composition.csv", rows)

    datasets = data["datasets"]
    fig, axes = plt.subplots(1, 2, figsize=(16, 8.6), sharey=True)
    colors = [BLUE, AMBER, GRID]
    names = ["observed", "placeholder", "missing"]
    labels = ["实值 observed", "占位词 placeholder", "缺失 missing"]
    for ax, scope, title in zip(
        axes,
        ["registry_scalar_fields", "research_columns"],
        ["注册标量字段（role=field，排除组逻辑行）", "研究池编码列（850 标量 + 780 读出列）"],
    ):
        sub = [r for r in rows if r["scope"] == scope]
        order = [d for d in datasets if any(r["dataset"] == d for r in sub)]
        y = np.arange(len(order))
        left = np.zeros(len(order))
        for key, color, label in zip(names, colors, labels):
            vals = np.array(
                [
                    float(next(r[key + "_ratio"] for r in sub if r["dataset"] == d))
                    for d in order
                ]
            )
            ax.barh(y, vals, left=left, color=color, height=0.78, label=label)
            left += vals
        ax.set_yticks(y)
        ax.set_yticklabels(order, fontsize=8)
        ax.set_xlim(0, 1)
        ax.set_xlabel("患者×列状态占比")
        ax.set_title(title, loc="left", fontsize=11)
        ax.invert_yaxis()
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
        ax.grid(True, axis="x", alpha=0.5, color=GRID)
        ax.tick_params(length=0)
    handles, labs = axes[0].get_legend_handles_labels()
    fig.legend(handles, labs, loc="lower center", ncol=3, fontsize=9, bbox_to_anchor=(0.5, -0.01))
    fig.suptitle(
        "记录组成以实值与缺失为主，占位词在各层占比均不超过 4%",
        fontsize=13,
        x=0.01,
        ha="left",
        y=1.01,
    )
    save_fig(fig, FIGS / "fig_record_composition.png")


def fig_constant_near_constant(value_rows: list[dict]) -> None:
    def part(row: dict) -> str:
        if row["v_empty"] == "True":
            return "V 空（0 唯一值）"
        if row["v_constant"] == "True" and row["r_variable_three"] == "True":
            return "V 恒定 · R 变化"
        if row["v_constant"] == "True" and row["r_variable_three"] == "False":
            return "V 恒定 · R 恒定"
        if row["near_constant_95"] == "True":
            return "近常数 · 非恒定"
        return "其余（有明显变异）"

    order = ["V 空（0 唯一值）", "V 恒定 · R 变化", "V 恒定 · R 恒定", "近常数 · 非恒定", "其余（有明显变异）"]
    rows: list[dict] = []
    for category in order:
        for kind in ("scalar", "readout"):
            n = sum(
                1
                for r in value_rows
                if part(r) == category and r["column_kind"] == kind
            )
            rows.append({"partition": category, "column_kind": kind, "n_columns": n})
    # 重叠口径计数
    overlap_rows = [
        {
            "metric": "v_unique_lt2",
            "n_columns": sum(1 for r in value_rows if r["v_unique_lt2"] == "True"),
            "definition": "V 唯一数 < 2（含 V 空与 V 恒定）",
        },
        {
            "metric": "v_constant",
            "n_columns": sum(1 for r in value_rows if r["v_constant"] == "True"),
            "definition": "V 唯一数 = 1",
        },
        {
            "metric": "mode_ratio_gt_0.95",
            "n_columns": sum(1 for r in value_rows if r["near_constant_95"] == "True"),
            "definition": "实值众数比例 > 95%（含 V 恒定）",
        },
        {
            "metric": "v_constant_r_variable",
            "n_columns": sum(1 for r in value_rows if r["v_constant_r_variable"] == "True"),
            "definition": "V 恒定且三态 R 变化",
        },
        {
            "metric": "v_r_both_constant",
            "n_columns": sum(1 for r in value_rows if r["v_r_both_constant"] == "True"),
            "definition": "V 恒定且三态 R 恒定",
        },
    ]
    write_csv(FIGS / "fig_constant_near_constant.csv", rows)
    write_csv(FIGS / "fig_constant_near_constant_overlap.csv", overlap_rows)

    fig, ax = plt.subplots(figsize=(11, 5.8))
    y = np.arange(len(order))
    scalar = np.array([next(r["n_columns"] for r in rows if r["partition"] == c and r["column_kind"] == "scalar") for c in order])
    readout = np.array([next(r["n_columns"] for r in rows if r["partition"] == c and r["column_kind"] == "readout") for c in order])
    ax.barh(y, scalar, color=BLUE, height=0.68, label="标量列")
    ax.barh(y, readout, left=scalar, color=AMBER, height=0.68, label="读出列")
    for i in range(len(order)):
        total = scalar[i] + readout[i]
        ax.text(total + 8, i, f"{total}", va="center", fontsize=9, color=INK)
    ax.set_yticks(y)
    ax.set_yticklabels(order, fontsize=10)
    ax.invert_yaxis()
    ax.set_xlabel("列数")
    ax.set_xlim(0, max(scalar + readout) * 1.18)
    ax.legend(loc="lower right", fontsize=9)
    clean_axes(ax, "x")
    ax.set_title(
        "1,630 个研究列中 380 列 V 恒定、545 列实值众数比例超过 95%",
        fontsize=13,
        loc="left",
        pad=12,
    )
    save_fig(fig, FIGS / "fig_constant_near_constant.png")


def fig_readout_group(data: dict, readout_table: list[dict]) -> None:
    rows = [r for r in readout_table if r["scope"] == "ALL" and r["column_kind"] == "readout"]
    rows.sort(key=lambda r: -int(r["n_columns"]))
    csv_rows = [
        {
            "group": r["group"],
            "group_label": r["group_label"],
            "n_columns": r["n_columns"],
            "n_supported_columns": r["n_supported_columns"],
            "n_unsupported_columns": r["n_unsupported_columns"],
            "supported_ratio": r["supported_ratio"],
            "support_median": r["support_median"],
            "support_min": r["support_min"],
            "support_max": r["support_max"],
            "v_observed_sum": r["v_observed_sum"],
        }
        for r in rows
    ]
    write_csv(FIGS / "fig_readout_group_distribution.csv", csv_rows)

    fig, ax = plt.subplots(figsize=(11, 6.0))
    y = np.arange(len(rows))
    supported = np.array([int(r["n_supported_columns"]) for r in rows])
    unsupported = np.array([int(r["n_unsupported_columns"]) for r in rows])
    ax.barh(y, supported, color=BLUE, height=0.66, label="有支持列（v_observed>0）")
    ax.barh(y, unsupported, left=supported, color=LIGHT, height=0.66, label="无支持列")
    for i, r in enumerate(rows):
        total = int(r["n_columns"])
        ratio = float(r["supported_ratio"]) if r["supported_ratio"] else 0.0
        ax.text(total + 3, i, f"{total} 列，支持 {ratio:.0%}", va="center", fontsize=8.5, color=INK)
    ax.set_yticks(y)
    ax.set_yticklabels([r["group_label"] for r in rows], fontsize=9.5)
    ax.invert_yaxis()
    ax.set_xlabel("读出列数")
    ax.set_xlim(0, max(np.array([int(r["n_columns"]) for r in rows])) * 1.28)
    ax.legend(loc="lower right", fontsize=9)
    clean_axes(ax, "x")
    ax.set_title(
        "读出列集中在病理、治疗与其他临床属性三组，组内有支持列占比差异明显",
        fontsize=13,
        loc="left",
        pad=12,
    )
    save_fig(fig, FIGS / "fig_readout_group_distribution.png")


# --------------------------------------------------------------------------- #
# 表 8：研究列覆盖率（1,630 列，snapshot 口径）
# --------------------------------------------------------------------------- #
def build_research_column_coverage(data: dict) -> list[dict]:
    registry = {(r["dataset"], r["field_path"]): r for r in data["registry"]}
    pool_group = {
        (r["dataset"], r["field_path"]): r
        for r in data["research"]
        if r["field_path"] in GROUP_NAMES
    }
    rows: list[dict] = []
    for stats in data["stats_rows"]:
        dataset = stats["dataset"]
        field = stats["field"]
        kind = stats["column_kind"]
        group = stats["readout_group"] if kind == "readout" else ""
        ref = registry.get((dataset, field)) if kind == "scalar" else pool_group.get((dataset, group))
        if ref is None:
            raise KeyError(f"no pool reference for {dataset} {field}")
        freq = json.loads(stats["r_three_state_frequency"])
        n = to_int(stats["n_patients"])
        obs = to_int(freq.get("observed"))
        ph = to_int(freq.get("placeholder"))
        miss = to_int(freq.get("missing"))
        rows.append(
            {
                "dataset": dataset,
                "field": field,
                "column_kind": kind,
                "group": group,
                "group_label": GROUP_LABELS.get(group, ""),
                "category": stats["category"],
                "in_formal_dp_pool": ref["in_formal_dp_pool"],
                "in_research_pool": ref["in_research_pool"],
                "n_patients": n,
                "observed_patients": obs,
                "placeholder_patients": ph,
                "missing_patients": miss,
                "observed_ratio": fmt(obs / n if n else None),
                "placeholder_ratio": fmt(ph / n if n else None),
                "missing_ratio": fmt(miss / n if n else None),
                "coverage": fmt(obs / n if n else None),
                "support_n": obs,
                "support_basis": "V",
                "r_state_frequency": stats["r_state_frequency"],
                "r_three_state_frequency": stats["r_three_state_frequency"],
                "composition_source": "snapshot_r3r4",
            }
        )
    return rows


# --------------------------------------------------------------------------- #
# 报告与 manifest
# --------------------------------------------------------------------------- #
def _content_cell_composition(stats_rows: list[dict], keys: set[tuple[str, str]]) -> dict:
    cells = 0
    freq = Counter()
    n_units = 0
    for row in stats_rows:
        if row["column_kind"] != "scalar":
            continue
        if (row["dataset"], row["field"]) not in keys:
            continue
        n_units += 1
        cells += to_int(row["n_patients"])
        f = json.loads(row["r_three_state_frequency"])
        for k, v in f.items():
            freq[k] += v
    return {
        "units": n_units,
        "cells": cells,
        "observed": freq["observed"],
        "placeholder": freq["placeholder"],
        "missing": freq["missing"],
        "obs_ratio": freq["observed"] / cells if cells else 0,
        "ph_ratio": freq["placeholder"] / cells if cells else 0,
        "miss_ratio": freq["missing"] / cells if cells else 0,
    }


def _cell_composition(rows: list[dict]) -> dict:
    split = sum(to_int(r.get("split_patients")) for r in rows)
    obs = sum(to_int(r.get("observed_patients")) for r in rows)
    ph = sum(to_int(r.get("placeholder_patients")) for r in rows)
    miss = sum(to_int(r.get("missing_patients")) for r in rows)
    return {
        "units": len(rows),
        "cells": split,
        "observed": obs,
        "placeholder": ph,
        "missing": miss,
        "obs_ratio": obs / split if split else 0,
        "ph_ratio": ph / split if split else 0,
        "miss_ratio": miss / split if split else 0,
    }


def build_report(
    data: dict,
    validation: dict,
    coverage_rows: list[dict],
    cross_rows: list[dict],
    mismatches: list[dict],
    value_rows: list[dict],
    value_summary: list[dict],
    constant_rows: list[dict],
    temporal_rows: list[dict],
    alias_rows: list[dict],
    readout_table: list[dict],
    presence_rows: list[dict],
    p2_diffs: list[dict],
) -> str:
    registry = data["registry"]
    datasets = data["datasets"]
    stats_rows = data["stats_rows"]
    scalars = [r for r in stats_rows if r["column_kind"] == "scalar"]
    readouts = [r for r in stats_rows if r["column_kind"] == "readout"]

    scalar_field_units = [
        r
        for r in registry
        if r["role"] == "field" and r["field_path"] not in GROUP_NAMES and r["category"] != ""
    ]
    formal_scalar_units = [
        r
        for r in registry
        if r["in_formal_dp_pool"] == "True" and r["field_path"] not in GROUP_NAMES
    ]
    research_scalar_units = [
        r
        for r in registry
        if r["in_research_pool"] == "True" and r["field_path"] not in GROUP_NAMES
    ]
    comp_all = _cell_composition(scalar_field_units)
    comp_formal_registry = _cell_composition(formal_scalar_units)
    comp_formal = _content_cell_composition(
        stats_rows, {(r["dataset"], r["field_path"]) for r in formal_scalar_units}
    )
    research_cells = 0
    research_freq = Counter()
    for r in stats_rows:
        freq = json.loads(r["r_three_state_frequency"])
        for k, v in freq.items():
            research_freq[k] += v
        research_cells += to_int(r["n_patients"])
    research_obs = research_freq["observed"] / research_cells
    research_ph = research_freq["placeholder"] / research_cells
    research_miss = research_freq["missing"] / research_cells

    scalar_cells = sum(to_int(r["n_patients"]) for r in scalars)
    scalar_freq = Counter()
    for r in scalars:
        freq = json.loads(r["r_three_state_frequency"])
        for k, v in freq.items():
            scalar_freq[k] += v
    readout_cells = sum(to_int(r["n_patients"]) for r in readouts)
    readout_freq = Counter()
    for r in readouts:
        freq = json.loads(r["r_three_state_frequency"])
        for k, v in freq.items():
            readout_freq[k] += v

    def n_flag(rows, key):
        return sum(1 for r in rows if r[key] == "True")

    v_empty = n_flag(value_rows, "v_empty")
    v_const = n_flag(value_rows, "v_constant")
    near = n_flag(value_rows, "near_constant_95")
    v_const_r_var = n_flag(value_rows, "v_constant_r_variable")
    both_const = n_flag(value_rows, "v_r_both_constant")
    v_observed = sum(r["v_observed"] for r in value_rows)

    presence_counts = Counter(r["presence_count"] for r in presence_rows)
    all_present = sum(1 for r in presence_rows if r["presence_count"] == len(datasets))
    single_present = sum(1 for r in presence_rows if r["presence_count"] == 1)

    temporal_post = sum(1 for r in temporal_rows if r["v_post_landmark_only"] == "True")
    temporal_r_usable = sum(
        1 for r in temporal_rows if r["r_usable_with_v_post_landmark_only"] == "True"
    )
    temporal_r_usable_formal = sum(
        1
        for r in temporal_rows
        if r["r_usable_with_v_post_landmark_only"] == "True" and r["in_formal_dp_pool"] == "True"
    )

    alias_formal = sum(1 for r in alias_rows if r["formal_alias_unit"] == "True")
    alias_missing = sum(1 for r in alias_rows if r["alias_copy_status"] == "not_present_not_copied")

    readout_all = {r["group"]: r for r in readout_table if r["scope"] == "ALL" and r["column_kind"] == "readout"}
    scalar_all = next(
        r for r in readout_table if r["scope"] == "ALL" and r["column_kind"] == "scalar"
    )

    def table(rows: list[dict], cols: list[str]) -> str:
        lines = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
        for row in rows:
            lines.append("| " + " | ".join(str(row.get(c, "")) for c in cols) + " |")
        return "\n".join(lines)

    key_rows = [
        {"metric": "癌种数", "value": len(datasets), "basis": "排除 PCPG"},
        {"metric": "固定 split 患者", "value": f"{sum(m['patients'] for m in data['snap_meta'].values()):,}", "basis": "快照 patients"},
        {"metric": "事件数", "value": f"{validation['events']:,}", "basis": "快照 labels"},
        {"metric": "端点", "value": "24 OS + 8 PFI", "basis": "快照 provenance"},
        {"metric": "注册单元", "value": f"{len(registry):,}", "basis": "field_registry.csv"},
        {"metric": "去重字段路径", "value": EXPECT["unique_paths"], "basis": "role=field 去重"},
        {"metric": "本地路径单元", "value": f"{EXPECT['local_path_units']:,}", "basis": "field_scale_summary 合计"},
        {"metric": "正式 D/P 池", "value": "843（D 754 / P 89）", "basis": "formal_dp_pool.csv"},
        {"metric": "研究池", "value": "971（D 754 / P 89 / M 128）", "basis": "research_pool.csv"},
        {"metric": "研究池展开列", "value": "1,630（850 标量 + 780 读出列）", "basis": "r3r4 stats"},
        {"metric": "注册 role=field 标量状态", "value": f"{comp_all['obs_ratio']:.1%} 实值 / {comp_all['ph_ratio']:.1%} 占位 / {comp_all['miss_ratio']:.1%} 缺失", "basis": f"{comp_all['units']:,} 单元（registry 计数）"},
        {"metric": "正式池标量状态", "value": f"{comp_formal['obs_ratio']:.1%} / {comp_formal['ph_ratio']:.1%} / {comp_formal['miss_ratio']:.1%}", "basis": f"{comp_formal['units']:,} 个标量单元（snapshot 口径；另 121 个组逻辑单元）"},
        {"metric": "研究编码列状态", "value": f"{research_obs:.1%} / {research_ph:.1%} / {research_miss:.1%}", "basis": f"{len(stats_rows):,} 列"},
        {"metric": "V 恒定 / 众数>95%", "value": f"{v_const} / {near}", "basis": "1,630 列"},
        {"metric": "V 恒定且 R 变化 / V、R 均恒定", "value": f"{v_const_r_var} / {both_const}", "basis": "1,630 列"},
        {"metric": "V 仅诊断后可用", "value": f"{temporal_post} 注册单元", "basis": "field_registry"},
        {"metric": "别名行 / 正式池别名单元", "value": f"{len(alias_rows)} / {alias_formal}", "basis": "alias_registry"},
        {"metric": "存在性", "value": f"{all_present} 条路径见于全部 {len(datasets)} 癌种；{single_present} 条仅见 1 个癌种", "basis": "333 条 role=field 路径"},
    ]

    group_rows = []
    for group in GROUP_NAMES:
        r = readout_all.get(group)
        if r:
            group_rows.append(
                {
                    "group": group,
                    "n_columns": r["n_columns"],
                    "n_supported": r["n_supported_columns"],
                    "supported_ratio": r["supported_ratio"],
                    "support_median": r["support_median"],
                    "support_range": f"{r['support_min']}–{r['support_max']}",
                }
            )

    discrepancy_rows = [
        {
            "item": "r_post_landmark_only 列",
            "finding": "registry 无此列；temporal_availability.csv 中 r_post_landmark_only 为派生列（=temporal_status==post_landmark_only），并以 is_derived 标注；v_post_landmark_only 直接保留",
            "affected": f"{temporal_post} 个注册单元",
            "handling": "表中注明派生；不冒充源列",
        },
        {
            "item": "注册表与内容快照三态计数",
            "finding": "850 个研究标量中 84 个单元计数不同，涉及 8 个 AJCC 分期/分级字段；registry 将 MX/TX/NX 等记为占位，snapshot/r3r4 记为 observed",
            "affected": "84/850 单元（8 个字段）",
            "handling": "以 snapshots/research_content_fix2 为记录状态权威；coverage_composition 同时列 registry 与 snapshot 两套计数，逐项列于 state_crosscheck",
        },
        {
            "item": "P2_语义处理效果_20261212.csv 与 r3r4 stats",
            "finding": "P2 表 treatment_event 202/194、molecular_lab 48/48；r3r4 no_parent stats 为 214/203、52/52；5 个数据集有差异",
            "affected": f"{len(p2_diffs)} 个数据集×组",
            "handling": "以 r3r4_readout_no_parent 为当前列口径；P2 表按旧版保留，不作删除",
        },
        {
            "item": "注册计数层级",
            "finding": "5,067 个注册单元与 4,779 个本地路径单元不是同一计数维度；逐数据集 local+container+derived 与 registry 行数存在 −2..+2 的核算差异",
            "affected": "24 个数据集",
            "handling": "两个数字分别按 inventory.json 口径复算通过；不据此改数",
        },
    ]

    md = []
    md.append("# 实验一：字段与数据统计（2026-12-12 新口径重跑）\n")
    md.append(
        "> **结论式摘要**：本报告覆盖 32 个 TCGA 癌种（排除 PCPG）、10,494 名固定 split 患者"
        f"（24 OS + 8 PFI，{validation['events']:,} 个事件）；字段注册 5,067 个癌种×字段单元"
        "（去重 333 条路径、本地路径单元 4,779）；正式 D/P 池 843（D 754 / P 89），研究池 971"
        "（另 M 128），展开为 1,630 个研究列（850 标量 + 780 读出列）。"
        f"注册 role=field 标量状态为 {comp_all['obs_ratio']:.1%} 实值 / {comp_all['ph_ratio']:.1%} 占位 / "
        f"{comp_all['miss_ratio']:.1%} 缺失；正式池为 {comp_formal['obs_ratio']:.1%} / "
        f"{comp_formal['ph_ratio']:.1%} / {comp_formal['miss_ratio']:.1%}。"
        f"1,630 列中 V 恒定 {v_const} 列（其中 {v_const_r_var} 列三态 R 有变化、{both_const} 列 R 也恒定），"
        f"实值众数比例 >95% 共 {near} 列；{temporal_post} 个注册单元的 V 仅诊断后可用。"
        "旧 12 癌种/5,032 患者、441/511 池与 CONCH 提示词口径只作历史对照。\n"
    )

    md.append("### 主要结果表\n")
    md.append(table(key_rows, ["metric", "value", "basis"]))
    md.append("")

    md.append("## 1. 数据、对象与口径\n")
    md.append("| 项目 | 设置 |\n|---|---|")
    md.append("| 队列 | 32 个 TCGA 癌种（排除 PCPG）；每癌种按配置端点使用实际标签：24 OS、8 PFI（BRCA、DLBC、LGG、PRAD、READ、TGCT、THCA、THYM） |")
    md.append("| 患者与折 | 固定 split 10,494 人，来自 `snapshots/research_content_fix2` 的 patients/labels/folds；未按字段覆盖换人或重分折 |")
    md.append("| 字段注册 | `inventory_content_fix2/field_registry.csv`：5,067 个癌种×字段单元；去重 333 条 role=field 路径；本地路径单元 4,779（`field_scale_summary.csv` 合计，与 `inventory.json` 一致） |")
    md.append("| 研究单位 | 直接字段＝标量列；对象族＝患者级语义读出列（一列＝一个组件×身份）；组只是读出列名单，不是分析单位 |")
    md.append("| 研究池展开 | 971 个研究池单元 = 850 个标量 + 121 个组逻辑单元；121 个组逻辑单元展开为 780 个读出列，总计 1,630 列 |")
    md.append("| 记录状态 | 三态 observed / placeholder / missing；850 个研究标量的内容状态以 `snapshots/research_content_fix2`（经 r3r4 stats 三态投影）为准；registry 计数并列供核对 |")
    md.append("| 时间 | landmark_0；`v_post_landmark_only` 直接来自 registry；`r_post_landmark_only` 源列不存在，按 `temporal_status==post_landmark_only` 派生并标注 |")
    md.append("| 统计边界 | 只描述输入数据；不训练模型、不计算 C/删除损失/SHAP，不使用 GPU |")
    md.append("")

    md.append("## 2. 主要结果\n")
    md.append("### 2.1 读出列按组\n")
    md.append(table(group_rows, ["group", "n_columns", "n_supported", "supported_ratio", "support_median", "support_range"]))
    md.append("")
    md.append(
        "说明：标量列另有 850 列，合计有支持列 849 列（`v_observed>0`），支持人数中位 "
        f"{scalar_all['support_median']}（范围 {scalar_all['support_min']}–{scalar_all['support_max']}）。"
        "组内“有支持列”按研究池 1,630 列逐列统计；组逻辑行本身不是患者级分析单位。\n"
    )
    md.append("### 2.2 覆盖率与记录组成\n")
    md.append(
        f"- 注册 role=field 标量：{comp_all['units']:,} 个单元、{comp_all['cells']:,} 个患者×字段格；"
        f"实值 {comp_all['observed']:,}（{comp_all['obs_ratio']:.1%}）、占位词 {comp_all['placeholder']:,}"
        f"（{comp_all['ph_ratio']:.1%}）、缺失 {comp_all['missing']:,}（{comp_all['miss_ratio']:.1%}）。"
    )
    md.append(
        f"- 正式 D/P 池标量：{comp_formal['units']:,} 个单元；snapshot 口径实值 {comp_formal['obs_ratio']:.1%}、"
        f"占位词 {comp_formal['ph_ratio']:.1%}、缺失 {comp_formal['miss_ratio']:.1%}；覆盖率中位 "
        f"{np.median([float(r['coverage']) for r in stats_rows if r['column_kind'] == 'scalar' and (r['dataset'], r['field']) in {(x['dataset'], x['field_path']) for x in formal_scalar_units}]):.1%}。"
        f"registry 计数为 {comp_formal_registry['obs_ratio']:.1%} / {comp_formal_registry['ph_ratio']:.1%} / "
        f"{comp_formal_registry['miss_ratio']:.1%}，差异来自 84 个 AJCC/分级字段的 MX/TX/NX 占位判定（见第 6 节）。"
    )
    md.append(
        f"- 研究编码列：{len(stats_rows):,} 列、{research_cells:,} 个患者×列格；实值 {research_obs:.1%}、"
        f"占位词 {research_ph:.1%}、缺失 {research_miss:.1%}。标量列实值 {scalar_freq['observed']/scalar_cells:.1%}、"
        f"缺失 {scalar_freq['missing']/scalar_cells:.1%}；读出列实值 {readout_freq['observed']/readout_cells:.1%}、"
        f"缺失 {readout_freq['missing']/readout_cells:.1%}。"
    )
    md.append("")
    md.append("### 2.3 取值变异与常数/近常数\n")
    md.append(
        f"- 1,630 个研究列中：V 空（唯一数 0）{v_empty} 列；V 恒定（唯一数 1）{v_const} 列；"
        f"实值众数比例 >95% 共 {near} 列；V 恒定且三态 R 变化 {v_const_r_var} 列；V、R 都恒定 {both_const} 列。"
    )
    md.append(
        "- 这些只是描述清单，不是删除阈值；V 恒定但 R 变化的列保留记录状态研究资格。"
    )
    md.append("")
    md.append("### 2.4 时间可得性与别名\n")
    md.append(
        f"- `v_post_landmark_only=True`：{temporal_post} 个注册单元（全部 observed=0）；其中 R 在 T0 可用且 V 仅诊断后 "
        f"{temporal_r_usable} 个单元，正式池内 {temporal_r_usable_formal} 个（TCGA-OV `diagnoses[].ajcc_pathologic_m`）。"
    )
    md.append(
        f"- 别名登记 {len(alias_rows)} 行：32 个 `diagnoses[].age_at_diagnosis`（canonical=`demographic.age_at_index`，"
        f"作为自有字段保留、未合并，正式池别名单元 {alias_formal} 个）；32 个 `gender` 在 raw JSON 不存在、未复制。"
    )
    md.append("")
    md.append("### 2.5 字段存在性\n")
    md.append(
        f"- 333 条 role=field 路径中，{all_present} 条见于全部 32 癌种，{single_present} 条仅见于 1 个癌种；"
        "其余路径按癌种呈长尾分布（详见存在性热图与矩阵 CSV）。"
    )
    md.append("")

    md.append("## 3. 表清单\n")
    md.append("| 表 | 行数 | 内容 |\n|---|---|---|")
    md.append(f"| `tables/per_cancer_registry_summary.csv` | {len(build_per_cancer_summary(data))} | 每癌种注册单元、D/P/M/O 分类、role 分布、正式/研究池、split 患者与事件、展开列 |")
    md.append(f"| `tables/coverage_composition.csv` | {len(coverage_rows):,} | 癌种×字段实值/占位词/缺失人数与比例、support_n、coverage（主列：850 标量为 snapshot 口径，其余 registry）；registry_* 并列核对 |")
    md.append(f"| `tables/state_crosscheck_registry_vs_snapshot.csv` | {len(cross_rows):,} | 850 个研究标量的 registry 与 snapshot 三态逐项核对 |")
    md.append(f"| `tables/state_crosscheck_mismatches.csv` | {len(mismatches)} | 三态计数不一致的标量单元 |")
    md.append(f"| `tables/value_variation.csv` | {len(value_rows):,} | 1,630 列实值唯一数、众数比例、V/R 变异标志、数值摘要 |")
    md.append(f"| `tables/value_variation_summary.csv` | {len(value_summary)} | 按标量/读出列与分类汇总的变异计数 |")
    md.append(f"| `tables/value_variation_v_constant_r_variable.csv` | {v_const_r_var} | V 恒定但三态 R 变化的单列清单 |")
    md.append(f"| `tables/temporal_availability.csv` | {len(temporal_rows):,} | 注册单元时间可得性；`r_post_landmark_only` 为派生列并由 is_derived 标注 |")
    md.append(f"| `tables/temporal_availability_summary.csv` | 由脚本生成 | 按数据集与 temporal_status 汇总的状态组成 |")
    md.append(f"| `tables/alias_registry_view.csv` | {len(alias_rows)} | 别名 64 行，canonical/alias、池成员、是否复制 |")
    md.append("| `tables/pool_lists/formal_dp_pool.csv`、`research_pool.csv`、`pool_diff.csv` | 843 / 971 / 128 | 池文件整理副本 |")
    md.append("| `tables/pool_lists/pool_lists_summary.csv`、`pool_membership.csv` | 由脚本生成 | 池计数汇总与注册成员并集视图 |")
    md.append(f"| `tables/readout_columns_by_group.csv` | {len(readout_table)} | 按数据集×组统计读出列数、有支持列、支持人数分布；标量列单列 |")
    md.append("| `tables/research_column_coverage.csv` | 1,630 | 研究列逐列的 snapshot 三态人数、比例与覆盖率 |")
    md.append(f"| `tables/constant_near_constant.csv` | {len(constant_rows)} | V 空、V 恒定、近常数、V 恒定 R 变化、V/R 均恒定清单；注明非删除阈值 |")
    md.append("")

    md.append("## 4. 图清单\n")
    md.append("| 图 | 源 CSV | 内容 |\n|---|---|---|")
    md.append("| `figures/fig_field_presence_heatmap.png` | `fig_field_presence_heatmap.csv` | 333 条字段路径×32 癌种存在性热图，附类别色带与出现计数 |")
    md.append("| `figures/fig_coverage_distribution.png` | `fig_coverage_distribution_hist.csv`、`fig_coverage_distribution_by_cancer.csv` | 覆盖率分布直方图与逐癌种正式池覆盖率 |")
    md.append("| `figures/fig_record_composition.png` | `fig_record_composition.csv` | 注册标量字段与研究编码列的实值/占位/缺失堆叠组成 |")
    md.append("| `figures/fig_constant_near_constant.png` | `fig_constant_near_constant.csv`、`fig_constant_near_constant_overlap.csv` | 常数/近常数计数（分标量与读出列），附重叠口径计数 |")
    md.append("| `figures/fig_readout_group_distribution.png` | `fig_readout_group_distribution.csv` | 8 个读出组的列数与有支持列分布 |")
    md.append("")

    md.append("## 5. 校验结果\n")
    md.append(f"- 断言校验：{sum(1 for c in validation['checks'] if c['pass'])}/{len(validation['checks'])} 通过；失败 {len(validation['failed'])} 项。")
    if validation["failed"]:
        md.append("")
        md.append(table(validation["failed"], ["name", "expected", "actual", "source"]))
    md.append("- 关键断言：32 癌种、10,494 患者、formal 843（D 754/P 89）、research 971（D 754/P 89/M 128）、研究列 1,630（850 标量+780 读出列）、去重路径 333、本地路径单元 4,779。")
    md.append("- inventory.json 的 19 项汇总按定义复算全部一致；r3r4 每个数据集的 fields/v_empty/v_constant/snapshot_fields 与根 summary 的 stats_fields/readout_columns 全部一致；快照 fold 测试集并集与患者集合一致，事件数与端点同 `field_scale_summary.csv` 一致。")
    md.append("")

    md.append("## 6. 不一致与缺失项（逐项）\n")
    md.append(table(discrepancy_rows, ["item", "finding", "affected", "handling"]))
    md.append("")
    if p2_diffs:
        md.append("P2 表与 r3r4 stats 的逐数据集差异：\n")
        md.append(table(p2_diffs, ["dataset", "group", "p2_columns", "stats_columns", "p2_supported", "stats_supported"]))
        md.append("")
    md.append(
        "三态计数不一致的 8 个字段为：`diagnoses[].ajcc_pathologic_m`、`ajcc_pathologic_n`、`ajcc_pathologic_t`、"
        "`ajcc_clinical_m`、`ajcc_clinical_n`、`ajcc_clinical_t`、`ajcc_pathologic_stage`、`tumor_grade`。"
        "逐单元数值见 `tables/state_crosscheck_mismatches.csv`；未改数、未补齐。"
    )
    md.append("")

    md.append("## 7. 与旧口径的关系\n")
    md.append(
        "旧 12 癌种/5,032 患者、441/511 池、旧 268 个 bank 字段与 CONCH 提示词编码只作历史对照，"
        "不用于本报告的计数或图表。旧结果目录未被改动。本报告的 32 癌种/10,494 患者口径来自 "
        "`main_pipeline_32cancers_20261211` 内容快照与 `main_pipeline_reconnect_20261212` 读出统计。"
    )
    md.append("")

    md.append("## 8. 复跑\n")
    md.append("```bash\n/data/fangyuxuan/miniconda3/envs/SurvPGC/bin/python scripts/exp1_statistics_20261212.py\n```")
    md.append("")
    md.append("脚本只读输入、只写 `results/experiment1_statistics_20261212/` 与展示层 `results_display/字段研究_完整结果_20261212/00_字段与数据统计/`；不使用 GPU。")
    md.append("")
    md.append("展示层 README 与 Main_ 主图见 `results_display/字段研究_完整结果_20261212/00_字段与数据统计/`，条目已写入展示根目录的 `结果索引.csv`。")
    md.append("")
    return "\n".join(md)


def build_manifest(
    data: dict,
    validation: dict,
    outputs: list[Path],
    p2_diffs: list[dict],
    mismatches: list[dict],
) -> dict:
    inputs = []
    for name in (
        "field_registry.csv",
        "formal_dp_pool.csv",
        "research_pool.csv",
        "pool_diff.csv",
        "alias_registry.csv",
        "field_scale_summary.csv",
        "inventory.json",
    ):
        path = INV / name
        rows = ""
        if path.suffix == ".csv":
            rows = len(read_csv(path))
        inputs.append(
            {
                "path": str(path.relative_to(ROOT)),
                "rows": rows,
                "bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            }
        )
    inputs.append(
        {
            "path": str(SNAP.relative_to(ROOT)) + "/<dataset>/snapshot.json",
            "datasets": len(data["datasets"]),
            "patients": sum(m["patients"] for m in data["snap_meta"].values()),
            "bytes": sum((SNAP / d / "snapshot.json").stat().st_size for d in data["datasets"]),
        }
    )
    inputs.append(
        {
            "path": str(READOUT.relative_to(ROOT)) + "/<dataset>/stats/field_stats.csv",
            "datasets": len(data["datasets"]),
            "rows": len(data["stats_rows"]),
            "bytes": sum((READOUT / d / "stats/field_stats.csv").stat().st_size for d in data["datasets"]),
        }
    )
    inputs.append(
        {
            "path": str(CLASSIFICATION.relative_to(ROOT)),
            "rows": len(data["classification"]),
            "bytes": CLASSIFICATION.stat().st_size,
            "sha256": sha256_file(CLASSIFICATION),
        }
    )

    out_entries = []
    for path in sorted(outputs):
        entry = {
            "path": str(path.relative_to(ROOT)),
            "bytes": path.stat().st_size,
        }
        if path.suffix == ".csv":
            with path.open(encoding="utf-8-sig", newline="") as fh:
                entry["rows"] = max(0, sum(1 for _ in fh) - 1)
        out_entries.append(entry)

    return {
        "schema": "exp1.statistics.20261212.v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "script": "scripts/exp1_statistics_20261212.py",
        "python": sys.version,
        "inputs": inputs,
        "outputs": out_entries,
        "validation": {
            "passed": validation["passed"],
            "n_checks": len(validation["checks"]),
            "n_failed": len(validation["failed"]),
            "checks": validation["checks"],
        },
        "summary": {
            "datasets": len(data["datasets"]),
            "patients": sum(m["patients"] for m in data["snap_meta"].values()),
            "events": validation["events"],
            "endpoints": validation["endpoints"],
            "registry_units": len(data["registry"]),
            "formation_units": len(data["formal"]),
            "research_units": len(data["research"]),
            "research_columns": len(data["stats_rows"]),
            "scalar_columns": sum(1 for r in data["stats_rows"] if r["column_kind"] == "scalar"),
            "readout_columns": sum(1 for r in data["stats_rows"] if r["column_kind"] == "readout"),
            "unique_field_paths": len(
                {r["field_path"] for r in data["registry"] if r["role"] == "field"}
            ),
            "local_path_units": sum(to_int(r["local_field_paths"]) for r in data["scale"]),
        },
        "discrepancies": [
            {
                "item": "r_post_landmark_only 源列不存在",
                "detail": "registry 只有 v_post_landmark_only；temporal_availability.csv 的 r_post_landmark_only=temporal_status==post_landmark_only，并由 r_post_landmark_only_is_derived=True 标注为派生。",
            },
            {
                "item": "registry 与 snapshot 三态计数不一致",
                "detail": f"{len(mismatches)} / 850 个研究标量单元，涉及 8 个 AJCC 分期/分级字段；逐项见 state_crosscheck_mismatches.csv。",
            },
            {
                "item": "P2 语义处理效果表与 r3r4 stats 列数不一致",
                "detail": f"{len(p2_diffs)} 个数据集×组差异；以 r3r4_readout_no_parent stats 为准。",
                "rows": p2_diffs,
            },
            {
                "item": "注册计数层级差异",
                "detail": "5,067 registry 单元 vs 4,779 local path units；两者按各自 inventory 口径复算一致，不互相替代。",
            },
        ],
    }


# --------------------------------------------------------------------------- #
# P2 历史表与当前 stats 的差异（只报告，不改旧表）
# --------------------------------------------------------------------------- #
def build_p2_diffs(data: dict) -> list[dict]:
    path = ROOT / "results/main_pipeline_reconnect_20261212/P2_语义处理效果_20261212.csv"
    if not path.is_file():
        return []
    p2_rows = read_csv(path)
    p2 = {(r["dataset"], r["group"]): r for r in p2_rows}
    stats_counter = defaultdict(lambda: {"columns": 0, "supported": 0})
    for row in data["stats_rows"]:
        if row["column_kind"] != "readout":
            continue
        key = (row["dataset"], row["readout_group"])
        stats_counter[key]["columns"] += 1
        if to_int(row["v_observed"]) > 0:
            stats_counter[key]["supported"] += 1
    diffs: list[dict] = []
    for key, counts in sorted(stats_counter.items()):
        old = p2.get(key)
        if old is None:
            diffs.append(
                {
                    "dataset": key[0],
                    "group": key[1],
                    "p2_columns": "missing",
                    "stats_columns": counts["columns"],
                    "p2_supported": "missing",
                    "stats_supported": counts["supported"],
                }
            )
            continue
        if to_int(old["columns"]) != counts["columns"] or to_int(old["columns_with_support"]) != counts["supported"]:
            diffs.append(
                {
                    "dataset": key[0],
                    "group": key[1],
                    "p2_columns": old["columns"],
                    "stats_columns": counts["columns"],
                    "p2_supported": old["columns_with_support"],
                    "stats_supported": counts["supported"],
                }
            )
    return diffs


# --------------------------------------------------------------------------- #
# 展示层
# --------------------------------------------------------------------------- #
def write_display(
    data: dict,
    validation: dict,
    key_numbers: dict,
    figure_files: list[tuple[str, str, str]],
    table_files: list[tuple[Path, str]],
    report_text: str,
) -> None:
    DISPLAY_STEP.mkdir(parents=True, exist_ok=True)
    DISPLAY_SUPP.mkdir(parents=True, exist_ok=True)

    copied_figs: list[tuple[str, str, str]] = []
    for src_name, display_name, question in figure_files:
        src = FIGS / src_name
        dst = DISPLAY_STEP / display_name
        shutil.copyfile(src, dst)
        copied_figs.append((display_name, str(dst.relative_to(ROOT)), question))

    for path, display_name in table_files:
        if path.is_file():
            shutil.copyfile(path, DISPLAY_SUPP / display_name)

    # 源 CSV 一并放入补充材料
    for name in (
        "fig_field_presence_heatmap.csv",
        "fig_coverage_distribution_hist.csv",
        "fig_coverage_distribution_by_cancer.csv",
        "fig_record_composition.csv",
        "fig_constant_near_constant.csv",
        "fig_constant_near_constant_overlap.csv",
        "fig_readout_group_distribution.csv",
    ):
        src = FIGS / name
        if src.is_file():
            shutil.copyfile(src, DISPLAY_SUPP / name)

    # README（结论式摘要置顶）
    readme = []
    readme.append("# 00 字段与数据统计（2026-12-12 新口径）\n")
    readme.append(
        "> **摘要**：32 个 TCGA 癌种（排除 PCPG）、10,494 名固定 split 患者（24 OS + 8 PFI，"
        f"{key_numbers['events']:,} 个事件）。字段注册 5,067 个癌种×字段单元（去重 333 条路径、"
        "本地路径单元 4,779）；正式 D/P 池 843（D 754 / P 89），研究池 971（另 M 128），"
        "展开为 1,630 个研究列（850 标量 + 780 读出列）。"
        f"注册 role=field 标量状态为 {key_numbers['field_obs']:.1%} 实值 / "
        f"{key_numbers['field_ph']:.1%} 占位 / {key_numbers['field_miss']:.1%} 缺失；"
        f"正式池为 {key_numbers['formal_obs']:.1%} / {key_numbers['formal_ph']:.1%} / "
        f"{key_numbers['formal_miss']:.1%}。1,630 列中 V 恒定 {key_numbers['v_const']} 列"
        f"（其中 {key_numbers['v_const_r_var']} 列三态 R 有变化），实值众数比例 >95% 共 "
        f"{key_numbers['near']} 列。旧 12 癌种/5,032 患者口径只作历史对照。\n"
    )
    readme.append("## 主图表\n")
    readme.append("| 图 | 问题 |\n|---|---|")
    for display_name, _, question in copied_figs:
        readme.append(f"| `{display_name}` | {question} |")
    readme.append("")
    readme.append("## 补充材料\n")
    readme.append("| 文件 | 内容 |\n|---|---|")
    supp_docs = {
        "per_cancer_registry_summary.csv": "每癌种注册、分类、role、正式/研究池、split 患者与事件",
        "coverage_composition.csv": "癌种×字段实值/占位/缺失人数与比例、support_n、coverage，附 snapshot 核对",
        "state_crosscheck_registry_vs_snapshot.csv": "850 个研究标量的 registry 与 snapshot 三态逐项核对",
        "state_crosscheck_mismatches.csv": "三态计数不一致的 84 个标量单元",
        "value_variation.csv": "1,630 列实值唯一数、众数比例、V/R 变异标志",
        "value_variation_summary.csv": "按标量/读出列与分类的变异计数汇总",
        "value_variation_v_constant_r_variable.csv": "V 恒定但三态 R 变化的单列清单",
        "temporal_availability.csv": "注册单元时间可得性（r_post_landmark_only 为派生并标注）",
        "temporal_availability_summary.csv": "按数据集与 temporal_status 的状态组成汇总",
        "alias_registry_view.csv": "别名 64 行、正式池 32 个别名单元、是否复制",
        "readout_columns_by_group.csv": "按数据集×组统计读出列数、有支持列、支持人数分布",
        "research_column_coverage.csv": "1,630 个研究列的 snapshot 三态人数、比例与覆盖率",
        "constant_near_constant.csv": "常数/近常数描述清单（不是删除阈值）",
        "pool_lists_summary.csv": "正式池/研究池/差集按数据集与分类计数",
        "pool_membership.csv": "注册字段的池成员并集视图",
    }
    for _, display_name in table_files:
        if display_name in supp_docs:
            readme.append(f"| `补充材料/{display_name}` | {supp_docs[display_name]} |")
    readme.append("")
    readme.append("## 口径与复跑\n")
    readme.append(
        "统计单位：直接字段＝标量列；对象族＝患者级语义读出列（一列＝一个组件×身份）；组只作读出列名单。"
        "记录状态三态 observed/placeholder/missing；850 个研究标量的内容状态以内容快照为准，"
        "registry 计数并列供核对。只读统计，不训练模型、不使用 GPU。\n"
    )
    readme.append("```bash\n/data/fangyuxuan/miniconda3/envs/SurvPGC/bin/python scripts/exp1_statistics_20261212.py\n```\n")
    readme.append("完整报告：[报告.md](报告.md)")
    (DISPLAY_STEP / "README.md").write_text("\n".join(readme) + "\n", encoding="utf-8")

    # 完整报告副本
    (DISPLAY_STEP / "报告.md").write_text(report_text, encoding="utf-8")

    # 结果索引：合并已有行，仅替换本步骤（00）的行
    index_path = DISPLAY_ROOT / "结果索引.csv"
    existing: list[dict] = []
    if index_path.is_file():
        existing = read_csv(index_path)
    prefix = str(DISPLAY_STEP.relative_to(ROOT))
    existing = [r for r in existing if not r.get("图表路径", "").startswith(prefix)]
    new_rows: list[dict] = []
    for display_name, rel_path, question in copied_figs:
        new_rows.append(
            {
                "步骤": "00",
                "问题": question,
                "图表路径": rel_path,
                "模型": "—",
                "癌种": "32 癌种",
                "状态": "complete",
            }
        )
    new_rows.append(
        {
            "步骤": "00",
            "问题": "字段与数据统计完整报告（含方法与校验）",
            "图表路径": str((DISPLAY_STEP / "报告.md").relative_to(ROOT)),
            "模型": "—",
            "癌种": "32 癌种",
            "状态": "complete",
        }
    )
    new_rows.append(
        {
            "步骤": "00",
            "问题": "每癌种字段注册与池汇总",
            "图表路径": str((DISPLAY_SUPP / "per_cancer_registry_summary.csv").relative_to(ROOT)),
            "模型": "—",
            "癌种": "32 癌种",
            "状态": "complete",
        }
    )
    new_rows.append(
        {
            "步骤": "00",
            "问题": "覆盖率与记录组成明细",
            "图表路径": str((DISPLAY_SUPP / "coverage_composition.csv").relative_to(ROOT)),
            "模型": "—",
            "癌种": "32 癌种",
            "状态": "complete",
        }
    )
    new_rows.append(
        {
            "步骤": "00",
            "问题": "常数/近常数清单（描述，不是删除阈值）",
            "图表路径": str((DISPLAY_SUPP / "constant_near_constant.csv").relative_to(ROOT)),
            "模型": "—",
            "癌种": "32 癌种",
            "状态": "complete",
        }
    )
    all_rows = existing + new_rows
    fieldnames = ["步骤", "问题", "图表路径", "模型", "癌种", "状态"]
    with index_path.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(all_rows)
    print(f"wrote {index_path.relative_to(ROOT)} ({len(new_rows)} new rows)")


# --------------------------------------------------------------------------- #
# 主流程
# --------------------------------------------------------------------------- #
def main() -> None:
    TABLES.mkdir(parents=True, exist_ok=True)
    FIGS.mkdir(parents=True, exist_ok=True)
    POOL_LISTS.mkdir(parents=True, exist_ok=True)
    setup_style()

    data = load_inputs()
    print("validating ...")
    validation = build_validation(data)
    print(f"  checks={len(validation['checks'])} failed={len(validation['failed'])}")
    if validation["failed"]:
        for failed in validation["failed"][:20]:
            print("  FAIL:", failed)

    print("building tables ...")
    per_cancer = build_per_cancer_summary(data)
    write_csv(TABLES / "per_cancer_registry_summary.csv", per_cancer)

    coverage_rows, cross_rows, mismatches = build_coverage_composition(data)
    write_csv(TABLES / "coverage_composition.csv", coverage_rows)
    write_csv(TABLES / "state_crosscheck_registry_vs_snapshot.csv", cross_rows)
    write_csv(TABLES / "state_crosscheck_mismatches.csv", mismatches)

    value_rows, value_summary = build_value_variation(data)
    write_csv(TABLES / "value_variation.csv", value_rows)
    write_csv(TABLES / "value_variation_summary.csv", value_summary)
    v_const_r_var_rows = [r for r in value_rows if r["v_constant_r_variable"] == "True"]
    write_csv(TABLES / "value_variation_v_constant_r_variable.csv", v_const_r_var_rows)

    constant_rows = build_constant_list(value_rows)
    write_csv(TABLES / "constant_near_constant.csv", constant_rows)

    temporal_rows, temporal_summary = build_temporal(data)
    write_csv(TABLES / "temporal_availability.csv", temporal_rows)
    write_csv(TABLES / "temporal_availability_summary.csv", temporal_summary)

    alias_rows = build_alias_view(data)
    write_csv(TABLES / "alias_registry_view.csv", alias_rows)

    pool_summary, pool_membership = build_pool_lists(data)
    write_csv(POOL_LISTS / "pool_lists_summary.csv", pool_summary)
    write_csv(POOL_LISTS / "pool_membership.csv", pool_membership)

    readout_table = build_readout_by_group(data)
    write_csv(TABLES / "readout_columns_by_group.csv", readout_table)

    research_column_coverage = build_research_column_coverage(data)
    write_csv(TABLES / "research_column_coverage.csv", research_column_coverage)

    print("building figures ...")
    presence_rows = fig_field_presence(data)
    fig_coverage_distribution(data)
    fig_record_composition(data)
    fig_constant_near_constant(value_rows)
    fig_readout_group(data, readout_table)

    p2_diffs = build_p2_diffs(data)
    report_text = build_report(
        data,
        validation,
        coverage_rows,
        cross_rows,
        mismatches,
        value_rows,
        value_summary,
        constant_rows,
        temporal_rows,
        alias_rows,
        readout_table,
        presence_rows,
        p2_diffs,
    )
    (OUT / "报告.md").write_text(report_text, encoding="utf-8")

    # 展示层副本
    figure_files = [
        ("fig_field_presence_heatmap.png", "Main_字段存在性热图.png", "字段路径×癌种存在性（333 条路径）"),
        ("fig_coverage_distribution.png", "Main_覆盖率分布图.png", "正式池/研究 M/池外字段覆盖率分布与逐癌种覆盖率"),
        ("fig_record_composition.png", "Main_记录组成堆叠图.png", "注册标量字段与研究编码列的实值/占位/缺失组成"),
        ("fig_constant_near_constant.png", "Main_常数与近常数计数图.png", "常数/近常数研究列计数"),
        ("fig_readout_group_distribution.png", "Main_读出列组分布图.png", "8 个读出组的列数与有支持列"),
    ]
    table_files = [
        (TABLES / "per_cancer_registry_summary.csv", "per_cancer_registry_summary.csv"),
        (TABLES / "coverage_composition.csv", "coverage_composition.csv"),
        (TABLES / "state_crosscheck_registry_vs_snapshot.csv", "state_crosscheck_registry_vs_snapshot.csv"),
        (TABLES / "state_crosscheck_mismatches.csv", "state_crosscheck_mismatches.csv"),
        (TABLES / "value_variation.csv", "value_variation.csv"),
        (TABLES / "value_variation_summary.csv", "value_variation_summary.csv"),
        (TABLES / "value_variation_v_constant_r_variable.csv", "value_variation_v_constant_r_variable.csv"),
        (TABLES / "temporal_availability.csv", "temporal_availability.csv"),
        (TABLES / "temporal_availability_summary.csv", "temporal_availability_summary.csv"),
        (TABLES / "alias_registry_view.csv", "alias_registry_view.csv"),
        (TABLES / "readout_columns_by_group.csv", "readout_columns_by_group.csv"),
        (TABLES / "research_column_coverage.csv", "research_column_coverage.csv"),
        (TABLES / "constant_near_constant.csv", "constant_near_constant.csv"),
        (POOL_LISTS / "pool_lists_summary.csv", "pool_lists_summary.csv"),
        (POOL_LISTS / "pool_membership.csv", "pool_membership.csv"),
    ]

    # 关键数（供展示层摘要）
    scalar_field_units = [
        r
        for r in data["registry"]
        if r["role"] == "field" and r["field_path"] not in GROUP_NAMES and r["category"] != ""
    ]
    formal_scalar_units = [
        r
        for r in data["registry"]
        if r["in_formal_dp_pool"] == "True" and r["field_path"] not in GROUP_NAMES
    ]
    comp_field = _cell_composition(scalar_field_units)
    comp_formal = _content_cell_composition(
        data["stats_rows"], {(r["dataset"], r["field_path"]) for r in formal_scalar_units}
    )
    key_numbers = {
        "events": validation["events"],
        "field_obs": comp_field["obs_ratio"],
        "field_ph": comp_field["ph_ratio"],
        "field_miss": comp_field["miss_ratio"],
        "formal_obs": comp_formal["obs_ratio"],
        "formal_ph": comp_formal["ph_ratio"],
        "formal_miss": comp_formal["miss_ratio"],
        "v_const": sum(1 for r in value_rows if r["v_constant"] == "True"),
        "v_const_r_var": sum(1 for r in value_rows if r["v_constant_r_variable"] == "True"),
        "near": sum(1 for r in value_rows if r["near_constant_95"] == "True"),
    }
    write_display(data, validation, key_numbers, figure_files, table_files, report_text)

    print("writing manifest ...")
    outputs = [p for p in OUT.rglob("*") if p.is_file() and p.name != "manifest.json"]
    manifest = build_manifest(data, validation, outputs, p2_diffs, mismatches)
    with (OUT / "manifest.json").open("w", encoding="utf-8") as fh:
        json.dump(manifest, fh, ensure_ascii=False, indent=2)
    print(f"wrote {(OUT / 'manifest.json').relative_to(ROOT)}")

    print("done.")
    print(
        "summary: datasets=%d patients=%d events=%d formal=%d research=%d columns=%d "
        "mismatches=%d checks_failed=%d"
        % (
            len(data["datasets"]),
            sum(m["patients"] for m in data["snap_meta"].values()),
            validation["events"],
            len(data["formal"]),
            len(data["research"]),
            len(data["stats_rows"]),
            len(mismatches),
            len(validation["failed"]),
        )
    )


if __name__ == "__main__":
    main()





