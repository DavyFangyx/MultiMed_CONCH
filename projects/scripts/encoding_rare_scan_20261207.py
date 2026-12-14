#!/usr/bin/env python3
"""类别合并对照:受影响字段扫描(只读)。

按当前编码器实际判型(to_numeric),对每个癌种每个外层训练折统计分类 V 的
低频(<5)类别数与合并患者比例;选出每癌种受影响最大的 1 个 D/P 分类字段。
只报告,不训练。
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from common.types import to_numeric  # noqa: E402

SNAP_DIR = ROOT / "results" / "field_pool_snapshots_20261202_RSTATE" / "research"
REGISTRY = ROOT / "results" / "field_pool_inventory_20261202_RSTATE" \
    / "field_registry.csv"
DATASETS = ["TCGA-BLCA", "TCGA-GBM", "TCGA-HNSC", "TCGA-KIRC", "TCGA-LAML",
            "TCGA-LUAD", "TCGA-LUSC", "TCGA-OV", "TCGA-PAAD", "TCGA-SKCM",
            "TCGA-STAD", "TCGA_LIHC"]


def field_value(value):
    if isinstance(value, list):
        return "|".join(str(v) for v in value)
    return value


def is_categorical(v_values):
    pairs = [field_value(v) for v in v_values if v is not None]
    if not pairs:
        return False
    for v in pairs:
        if to_numeric(v) is None:
            return True
    return False


def main() -> None:
    registry = list(csv.DictReader(open(REGISTRY, encoding="utf-8-sig")))
    dp_fields = {(r["dataset"], r["field_path"]) for r in registry
                 if r["category"] in ("D", "P")}
    rows = []
    for ds in DATASETS:
        snap = json.load(open(SNAP_DIR / ds / "snapshot.json", encoding="utf-8"))
        nodes = snap["nodes"]
        affected = {}
        for field, node in nodes.items():
            if (ds, field) not in dp_fields:
                continue
            if "V" not in node or not is_categorical(list(node["V"].values())):
                continue
            merged_fracs = []
            n_rare_cats = 0
            for fold in snap["folds"]:
                train = set(fold["train"])
                counts = {}
                for pid, v in node["V"].items():
                    if pid in train and v is not None:
                        c = str(field_value(v))
                        counts[c] = counts.get(c, 0) + 1
                merged = sum(n for c, n in counts.items() if n < 5)
                total = sum(counts.values())
                if total:
                    merged_fracs.append(merged / total)
                n_rare_cats += sum(1 for c, n in counts.items() if n < 5)
            if any(f > 0 for f in merged_fracs):
                affected[field] = {
                    "mean_merged_frac": sum(merged_fracs) / len(merged_fracs),
                    "max_merged_frac": max(merged_fracs),
                    "total_rare_cats_over_folds": n_rare_cats,
                }
        if not affected:
            rows.append({"dataset": ds, "selected_field": "",
                         "mean_merged_frac": "", "max_merged_frac": "",
                         "reason": "无受影响分类 V 字段"})
            continue
        chosen = sorted(affected.items(),
                        key=lambda kv: (-kv[1]["mean_merged_frac"], kv[0]))[0]
        rows.append({"dataset": ds, "selected_field": chosen[0],
                     "mean_merged_frac": f"{chosen[1]['mean_merged_frac']:.4f}",
                     "max_merged_frac": f"{chosen[1]['max_merged_frac']:.4f}",
                     "total_rare_cats_over_folds":
                     chosen[1]["total_rare_cats_over_folds"],
                     "n_affected_fields": len(affected)})
    out = ROOT / "results" / "encoding_rare_category_pilot_20261207"
    out.mkdir(parents=True, exist_ok=True)
    with (out / "scan_affected_fields.csv").open("w", encoding="utf-8-sig",
                                                 newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(r["dataset"], "|", r["selected_field"][:52], "|",
              r["mean_merged_frac"], "|", r.get("n_affected_fields", ""))


if __name__ == "__main__":
    main()
