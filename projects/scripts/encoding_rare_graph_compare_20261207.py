#!/usr/bin/env python3
"""实验二:有向图类别合并对照(2026-12-07 修复版)。

修复:1)只对编码器实际判型为 nominal 的 V 做 rare 干预,数值字段冻结;
2)连续分箱复用原 field_graph.structure._encode 的 number>cut 定义与既有切点;
3)同字段 R-V 对排除;4)无序节点对去重(两节点均受影响只计一次);
5)支持充分判据 n>=20 且 min_state_count>=5 按方向分别计算;
6)状态/支持变化在过滤可估点之前统计,0.9/0.95 独立计数。
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from common.types import to_numeric  # noqa: E402
from field_graph.pairwise import _scores  # noqa: E402

SNAP_DIR = ROOT / "results" / "field_pool_snapshots_20261202_RSTATE" / "research"
STRUCT_DIR = ROOT / "results" / "field_structure_pairwise_20261203_rstate_research"
OUT = ROOT / "results" / "encoding_rare_category_pilot_20261207" / "exp2_graph"
DATASETS = ["TCGA-BLCA", "TCGA-GBM", "TCGA-HNSC", "TCGA-KIRC", "TCGA-LAML",
            "TCGA-LUAD", "TCGA-LUSC", "TCGA-OV", "TCGA-PAAD", "TCGA-SKCM",
            "TCGA-STAD", "TCGA_LIHC"]
MIN_SUPPORT_N = 20
MIN_STATE_COUNT = 5


def fv(value):
    return "|".join(str(v) for v in value) if isinstance(value, list) else value


def _encode_like(value, boundaries):
    try:
        number = float(value)
    except (ValueError, TypeError):
        return str(value)
    if boundaries:
        return f"bin:{sum(number > cut for cut in boundaries)}"
    return str(value)


def _read_nodes(dataset):
    rows = list(csv.DictReader(
        open(STRUCT_DIR / dataset / "nodes.csv", encoding="utf-8-sig")))
    out = {}
    for r in rows:
        out[r["node"]] = {
            "field": r["field"], "channel": r["channel"],
            "representation": r["representation"],
            "boundaries": json.loads(r["boundaries"]) if r["boundaries"] else [],
        }
    return out


def _numeric_bounds(boundaries):
    return [float(b) for b in boundaries]


def build_arm(snapshot, nodes_meta, train, rare_threshold):
    train = list(train)
    values = {}
    merge_log = {}
    nominal_v = {}
    for node, meta in nodes_meta.items():
        field, channel = meta["field"], meta["channel"]
        raw = snapshot["nodes"][field][channel]
        if channel == "R":
            values[node] = [str(raw[p]) if p in raw else "__missing__" for p in train]
            continue
        defined = {p: fv(raw[p]) for p in raw if p in train and raw[p] is not None}
        pats = sorted(defined)
        vals = [defined[p] for p in pats]
        all_numeric = all(to_numeric(v) is not None for v in vals)
        if all_numeric:
            bounds = _numeric_bounds(meta["boundaries"]) \
                if meta["representation"] in ("quantile_bins",
                                              "continuous_binned") else []
            vals = [_encode_like(v, bounds) for v in vals]
        else:
            nominal_v[node] = True
            counts = {}
            for v in vals:
                counts[v] = counts.get(v, 0) + 1
            rare = {c for c, n in counts.items() if n < rare_threshold}
            if rare:
                merge_log[node] = {c: counts[c] for c in sorted(rare)}
                vals = ["__OTHER__" if v in rare else v for v in vals]
        series = {p: v for p, v in zip(pats, vals)}
        values[node] = [series.get(p) for p in train]
    return values, merge_log, nominal_v


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    cache = {}
    summary_rows = []
    for ds in DATASETS:
        snap = json.load(open(SNAP_DIR / ds / "snapshot.json", encoding="utf-8"))
        nodes_meta = _read_nodes(ds)
        (OUT / ds).mkdir(parents=True, exist_ok=True)
        for fold in snap["folds"]:
            train = fold["train"]
            r5, log5, nom5 = build_arm(snap, nodes_meta, train, 5)
            r1, _, _ = build_arm(snap, nodes_meta, train, 1)
            affected = [n for n in nodes_meta if n in log5]
            if not affected:
                continue
            all_nodes = list(nodes_meta)
            affected_set = set(affected)
            pairs = set()
            for a in all_nodes:
                for b in all_nodes:
                    if a == b:
                        continue
                    if nodes_meta[a]["field"] == nodes_meta[b]["field"]:
                        continue
                    if a in affected_set or b in affected_set:
                        pairs.add(tuple(sorted((a, b))))
            rows = []
            for a, b in sorted(pairs):
                left5, right5 = r5[a], r5[b]
                left1, right1 = r1[a], r1[b]
                common5 = [i for i in range(len(train))
                           if left5[i] is not None and right5[i] is not None]
                common1 = [i for i in range(len(train))
                           if left1[i] is not None and right1[i] is not None]
                pair_rows = []
                for tag, common, left, right in (("rare5", common5, left5, right5),
                                                 ("rare1", common1, left1, right1)):
                    n = len(common)
                    if n < 2:
                        pair_rows.append({"arm": tag, "support_n": n,
                                          "F_ab": "", "s_ab": "", "F_ba": "",
                                          "s_ba": "", "status_ab":
                                          "insufficient_support",
                                          "status_ba": "insufficient_support",
                                          "min_state_ab": "",
                                          "min_state_ba": "",
                                          "support_sufficient_ab": False,
                                          "support_sufficient_ba": False})
                        continue
                    aa = [left[i] for i in common]
                    bb = [right[i] for i in common]
                    fwd, rev = _scores(aa, bb, cache)
                    suff_ab = n >= MIN_SUPPORT_N and \
                        (fwd.get("min_state_count") or 0) >= MIN_STATE_COUNT
                    suff_ba = n >= MIN_SUPPORT_N and \
                        (rev.get("min_state_count") or 0) >= MIN_STATE_COUNT
                    pair_rows.append({"arm": tag, "support_n": n,
                                      "F_ab": fwd["F"], "s_ab": fwd["s"],
                                      "F_ba": rev["F"], "s_ba": rev["s"],
                                      "status_ab": fwd["status"],
                                      "status_ba": rev["status"],
                                      "min_state_ab": fwd["min_state_count"],
                                      "min_state_ba": rev["min_state_count"],
                                      "support_sufficient_ab": suff_ab,
                                      "support_sufficient_ba": suff_ba})
                rows.append({
                    "dataset": ds, "fold": fold["fold"],
                    "node_a": a, "node_b": b,
                    "a_affected": a in affected_set,
                    "b_affected": b in affected_set,
                    "merged_examples": json.dumps(log5[a] if a in log5
                                                  else log5[b],
                                                  ensure_ascii=False),
                    "rare5_F_ab": pair_rows[0]["F_ab"],
                    "rare5_s_ab": pair_rows[0]["s_ab"],
                    "rare5_F_ba": pair_rows[0]["F_ba"],
                    "rare5_s_ba": pair_rows[0]["s_ba"],
                    "rare5_status_ab": pair_rows[0]["status_ab"],
                    "rare5_status_ba": pair_rows[0]["status_ba"],
                    "rare5_support_n": pair_rows[0]["support_n"],
                    "rare5_min_state_ab": pair_rows[0]["min_state_ab"],
                    "rare5_min_state_ba": pair_rows[0]["min_state_ba"],
                    "rare5_suff_ab": pair_rows[0]["support_sufficient_ab"],
                    "rare5_suff_ba": pair_rows[0]["support_sufficient_ba"],
                    "rare1_F_ab": pair_rows[1]["F_ab"],
                    "rare1_s_ab": pair_rows[1]["s_ab"],
                    "rare1_F_ba": pair_rows[1]["F_ba"],
                    "rare1_s_ba": pair_rows[1]["s_ba"],
                    "rare1_status_ab": pair_rows[1]["status_ab"],
                    "rare1_status_ba": pair_rows[1]["status_ba"],
                    "rare1_support_n": pair_rows[1]["support_n"],
                    "rare1_min_state_ab": pair_rows[1]["min_state_ab"],
                    "rare1_min_state_ba": pair_rows[1]["min_state_ba"],
                    "rare1_suff_ab": pair_rows[1]["support_sufficient_ab"],
                    "rare1_suff_ba": pair_rows[1]["support_sufficient_ba"],
                })
                summary_rows.append(rows[-1])
            with (OUT / ds / f"fold{fold['fold']}_edges.csv").open(
                    "w", encoding="utf-8-sig", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
                w.writeheader()
                w.writerows(rows)
            print(f"{ds} fold{fold['fold']}: affected {len(affected)} nominal-V, "
                  f"{len(rows)} 无序对", flush=True)
    with (OUT / "Main_边s合并对照.csv").open("w", encoding="utf-8-sig",
                                             newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(summary_rows[0].keys()))
        w.writeheader()
        w.writerows(summary_rows)
    print(f"total unordered pairs: {len(summary_rows)}")


if __name__ == "__main__":
    main()
