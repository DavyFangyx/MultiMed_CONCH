#!/usr/bin/env python3
"""Read-only summary of the formal 5-fold results (no training, no writes to runs).

Produces per (cancer, source, k, predictor) rows: n_folds with finite cindex,
5-fold mean C, and per auxiliary metric the number of valid folds plus the
recorded not_estimable reasons (kept as-is; grids and patients are never
changed to force completeness).
"""

from __future__ import annotations

import argparse
import collections
import csv
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FORMAL_ROOT = ROOT / "results" / "screening_baseline_20261206" / "formal"
MODALITIES = ("mlp_clinic_flatten", "snn_clinic_flatten", "clinic_cox")
METRICS = ("cindex", "cindex_ipcw", "ibs", "iauc", "loss")


def parse_run_name(run_name: str) -> dict:
    # tcga_blca__screening_baseline__cox_selected__mlp_clinic_flatten__OS__formal
    # tcga_blca__screening_baseline__rf_top_kk10__snn_clinic_flatten__OS__formal
    parts = run_name.split("__")
    modality = next((m for m in MODALITIES if m in run_name), "?")
    source = "cox_selected" if "cox_selected" in run_name else "rf_top_k"
    k = None
    for part in parts:
        if part.startswith("rf_top_kk") and part[len("rf_top_kk"):].isdigit():
            k = int(part[len("rf_top_kk"):])
    return {"study": parts[0], "source": source, "k": k, "modality": modality}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", default=str(FORMAL_ROOT / "_summary.csv"))
    args = parser.parse_args()

    rows: list[dict] = []
    for run_dir in sorted(FORMAL_ROOT.glob("*/fivefold/runs/*/*")):
        modality_dir = run_dir
        status_files = sorted(modality_dir.glob("val_fold*_metrics_status.json"))
        if not status_files:
            continue
        info = parse_run_name(run_dir.parent.name)
        record = {
            "dataset": run_dir.parts[run_dir.parts.index("formal") + 1],
            "study": info["study"],
            "source": info["source"],
            "k": info["k"] if info["k"] is not None else "",
            "modality": info["modality"],
            "n_status_files": len(status_files),
        }
        metric_fold_counts: dict[str, int] = collections.defaultdict(int)
        metric_reasons: dict[str, collections.Counter] = {
            m: collections.Counter() for m in METRICS
        }
        cindex_values: list[float] = []
        for path in status_files:
            data = json.loads(path.read_text(encoding="utf-8"))
            for metric in METRICS:
                rec = data.get(metric, {})
                status = rec.get("status")
                if metric == "loss" and status is None:
                    # The evaluator records loss status only when it is not
                    # estimable; successful losses live in the fold CSV.
                    loss_path = path.with_name(
                        path.name.replace("val_fold", "val_result_fold")
                        .replace("_metrics_status.json", ".csv")
                    )
                    with loss_path.open(encoding="utf-8", newline="") as handle:
                        loss_rows = list(csv.DictReader(handle))
                    if len(loss_rows) != 1:
                        raise ValueError(f"expected one metric row in {loss_path}")
                    loss_value = float(loss_rows[0]["val_loss"])
                    if not math.isfinite(loss_value):
                        raise ValueError(
                            f"non-finite loss without an explicit status: {loss_path}"
                        )
                    status = "ok"
                if status == "ok":
                    metric_fold_counts[metric] += 1
                    if metric == "cindex" and rec.get("value") is not None:
                        cindex_values.append(float(rec["value"]))
                elif status is not None:
                    reason = str(rec.get("reason", "?"))
                    metric_reasons[metric][reason] += 1
        record["n_folds_cindex_ok"] = len(cindex_values)
        record["cindex_mean"] = (
            round(float(sum(cindex_values) / len(cindex_values)), 9)
            if cindex_values else ""
        )
        for metric in METRICS[1:]:
            record[f"n_folds_{metric}_ok"] = metric_fold_counts[metric]
            record[f"{metric}_reasons"] = "; ".join(
                f"{count}x {reason}" for reason, count in
                metric_reasons[metric].most_common()
            )
        rows.append(record)

    order = {"mlp_clinic_flatten": 0, "snn_clinic_flatten": 1, "clinic_cox": 2}
    rows.sort(key=lambda r: (
        r["dataset"], order.get(r["modality"], 9),
        r["source"], r["k"] if r["k"] != "" else 0,
    ))
    fieldnames = ["dataset", "study", "source", "k", "modality",
                  "n_status_files", "n_folds_cindex_ok", "cindex_mean",
                  "n_folds_cindex_ipcw_ok", "cindex_ipcw_reasons",
                  "n_folds_ibs_ok", "ibs_reasons",
                  "n_folds_iauc_ok", "iauc_reasons",
                  "n_folds_loss_ok", "loss_reasons"]
    with open(args.csv, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {args.csv} ({len(rows)} rows)")
    incomplete = [r for r in rows if r["n_folds_cindex_ok"] != 5]
    nonfinite = [r for r in rows if r["cindex_mean"] == ""]
    print(f"rows with !=5 finite cindex folds: {len(incomplete)}")
    for r in incomplete[:20]:
        print("  ", r["dataset"], r["source"], r["k"], r["modality"],
              "folds:", r["n_folds_cindex_ok"])
    print(f"rows without any finite cindex: {len(nonfinite)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
