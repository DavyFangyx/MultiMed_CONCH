#!/usr/bin/env python3
"""Run the screening baseline for one dataset (Cox stepwise + RF top-k).

Screens once on the full cohort (union of train+val over the existing folds),
fixes the selected sets, and writes them to disk.  No 5-fold training happens
here; use ``scripts/screening_baseline_downstream.py`` for the dry-run entry
into the existing evaluation harness.

Example (SurvPGC env python):
  python scripts/screening_baseline_run.py --dataset TCGA-BLCA --endpoint OS
  python scripts/screening_baseline_run.py --dataset TCGA-BLCA \
      --n-estimators 10 --out results/screening_baseline_20261206/smoke/TCGA-BLCA
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from common.patient_set import (  # noqa: E402
    display_to_study,
    endpoint_label_path,
    endpoint_split_root,
)
from screening_baseline.cox_screen import run_stepwise  # noqa: E402
from screening_baseline.data import (  # noqa: E402
    align_cohort_labels,
    cohort_from_splits,
    encode_screening_matrix,
    validate_snapshot,
)
from screening_baseline.heuristic import load_heuristic  # noqa: E402
from screening_baseline.rf_screen import rf_field_importance  # noqa: E402
from screening_baseline.tau import tau_months_for  # noqa: E402

SNAPSHOT_ROOT = ROOT / "results" / "field_pool_snapshots_20261202_RSTATE"
COX_TABLE_DEFAULT = (
    ROOT / "results" / "cox_converged_recompute_20261203" / "r3r4_summary"
    / "cox_r3r4_summary_all.csv"
)
DEFAULT_OUT_ROOT = ROOT / "results" / "screening_baseline_20261206"


def resolve_paths(args) -> dict:
    study = display_to_study(args.dataset)
    snapshot = Path(args.snapshot) if args.snapshot else (
        SNAPSHOT_ROOT / args.pool / args.dataset / "snapshot.json"
    )
    splits = Path(args.splits) if args.splits else (
        endpoint_split_root(args.endpoint) / study
    )
    label = Path(args.label) if args.label else endpoint_label_path(
        args.dataset, args.endpoint
    )
    cox_table = Path(args.cox_table) if args.cox_table else COX_TABLE_DEFAULT
    out = Path(args.out) if args.out else DEFAULT_OUT_ROOT / args.dataset
    missing = [str(p) for p in (snapshot, splits, label) if not p.exists()]
    if missing:
        raise FileNotFoundError("missing required inputs:\n  " + "\n  ".join(missing))
    return {"snapshot": snapshot, "splits": splits, "label": label,
            "cox_table": cox_table, "out": out}


def json_safe(payload):
    return json.loads(json.dumps(payload, default=float, ensure_ascii=False))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--endpoint", default="OS", choices=["OS", "PFI"])
    parser.add_argument("--pool", default="formal", choices=["formal"])
    parser.add_argument("--snapshot", default="")
    parser.add_argument("--splits", default="")
    parser.add_argument("--label", default="")
    parser.add_argument("--cox-table", default="")
    parser.add_argument("--out", default="")
    parser.add_argument("--n-estimators", type=int, default=500,
                        help="official default 500; smaller values are for smoke only")
    parser.add_argument("--n-jobs", type=int, default=8)
    parser.add_argument("--fields", default="",
                        help="optional comma-separated subset override for smoke/tests")
    parser.add_argument("--skip-cox", action="store_true",
                        help="run RF only (e.g. when no heuristic table exists)")
    parser.add_argument("--tau-override", type=float, default=None,
                        help="ordinary tau override; the driver never searches tau")
    args = parser.parse_args()
    try:
        return _run(args)
    except ValueError as err:
        print(f"error: {err}", file=sys.stderr)
        return 1


def _run(args) -> int:
    paths = resolve_paths(args)
    snapshot = json.loads(Path(paths["snapshot"]).read_text(encoding="utf-8"))
    cohort = cohort_from_splits(paths["splits"])
    labels = align_cohort_labels(
        cohort["patients"], pd.read_csv(paths["label"])
    )
    candidate = [str(f) for f in snapshot["fields"]]
    validate_snapshot(
        snapshot, args.dataset, args.pool, cohort["patients"], candidate
    )
    if args.fields:
        wanted = [f.strip() for f in args.fields.split(",") if f.strip()]
        unknown = sorted(set(wanted) - set(candidate))
        if unknown:
            raise ValueError(f"--fields not in snapshot pool: {unknown}")
        candidate = [f for f in candidate if f in wanted]
        if not candidate:
            raise ValueError("--fields left an empty candidate pool")
    design = encode_screening_matrix(snapshot, cohort["patients"], candidate)

    tau = args.tau_override if args.tau_override is not None else tau_months_for(
        args.dataset, args.endpoint
    )
    summary: dict = {
        "dataset": args.dataset,
        "endpoint": args.endpoint,
        "pool": args.pool,
        "n_patients": len(cohort["patients"]),
        "n_events": int(labels["delta"].sum()),
        "n_censored": int((~labels["delta"].astype(bool)).sum()),
        "candidate_fields": candidate,
        "n_candidate_fields": len(candidate),
        "tau": tau,
        "snapshot": str(paths["snapshot"]),
        "splits": str(paths["splits"]),
        "label": str(paths["label"]),
        "extra_label_patients": labels["extra_label_patients"],
        "encoding": {
            "n_patients": design["n_patients"],
            "n_columns": len(design["columns"]),
            "rare_threshold": design["encoder"]["rare_threshold"],
            "field_order": design["field_order"],
        },
    }

    cox_result = None
    partial = False
    if not args.skip_cox:
        heuristic = load_heuristic(paths["cox_table"], args.dataset, set(candidate))
        if heuristic is None:
            summary["cox_screening"] = {
                "status": "missing_input",
                "reason": f"no single-field Cox table at {paths['cox_table']}; "
                          "the heuristic order cannot be built; RF results "
                          "are still produced",
            }
            partial = True
        else:
            summary["cox_heuristic_excluded"] = heuristic["excluded"]
            summary["cox_heuristic_exclusion_reasons"] = heuristic["reasons"]
            if not heuristic["order"]:
                raise ValueError(
                    f"all candidate fields excluded from the heuristic for "
                    f"{args.dataset}; no Cox screening order exists"
                )
            cox_result = run_stepwise(
                design, labels["times"], labels["delta"].astype(bool),
                heuristic["order"],
            )
            summary["cox_screening"] = {
                "status": "complete",
                "heuristic_table": str(paths["cox_table"]),
                "heuristic": heuristic["order"],
                "selected": cox_result["selected"],
                "ci": cox_result["ci"],
                "aic": cox_result["aic"],
                "null_ll": cox_result["null_ll"],
                "null_aic": cox_result["null_aic"],
                "null_ci": cox_result["null_ci"],
                "n_steps": cox_result["n_steps"],
                "n_accepted": cox_result["n_accepted"],
                "n_failed": cox_result["n_failed"],
                "n_warning": cox_result["n_warning"],
            }
    else:
        summary["cox_screening"] = {"status": "skipped", "reason": "--skip-cox"}

    rf_result = rf_field_importance(
        design, labels["times"], labels["delta"].astype(bool), tau,
        n_estimators=args.n_estimators, n_jobs=args.n_jobs,
    )
    summary["rf_importance"] = rf_result

    out = Path(paths["out"])
    out.mkdir(parents=True, exist_ok=True)
    (out / "screening_summary.json").write_text(
        json.dumps(json_safe(summary), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    if cox_result is not None:
        step_rows = []
        for i, step in enumerate(cox_result["steps"]):
            row = {
                "step": i,
                "field": step["field"],
                "candidate": ";".join(step["candidate"]),
                "n_columns_raw": step["n_columns_raw"],
                "n_columns_independent": step["n_columns_independent"],
                "status": step.get("status", ""),
                "warning": step.get("warning", ""),
                "error": step.get("error", ""),
                "note": step.get("note", ""),
                "decision": step.get("decision", ""),
                "ci": step.get("ci", ""),
                "aic": step.get("aic", ""),
                "ll": step.get("ll", ""),
                "ll_ge_null": step.get("ll_ge_null", ""),
                "dropped_columns": json.dumps(step["dropped_columns"],
                                              ensure_ascii=False),
            }
            step_rows.append(row)
        pd.DataFrame(step_rows).to_csv(out / "cox_steps.csv", index=False)
    selected_fields = {
        "dataset": args.dataset,
        "endpoint": args.endpoint,
        "cox_selected": cox_result["selected"] if cox_result is not None else [],
        "rf_top_k": rf_result["top_k"],
    }
    (out / "selected_fields.json").write_text(
        json.dumps(json_safe(selected_fields), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    rf_rows = [
        {"rank": i + 1, **row}
        for i, row in enumerate(rf_result["per_field"])
    ]
    pd.DataFrame(rf_rows).to_csv(out / "rf_importance.csv", index=False)

    print(json.dumps(
        {k: summary[k] for k in
         ("dataset", "endpoint", "n_patients", "n_events", "n_censored",
          "n_candidate_fields", "tau", "cox_screening", "rf_importance")},
        ensure_ascii=False, indent=2, default=float))
    print(f"outputs written to {out}")
    if partial:
        print("PARTIAL: Cox screening missing its input table; "
              "only RF results are complete", file=sys.stderr)
        return 3
    return 0


if __name__ == "__main__":
    sys.exit(main())
