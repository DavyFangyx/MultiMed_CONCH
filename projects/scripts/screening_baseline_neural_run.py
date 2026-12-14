#!/usr/bin/env python3
"""MLP/SNN stepwise field screening driver (no five-fold training here).

Screens once on the full cohort (existing folds' train+val union) with the
fixed 12-epoch discrete-NLL config and the field-penalized score
J(S) = 2*NLL_sum(S) + 2*|S|.  Writes per-model summaries and steps into
results/screening_baseline_20261206/neural/{DS}/ and a
selected_fields.json with mlp_selected / snn_selected lists for the existing
downstream dry-run entry.

Example:
  python scripts/screening_baseline_neural_run.py --dataset TCGA-BLCA
  python scripts/screening_baseline_neural_run.py --dataset TCGA-BLCA \\
      --model mlp --fields demographic.age_at_index,demographic.days_to_birth \\
      --out results/screening_baseline_20261206/neural/smoke/TCGA-BLCA
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
for extra in (str(ROOT / "src"), str(ROOT / "Clinic_Analyzer")):
    if extra not in sys.path:
        sys.path.insert(0, extra)

from common.patient_set import (  # noqa: E402
    display_to_study,
    endpoint_label_path,
    endpoint_split_root,
)
from screening_baseline.data import (  # noqa: E402
    align_cohort_labels,
    cohort_from_splits,
    encode_screening_matrix,
    validate_snapshot,
)
from screening_baseline.heuristic import load_heuristic  # noqa: E402
from screening_baseline.neural_screen import (  # noqa: E402
    build_neural_rows,
    fit_cohort_bins,
    run_neural_stepwise,
)

SNAPSHOT_ROOT = ROOT / "results" / "field_pool_snapshots_20261202_RSTATE"
HANDOFF_ROOT = ROOT / "results" / "r3r4_20261203" / "r3r4_summary_mlp_snn"
DEFAULT_OUT_ROOT = ROOT / "results" / "screening_baseline_20261206" / "neural"
HANDOFF_TABLE = {
    "mlp_clinic_flatten": "handoff_all_mlp_clinic_flatten.csv",
    "snn_clinic_flatten": "handoff_all_snn_clinic_flatten.csv",
}


def json_safe(payload):
    return json.loads(json.dumps(payload, default=float, ensure_ascii=False))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--endpoint", default="OS", choices=["OS", "PFI"])
    parser.add_argument("--pool", default="formal", choices=["formal"])
    parser.add_argument("--model", default="both",
                        choices=["mlp", "snn", "both"])
    parser.add_argument("--snapshot", default="")
    parser.add_argument("--splits", default="")
    parser.add_argument("--label", default="")
    parser.add_argument("--handoff-dir", default=str(HANDOFF_ROOT))
    parser.add_argument("--out", default="")
    parser.add_argument("--fields", default="",
                        help="optional comma-separated subset override for smoke")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda:0"],
                        help="Bind one physical GPU with CUDA_VISIBLE_DEVICES and use cuda:0")
    args = parser.parse_args()

    study = display_to_study(args.dataset)
    snapshot_path = Path(args.snapshot) if args.snapshot else (
        SNAPSHOT_ROOT / args.pool / args.dataset / "snapshot.json"
    )
    splits = Path(args.splits) if args.splits else (
        endpoint_split_root(args.endpoint) / study
    )
    label = Path(args.label) if args.label else endpoint_label_path(
        args.dataset, args.endpoint
    )
    for path in (snapshot_path, splits, label):
        if not path.exists():
            raise FileNotFoundError(f"missing input: {path}")

    snapshot = json.loads(snapshot_path.read_text(encoding="utf-8"))
    cohort = cohort_from_splits(splits)
    labels = align_cohort_labels(cohort["patients"], pd.read_csv(label))
    candidate = [str(f) for f in snapshot["fields"]]
    validate_snapshot(snapshot, args.dataset, args.pool, cohort["patients"],
                      candidate)
    if args.fields:
        wanted = [f.strip() for f in args.fields.split(",") if f.strip()]
        unknown = sorted(set(wanted) - set(candidate))
        if unknown:
            raise ValueError(f"--fields not in snapshot pool: {unknown}")
        candidate = [f for f in candidate if f in wanted]
        if not candidate:
            raise ValueError("--fields left an empty candidate pool")

    design = encode_screening_matrix(snapshot, cohort["patients"], candidate)
    neural_rows = build_neural_rows(snapshot, cohort["patients"], design)
    bins_info = fit_cohort_bins(labels["times"], labels["delta"].astype(bool))
    censor = labels["censorship"].astype(np.int64)

    out = Path(args.out) if args.out else DEFAULT_OUT_ROOT / args.dataset
    out.mkdir(parents=True, exist_ok=True)
    models = (["mlp_clinic_flatten"] if args.model == "mlp"
              else ["snn_clinic_flatten"] if args.model == "snn"
              else ["mlp_clinic_flatten", "snn_clinic_flatten"])
    selected: dict[str, list[str]] = {}
    for model_name in models:
        handoff = load_heuristic(
            Path(args.handoff_dir) / HANDOFF_TABLE[model_name],
            args.dataset, set(candidate),
        )
        if handoff is None:
            raise FileNotFoundError(
                f"no heuristic table for {model_name}: {args.handoff_dir}"
            )
        if not handoff["order"]:
            raise ValueError(
                f"all candidate fields excluded from the {model_name} "
                "heuristic; no screening order exists"
            )
        outcome = run_neural_stepwise(
            model_name, neural_rows, design["field_order"], handoff["order"],
            bins_info["bins"], censor, labels["times"],
            labels["delta"].astype(bool), epochs=args.epochs, device=args.device,
        )
        summary = {
            "dataset": args.dataset,
            "endpoint": args.endpoint,
            "pool": args.pool,
            "model": model_name,
            "n_patients": len(cohort["patients"]),
            "n_events": int(labels["delta"].sum()),
            "n_censored": int((~labels["delta"].astype(bool)).sum()),
            "candidate_fields": candidate,
            "n_candidate_fields": len(candidate),
            "epochs": args.epochs,
            "seed": 0,
            "device": args.device,
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
            "loss": "nll_surv alpha=0 reduction=sum",
            "score": ("field_penalized_score = 2*NLL_sum + 2*n_fields; "
                      "constant baseline hazards shared, not penalized"),
            "bin_edges": [float(e) for e in bins_info["edges"]],
            "heuristic": handoff["order"],
            "heuristic_excluded": handoff["excluded"],
            "heuristic_exclusion_reasons": handoff["reasons"],
            "selected": outcome["selected"],
            "ci": outcome["ci"],
            "ci_null": outcome["ci_null"],
            "field_penalized_score": outcome["score"],
            "score_null": outcome["score_null"],
            "nll_null": outcome["nll_null"],
            "baseline_hazards": outcome["baseline_hazards"],
            "baseline_d": outcome["baseline_d"],
            "baseline_n": outcome["baseline_n"],
            "n_steps": outcome["n_steps"],
            "n_accepted": outcome["n_accepted"],
            "n_failed": outcome["n_failed"],
            "n_warning": outcome["n_warning"],
        }
        (out / f"{model_name}_screening_summary.json").write_text(
            json.dumps(json_safe(summary), ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        step_rows = []
        for i, step in enumerate(outcome["steps"]):
            step_rows.append({
                "step": i,
                "field": step["field"],
                "candidate": ";".join(step["candidate"]),
                "status": step.get("status", ""),
                "warning": step.get("warning", ""),
                "error": step.get("error", ""),
                "note": step.get("note", ""),
                "decision": step.get("decision", ""),
                "ci": step.get("ci", ""),
                "nll": step.get("nll", ""),
                "n_fields": step.get("n_fields", ""),
                "field_penalized_score": step.get("field_penalized_score", ""),
                "reason": step.get("reason", ""),
            })
        pd.DataFrame(step_rows).to_csv(out / f"{model_name}_steps.csv",
                                       index=False)
        selected[model_name] = outcome["selected"]
        print(json.dumps(
            {k: summary[k] for k in
             ("dataset", "model", "n_patients", "n_events", "n_candidate_fields",
              "selected", "ci", "field_penalized_score", "n_steps",
              "n_accepted", "n_failed")},
            ensure_ascii=False, indent=2, default=float))

    payload_path = out / "selected_fields.json"
    if payload_path.is_file():
        existing = json.loads(payload_path.read_text(encoding="utf-8"))
        if existing.get("dataset") not in (None, args.dataset):
            raise ValueError(
                f"existing selected_fields.json belongs to "
                f"{existing.get('dataset')!r}, refusing to overwrite another "
                f"dataset's product"
            )
        if existing.get("endpoint") not in (None, args.endpoint):
            raise ValueError(
                f"existing selected_fields.json uses endpoint "
                f"{existing.get('endpoint')!r}, refusing to mix endpoints"
            )
    else:
        existing = {}
    payload = {
        "dataset": args.dataset,
        "endpoint": args.endpoint,
        "cox_selected": existing.get("cox_selected", []),
        "rf_top_k": existing.get("rf_top_k", {}),
        "mlp_selected": (
            selected.get("mlp_clinic_flatten")
            if "mlp_clinic_flatten" in selected
            else existing.get("mlp_selected", [])
        ),
        "snn_selected": (
            selected.get("snn_clinic_flatten")
            if "snn_clinic_flatten" in selected
            else existing.get("snn_selected", [])
        ),
    }
    payload_path.write_text(
        json.dumps(json_safe(payload), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"outputs written to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
