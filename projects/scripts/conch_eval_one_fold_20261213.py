#!/usr/bin/env python3
"""Run one real Clinic_Analyzer fold against a CONCH prompt bank.

This is the per-fold worker used by ``conch_fivefold_entry_20261213.py``.  It
uses the stock ``evaluate.run_one`` path with ``field_full=True``: the bank's
formal scalar + readout columns are fed as the full model input, with the
bank's own R/V row layout.  One process = one fold, so each fold loads its own
per-fold CONCH bank and cannot apply a fold0 mapping to another fold.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _path in (ROOT / "Clinic_Analyzer", ROOT / "src", ROOT):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

import evaluate  # noqa: E402

TASK_PROTOCOL = "legacy_clinical_v1"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clinic-dir", required=True)
    parser.add_argument("--study", required=True)
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--modality", required=True)
    parser.add_argument("--results-dir", required=True)
    parser.add_argument("--fold", type=int, required=True)
    parser.add_argument("--endpoint", choices=("OS", "PFI"), required=True)
    parser.add_argument("--label-file", default=None)
    parser.add_argument("--split-dir", default=None)
    parser.add_argument("--label-col", default="survival_months")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)

    extra = [
        "--results_dir", str(args.results_dir),
        "--seed", str(args.seed),
        "--max_epochs", str(args.epochs),
        "--k_start", str(args.fold),
        "--k_end", str(args.fold + 1),
    ]
    if args.endpoint == "PFI":
        if not args.label_file or not args.split_dir:
            raise SystemExit("PFI requires --label-file and --split-dir")
        extra += [
            "--label_file", str(args.label_file),
            "--split_dir", str(args.split_dir),
            "--label_col", str(args.label_col),
        ]
    result = evaluate.run_one(
        clinic_dir=str(args.clinic_dir),
        study=str(args.study),
        run_name=str(args.run_name),
        modality=str(args.modality),
        exp_group="runs",
        extra_argv=extra,
        field_full=True,
        allow_management_fields=False,
    )
    print(json.dumps({
        "status": "complete", "results_dir": str(result),
        "fold": int(args.fold), "modality": str(args.modality),
        "protocol": TASK_PROTOCOL,
    }, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
