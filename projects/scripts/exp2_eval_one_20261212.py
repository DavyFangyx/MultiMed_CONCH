#!/usr/bin/env python3
"""Experiment 2 (problem 2, 3a/3c) single-arm driver.

One task = one cancer x column x model x view, all five folds in one
``Clinic_Analyzer/evaluate.py`` process.  The stock CLI of ``evaluate.py``
derives the study from a ``field_bank``-style path, which the reconnect
``banks_no_parent/<dataset>/fold<K>/embeddings/pt`` layout does not match; this
driver therefore calls ``evaluate.run_one`` directly with the study supplied by
the job plan.  No training-semantics code is changed.

Task JSON (written by scripts/exp2_readout_run_20261212.py) fields:
  dataset, field, group_fields, onehot_fields, snapshot, study, endpoint,
  model, view, encoding, clinic_dir, results_base, run_name, label_file,
  split_dir, label_col, allow_management_fields, n_folds

Endpoint routing:
  OS  -> leave label_file/split_dir to the standard inference
         (Clinic_Analyzer/data/datasets_csv/metadata/<study>.csv,
          Clinic_Analyzer/data/splits/5foldcv/<study>)
  PFI -> pass --label_file results/labels_cdr_pfi/<study>__landmark_0.csv and
         --split_dir Clinic_Analyzer/data/splits/cdr_pfi/<study> explicitly
         (label column stays survival_months).

``--validate-only`` monkeypatches ``main.main`` to only build fold splits (no
model, no training) and prints train/val/test sizes.  This exercises the real
field resolution, fold-internal one-hot fitting, label and split loading.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _path in (ROOT / "Clinic_Analyzer", ROOT / "src", ROOT):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

import evaluate  # noqa: E402
import main as analyzer_main  # noqa: E402

DEFAULT_LABEL_COL = "survival_months"
TASK_PROTOCOL = "legacy_clinical_v1_type_wise_r2_full_vocab"


def _build_extra_argv(task: dict) -> list[str]:
    extra = [
        "--results_dir", str(task["results_base"]),
        "--seed", "0",
        "--max_epochs", "12",
        "--k_start", "-1",
        "--k_end", "-1",
        "--label_col", str(task.get("label_col") or DEFAULT_LABEL_COL),
        "--onehot_snapshot", str(task["snapshot"]),
        "--onehot_fields", json.dumps(task["onehot_fields"], ensure_ascii=False),
    ]
    if task.get("label_file"):
        extra += ["--label_file", str(task["label_file"])]
    if task.get("split_dir"):
        extra += ["--split_dir", str(task["split_dir"])]
    return extra


def _dry_main(args) -> None:
    """Validation-only replacement for main(): build fold splits, no model."""
    folds = range(int(args.k_start) if args.k_start >= 0 else 0,
                  int(args.k_end) if args.k_end >= 0 else int(args.k))
    for fold in folds:
        csv_path = os.path.join(args.split_dir, f"splits_{fold}.csv")
        train, val, test = args.dataset_factory.return_splits(args, csv_path, fold)
        print(
            f"[validate] fold{fold} train={len(train)} val={len(val)} "
            f"test={len(test)}",
            flush=True,
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", type=Path, required=True)
    parser.add_argument("--validate-only", action="store_true")
    args_ns = parser.parse_args(argv)
    task = json.loads(args_ns.task.read_text(encoding="utf-8"))
    if task.get("group_fields"):
        raise SystemExit(f"group arm is out of scope for this runner: {task['run_name']}")
    required = ["dataset", "field", "onehot_fields", "snapshot", "study",
                "model", "view", "clinic_dir", "results_base", "run_name"]
    missing = [key for key in required if not task.get(key)]
    if missing:
        raise SystemExit(f"task JSON missing required keys: {missing}")
    if not Path(task["clinic_dir"]).is_dir():
        raise SystemExit(f"clinic_dir missing: {task['clinic_dir']}")
    if not Path(task["snapshot"]).is_file():
        raise SystemExit(f"snapshot missing: {task['snapshot']}")
    if task.get("endpoint") == "PFI":
        if not task.get("label_file") or not task.get("split_dir"):
            raise SystemExit("PFI task requires explicit label_file and split_dir")
        if not Path(task["label_file"]).is_file():
            raise SystemExit(f"PFI label file missing: {task['label_file']}")
        if not Path(task["split_dir"]).is_dir():
            raise SystemExit(f"PFI split dir missing: {task['split_dir']}")
    results_dir = Path(task["results_base"]) / "runs" / task["run_name"] / task["model"]
    previous = results_dir / "exp2_task.json"
    if any(results_dir.glob("split_*_results.pkl")) or any(results_dir.glob("s_*_checkpoint.pt")):
        old_protocol = json.loads(previous.read_text(encoding="utf-8")).get("protocol") if previous.is_file() else None
        if old_protocol != TASK_PROTOCOL:
            raise SystemExit("refusing to overwrite three-state/unknown results with two-state encoding; use a separate output directory")
    if args_ns.validate_only:
        analyzer_main.main = _dry_main
    print(json.dumps({
        "run_name": task["run_name"], "dataset": task["dataset"],
        "study": task["study"], "endpoint": task.get("endpoint", "OS"),
        "model": task["model"], "view": task["view"],
        "validate_only": bool(args_ns.validate_only),
    }, ensure_ascii=False), flush=True)
    evaluate.run_one(
        clinic_dir=str(task["clinic_dir"]),
        study=str(task["study"]),
        run_name=str(task["run_name"]),
        modality=str(task["model"]),
        exp_group="runs",
        extra_argv=_build_extra_argv(task),
        allow_management_fields=bool(task.get("allow_management_fields", False)),
    )
    results_dir = (
        Path(task["results_base"]) / "runs" / task["run_name"] / task["model"]
    )
    results_dir.mkdir(parents=True, exist_ok=True)
    payload = dict(task)
    payload.update({
        "results_dir": str(results_dir),
        "completed_at": __import__("time").strftime("%Y-%m-%dT%H:%M:%S%z"),
        "protocol": TASK_PROTOCOL,
        "encoding": "type_wise",
        "vocab_scope": "full_cohort",
        "validate_only": bool(args_ns.validate_only),
    })
    (results_dir / "exp2_task.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
