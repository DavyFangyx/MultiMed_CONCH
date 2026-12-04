#!/usr/bin/env python3
"""Build a pre-training R3/R4 one-task plan from canonical split/label/bank.

The plan is written before the run and contains no checkpoint content hash.
The actual run receipt (written by evaluate.run_one) supplies per-fold
checkpoint/prediction credentials afterwards.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _path in (ROOT, ROOT / "src"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from discovery.r3r4_job_scope import build_task_identity  # noqa: E402


def _write_text(path: Path, text: str) -> None:
    if path.exists():
        if path.read_text(encoding="utf-8") == text:
            return
        raise FileExistsError(f"refusing to overwrite different existing output: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split-file", type=Path, required=True)
    parser.add_argument("--label-file", type=Path, required=True)
    parser.add_argument("--bank-dir", type=Path, required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--field", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--view", choices=("full", "r_only"), required=True)
    parser.add_argument("--encoding", required=True)
    parser.add_argument("--pool", default="research")
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    identity, task_id, fold_support = build_task_identity(
        dataset=args.dataset, field=args.field, model=args.model, view=args.view,
        encoding=args.encoding, pool=args.pool, split_file=args.split_file,
        label_file=args.label_file, bank_root=args.bank_dir,
        folds=(int(args.fold),), epochs=int(args.epochs), seed=int(args.seed),
    )
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    plan_path = out / "plan.csv"
    import io
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=[
        "task_id", "task_identity", "status", "n_folds", "dataset", "field", "model", "view",
    ])
    writer.writeheader()
    writer.writerow({"task_id": task_id, "task_identity": json.dumps(identity, ensure_ascii=False),
                     "status": "ready", "n_folds": 1, "dataset": args.dataset,
                     "field": args.field, "model": args.model, "view": args.view})
    _write_text(plan_path, buffer.getvalue())
    test_ids = list(fold_support[int(args.fold)])
    labels_frame = list(csv.DictReader(args.label_file.open("r", encoding="utf-8-sig", newline="")))
    labels_by_case = {}
    for raw in labels_frame:
        case = str(raw.get("case_id", "")).strip()
        if case:
            labels_by_case[case] = {
                "time": float(raw["survival_months"]),
                "event": int(1 - float(raw["censorship"])),
            }
    missing = sorted(set(test_ids) - set(labels_by_case))
    if missing:
        raise ValueError(f"canonical label file lacks split patients: {missing[:10]}")
    support = {args.dataset: {"folds": {str(args.fold): test_ids}, "fields": [args.field]}}
    labels = {args.dataset: {pid: labels_by_case[pid] for pid in test_ids}}
    _write_text(out / "support.json", json.dumps(support, ensure_ascii=False, indent=2) + "\n")
    _write_text(out / "labels.json", json.dumps(labels, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"status": "complete", "task_id": task_id, "plan": str(plan_path),
                      "folds": [args.fold], "patients": len(test_ids)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
