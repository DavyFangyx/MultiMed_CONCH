#!/usr/bin/env python3
"""Summarize R3/R4 patient predictions, C/bootstrap and optional v.

No plan, receipt, task-id or file-hash gate is required.  Inputs are the
patient-level prediction rows and, optionally, canonical support/label files
or one snapshot for cross-checking.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _path in (ROOT, ROOT / "src"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from common.run_record import run_record  # noqa: E402
from discovery.r3r4_summary import write_summary_bundle  # noqa: E402
from field_graph.data import load_snapshot  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--stats", type=Path, default=None,
                        help="optional field_stats.csv for coverage/mode axes")
    parser.add_argument("--expected-support", type=Path, default=None)
    parser.add_argument("--expected-labels", type=Path, default=None)
    parser.add_argument("--snapshot", type=Path, default=None,
                        help="snapshot used only to derive support/labels for checks")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--n-bootstrap", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    with run_record(args.out, stage="r3r4.summarize", config={
        "predictions": args.predictions,
        "stats": args.stats,
        "expected_support": args.expected_support,
        "expected_labels": args.expected_labels,
        "snapshot": args.snapshot,
        "out": args.out,
        "n_bootstrap": args.n_bootstrap,
        "seed": args.seed,
    }) as record:
        predictions = json.loads(args.predictions.read_text(encoding="utf-8"))
        if not isinstance(predictions, list):
            raise ValueError("predictions must be a JSON list")
        expected_support = None
        expected_labels = None
        if args.expected_support is not None:
            expected_support = json.loads(args.expected_support.read_text(encoding="utf-8"))
            if args.expected_labels is not None:
                expected_labels = json.loads(args.expected_labels.read_text(encoding="utf-8"))
        elif args.snapshot is not None:
            snapshot = load_snapshot(args.snapshot)
            dataset = str(snapshot["dataset"])
            expected_support = {dataset: {
                "folds": {str(index): list(fold["test"]) for index, fold in enumerate(snapshot["folds"])},
                "fields": [str(field) for field in snapshot.get("fields", {})],
            }}
            expected_labels = {dataset: snapshot["labels"]}
        stats_rows = None
        if args.stats is not None:
            import csv
            with args.stats.open("r", encoding="utf-8-sig", newline="") as handle:
                stats_rows = list(csv.DictReader(handle))
            for row in stats_rows:
                for key in ("coverage", "v_mode_ratio"):
                    row[key] = float(row[key]) if row.get(key) not in (None, "") else None
        summary = write_summary_bundle(predictions, args.out, stats_rows=stats_rows,
                                       expected_support=expected_support,
                                       expected_labels=expected_labels,
                                       n_bootstrap=args.n_bootstrap, seed=args.seed)
        record["summary"] = {"status": summary["status"], "rows": len(summary["rows"]),
                             "figures": summary.get("figures")}
        print(json.dumps({"status": summary["status"], "out": str(args.out),
                          "rows": len(summary["rows"]), "figures": summary.get("figures")},
                         ensure_ascii=False))
        return 0 if summary["status"] in {"complete", "partial"} else 2


if __name__ == "__main__":
    raise SystemExit(main())
