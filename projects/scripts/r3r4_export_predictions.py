#!/usr/bin/env python3
"""Export patient-level prediction rows from a real run pkl.

This is a plain data conversion step: no plan, receipt, task-id or file-hash
gate.  An optional scoring artifact can add NLL/baseline columns.
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _path in (ROOT, ROOT / "src"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from common.run_record import run_record  # noqa: E402


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--field", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--view", choices=("full", "r_only"), required=True)
    parser.add_argument("--scoring", type=Path, default=None,
                        help="optional scoring_artifact.json with patient NLL/baseline")
    args = parser.parse_args(argv)
    with run_record(args.out, stage="r3r4.export_predictions", config={
        "run_dir": args.run_dir, "out": args.out, "fold": args.fold,
        "dataset": args.dataset, "field": args.field, "model": args.model,
        "view": args.view, "scoring": args.scoring,
    }) as record:
        pkl_path = args.run_dir / f"split_{args.fold}_results.pkl"
        if not pkl_path.is_file():
            raise FileNotFoundError(f"prediction pkl missing: {pkl_path}")
        with pkl_path.open("rb") as handle:
            results = pickle.load(handle)
        if not isinstance(results, dict) or not results:
            raise ValueError("prediction pkl is empty")
        scoring = None
        if args.scoring is not None:
            scoring = json.loads(args.scoring.read_text(encoding="utf-8"))
            if scoring.get("status") != "complete":
                raise ValueError(f"scoring artifact is not complete: {scoring.get('reason')}")
            if sorted(scoring.get("patients", [])) != sorted(str(pid) for pid in results):
                raise ValueError("scoring artifact patients differ from predictions")
        rows = []
        for pid in sorted(str(pid) for pid in results):
            payload = results[pid]
            censorship = float(payload["censorship"])
            if censorship not in (0.0, 1.0):
                raise ValueError(f"censorship is not 0/1 for {pid}")
            row = {"patient_id": pid, "time": float(payload["time"]),
                   "event": int(1 - censorship), "risk": float(payload["risk"])}
            if scoring is not None:
                row.update(scoring["scores"][pid])
            rows.append(row)
        out = args.out
        payload = [{"dataset": args.dataset, "field": args.field, "model": args.model,
                    "view": args.view, "fold": args.fold, "patients": rows}]
        path = out / "predictions.json"
        text = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
        if path.exists() and path.read_text(encoding="utf-8") != text:
            raise FileExistsError(f"refusing to overwrite different existing output: {path}")
        path.write_text(text, encoding="utf-8")
        record["summary"] = {"rows": len(rows)}
        print(json.dumps({"status": "complete", "rows": len(rows), "out": str(out)},
                         ensure_ascii=False))
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
