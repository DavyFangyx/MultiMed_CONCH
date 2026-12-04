#!/usr/bin/env python3
"""Compute a patient NLL/baseline scoring artifact from a real run fold.

No plan/receipt/task-id is required; the command is ordinary experiment
configuration plus the actual run directory.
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
from discovery.r3r4_scoring import compute_scoring_artifact  # noqa: E402


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--field", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--view", choices=("full", "r_only"), required=True)
    args = parser.parse_args(argv)
    with run_record(args.out, stage="r3r4.score_predictions", config={
        "run_dir": args.run_dir, "out": args.out, "fold": args.fold,
        "dataset": args.dataset, "field": args.field, "model": args.model,
        "view": args.view,
    }) as record:
        task = {"dataset": args.dataset, "field": args.field,
                "model": args.model, "view": args.view}
        artifact = compute_scoring_artifact(task, args.run_dir, args.fold)
        path = args.out / "scoring_artifact.json"
        text = json.dumps(artifact, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
        if path.exists() and path.read_text(encoding="utf-8") != text:
            raise FileExistsError(f"refusing to overwrite different existing output: {path}")
        path.write_text(text, encoding="utf-8")
        record["summary"] = {"status": artifact["status"]}
        print(json.dumps({"status": artifact["status"], "out": str(args.out)}, ensure_ascii=False))
        return 0 if artifact["status"] == "complete" else 2


if __name__ == "__main__":
    raise SystemExit(main())
