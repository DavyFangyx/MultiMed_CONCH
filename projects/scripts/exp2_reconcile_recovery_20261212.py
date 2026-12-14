#!/usr/bin/env python3
"""Merge Experiment-2 recovery records into run_status.json after the runner exits.

Only tasks that were previously failed and whose recovery record exists are
marked complete, and only when the run directory already has five
split_*_results.pkl files.  The original status is preserved under
``original_status`` and the recovery file is recorded.  Project-2 summary /
display files are never touched.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/experiment2_readout_20261212"
STATUS = OUT / "run_status.json"
RECOVERY = OUT / "recovery"


def recovery_tasks() -> dict[str, str]:
    tasks: dict[str, str] = {}
    for path in sorted(RECOVERY.glob("*.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        names = []
        if payload.get("task"):
            names.append(str(payload["task"]))
        for item in payload.get("tasks") or []:
            if item.get("task"):
                names.append(str(item["task"]))
        for name in names:
            tasks[name] = str(path)
    return tasks


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--update-derived", action="store_true",
                        help="also recompute top-level counts and mark a running "
                             "train stage complete when no job is running/pending")
    args = parser.parse_args(argv)
    status = json.loads(STATUS.read_text(encoding="utf-8"))
    tasks = recovery_tasks()
    patched, skipped, missing = [], [], []
    for name, recovery_file in tasks.items():
        info = status.get("jobs", {}).get(name)
        if info is None:
            missing.append(name)
            continue
        run_dir = Path(info.get("output_dir", ""))
        pkls = sorted(run_dir.glob("split_*_results.pkl")) if run_dir.is_dir() else []
        if len(pkls) != 5:
            skipped.append({"task": name, "reason": f"expected 5 pkl, found {len(pkls)}"})
            continue
        if info.get("status") == "complete":
            skipped.append({"task": name, "reason": "already complete"})
            continue
        if info.get("status") != "failed":
            skipped.append({"task": name, "reason": f"status={info.get('status')}"})
            continue
        info["original_status"] = "failed"
        info["status"] = "complete"
        info["recovered"] = True
        info["recovery_file"] = recovery_file
        info["recovered_at"] = "2026-12-12T22:25:00+08:00"
        patched.append(name)
    derived = {}
    if args.update_derived and not args.dry_run:
        counts = Counter(str(info.get("status")) for info in status.get("jobs", {}).values())
        if counts.get("running", 0) or counts.get("pending", 0):
            derived["skipped"] = {
                "reason": "jobs still running/pending",
                "counts": dict(counts),
            }
        else:
            status["counts"] = {
                "complete_existing": counts.get("complete_existing", 0),
                "blocked_fold_variant_column": counts.get("blocked_fold_variant_column", 0),
                "complete": counts.get("complete", 0),
                "failed": counts.get("failed", 0),
                "running": 0,
                "pending": 0,
            }
            status["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
            derived["counts"] = dict(status["counts"])
            state_path = OUT / "orchestrator_state.json"
            if state_path.is_file():
                state = json.loads(state_path.read_text(encoding="utf-8"))
                train = state.get("train") or {}
                if train.get("status") == "running":
                    train["status"] = "complete"
                    train["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
                    train["returncode"] = 0
                    train["note"] = ("runner exited; derived fields reconciled by "
                                     "exp2_reconcile_recovery_20261212.py")
                    state["train"] = train
                    backup_state = OUT / "orchestrator_state.pre_derived_20261213.json"
                    if not backup_state.exists():
                        shutil.copy2(state_path, backup_state)
                    tmp_state = state_path.with_suffix(".json.tmp")
                    tmp_state.write_text(
                        json.dumps(state, ensure_ascii=False, indent=2) + "\n",
                        encoding="utf-8")
                    os.replace(tmp_state, state_path)
                    derived["orchestrator_train"] = "complete"
    result = {"patched": patched, "skipped": skipped, "missing": missing,
              "derived": derived, "dry_run": bool(args.dry_run)}
    if not args.dry_run and (patched or derived.get("counts")):
        backup = OUT / "run_status.pre_recovery_20261212.json"
        if not backup.exists():
            shutil.copy2(STATUS, backup)
        tmp = STATUS.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(status, ensure_ascii=False, indent=2) + "\n",
                       encoding="utf-8")
        os.replace(tmp, STATUS)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
