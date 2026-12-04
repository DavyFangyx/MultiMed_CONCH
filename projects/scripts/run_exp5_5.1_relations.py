#!/usr/bin/env python
"""Run experiment-five 5.1 relations for one manifest per dataset, CPU only.

Each dataset is an independent subprocess (``python -m multimodal.cli --stage
relations``) so a not-estimable pair in one dataset cannot stop the others.
The CLI returns 2 for a ``partial`` result (at least one not-estimable pair);
that is recorded as a completed run, not an infrastructure failure.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import datetime as dt
import json
import os
import subprocess
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DISPLAY = {
    "tcga_kirc": "TCGA-KIRC",
    "tcga_lihc": "TCGA_LIHC",
    "tcga_luad": "TCGA-LUAD",
    "tcga_lusc": "TCGA-LUSC",
}


def utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def run_one(study: str, out_root: Path, threads: int) -> dict:
    display = DISPLAY[study]
    dataset_dir = out_root / display
    manifest = dataset_dir / "manifest.json"
    out = dataset_dir / "relations"
    log_dir = dataset_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / "relations.log"
    env = dict(os.environ)
    env["PYTHONPATH"] = str(PROJECT_ROOT / "src")
    env["OMP_NUM_THREADS"] = str(threads)
    env["MKL_NUM_THREADS"] = str(threads)
    env["OPENBLAS_NUM_THREADS"] = str(threads)
    command = [sys.executable, "-m", "multimodal.cli", "--stage", "relations",
               "--manifest", str(manifest), "--out", str(out)]
    started = utc_now()
    t0 = time.time()
    with log_path.open("w", encoding="utf-8") as handle:
        handle.write(f"started_utc={started}\n")
        handle.write(f"command={' '.join(command)}\n")
        handle.flush()
        proc = subprocess.run(command, cwd=str(PROJECT_ROOT), env=env,
                              stdout=handle, stderr=subprocess.STDOUT, text=True)
    duration = time.time() - t0
    finished = utc_now()
    stdout = log_path.read_text(encoding="utf-8")
    try:
        message = json.loads(stdout.strip().splitlines()[-1])
    except (json.JSONDecodeError, IndexError):
        message = {}
    status = "completed" if proc.returncode in (0, 2) else "failed"
    record = {
        "dataset": display,
        "study": study,
        "status": status,
        "returncode": proc.returncode,
        "cli_status": message.get("status", ""),
        "rows": message.get("rows", ""),
        "not_estimable": message.get("not_estimable", ""),
        "started_utc": started,
        "finished_utc": finished,
        "duration_seconds": round(duration, 3),
        "threads": threads,
        "command": " ".join(command),
        "log": str(log_path),
        "out": str(out),
    }
    with (dataset_dir / "run_status.json").open("w", encoding="utf-8") as handle:
        json.dump(record, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    return record


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", default=list(DISPLAY), choices=list(DISPLAY))
    parser.add_argument("--out-root", type=Path,
                        default=PROJECT_ROOT / "results" / "experiment5_5.1_real_20261203")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args(argv)
    records: list[dict] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(run_one, study, args.out_root, args.threads): study
                   for study in args.datasets}
        for future in concurrent.futures.as_completed(futures):
            record = future.result()
            records.append(record)
            print(json.dumps(record, ensure_ascii=False), flush=True)
    records.sort(key=lambda item: item["dataset"])
    summary = {
        "status": "complete" if all(item["status"] == "completed" for item in records) else "failed",
        "started_utc": min(item["started_utc"] for item in records),
        "finished_utc": max(item["finished_utc"] for item in records),
        "wall_seconds_max": max(item["duration_seconds"] for item in records),
        "workers": args.workers,
        "threads_per_worker": args.threads,
        "datasets": records,
    }
    path = args.out_root / "run_status.json"
    with path.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    print(json.dumps({"status": summary["status"], "out": str(path),
                      "wall_seconds_max": summary["wall_seconds_max"]}, ensure_ascii=False))
    return 0 if summary["status"] == "complete" else 1


if __name__ == "__main__":
    raise SystemExit(main())
