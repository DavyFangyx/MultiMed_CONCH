#!/usr/bin/env python3
"""Detached orchestration for the Experiment 2 single-column profile.

Stage A: train all schedulable arms with 4 workers on GPUs 5/6/7
         (scripts/exp2_readout_run_20261212.py --execute).
Stage B: score (R-only), export all views, summarize per dataset with
         bootstrap=2000 (scripts/exp2_readout_summarize_20261212.py).
Stage C: report the display-layer hand-off (results_display/..., built after
         this stage; not produced here).

Launch (detached; a new type-wise root and display root are explicit):
  nohup setsid /data/fangyuxuan/miniconda3/envs/SurvPGC/bin/python \
      scripts/exp2_readout_orchestrate_20261212.py \
      --out <new-type-wise-root> --display-root <new-display-root> --gpus 5,6,7 \
      > <new-type-wise-root>/logs/orchestrator.log 2>&1 < /dev/null &
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/experiment2_readout_20261212"
RUNNER = ROOT / "scripts/exp2_readout_run_20261212.py"
SUMMARIZER = ROOT / "scripts/exp2_readout_summarize_20261212.py"


def run_stage(name: str, command: list[str]) -> int:
    log_dir = OUT / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"orchestrator_{name}.log"
    state_path = OUT / "orchestrator_state.json"
    state = {}
    if state_path.is_file():
        state = json.loads(state_path.read_text(encoding="utf-8"))
    state[name] = {"started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                   "command": command, "status": "running"}
    state_path.write_text(json.dumps(state, ensure_ascii=False, indent=2) + "\n",
                          encoding="utf-8")
    print(f"[orchestrate] stage {name} start: {' '.join(command)}", flush=True)
    with log_path.open("a", encoding="utf-8") as handle:
        handle.write(f"\n### {time.strftime('%Y-%m-%dT%H:%M:%S%z')} "
                     f"{' '.join(command)}\n")
        handle.flush()
        rc = subprocess.run(command, cwd=str(ROOT), stdout=handle,
                            stderr=subprocess.STDOUT, check=False).returncode
    state[name].update({"finished_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                        "returncode": rc,
                        "status": "complete" if rc == 0 else "failed"})
    state_path.write_text(json.dumps(state, ensure_ascii=False, indent=2) + "\n",
                          encoding="utf-8")
    print(f"[orchestrate] stage {name} finished rc={rc}", flush=True)
    return rc


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpus", default="5,6,7")
    parser.add_argument("--workers-per-gpu", default=None,
                        help="per-GPU worker counts passed to the runner, e.g. "
                             "'1:3,5:2,6:2,7:3'")
    parser.add_argument("--cox-cpu-workers", type=int, default=0,
                        help="CPU-only Cox workers passed to the runner")
    parser.add_argument("--out", type=Path, required=True,
                        help="new type-wise results root shared by runner and summarizer")
    parser.add_argument("--display-root", type=Path, default=None,
                        help="new display output root; display stage is skipped when "
                             "omitted so the historical display root is never overwritten")
    parser.add_argument("--summary-workers", type=int, default=16)
    parser.add_argument("--skip-train", action="store_true")
    parser.add_argument("--skip-summary", action="store_true")
    parser.add_argument("--skip-preflight-blocked", action="store_true",
                        help="run the pending arms and leave fold-variant readout "
                             "columns unscheduled (reported as not estimable)")
    parser.add_argument("--tag", default="summary")
    args = parser.parse_args(argv)
    global OUT
    OUT = args.out.resolve()
    legacy_root = (ROOT / "results/experiment2_readout_20261212").resolve()
    if OUT == legacy_root:
        raise SystemExit(
            "--out points at the historical three-state root; pass a new "
            "type-wise root")
    OUT.mkdir(parents=True, exist_ok=True)

    common = ["--out", str(OUT)]

    if not args.skip_train:
        command = [sys.executable, str(RUNNER), "--execute",
                   "--gpus", args.gpus, *common]
        if args.workers_per_gpu:
            command += ["--workers-per-gpu", args.workers_per_gpu]
        if args.cox_cpu_workers:
            command += ["--cox-cpu-workers", str(args.cox_cpu_workers)]
        if args.skip_preflight_blocked:
            command.append("--skip-preflight-blocked")
        rc = run_stage("train", command)
        if rc == 3:
            print("[orchestrate] training refused to start (preflight/policy); "
                  "stopping", flush=True)
            return rc
        if rc != 0:
            print("[orchestrate] training finished with failed tasks; summarizing "
                  "the completed arms and recording failures", flush=True)

    if not args.skip_summary:
        command = [sys.executable, str(SUMMARIZER),
                   "--workers", str(args.summary_workers), "--tag", args.tag,
                   *common]
        rc = run_stage("summary", command)
        if rc != 0:
            print("[orchestrate] summary stage reported failures", flush=True)
            return rc

    display = ROOT / "scripts/exp2_display_20261212.py"
    if args.display_root is not None and display.is_file():
        display_root = args.display_root.resolve()
        command = [sys.executable, str(display), "--tag", args.tag,
                   "--readout-root", str(OUT), "--out-root", str(display_root)]
        rc = run_stage("display", command)
        if rc != 0:
            print("[orchestrate] display stage failed; training/summary products are "
                  "unaffected, see logs/orchestrator_display.log", flush=True)
    elif args.display_root is None:
        print("[orchestrate] display skipped: pass --display-root for a new display "
              "root (historical display root is not overwritten)", flush=True)
    else:
        print("[orchestrate] display script not found; training/summary products are "
              "complete", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
