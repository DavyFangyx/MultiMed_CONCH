#!/usr/bin/env python3
"""Watch converged Cox single-field completion and deliver per-cancer tables.

Reads only the converged recompute directory, verifies five fold predictions
and five ``cox_fit_fold*.json`` with ``converged=True``, builds all-field C/CI
tables for full and R-only, and notifies project-2 only for full tables.
No training, no GPU, no writes outside the recompute directory.
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/cox_converged_recompute_20261203"
JOBS = OUT / "jobs/train_jobs.csv"
STATS = OUT / "stats/field_stats.csv"
STATE = OUT / "ws_state.json"
LOG = OUT / "ws.log"
RELAY = "/data/fangyuxuan/.agentworkforce/relay/bin/agent-relay-node"
SOCKET = "/run/user/1010/agent-relay/relay.sock"
PROJECT2 = "claude-trident-project-trident-project-2"
CODEX = "codex-trident-project-3@ubuntu-4u-gpu-server-254228224193785856"


def log(message: str) -> None:
    line = f"{time.strftime('%Y-%m-%dT%H:%M:%S%z')} {message}"
    print(line, flush=True)
    with LOG.open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")


def relay(target: str, body: str) -> None:
    proc = subprocess.run([RELAY, "send", "--socket", SOCKET, "--to", target,
                           "--body", body], capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        log(f"relay failed target={target}: {proc.stderr.strip()}")


def task_ready(job: dict) -> bool:
    directory = Path(job["output_dir"])
    if not all((directory / f"split_{fold}_results.pkl").is_file() for fold in range(5)):
        return False
    for fold in range(5):
        fit = directory / f"cox_fit_fold{fold}.json"
        if not fit.is_file():
            return False
        try:
            payload = json.loads(fit.read_text(encoding="utf-8"))
        except Exception:
            return False
        if payload.get("converged") is not True:
            return False
    return True


def build_table(dataset: str, view: str) -> tuple[bool, str]:
    proc = subprocess.run([
        sys.executable, "scripts/r3r4_cox_full_table.py",
        "--out", str(OUT), "--jobs", str(JOBS), "--stats", str(STATS),
        "--datasets", dataset, "--workers", "2", "--view", view,
    ], cwd=str(ROOT), capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        log(f"{dataset}/{view}: table failed rc={proc.returncode}: "
            f"{proc.stderr.strip()[:400]}")
        return False, ""
    path = OUT / ("cox_full_summary" if view == "full" else "cox_r_only_summary") \
        / f"{dataset}_cox_{'full' if view == 'full' else 'r_only'}.csv"
    return path.is_file(), str(path)


def main() -> int:
    state = json.loads(STATE.read_text(encoding="utf-8")) if STATE.is_file() else {
        "full": [], "r_only": [], "all_notified": False}
    jobs = pd.read_csv(JOBS)
    cox = jobs[jobs["model"] == "clinic_cox"]
    datasets = sorted(cox["dataset"].unique())
    while True:
        for dataset in datasets:
            group = cox[cox["dataset"] == dataset]
            for view in ("full", "r_only"):
                key = f"{dataset}/{view}"
                if key in state[view]:
                    continue
                view_jobs = group[group["view"] == view]
                if view_jobs.empty:
                    state[view].append(key)
                    continue
                if not all(task_ready(row.to_dict()) for _, row in view_jobs.iterrows()):
                    continue
                log(f"{dataset}/{view}: all {len(view_jobs)} tasks ready")
                ok, path = build_table(dataset, view)
                if not ok:
                    continue
                state[view].append(key)
                if view == "full":
                    frame = pd.read_csv(path)
                    legal = frame[frame["legal_dp"] == True]  # noqa: E712
                    positive = legal[legal["status"] == "positive_ci_lower_gt_0.505"]
                    relay(PROJECT2, (
                        f"{dataset} 新版 Cox full 全部完成({len(frame)}/{len(frame)});"
                        f"表:{path}. N={len(frame)};legal D/P={len(legal)};"
                        f"positive_ci_lower_gt_0.505={len(positive)};"
                        f"not_estimable={int((frame['status'] == 'not_estimable').sum())}. "
                        "全部字段均在此表(不只显著);5折等权 mean,2000 bootstrap CI;"
                        "可冻结池;请用新目录做配对,不覆盖旧 provisional。"
                    ))
                    log(f"{dataset}: full table notified project-2 ({len(legal)} legal, "
                        f"{len(positive)} positive)")
                STATE.write_text(json.dumps(state, ensure_ascii=False, indent=2) + "\n",
                                 encoding="utf-8")
        full_ready = [d for d in datasets
                      if f"{d}/full" in state["full"]
                      and f"{d}/r_only" in state["r_only"]]
        if len(full_ready) == len(datasets) and not state["all_notified"]:
            relay(CODEX, f"全部 {len(datasets)} 癌种新版 Cox full/R-only 表已齐;"
                         f"full 表目录 {OUT / 'cox_full_summary'},"
                         f"R-only 表目录 {OUT / 'cox_r_only_summary'}。")
            state["all_notified"] = True
            STATE.write_text(json.dumps(state, ensure_ascii=False, indent=2) + "\n",
                             encoding="utf-8")
            log("all Cox tables ready; codex notified")
            break
        time.sleep(60)


if __name__ == "__main__":
    raise SystemExit(main())
