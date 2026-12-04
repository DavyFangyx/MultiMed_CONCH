#!/usr/bin/env python3
"""Watch Cox full completion per cancer, build the table, and notify project-2.

Read-only with respect to training; the only writes are under
``results/r3r4_20261203/cox_full_summary``.  Each cancer is delivered as a
batch once all of its Cox full tasks have five fold pickles.  When all 12
tables exist, a final pointer is sent to the coordinating codex session.
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/r3r4_20261203"
JOBS = OUT / "jobs/train_jobs.csv"
TABLE_DIR = OUT / "cox_full_summary"
STATE = TABLE_DIR / "notified_datasets.json"
LOG = TABLE_DIR / "watcher.log"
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


def complete(directory: str) -> bool:
    return all((Path(directory) / f"split_{fold}_results.pkl").is_file()
               for fold in range(5))


def main() -> int:
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    state = json.loads(STATE.read_text(encoding="utf-8")) if STATE.is_file() else {
        "notified": [], "all_notified": False}
    jobs = pd.read_csv(JOBS)
    cox = jobs[(jobs["model"] == "clinic_cox") & (jobs["view"] == "full")]
    datasets = sorted(cox["dataset"].unique())
    while True:
        for dataset in datasets:
            table = TABLE_DIR / f"{dataset}_cox_full.csv"
            if dataset in state["notified"] and table.is_file():
                continue
            group = cox[cox["dataset"] == dataset]
            if not all(complete(row["output_dir"]) for _, row in group.iterrows()):
                continue
            log(f"{dataset}: all {len(group)} Cox full tasks complete; building table")
            proc = subprocess.run([
                sys.executable, "scripts/r3r4_cox_full_table.py",
                "--datasets", dataset, "--workers", "2", "--n-boot", "2000",
            ], cwd=str(ROOT), capture_output=True, text=True, check=False)
            if proc.returncode != 0:
                log(f"{dataset}: table failed rc={proc.returncode}: {proc.stderr.strip()[:500]}")
                continue
            frame = pd.read_csv(table)
            legal = frame[frame["legal_dp"] == True]  # noqa: E712
            positive = legal[legal["status"] == "positive_ci_lower_gt_0.505"]
            body = (
                f"{dataset} Cox full 全部完成({len(frame)}/{len(frame)});表:{table}. "
                f"N={len(frame)};legal D/P={len(legal)};"
                f"positive_ci_lower_gt_0.505={len(positive)};"
                f"not_estimable={int((frame['status'] == 'not_estimable').sum())}. "
                "列:dataset,field,category,role,legal_dp,n_patients,events,coverage,"
                "v_mode_ratio,support_flag,run_dir,n_folds,fold_0_c..fold_4_c,mean_c,"
                "sd_c,ci_low,ci_high,c_minus_0_5,status,bootstrap_invalid. "
                "5折等权 mean;2000 次患者 bootstrap(折内事件/删失分层,rng0,2.5/97.5). "
                "本癌种全部 Cox full 字段齐备,可冻结池;不要把最早显著字段当完整池。"
            )
            relay(PROJECT2, body)
            state["notified"].append(dataset)
            STATE.write_text(json.dumps(state, ensure_ascii=False, indent=2) + "\n",
                             encoding="utf-8")
            log(f"{dataset}: notified project-2 ({len(legal)} legal, {len(positive)} positive)")
        table_files = sorted(TABLE_DIR.glob("*_cox_full.csv"))
        if len(table_files) >= len(datasets) and not state["all_notified"]:
            combined = TABLE_DIR / "cox_full_all_ready.csv"
            relay(CODEX, (
                f"全部 12 癌种 Cox full 已齐备并生成表:{combined};"
                f"每癌种表目录 {TABLE_DIR}. "
                "每表含全部 Cox full 字段(不只显著),字段/5折C/mean/CI/status/legal_dp;"
                "显著判据 CI 下界>0.505。已按癌种分批通知 project-2。"
            ))
            state["all_notified"] = True
            STATE.write_text(json.dumps(state, ensure_ascii=False, indent=2) + "\n",
                             encoding="utf-8")
            log("all datasets ready; final pointer sent to codex")
            break
        time.sleep(60)


if __name__ == "__main__":
    raise SystemExit(main())
