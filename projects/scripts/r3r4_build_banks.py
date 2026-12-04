#!/usr/bin/env python3
"""Build the R3/R4 full and three-state R-only banks (CPU only).

The full prompt banks already exist.  This driver fills:
- prompt_r3 (R-only, three-state) per dataset;
- onehot full per fold (fold1-4; fold0 already exists);
- onehot_r3 (R-only, three-state) per fold.

It is resumable: a bank is skipped when its field_index.json exists.  No
training, no queue, no result overwrite.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
POLICY = "field-pool-inventory-2026-12-02-rstate"
SNAPSHOTS = "results/field_pool_snapshots_20261202_RSTATE/research"
DATASETS = [
    "TCGA-BLCA", "TCGA-GBM", "TCGA-HNSC", "TCGA-KIRC", "TCGA-LAML",
    "TCGA-LUAD", "TCGA-LUSC", "TCGA-OV", "TCGA-PAAD", "TCGA-SKCM",
    "TCGA-STAD", "TCGA_LIHC",
]
LOG_DIR = ROOT / "results/r3r4_20261203/logs/bank_build"
PYTHON = sys.executable


def bank_index(dataset: str, family: str, fit_tag: str) -> Path:
    return (ROOT / "outputs" / dataset / "field_bank" / family
            / POLICY / ("rv2" if family == "onehot_inventory" else "r3")
            / "research" / fit_tag / "landmark_0" / "field_index.json")


def run(label: str, command: list[str]) -> None:
    log_path = LOG_DIR / f"{label}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as handle:
        handle.write("# " + " ".join(command) + "\n")
        handle.flush()
        proc = subprocess.run(command, cwd=str(ROOT), stdout=handle,
                              stderr=subprocess.STDOUT, check=False)
    if proc.returncode != 0:
        raise SystemExit(f"bank build failed: {label} (rc={proc.returncode}, log={log_path})")
    print(f"[ok] {label}", flush=True)


def build_prompt_r3(dataset: str) -> None:
    index = bank_index(dataset, "prompt_inventory", "nofit")
    if index.is_file():
        return
    run(f"{dataset}_prompt_r3", [
        PYTHON, "scripts/build_inventory_field_bank.py", "prompt",
        "--dataset", dataset,
        "--snapshots-dir", SNAPSHOTS,
        "--expected-policy-version", POLICY,
        "--r-only", "--r-projection", "three_state",
    ])


def build_onehot(dataset: str, fold: int, r_only: bool) -> None:
    family = "onehot_inventory"
    tag = f"fold{fold}"
    index = (ROOT / "outputs" / dataset / "field_bank" / family / POLICY
             / ("r3" if r_only else "rv2") / "research" / tag
             / "landmark_0" / "field_index.json")
    if index.is_file():
        return
    command = [
        PYTHON, "scripts/build_inventory_field_bank.py", "onehot",
        "--dataset", dataset,
        "--snapshots-dir", SNAPSHOTS,
        "--expected-policy-version", POLICY,
        "--fit-fold", str(fold),
    ]
    if r_only:
        command += ["--r-only", "--r-projection", "three_state"]
    run(f"{dataset}_onehot_{'r3' if r_only else 'full'}_{tag}", command)


def main() -> int:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    for dataset in DATASETS:
        build_prompt_r3(dataset)
        for fold in range(5):
            build_onehot(dataset, fold, r_only=False)
            build_onehot(dataset, fold, r_only=True)
    summary = {
        "status": "complete",
        "datasets": DATASETS,
        "prompt_r3": [str(bank_index(dataset, "prompt_inventory", "nofit")) for dataset in DATASETS],
        "onehot_full": {dataset: [str(bank_index(dataset, "onehot_inventory", f"fold{fold}"))
                                  for fold in range(5)] for dataset in DATASETS},
    }
    out = ROOT / "results/r3r4_20261203/bank_build_summary.json"
    out.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": "complete", "datasets": len(DATASETS),
                      "summary": str(out)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
