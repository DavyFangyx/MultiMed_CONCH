#!/usr/bin/env python3
"""Prepare the R3/R4 formal training job table from the dry-run plan.

Keeps only trainable tasks (ready/pending_bank after banks exist), writes one
field-template JSON per prompt task, records the Cox on-the-fly one-hot
snapshot, and skips all not_estimable placeholders.  No training.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/r3r4_20261203"
PLAN = OUT / "plan/job_plan.csv"
STATS = OUT / "stats/field_stats.csv"


def slugify(field: str) -> str:
    text = re.sub(r"[\[\]\./]+", "_", field)
    return re.sub(r"_+", "_", text).strip("_")


def snap_dir(dataset: str) -> Path:
    return ROOT / "results/field_pool_snapshots_20261202_RSTATE/research" / dataset


def main() -> int:
    plan = pd.read_csv(PLAN)
    stats = pd.read_csv(STATS)
    stats_by = {(str(row["dataset"]), str(row["field"])): row for _, row in stats.iterrows()}
    trainable = plan[plan["status"].isin(["ready", "pending_bank"])].copy()
    templates = OUT / "field_templates"
    templates.mkdir(parents=True, exist_ok=True)
    jobs = []
    missing = []
    for _, row in trainable.iterrows():
        dataset = str(row["dataset"])
        field = str(row["field"])
        model = str(row["model"])
        view = str(row["view"])
        encoding = str(row["encoding"])
        banks = json.loads(row["bank_paths"])
        if model == "clinic_cox":
            clinic_dir = Path(banks[0]) / "embeddings" / "pt"
            snapshot = snap_dir(dataset) / "snapshot.json"
            onehot_fields = json.dumps([field], ensure_ascii=False)
            template = ""
            template_arg = None
            if not clinic_dir.is_dir() or not snapshot.is_file():
                missing.append(f"{dataset}|{field}|{model}|{view}")
                continue
        else:
            clinic_dir = Path(banks[0]) / "embeddings" / "pt"
            snapshot = ""
            onehot_fields = ""
            template = str(templates / f"{dataset}__{slugify(field)}.json")
            template_arg = {"dataset": dataset, "field": field, "fields": [field]}
            if not clinic_dir.is_dir():
                missing.append(f"{dataset}|{field}|{model}|{view}")
                continue
            if not Path(template).is_file():
                Path(template).write_text(
                    json.dumps(template_arg, ensure_ascii=False, indent=2) + "\n",
                    encoding="utf-8")
        stat_row = stats_by.get((dataset, field))
        category = str(stat_row["category"]) if stat_row is not None else ""
        run_name = f"{dataset}__{slugify(field)}__{model}__{view}"
        protocol = ("clinic_cox_converged_lbfgs_l2_0.001"
                    if model == "clinic_cox" else "mlp_snn_12")
        jobs.append({
            "dataset": dataset,
            "field": field,
            "category": category,
            "model": model,
            "view": view,
            "encoding": encoding,
            "n_folds": int(row["n_folds"]),
            "clinic_dir": str(clinic_dir),
            "snapshot": str(snapshot),
            "onehot_fields": onehot_fields,
            "field_template": template,
            "run_name": run_name,
            "protocol": protocol,
            "output_dir": str(OUT / "runs" / run_name / model),
            "allow_management_fields": category == "M",
            "status": "ready",
        })
    jobs_frame = pd.DataFrame(jobs)
    jobs_dir = OUT / "jobs"
    jobs_dir.mkdir(parents=True, exist_ok=True)
    jobs_frame.to_csv(jobs_dir / "train_jobs.csv", index=False)
    (jobs_dir / "train_jobs.json").write_text(
        json.dumps({"tasks": jobs, "missing": missing}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8")
    summary = {
        "status": "complete" if not missing else "partial",
        "tasks": len(jobs),
        "fold_trainings": len(jobs) * 5,
        "not_estimable_tasks": int((plan["status"] == "not_estimable").sum()),
        "by_view": jobs_frame["view"].value_counts().to_dict() if len(jobs_frame) else {},
        "by_model": jobs_frame["model"].value_counts().to_dict() if len(jobs_frame) else {},
        "management_tasks": int(jobs_frame["allow_management_fields"].sum()) if len(jobs_frame) else 0,
        "missing_banks": missing,
    }
    (jobs_dir / "job_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
