#!/usr/bin/env python3
"""Build training jobs for deduplicated compatibility groups (>=3 fields)."""
from __future__ import annotations
import json, shutil
from pathlib import Path
import pandas as pd

ROOT = Path("/data/fangyuxuan/projects/medical_dl/trident_project/CONCH-main/projects")
OUT = ROOT / "results/deduplicated_compatibility_groups_20261205"
BASE = ROOT / "results/r3r4_20261203/jobs/train_jobs.csv"
PRIOR = ROOT / "results/r5_group_effects_20261204/group_plan.csv"


def jload(text):
    try: return json.loads(text)
    except Exception: return []


def main():
    groups = pd.read_csv(OUT / "unique_train_groups.csv")
    base = pd.read_csv(BASE)
    prior = {}
    if PRIOR.is_file():
        p = pd.read_csv(PRIOR)
        for _, r in p.iterrows():
            prior[(r.dataset, tuple(sorted(jload(r.fields))))] = (r.execution, r.run_dir)
    templates = OUT / "templates"
    templates.mkdir(parents=True, exist_ok=True)
    jobs = []
    reuse = []
    for _, group in groups.iterrows():
        fields = [str(f) for f in jload(group.fields)]
        model = str(group.model)
        model_name = {"Cox": "clinic_cox", "MLP": "mlp_clinic_flatten",
                      "SNN": "snn_clinic_flatten"}[model]
        source = base[(base.dataset == group.dataset)
                      & (base.model == model_name) & (base.view == "full")]
        if source.empty:
            raise ValueError(f"missing base job {group.dataset}/{model_name}")
        source = source.iloc[0]
        prior_key = (group.dataset, tuple(sorted(fields)))
        if model == "Cox" and prior_key in prior:
            execution, run_dir = prior[prior_key]
            if execution == "new_converged_group":
                pkls = all((Path(run_dir) / f"split_{f}_results.pkl").is_file()
                           for f in range(5))
                if pkls:
                    reuse.append({**group.to_dict(), "reuse_run_dir": run_dir})
                    continue
        run_name = f"{group.group_id}__{model_name}__full"
        output_dir = (OUT / "runs" / run_name / model_name).resolve()
        job = {
            "dataset": group.dataset, "field": " + ".join(fields),
            "field_a": fields[0] if fields else "", "field_b": "",
            "group_id": group.group_id, "group_size": int(group["size"]),
            "model": model_name, "view": "full", "n_folds": 5,
            "clinic_dir": str(source["clinic_dir"]),
            "snapshot": "", "onehot_fields": "", "field_template": "",
            "run_name": run_name, "output_dir": str(output_dir),
            "allow_management_fields": False, "status": "ready",
        }
        if model == "Cox":
            job["snapshot"] = str(source["snapshot"])
            job["onehot_fields"] = json.dumps(fields, ensure_ascii=False)
        else:
            template = templates / model / f"{group.group_id}.json"
            template.parent.mkdir(parents=True, exist_ok=True)
            template.write_text(json.dumps({
                "dataset": group.dataset, "field": " + ".join(fields),
                "fields": fields,
            }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            job["field_template"] = str(template)
        jobs.append(job)
    (OUT / "jobs").mkdir(parents=True, exist_ok=True)
    (OUT / "jobs/group_jobs.json").write_text(
        json.dumps({"tasks": jobs}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8")
    pd.DataFrame(jobs).to_csv(OUT / "jobs/group_jobs.csv", index=False,
                              encoding="utf-8-sig")
    pd.DataFrame(reuse).to_csv(OUT / "jobs/reused_existing_groups.csv", index=False,
                               encoding="utf-8-sig")
    summary = {
        "unique_train_groups": int(len(groups)),
        "jobs_to_run": len(jobs),
        "reused_existing": len(reuse),
        "by_model": pd.DataFrame(jobs).groupby("model").size().to_dict() if jobs else {},
        "fold_trainings": len(jobs) * 5,
    }
    (OUT / "jobs/job_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
