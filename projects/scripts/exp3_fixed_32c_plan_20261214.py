#!/usr/bin/env python3
"""Experiment 3 Stage 1: fixed schemes + FULL job plan (2026-12-14).

Builds ``job_plan_fixed_32c.csv`` under
``results/experiment3_fixed_32c_20261214`` for the 32-cancer main pipeline
(excluding PCPG; 24 OS + 8 PFI).

Schemes (view=full, encoding=ordinary, ordinary bank):
  * MULTISURV / SURVPGC / MMSURV / INTEGRATIVE_DNN
    -> expected columns are ``fields`` of
       ``results/exp3_paper_projection_20261212/projected_templates/
       <dataset>/<WORK>_fields.json``
  * FULL
    -> expected columns are ``column_id`` rows of
       ``results/exp3_paper_projection_20261212/full_columns.csv`` with
       ``in_formal_dp_pool=True``

Full-cohort catalogue: the expected full formal column list is kept intact.
Column identity is not reduced by a five-fold train-fitted bank intersection;
the same fixed full-cohort catalogue supplies all declared logical columns.
A column without training support is retained by the training entry with an
empty V (vocabulary/categorical scan is full-cohort; numeric mean/std remains
train-only).  No runtime declaration file is introduced.

Each plan row is one task = dataset x scheme x model.  Models:
``mlp_clinic_flatten``, ``snn_clinic_flatten``, ``clinic_cox``.

Usage:
  python scripts/exp3_fixed_32c_plan_20261214.py
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SNAP_ROOT = ROOT / "results/main_pipeline_32cancers_20261211/snapshots/research_content_fix2"
BANK_ROOT = ROOT / "results/main_pipeline_reconnect_20261212/banks_no_parent"
PROJ_ROOT = ROOT / "results/exp3_paper_projection_20261212"
TEMPLATE_ROOT = PROJ_ROOT / "projected_templates"
FULL_CSV = PROJ_ROOT / "full_columns.csv"
OUT = ROOT / "results/experiment3_fixed_32c_20261214"
PLAN = OUT / "job_plan_fixed_32c.csv"

PAPER_SCHEMES = ("MULTISURV", "SURVPGC", "MMSURV", "INTEGRATIVE_DNN")
SCHEMES = PAPER_SCHEMES + ("FULL",)
MODELS = ("mlp_clinic_flatten", "snn_clinic_flatten", "clinic_cox")
VIEW = "full"
ENCODING = "ordinary"
PFI_CANCERS = {"BRCA", "DLBC", "LGG", "PRAD", "READ", "TGCT", "THCA", "THYM"}


def study_for(dataset: str) -> str:
    return dataset.lower().replace("-", "_")


def endpoint_for(dataset: str) -> str:
    return "PFI" if dataset.replace("TCGA-", "").replace("TCGA_", "") in PFI_CANCERS else "OS"


def route_for(dataset: str) -> dict:
    study = study_for(dataset)
    if endpoint_for(dataset) == "PFI":
        return {
            "endpoint": "PFI",
            "study": study,
            "label_file": str(ROOT / "results/labels_cdr_pfi" / f"{study}__landmark_0.csv"),
            "split_dir": str(ROOT / "Clinic_Analyzer/data/splits/cdr_pfi" / study),
            "label_col": "survival_months",
        }
    return {
        "endpoint": "OS",
        "study": study,
        "label_file": str(ROOT / "Clinic_Analyzer/data/datasets_csv/metadata" / f"{study}.csv"),
        "split_dir": str(ROOT / "Clinic_Analyzer/data/splits/5foldcv" / study),
        "label_col": "survival_months",
    }


def datasets() -> list[str]:
    return sorted(
        path.name for path in SNAP_ROOT.iterdir()
        if path.is_dir() and path.name.startswith("TCGA")
    )


def load_full_columns() -> dict[str, list[str]]:
    expected: dict[str, list[tuple[int, int, str]]] = {}
    with FULL_CSV.open("r", encoding="utf-8-sig", newline="") as handle:
        for order, row in enumerate(csv.DictReader(handle)):
            if str(row.get("in_formal_dp_pool", "")).strip().lower() != "true":
                continue
            dataset = str(row["dataset"]).strip()
            column_id = str(row["column_id"]).strip()
            if not dataset or not column_id:
                continue
            try:
                column_order = int(str(row.get("column_order") or order))
            except ValueError:
                column_order = order
            expected.setdefault(dataset, []).append((column_order, order, column_id))
    out: dict[str, list[str]] = {}
    for dataset, items in expected.items():
        seen: set[str] = set()
        ordered: list[str] = []
        for _column_order, _order, column_id in sorted(items):
            if column_id in seen:
                continue
            seen.add(column_id)
            ordered.append(column_id)
        out[dataset] = ordered
    return out


def load_template_fields(dataset: str, scheme: str) -> list[str]:
    path = TEMPLATE_ROOT / dataset / f"{scheme}_fields.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    seen: set[str] = set()
    ordered: list[str] = []
    for field in payload.get("fields") or []:
        field = str(field)
        if field in seen:
            continue
        seen.add(field)
        ordered.append(field)
    return ordered


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=None,
                        help="new plan root; required so the historical plan is not overwritten")
    parser.add_argument("--plan", type=Path, default=None)
    args = parser.parse_args(argv)
    if args.out is None:
        raise SystemExit("--out <new plan root> is required; the historical plan is read-only")
    out_root = Path(args.out)
    plan_path = Path(args.plan) if args.plan is not None else out_root / "job_plan_fixed_32c.csv"
    full_columns = load_full_columns()
    rows: list[dict] = []
    missing_datasets: list[str] = []
    for dataset in datasets():
        snapshot = SNAP_ROOT / dataset / "snapshot.json"
        clinic_dir = BANK_ROOT / dataset / "fold0" / "embeddings/pt"
        base_ok = snapshot.is_file() and clinic_dir.is_dir()
        missing_folds = [
            fold for fold in range(5)
            if not (BANK_ROOT / dataset / f"fold{fold}" / "field_index.json").is_file()
        ]
        if missing_folds:
            base_ok = False
        route = route_for(dataset)
        if not base_ok:
            missing_datasets.append(dataset)
        for scheme in SCHEMES:
            expected = (full_columns.get(dataset, []) if scheme == "FULL"
                        else load_template_fields(dataset, scheme))
            expected_set = set(expected)
            common = list(expected)
            excluded: list[str] = []
            if not base_ok:
                status, reason = "preflight_error", (
                    f"snapshot/bank/fold index missing (snapshot={snapshot.is_file()}, "
                    f"clinic_dir={clinic_dir.is_dir()}, missing_folds={missing_folds})")
            elif not expected:
                status, reason = "blocked_empty_template", "expected column set is empty"
            else:
                status, reason = "ready", "full-cohort catalogue; all declared identities retained"
            arm = f"exp3_{scheme}"
            for model in MODELS:
                run_name = f"{dataset}__{arm}__{model}__{VIEW}"
                rows.append({
                    "dataset": dataset,
                    "scheme": scheme,
                    "arm": arm,
                    "model": model,
                    "view": VIEW,
                    "encoding": ENCODING,
                    "vocab_scope": "full_cohort",
                    "fields": json.dumps(common, ensure_ascii=False),
                    "onehot_fields": json.dumps(common, ensure_ascii=False),
                    "excluded_columns": json.dumps(excluded, ensure_ascii=False),
                    "n_fields": len(common),
                    "n_expected": len(expected),
                    "expected_fields": json.dumps(expected, ensure_ascii=False),
                    "snapshot": str(snapshot),
                    "clinic_dir": str(clinic_dir),
                    "run_name": run_name,
                    "output_dir": str(out_root / "runs" / run_name / model),
                    "endpoint": route["endpoint"],
                    "study": route["study"],
                    "label_file": route["label_file"],
                    "split_dir": route["split_dir"],
                    "label_col": route["label_col"],
                    "allow_management_fields": "False",
                    "status": status,
                    "reason": reason,
                })
    out_root.mkdir(parents=True, exist_ok=True)
    columns = [
        "dataset", "scheme", "arm", "model", "view", "encoding", "vocab_scope", "fields",
        "onehot_fields", "excluded_columns", "n_fields", "n_expected",
        "expected_fields", "snapshot", "clinic_dir", "run_name", "output_dir",
        "endpoint", "study", "label_file", "split_dir", "label_col",
        "allow_management_fields", "status", "reason",
    ]
    tmp = plan_path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, lineterminator="\n",
                                extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    tmp.replace(plan_path)

    counts: dict[tuple[str, str], int] = {}
    arms: dict[tuple[str, str], dict] = {}
    for row in rows:
        counts[(row["scheme"], row["status"])] = counts.get((row["scheme"], row["status"]), 0) + 1
        arms.setdefault((row["scheme"], row["dataset"]), row)
    print(f"[plan] datasets={len(datasets())} rows={len(rows)} plan={plan_path}")
    if missing_datasets:
        print(f"[plan] datasets with preflight errors: {missing_datasets}")
    for scheme in SCHEMES:
        ready = counts.get((scheme, "ready"), 0)
        blocked = sum(value for (name, status), value in counts.items()
                      if name == scheme and status.startswith("blocked"))
        errored = counts.get((scheme, "preflight_error"), 0)
        arm_rows = [row for (name, _dataset), row in arms.items() if name == scheme]
        with_excluded = [row for row in arm_rows
                         if json.loads(row["excluded_columns"])]
        n_excluded = sum(len(json.loads(row["excluded_columns"])) for row in arm_rows)
        print(f"[plan] {scheme}: tasks={ready + blocked + errored} ready={ready} "
              f"blocked={blocked} preflight_error={errored} "
              f"arms_with_excluded={len(with_excluded)} excluded_columns={n_excluded}")
    total_ready = sum(1 for row in rows if row["status"] == "ready")
    total_blocked = sum(1 for row in rows if row["status"].startswith("blocked"))
    total_error = sum(1 for row in rows if row["status"] == "preflight_error")
    print(f"[plan] total ready={total_ready} blocked={total_blocked} "
          f"preflight_error={total_error}")
    return 0 if total_error == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
