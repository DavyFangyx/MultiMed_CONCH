#!/usr/bin/env python3
"""Prepare the M-field univariate C-index experiment (research diagnostic).

Reads the accepted RSTATE research inventory, selects the M management units,
verifies each unit is covered by the accepted research prompt bank, writes one
field-template JSON per unit, per-fold cohort counts, and input paths.

No training happens here.  Output root:
``results/m_solo_cindex_20261203/preflight``.
"""

from __future__ import annotations

import csv
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


INVENTORY = ROOT / "results/field_pool_inventory_20261202_RSTATE"
SNAPSHOTS = ROOT / "results/field_pool_snapshots_20261202_RSTATE/research"
OUT_ROOT = ROOT / "results/m_solo_cindex_20261203"
POLICY_VERSION = "field-pool-inventory-2026-12-02-rstate"
BANK_VERSION = "rv2"
CLASSIFICATION = ROOT / "ClinicDatasets/field_classification/csv/gdc_portal_field_classification.csv"

COLUMNS = [
    "dataset", "field_path", "slug", "category", "role", "temporal_status",
    "r_temporal_status", "v_post_landmark_only", "v_available", "r_available",
    "support_basis", "support_n", "support_flag", "value_unique_count",
    "split_patients", "observed_patients", "placeholder_patients",
    "missing_patients", "coverage", "bank_dir",
    "template_path", "fold_count", "fold_train_n", "fold_train_events",
    "fold_test_n", "fold_test_events", "test_union_patients", "test_union_events",
]


def slugify(field: str) -> str:
    import re
    text = re.sub(r"[\[\]\./]+", "_", field)
    return re.sub(r"_+", "_", text).strip("_")


def study_name(dataset: str) -> str:
    return dataset.lower().replace("-", "_")


def bank_dir_for(dataset: str) -> Path:
    return (ROOT / "outputs" / dataset / "field_bank" / "prompt_inventory"
            / POLICY_VERSION / BANK_VERSION / "research" / "nofit" / "landmark_0")


def write_json(path: Path, payload, *, overwrite: bool = False) -> None:
    text = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
    if path.exists() and not overwrite and path.read_text(encoding="utf-8") != text:
        raise FileExistsError(f"refusing to overwrite different existing file: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def write_csv(path: Path, columns, rows) -> None:
    import io
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=list(columns), extrasaction="ignore",
                            lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({column: row.get(column, "") for column in columns})
    text = "﻿" + buffer.getvalue()
    if path.exists() and path.read_text(encoding="utf-8") != text:
        raise FileExistsError(f"refusing to overwrite different existing file: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def load_label_split_counts(dataset: str) -> dict:
    import pandas as pd
    study = study_name(dataset)
    label_path = ROOT / "Clinic_Analyzer/data/datasets_csv/metadata" / f"{study}.csv"
    split_dir = ROOT / "Clinic_Analyzer/data/splits/5foldcv" / study
    labels = pd.read_csv(label_path, index_col=0)
    labels = labels.dropna(subset=["survival_months", "censorship"])
    labels["case_id"] = labels["case_id"].astype(str)
    events = 1 - labels["censorship"].astype(float)
    event_by_case = dict(zip(labels["case_id"], events))
    counts = []
    union = set()
    for fold in range(5):
        split = pd.read_csv(split_dir / f"splits_{fold}.csv", index_col=0)
        fold_counts = {}
        for key in ("train", "val", "test"):
            ids = [str(value) for value in split[key].dropna()]
            present = [cid for cid in ids if cid in event_by_case]
            fold_counts[key] = {
                "n": len(present),
                "events": int(sum(1 for cid in present if event_by_case[cid] > 0.5)),
                "ids": present,
            }
        union.update(fold_counts["test"]["ids"])
        counts.append(fold_counts)
    union_events = int(sum(1 for cid in union if event_by_case.get(cid, 0) > 0.5))
    return {
        "study": study,
        "label_file": str(label_path),
        "split_dir": str(split_dir),
        "folds": [
            {key: {"n": fold[key]["n"], "events": fold[key]["events"]}
             for key in ("train", "val", "test")}
            for fold in counts
        ],
        "test_union_patients": len(union),
        "test_union_events": union_events,
        "val_equals_test": all(
            set(fold["val"]["ids"]) == set(fold["test"]["ids"]) for fold in counts
        ),
    }


def main() -> int:
    units_path = INVENTORY / "research_pool.csv"
    with units_path.open("r", encoding="utf-8-sig", newline="") as handle:
        pool_rows = list(csv.DictReader(handle))
    m_rows = [row for row in pool_rows if row.get("category") == "M"]
    if not m_rows:
        raise SystemExit("no M units in the accepted research pool")

    preflight_dir = OUT_ROOT / "preflight"
    templates_dir = OUT_ROOT / "field_templates"
    preflight_dir.mkdir(parents=True, exist_ok=True)
    templates_dir.mkdir(parents=True, exist_ok=True)

    per_dataset_counts: dict[str, dict] = {}
    jobs = []
    rows_out = []
    seen_slugs = set()
    for row in m_rows:
        dataset = row["dataset"]
        field = row["field_path"]
        slug = slugify(field)
        key = (dataset, slug)
        if key in seen_slugs:
            raise SystemExit(f"duplicate unit slug: {key}")
        seen_slugs.add(key)

        bank_dir = bank_dir_for(dataset)
        index_path = bank_dir / "field_index.json"
        if not index_path.is_file():
            raise FileNotFoundError(f"research bank missing: {index_path}")
        index = json.loads(index_path.read_text(encoding="utf-8"))
        if field not in index["fields"]:
            raise SystemExit(f"field absent from bank: {dataset} / {field}")
        inventory_meta = index.get("inventory") or {}
        if inventory_meta.get("inventory_pool") != "research":
            raise SystemExit(f"bank is not a research bank: {index_path}")
        if inventory_meta.get("inventory_policy_version") != POLICY_VERSION:
            raise SystemExit(f"bank policy version mismatch: {index_path}")

        if dataset not in per_dataset_counts:
            per_dataset_counts[dataset] = load_label_split_counts(dataset)
        counts = per_dataset_counts[dataset]

        template_path = templates_dir / f"{dataset}__{slug}.json"
        write_json(template_path, {
            "dataset": dataset,
            "field": field,
            "fields": [field],
            "physical_rows": list(index["row_layout"]["field_rows"][field]),
        }, overwrite=True)

        fold_test_n = [fold["test"]["n"] for fold in counts["folds"]]
        fold_test_events = [fold["test"]["events"] for fold in counts["folds"]]
        row_out = {
            **{column: row.get(column, "") for column in COLUMNS},
            "dataset": dataset,
            "field_path": field,
            "slug": slug,
            "bank_dir": str(bank_dir),
            "template_path": str(template_path),
            "fold_count": 5,
            "fold_train_n": "|".join(str(f["train"]["n"]) for f in counts["folds"]),
            "fold_train_events": "|".join(str(f["train"]["events"]) for f in counts["folds"]),
            "fold_test_n": "|".join(str(value) for value in fold_test_n),
            "fold_test_events": "|".join(str(value) for value in fold_test_events),
            "test_union_patients": counts["test_union_patients"],
            "test_union_events": counts["test_union_events"],
        }
        rows_out.append(row_out)
        jobs.append({
            "dataset": dataset,
            "study": counts["study"],
            "field_path": field,
            "slug": slug,
            "run_name": f"{dataset}__{slug}",
            "bank_dir": str(bank_dir),
            "clinic_dir": str(bank_dir / "embeddings" / "pt"),
            "template_path": str(template_path),
        })

    write_csv(preflight_dir / "m_units.csv", COLUMNS, rows_out)
    write_json(preflight_dir / "jobs.json", {
        "inventory": str(INVENTORY),
        "policy_version": POLICY_VERSION,
        "snapshots": str(SNAPSHOTS),
        "n_units": len(jobs),
        "n_fold_trainings": len(jobs) * 5,
        "datasets": sorted({job["dataset"] for job in jobs}),
        "jobs": jobs,
    })

    input_metadata = {
        "inventory_dir": str(INVENTORY),
        "inventory_policy_version": POLICY_VERSION,
        "research_pool": str(INVENTORY / "research_pool.csv"),
        "classification_file": str(CLASSIFICATION),
        "datasets": {
            dataset: {
                "study": info["study"],
                "label_file": info["label_file"],
                "split_dir": info["split_dir"],
                "fold_counts": info["folds"],
                "test_union_patients": info["test_union_patients"],
                "test_union_events": info["test_union_events"],
                "val_equals_test": info["val_equals_test"],
                "snapshot_path": str(SNAPSHOTS / dataset / "snapshot.json"),
                "bank_dir": str(bank_dir_for(dataset)),
            }
            for dataset, info in sorted(per_dataset_counts.items())
        },
        "training_protocol": {
            "modality": "mlp_clinic_flatten",
            "encoding": "CONCH prompt_rv (R row + V row per logical field)",
            "seed": 0,
            "max_epochs": 12,
            "checkpoint": "fixed epoch 12 (save_best_from_epoch=12; last-epoch fallback)",
            "folds": 5,
            "k_start": -1,
            "k_end": -1,
            "lr": 0.0005,
            "batch_size": 1,
            "bag_loss": "nll_surv",
            "alpha_surv": 0.5,
            "reg": 0.001,
            "opt": "radam",
        },
        "code": {
            "git_head": subprocess.run(
                ["git", "-C", str(ROOT.parent), "rev-parse", "HEAD"],
                capture_output=True, text=True, check=False,
            ).stdout.strip(),
        },
    }
    write_json(preflight_dir / "inputs.json", input_metadata)

    print(json.dumps({
        "status": "complete",
        "units": len(jobs),
        "fold_trainings": len(jobs) * 5,
        "per_dataset": {
            dataset: sum(1 for job in jobs if job["dataset"] == dataset)
            for dataset in sorted({job["dataset"] for job in jobs})
        },
        "preflight_dir": str(preflight_dir),
    }, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
