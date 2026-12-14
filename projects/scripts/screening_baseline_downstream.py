#!/usr/bin/env python3
"""Dry-run entry for the fixed-selected-set 5-fold evaluation.

Builds a field template + a complete Clinic_Analyzer conf for a set selected
by the screening baseline, validates every input the run would touch (label,
splits, snapshot, bank field coverage, evaluate.resolve_field_indices, and
the training-side one-hot encoder path), and prints the exact run.sh command.
It never enqueues into the shared queue and never trains.  The research/M
pool is out of scope and rejected explicitly.

Example:
  python scripts/screening_baseline_downstream.py --dataset TCGA-BLCA \\
      --fields-file results/screening_baseline_20261206/TCGA-BLCA/selected_fields.json \\
      --fields-source cox_selected --modality clinic_cox --endpoint OS
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from common.patient_set import (  # noqa: E402
    display_to_study,
    endpoint_label_path,
    endpoint_split_root,
)

BANK_POLICY = "field-pool-inventory-2026-12-02-rstate"
ANALYZER_DIR = ROOT / "Clinic_Analyzer"
RUN_SH = ANALYZER_DIR / "run.sh"
BAG_LOSS_BY_PRESET = {
    "clinic_cox": "cox_surv",
    "mlp_clinic_flatten": "nll_surv",
    "snn_clinic_flatten": "nll_surv",
}


def bank_dir_for(dataset: str, pool: str, modality: str) -> Path:
    if modality == "clinic_cox":
        family, fit_tag = "onehot_inventory", "fold0"
    elif modality in ("mlp_clinic_flatten", "snn_clinic_flatten"):
        family, fit_tag = "prompt_inventory", "nofit"
    else:
        raise ValueError(f"unsupported modality {modality!r}")
    return (
        ROOT / "outputs" / dataset / "field_bank" / family
        / BANK_POLICY / "rv2" / pool / fit_tag / "landmark_0" / "embeddings" / "pt"
    )


def snapshot_path(dataset: str, pool: str) -> Path:
    return ROOT / "results" / "field_pool_snapshots_20261202_RSTATE" / pool \
        / dataset / "snapshot.json"


def validate_field_index(bank_dir: Path, fields: list[str]) -> None:
    index_path = bank_dir.parent.parent / "field_index.json"
    if not index_path.is_file():
        raise FileNotFoundError(f"bank field_index missing: {index_path}")
    index = json.loads(index_path.read_text(encoding="utf-8"))
    bank_fields = [str(f) for f in index.get("fields", [])]
    missing = sorted(set(fields) - set(bank_fields))
    if missing:
        raise ValueError(
            f"{len(missing)} selected fields absent from bank {bank_dir}: {missing}"
        )
    print(f"[ok] bank index covers all {len(fields)} selected fields: {index_path}")


def validate_evaluate_entry(modality: str, bank_dir: Path, template_path: Path,
                            snapshot: Path, splits: Path) -> None:
    """Exercise the real evaluate.py field-resolution and one-hot paths."""
    sys.path.insert(0, str(ANALYZER_DIR))
    from evaluate import resolve_field_indices

    idx, keep, _ = resolve_field_indices(
        str(bank_dir), field_template=str(template_path)
    )
    if idx is None:
        raise ValueError("resolve_field_indices returned no indices for the template")
    print(f"[ok] evaluate.resolve_field_indices -> {len(idx)} rows "
          f"(fields kept: {len(keep)})")
    if modality != "clinic_cox":
        return
    # training-side one-hot: exercise the exact per-fold encoder path used by
    # the dataset loader (fit on fold-0 train, transform train+val), no training.
    sys.path.insert(0, str(ROOT / "src"))
    import pandas as pd

    from field_graph.prediction import fit_onehot_encoder, transform_onehot
    from field_graph.data import load_snapshot

    snap = load_snapshot(snapshot)
    fold0 = pd.read_csv(splits / "splits_0.csv")
    train_ids = [str(x) for x in fold0["train"].dropna()]
    val_ids = [str(x) for x in fold0["val"].dropna()]
    train_ids = [pid.split(";")[0] for pid in train_ids]
    val_ids = [pid.split(";")[0] for pid in val_ids]
    encoder = fit_onehot_encoder(snap, train_ids, fields=keep, rare_threshold=5)
    rows = transform_onehot(encoder, snap, train_ids + val_ids)
    print(f"[ok] training-side one-hot path: fold0 train={len(train_ids)} "
          f"val={len(val_ids)} -> matrix {rows.shape}")


def validate_conf_keys(conf_path: Path) -> dict:
    required = {
        "KIND", "EXP_GROUP", "RUN_NAME", "PRESET", "STUDY",
        "LABEL_FILE_PATH", "SPLIT_DIR_PATH", "CLINIC_DIR_PATH",
        "RESULTS_BASE", "SEED", "FIELD_TEMPLATE", "K", "MAX_EPOCHS",
        "FIXED_FINAL_EPOCH", "BAG_LOSS",
    }
    values: dict[str, str] = {}
    for line in conf_path.read_text(encoding="utf-8").splitlines():
        if "=" not in line or line.startswith("#"):
            continue
        key, _, value = line.partition("=")
        values[key.strip()] = value.strip()
    missing = sorted(required - set(values))
    if missing:
        raise ValueError(f"conf lacks keys: {missing}")
    for key in ("K", "MAX_EPOCHS", "FIXED_FINAL_EPOCH", "SEED"):
        if values[key] not in ("5", "12", "1", "0"):
            raise ValueError(f"conf key {key} = {values[key]!r} violates protocol")
    print(f"[ok] conf completeness: {len(values)} keys, protocol keys "
          f"K=5/MAX_EPOCHS=12/FIXED_FINAL_EPOCH=1/SEED=0")
    return values


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--fields-file", required=True)
    parser.add_argument("--fields-source", default="cox_selected",
                        choices=["cox_selected", "rf_top_k",
                                 "mlp_selected", "snn_selected"])
    parser.add_argument("--top-k", default="10",
                        help="top-k key for rf_top_k source (10/20/30/40/50)")
    parser.add_argument("--modality", default="clinic_cox",
                        choices=["clinic_cox", "mlp_clinic_flatten",
                                 "snn_clinic_flatten"])
    parser.add_argument("--endpoint", default="OS", choices=["OS", "PFI"])
    parser.add_argument("--pool", default="formal", choices=["formal"])
    parser.add_argument("--out-dir", default="",
                        help="conf/template output dir; default = fields-file dir")
    parser.add_argument("--results-base", default="",
                        help="RESULTS_BASE override; default = "
                             "results/screening_baseline_20261206/formal/{DS}/fivefold")
    args = parser.parse_args()

    payload = json.loads(Path(args.fields_file).read_text(encoding="utf-8"))
    if payload.get("dataset") not in (None, args.dataset):
        raise ValueError(
            f"fields file dataset {payload.get('dataset')!r} != "
            f"--dataset {args.dataset!r}; refusing to mix cancer products"
        )
    if payload.get("endpoint") not in (None, args.endpoint):
        raise ValueError(
            f"fields file endpoint {payload.get('endpoint')!r} != "
            f"--endpoint {args.endpoint!r}; refusing to mix endpoint products"
        )
    if args.fields_source == "cox_selected":
        fields = [str(f) for f in payload.get("cox_selected", [])]
        k_tag = ""
    elif args.fields_source in ("mlp_selected", "snn_selected"):
        fields = [str(f) for f in payload.get(args.fields_source, [])]
        k_tag = ""
    else:
        top_k_map = payload.get("rf_top_k", {})
        fields = [str(f) for f in top_k_map.get(args.top_k, [])]
        k_tag = f"k{args.top_k}"
    if not fields:
        raise ValueError(
            f"fields source {args.fields_source!r} (top_k={args.top_k}) is empty "
            f"in {args.fields_file}"
        )

    study = display_to_study(args.dataset)
    label = endpoint_label_path(args.dataset, args.endpoint)
    splits = endpoint_split_root(args.endpoint) / study
    bank_dir = bank_dir_for(args.dataset, args.pool, args.modality)
    snap = snapshot_path(args.dataset, args.pool)
    for path, what in ((label, "label"), (splits, "splits"),
                       (snap, "snapshot")):
        if not path.exists():
            raise FileNotFoundError(f"{what} missing: {path}")
        print(f"[ok] {what}: {path}")
    validate_field_index(bank_dir, fields)

    out_dir = Path(args.out_dir) if args.out_dir else Path(args.fields_file).parent
    out_dir.mkdir(parents=True, exist_ok=True)
    run_name = (
        f"{study}__screening_baseline__{args.fields_source}{k_tag}"
        f"__{args.modality}__{args.endpoint}__{args.pool}"
    )
    template = {
        "dataset": args.dataset,
        "field": args.fields_source,
        "fields": fields,
    }
    template_path = out_dir / (
        f"field_template__{args.fields_source}{k_tag}__{args.modality}"
        f"__{args.endpoint}__{args.pool}.json"
    )
    template_path.write_text(
        json.dumps(template, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    validate_evaluate_entry(args.modality, bank_dir, template_path, snap, splits)

    results_base = (
        Path(args.results_base) if args.results_base
        else ROOT / "results" / "screening_baseline_20261206" / "formal"
        / args.dataset / "fivefold"
    )
    conf_lines = [
        "KIND=cindex",
        "EXP_GROUP='runs'",
        f"RUN_NAME='{run_name}'",
        f"PRESET='{args.modality}'",
        f"STUDY='{study}'",
        f"LABEL_FILE_PATH='{label}'",
        f"SPLIT_DIR_PATH='{splits}'",
        f"CLINIC_DIR_PATH='{bank_dir}'",
        f"RESULTS_BASE='{results_base}'",
        "WANDB_MODE=disabled",
        "SEED=0",
        f"FIELD_TEMPLATE='{template_path}'",
        "K=5",
        "MAX_EPOCHS=12",
        "FIXED_FINAL_EPOCH=1",
        f"BAG_LOSS={BAG_LOSS_BY_PRESET[args.modality]}",
    ]
    if args.modality == "clinic_cox":
        conf_lines.append(f"ONEHOT_SNAPSHOT='{snap}'")
        conf_lines.append("REG=0.001")
    conf_path = out_dir / (
        f"screening_baseline__{args.fields_source}{k_tag}__{args.modality}"
        f"__{args.endpoint}__{args.pool}.conf"
    )
    conf_path.write_text("\n".join(conf_lines) + "\n", encoding="utf-8")
    validate_conf_keys(conf_path)

    print(f"[ok] field template: {template_path}")
    print(f"[ok] conf (not enqueued): {conf_path}")
    print("runnable command (not executed):")
    print(f"  cd {RUN_SH.parent} && bash run.sh {conf_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
