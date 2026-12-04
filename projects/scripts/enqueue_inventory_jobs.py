#!/usr/bin/env python3
"""Enqueue FULL arms for the accepted inventory banks.

The script is a new-mainline companion, not a replacement for old configs.
Conf names carry the plain experiment/scheme/modality; use a batch-specific
queue root for independent batches.

Usage (projects/ root):
  python scripts/enqueue_inventory_jobs.py --inventory results/field_pool_inventory_20261202_RSTATE \
      --pool formal --dry-run
  python scripts/enqueue_inventory_jobs.py --inventory ... --pool formal --enqueue
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _path in (ROOT, ROOT / "src"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from common.patient_set import (  # noqa: E402
    display_to_study, endpoint_label_path, endpoint_split_root, main_datasets_by_label_events,
)
from common.paths import dataset_inventory_field_bank_dir  # noqa: E402
from discovery.candidate_pool import assert_bank_covers_pool, resolve_candidate_pool  # noqa: E402
from manual_pipeline.cindex import (  # noqa: E402
    conf_filename,
    conf_text,
    ensure_queue_dirs,
    existing_conf_path,
    _write_exclusive,
)

POLICY = "field-pool-inventory-2026-12-02-rstate"
MODEL_ENCODING = {
    "mlp_clinic_flatten": "prompt",
    "mlp_clinic_mean": "prompt",
    "snn_clinic_flatten": "prompt",
    "snn_clinic_mean": "prompt",
    "clinic_cox": "onehot",
}


def _bank_dir(dataset: str, pool: str, encoding: str) -> Path:
    fit_tag = "nofit" if encoding == "prompt" else "fold0"
    return dataset_inventory_field_bank_dir(
        dataset, encoding, POLICY, pool, "landmark_0",
        bank_version="rv2", fit_tag=fit_tag,
    )


def build_jobs(datasets: list[str], inventory: Path, pool: str, modalities: list[str],
               results_base_override: Path | None, max_epochs: int = 12) -> list[dict]:
    jobs = []
    metric_protocol = "strict_v1"
    protocol = (
        f"5foldcv/seed0/max_epochs{int(max_epochs)}/"
        "fixed_final_epoch_v2/onehot_fold_internal/"
        "train_only_binning/train_only_ipcw/strict_metrics"
    )
    for dataset in datasets:
        pool_info = resolve_candidate_pool(dataset, inventory_dir=inventory, pool=pool)
        snapshot_path = (ROOT / "results" / "field_pool_snapshots_20261202_RSTATE"
                         / pool / dataset / "snapshot.json")
        onehot_fields = json.dumps([str(field) for field in pool_info.fields],
                                   ensure_ascii=False)
        study = display_to_study(dataset)
        split_dir = endpoint_split_root("OS") / study
        label_file = endpoint_label_path(dataset, "OS")
        for modality in modalities:
            encoding = MODEL_ENCODING.get(modality)
            if encoding is None:
                raise ValueError(f"unsupported modality: {modality}")
            bank_root = _bank_dir(dataset, pool, encoding)
            index_path = bank_root / "field_index.json"
            if not snapshot_path.is_file():
                jobs.append({"dataset": dataset, "modality": modality,
                             "status": "missing_snapshot",
                             "snapshot_path": str(snapshot_path)})
                continue
            if not index_path.is_file():
                jobs.append({"dataset": dataset, "modality": modality, "status": "missing_bank",
                             "bank_root": str(bank_root)})
                continue
            index = json.loads(index_path.read_text(encoding="utf-8"))
            assert_bank_covers_pool(index, pool_info.fields)
            scheme = f"inv_full_lm0_{dataset}"
            if modality == "clinic_cox":
                scheme = f"{scheme}__coxconv"
            results_base = results_base_override or (ROOT / "results")
            job = {
                "dataset": dataset, "study": study, "modality": modality,
                "encoding": encoding, "scheme": scheme, "bank_root": bank_root,
                "max_epochs": int(max_epochs), "metric_protocol": metric_protocol,
                "clinic_dir": bank_root / "embeddings" / "pt",
                "split_dir": split_dir, "label_file": label_file,
                "results_base": results_base,
                "onehot_snapshot": snapshot_path if encoding == "onehot" else None,
                "onehot_fields": onehot_fields if encoding == "onehot" else None,
                "fixed_final_epoch": True,
                "protocol": protocol,
                "conf_name": conf_filename(study, scheme, modality, "landmark_0",
                                           family="inv_", encoding="" if encoding == "prompt" else encoding),
                "run_name": f"{study}__{scheme}",
                "status": "ready",
            }
            jobs.append(job)
    return jobs


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventory", type=Path, required=True)
    parser.add_argument("--pool", choices=("formal", "research"), default="formal")
    parser.add_argument("--datasets", default=None)
    parser.add_argument("--modalities", default="mlp_clinic_flatten,snn_clinic_flatten,clinic_cox")
    parser.add_argument("--queue-root", type=Path, default=ROOT / "Clinic_Analyzer" / "configs" / "inventory_rv2")
    parser.add_argument("--results-base", type=Path, default=None)
    parser.add_argument("--max-epochs", type=int, default=12)
    parser.add_argument("--enqueue", action="store_true", help="write confs; default is dry-run")
    parser.add_argument("--dry-run", action="store_true", help="explicit dry-run (default)")
    args = parser.parse_args(argv)
    if int(args.max_epochs) != 12:
        raise SystemExit(
            "formal inventory tasks require --max-epochs 12; non-12 smoke runs "
            "must not use this enqueue entry"
        )
    datasets = ([x.strip() for x in args.datasets.split(",") if x.strip()]
                if args.datasets else main_datasets_by_label_events(100))
    modalities = [x.strip() for x in args.modalities.split(",") if x.strip()]
    jobs = build_jobs(datasets, args.inventory, args.pool, modalities, args.results_base,
                      max_epochs=args.max_epochs)
    ready = [job for job in jobs if job.get("status") == "ready"]
    if not args.enqueue:
        print(json.dumps({"status": "dry_run", "ready": len(ready),
                          "missing_bank": len([job for job in jobs if job.get("status") == "missing_bank"]),
                          "missing_snapshot": len([job for job in jobs if job.get("status") == "missing_snapshot"]),
                          "max_epochs": int(args.max_epochs),
                          "metric_protocol": "strict_v1",
                          "jobs": jobs}, ensure_ascii=False, indent=2, default=str))
        return 0
    root = ensure_queue_dirs(args.queue_root)
    created = existing = 0
    for job in ready:
        found = existing_conf_path(root, job["conf_name"], buckets=("queue", "running", "done", "failed"))
        if found is not None:
            existing += 1
            continue
        content = conf_text(
            study=job["study"], scheme=job["scheme"], modality=job["modality"],
            run_name=job["run_name"],
            clinic_dir=job["clinic_dir"], split_dir=job["split_dir"],
            results_base=job["results_base"], seed=0, max_epochs=args.max_epochs,
            landmark_tag="landmark_0", exp_group="inventory_formal/runs",
            label_file=job["label_file"], field_full=True, pool_id=args.pool,
            onehot_snapshot=job["onehot_snapshot"],
            onehot_fields=job["onehot_fields"],
            fixed_final_epoch=job["fixed_final_epoch"],
        )
        dest = root / "queue" / job["conf_name"]
        if _write_exclusive(dest, content):
            created += 1
        else:
            existing += 1
    print(json.dumps({"status": "enqueued", "created": created, "existing": existing,
                      "missing_bank": len([job for job in jobs if job.get("status") == "missing_bank"]),
                      "queue_root": str(root)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
