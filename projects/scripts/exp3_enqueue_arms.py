#!/usr/bin/env python3
"""实验三固定臂入队:论文投影(FIELD_TEMPLATE)+ FULL(FIELD_FULL),三模型同池。

字段池 = 无新裁定维持 B(formal 池原样;策略身份写入 run_config 说明,不冒充
实验二证据冻结的策略)。三种模型使用同一批 projection 产物与同一冻结池:
  mlp_clinic_flatten / snn_clinic_flatten → prompt rv2 inventory bank
  clinic_cox                            → onehot rv2 inventory bank(折内拟合)
MLP/SNN 固定第 12 轮;clinic Cox 训练目标收敛拟合(L-BFGS, Breslow)。

conf 家族前缀 exp3_,独立队列根与独立结果根,不覆盖旧结果。
用法(projects/ 根目录):
  python scripts/exp3_enqueue_arms.py --kind all --enqueue [--datasets TCGA-GBM]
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
    conf_filename, conf_text, ensure_queue_dirs, existing_conf_path, _write_exclusive,
)

POLICY = "field-pool-inventory-2026-12-02-rstate"
WORKS = ("MULTISURV", "SURVPGC", "MMSURV", "INTEGRATIVE_DNN")
MODEL_ENCODING = {
    "mlp_clinic_flatten": "prompt",
    "snn_clinic_flatten": "prompt",
    "clinic_cox": "onehot",
}
DEFAULT_PROJECTION_ROOT = ROOT / "results" / "exp3_paper_projection_20261204"
DEFAULT_RESULTS_BASE = ROOT / "results" / "exp3_fixed_lm0"


def _bank_dir(dataset: str, encoding: str) -> Path:
    fit_tag = "nofit" if encoding == "prompt" else "fold0"
    return dataset_inventory_field_bank_dir(
        dataset, encoding, POLICY, "formal", "landmark_0",
        bank_version="rv2", fit_tag=fit_tag,
    )


def build_jobs(datasets: list[str], inventory: Path, modalities: list[str],
               projection_root: Path, results_base: Path, max_epochs: int) -> list[dict]:
    jobs: list[dict] = []
    strategy_note = "B (无新裁定维持 B:formal 池原样,无 R3/R4/R5 删除)"
    for dataset in datasets:
        pool_info = resolve_candidate_pool(dataset, inventory_dir=inventory, pool="formal")
        snapshot_path = ROOT / "results" / "field_pool_snapshots_20261202_RSTATE" / "formal" / dataset / "snapshot.json"
        study = display_to_study(dataset)
        split_dir = endpoint_split_root("OS") / study
        label_file = endpoint_label_path(dataset, "OS")
        for modality in modalities:
            encoding = MODEL_ENCODING.get(modality)
            if encoding is None:
                raise ValueError(f"unsupported modality: {modality}")
            bank_root = _bank_dir(dataset, encoding)
            index_path = bank_root / "field_index.json"
            if not index_path.is_file():
                jobs.append({"dataset": dataset, "modality": modality,
                             "status": "missing_bank", "bank_root": str(bank_root)})
                continue
            if not snapshot_path.is_file():
                jobs.append({"dataset": dataset, "modality": modality,
                             "status": "missing_snapshot", "snapshot_path": str(snapshot_path)})
                continue
            index = json.loads(index_path.read_text(encoding="utf-8"))
            assert_bank_covers_pool(index, pool_info.fields)
            common = {
                "dataset": dataset, "study": study, "modality": modality,
                "encoding": encoding, "bank_root": bank_root,
                "max_epochs": int(max_epochs),
                "clinic_dir": bank_root / "embeddings" / "pt",
                "split_dir": split_dir, "label_file": label_file,
                "results_base": results_base,
                "onehot_snapshot": snapshot_path if encoding == "onehot" else None,
                "fixed_final_epoch": True,
                "strategy": strategy_note,
                "inventory": str(inventory),
                "pool": "formal",
            }
            # FULL 臂
            scheme = f"exp3_full_lm0_{dataset}"
            if modality == "clinic_cox":
                scheme = f"{scheme}__coxconv"
            onehot_fields = json.dumps([str(f) for f in pool_info.fields],
                                       ensure_ascii=False) if encoding == "onehot" else None
            jobs.append({
                **common, "arm": "full", "scheme": scheme,
                "field_full": True,
                "onehot_fields": onehot_fields,
                "conf_name": conf_filename(study, scheme, modality, "landmark_0",
                                           family="exp3_", encoding="" if encoding == "prompt" else encoding),
                "run_name": f"{study}__{scheme}",
                "status": "ready",
            })
            # 论文投影臂
            for work in WORKS:
                template_path = projection_root / "projected_templates" / dataset / f"{work}_fields.json"
                if not template_path.is_file():
                    jobs.append({**common, "arm": f"paper:{work}", "scheme": work,
                                 "status": "missing_projection",
                                 "template_path": str(template_path)})
                    continue
                payload = json.loads(template_path.read_text(encoding="utf-8"))
                kept = [str(f) for f in payload.get("fields", [])]
                scheme = f"exp3_work_lm0_{work}_{dataset}"
                if modality == "clinic_cox":
                    scheme = f"{scheme}__coxconv"
                if not kept:
                    jobs.append({**common, "arm": f"paper:{work}", "scheme": scheme,
                                 "status": "not_applicable"})
                    continue
                assert_bank_covers_pool(index, kept)
                onehot_fields = json.dumps(kept, ensure_ascii=False) if encoding == "onehot" else None
                jobs.append({
                    **common, "arm": f"paper:{work}", "scheme": scheme,
                    "field_template": template_path,
                    "onehot_fields": onehot_fields,
                    "conf_name": conf_filename(study, scheme, modality, "landmark_0",
                                               family="exp3_", encoding="" if encoding == "prompt" else encoding),
                    "run_name": f"{study}__{scheme}",
                    "status": "ready",
                })
    return jobs


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventory", type=Path,
                        default=ROOT / "results" / "field_pool_inventory_20261202_RSTATE")
    parser.add_argument("--projection-root", type=Path, default=DEFAULT_PROJECTION_ROOT)
    parser.add_argument("--datasets", default=None)
    parser.add_argument("--modalities", default="mlp_clinic_flatten,snn_clinic_flatten,clinic_cox")
    parser.add_argument("--queue-root", type=Path,
                        default=ROOT / "Clinic_Analyzer" / "configs" / "exp3_fixed")
    parser.add_argument("--results-base", type=Path, default=DEFAULT_RESULTS_BASE)
    parser.add_argument("--max-epochs", type=int, default=12)
    parser.add_argument("--enqueue", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="explicit dry-run (default)")
    args = parser.parse_args(argv)
    if int(args.max_epochs) != 12:
        raise SystemExit("formal exp3 tasks require --max-epochs 12; smoke runs must not use this entry")
    datasets = ([x.strip() for x in args.datasets.split(",") if x.strip()]
                if args.datasets else main_datasets_by_label_events(100))
    modalities = [x.strip() for x in args.modalities.split(",") if x.strip()]
    jobs = build_jobs(datasets, args.inventory, modalities, args.projection_root,
                      args.results_base, max_epochs=args.max_epochs)
    ready = [job for job in jobs if job.get("status") == "ready"]
    if not args.enqueue:
        print(json.dumps({
            "status": "dry_run", "ready": len(ready),
            "missing_bank": len([j for j in jobs if j.get("status") == "missing_bank"]),
            "missing_snapshot": len([j for j in jobs if j.get("status") == "missing_snapshot"]),
            "missing_projection": len([j for j in jobs if j.get("status") == "missing_projection"]),
            "not_applicable": len([j for j in jobs if j.get("status") == "not_applicable"]),
            "jobs": jobs,
        }, ensure_ascii=False, indent=2, default=str))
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
            landmark_tag="landmark_0", exp_group="runs",
            label_file=job["label_file"],
            field_template=job.get("field_template"),
            field_full=bool(job.get("field_full", False)),
            onehot_snapshot=job.get("onehot_snapshot"),
            onehot_fields=job.get("onehot_fields"),
            fixed_final_epoch=job["fixed_final_epoch"],
        )
        dest = root / "queue" / job["conf_name"]
        if _write_exclusive(dest, content):
            created += 1
        else:
            existing += 1
    print(json.dumps({
        "status": "enqueued", "created": created, "existing": existing,
        "ready": len(ready), "queue_root": str(root),
    }, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
