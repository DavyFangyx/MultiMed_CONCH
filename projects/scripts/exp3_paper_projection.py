#!/usr/bin/env python3
"""实验三固定配置的论文方案投影:原清单 → 类别/角色/时点资格 → 当前策略 → 实际输入。

每癌种对四个论文方案(MULTISURV/SURVPGC/MMSURV/INTEGRATIVE_DNN)做可解释投影:
  * 保留原清单与逐项排除原因(不在正式池 / 角色非字段 / 类别非 D/P / 时点);
  * 投影结果物化为 per-dataset 的 projected fields.json(训练时 FIELD_TEMPLATE 指向它,
    不修改 templates/manual_schemes 下的原清单);
  * 无合法输入的方案标 not_applicable,不填 0.5;
  * 候选池 = 无新裁定时维持 B(formal 池原样,不恢复旧 R3/R4/R5 阈值或别名硬删除),
    策略身份如实记录,不冒充实验二证据冻结的科学策略。

产物:
  results/exp3_paper_projection_<tag>/projected_templates/{dataset}/{WORK}_fields.json
  results/exp3_paper_projection_<tag>/projection_report.csv
  results/exp3_paper_projection_<tag>/projection_report.json
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _path in (ROOT, ROOT / "src"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from common.field_policy import load_classification, resolve_field_usage  # noqa: E402
from common.patient_set import main_datasets_by_label_events  # noqa: E402
from common.run_record import run_record  # noqa: E402
from discovery.candidate_pool import assert_bank_covers_pool, resolve_candidate_pool  # noqa: E402

WORKS = ("MULTISURV", "SURVPGC", "MMSURV", "INTEGRATIVE_DNN")
DEFAULT_INVENTORY = ROOT / "results" / "field_pool_inventory_20261202_RSTATE"
DEFAULT_OUT = ROOT / "results" / "exp3_paper_projection_20261204"


def project_work(template_fields: list[str], pool_fields: list[str],
                 classification) -> dict:
    """原清单 → 保留字段 + 逐项排除原因(不静默求交,不伪造输入)。"""
    pool = set(pool_fields)
    kept: list[str] = []
    excluded: list[dict] = []
    for field in template_fields:
        usage = resolve_field_usage(field, classification)
        role = usage["role"]
        category = usage["category"]
        if role != "field":
            reason = f"role:{role}"
        elif category not in {"D", "P"}:
            reason = f"category:{category or 'unmapped'}"
        elif field not in pool:
            reason = "not_in_formal_pool"
        else:
            kept.append(field)
            continue
        excluded.append({
            "field": field,
            "reason": reason,
            "role": role,
            "category": category,
        })
    return {
        "n_template": len(template_fields),
        "n_kept": len(kept),
        "kept": kept,
        "excluded": excluded,
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventory", type=Path, default=DEFAULT_INVENTORY)
    parser.add_argument("--pool", choices=("formal", "research"), default="formal")
    parser.add_argument("--datasets", default=None, help="逗号分隔;缺省 = 12 个 OS 主集")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args(argv)

    datasets = ([x.strip() for x in args.datasets.split(",") if x.strip()]
                if args.datasets else main_datasets_by_label_events(100))
    classification, _ = load_classification()
    report_rows: list[dict] = []
    not_applicable: list[dict] = []
    with run_record(args.out, stage="exp3.paper_projection", config={
        "inventory": args.inventory, "pool": args.pool, "datasets": datasets,
        "works": list(WORKS),
        "strategy": "B (无新裁定维持 B:formal 池原样,无 R3/R4/R5 删除)",
    }) as record:
        for dataset in datasets:
            pool_info = resolve_candidate_pool(dataset, inventory_dir=args.inventory,
                                               pool=args.pool)
            pool_fields = list(pool_info.fields)
            bank_index = None
            from common.paths import dataset_inventory_field_bank_dir
            bank_root = dataset_inventory_field_bank_dir(
                dataset, "prompt", "field-pool-inventory-2026-12-02-rstate",
                args.pool, "landmark_0", bank_version="rv2", fit_tag="nofit",
            )
            index_path = bank_root / "field_index.json"
            if index_path.is_file():
                bank_index = json.loads(index_path.read_text(encoding="utf-8"))
            for work in WORKS:
                template_path = ROOT / "templates" / "manual_schemes" / work / "fields.json"
                payload = json.loads(template_path.read_text(encoding="utf-8"))
                template_fields = [str(f) for f in payload.get("fields", [])]
                projection = project_work(template_fields, pool_fields, classification)
                kept = projection["kept"]
                status = "ready"
                if not kept:
                    status = "not_applicable"
                    not_applicable.append({"dataset": dataset, "work": work})
                elif bank_index is not None:
                    assert_bank_covers_pool(bank_index, kept)
                out_dir = args.out / "projected_templates" / dataset
                out_dir.mkdir(parents=True, exist_ok=True)
                (out_dir / f"{work}_fields.json").write_text(
                    json.dumps({
                        "fields": kept,
                        "original_fields": template_fields,
                        "excluded": projection["excluded"],
                        "source_template": str(template_path),
                        "dataset": dataset,
                        "inventory": str(args.inventory),
                        "pool": args.pool,
                        "strategy": "B",
                    }, ensure_ascii=False, indent=2) + "\n",
                    encoding="utf-8",
                )
                report_rows.append({
                    "dataset": dataset,
                    "work": work,
                    "n_template": projection["n_template"],
                    "n_kept": len(kept),
                    "kept_fields": "|".join(kept),
                    "n_excluded": len(projection["excluded"]),
                    "excluded": json.dumps(projection["excluded"], ensure_ascii=False),
                    "status": status,
                })
                print(f"[projection] {dataset} {work}: kept {len(kept)}/"
                      f"{projection['n_template']} excluded={len(projection['excluded'])} "
                      f"status={status}")
        args.out.mkdir(parents=True, exist_ok=True)
        with open(args.out / "projection_report.csv", "w", encoding="utf-8",
                  newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(report_rows[0].keys()))
            writer.writeheader()
            writer.writerows(report_rows)
        summary = {
            "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "inventory": str(args.inventory),
            "pool": args.pool,
            "datasets": datasets,
            "works": list(WORKS),
            "strategy": "B (无新裁定维持 B:formal 池原样,无 R3/R4/R5 删除)",
            "n_rows": len(report_rows),
            "n_ready": sum(1 for r in report_rows if r["status"] == "ready"),
            "n_not_applicable": len(not_applicable),
            "not_applicable": not_applicable,
        }
        (args.out / "projection_report.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        record["summary"] = summary
        print(json.dumps(summary, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
