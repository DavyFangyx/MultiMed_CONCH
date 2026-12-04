#!/usr/bin/env python3
"""Read-only formal job table for the accepted inventory pipeline.

It does not enqueue or train.  It reports, per dataset and arm:
- accepted-pool field count and paper-template projection/exclusions;
- bank presence for the rv2 inventory banks;
- planned training runs (FULL and paper projections), output paths and
  illustrative resource estimates;
- reusable old results (none unless identity matches) and open gaps.

Usage (projects/ root):
  python scripts/plan_inventory_jobs.py \
    --inventory results/field_pool_inventory_20261202_RSTATE \
    --output results/inventory_jobs_plan_20261202
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
for _path in (ROOT, ROOT / "src"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from common.field_policy import load_classification, resolve_field_usage  # noqa: E402
from common.paths import dataset_inventory_field_bank_dir, require_landmark_tag  # noqa: E402
from common.patient_set import main_datasets_by_label_events  # noqa: E402
from discovery.candidate_pool import resolve_candidate_pool  # noqa: E402


def _projection(template_fields: list[str], pool_fields: list[str], classification) -> dict[str, Any]:
    pool = set(pool_fields)
    kept, excluded = [], []
    for field in template_fields:
        usage = resolve_field_usage(field, classification)
        if field not in pool:
            excluded.append({"field": field, "reason": "not_in_formal_pool", "role": usage["role"], "category": usage["category"]})
        elif usage["role"] != "field":
            excluded.append({"field": field, "reason": f"role:{usage['role']}", "role": usage["role"], "category": usage["category"]})
        elif usage["category"] not in {"D", "P"}:
            excluded.append({"field": field, "reason": f"category:{usage['category']}", "role": usage["role"], "category": usage["category"]})
        else:
            kept.append(field)
    return {"n_template": len(template_fields), "n_kept": len(kept), "kept": kept, "excluded": excluded}


def plan(inventory: Path, output: Path) -> dict[str, Any]:
    classification, records = load_classification()
    datasets = main_datasets_by_label_events(100)
    paper_works = ("MULTISURV", "SURVPGC", "MMSURV", "INTEGRATIVE_DNN")
    works = [work for work in paper_works
             if (ROOT / "templates" / "manual_schemes" / work / "fields.json").is_file()]
    plan_datasets: list[dict[str, Any]] = []
    totals = {
        "datasets": len(datasets),
        "formal_fields": 0,
        "research_fields": 0,
        "full_runs": 0,
        "paper_runs": 0,
        "banks_prompt": 0,
        "banks_onehot": 0,
        "paper_projected_fields": 0,
    }
    for dataset in datasets:
        formal = resolve_candidate_pool(dataset, inventory_dir=inventory, pool="formal")
        research = resolve_candidate_pool(dataset, inventory_dir=inventory, pool="research")
        formal_fields = list(formal.fields)
        prompt_root = dataset_inventory_field_bank_dir(
            dataset, "prompt", "field-pool-inventory-2026-12-02-rstate",
            "formal", "landmark_0", bank_version="rv2", fit_tag="nofit",
        )
        onehot_root = dataset_inventory_field_bank_dir(
            dataset, "onehot", "field-pool-inventory-2026-12-02-rstate",
            "formal", "landmark_0", bank_version="rv2", fit_tag="fold0",
        )
        prompt_ok = (prompt_root / "field_index.json").is_file()
        onehot_ok = (onehot_root / "field_index.json").is_file()
        projections = {}
        for work in works:
            payload = json.loads((ROOT / "templates" / "manual_schemes" / work / "fields.json").read_text(encoding="utf-8"))
            projections[work] = _projection([str(x) for x in payload.get("fields", [])], formal_fields, classification)
        full_runs = 5 * 3                    # 5 folds x {MLP,SNN,Cox}
        paper_runs = 5 * 3 * len(works)      # 5 folds x 3 models x paper works
        plan_datasets.append({
            "dataset": dataset,
            "formal_fields": len(formal_fields),
            "research_fields": len(research.fields),
            "bank_prompt_rv2": {"path": str(prompt_root), "present": prompt_ok},
            "bank_onehot_rv2_fold0": {"path": str(onehot_root), "present": onehot_ok},
            "paper_projection": projections,
            "planned_runs": {"full": full_runs, "paper_projection": paper_runs},
            "output_root": str(ROOT / "results" / "inventory_formal" / dataset),
            "reusable_baseline": "none (old banks/results lack inventory identity)",
        })
        totals["formal_fields"] += len(formal_fields)
        totals["research_fields"] += len(research.fields)
        totals["full_runs"] += full_runs
        totals["paper_runs"] += paper_runs
        totals["banks_prompt"] += int(prompt_ok)
        totals["banks_onehot"] += int(onehot_ok)
        totals["paper_projected_fields"] += sum(item["n_kept"] for item in projections.values())
    total_runs = totals["full_runs"] + totals["paper_runs"]
    report = {
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "inventory": str(inventory),
        "pool": "formal",
        "works": works,
        "totals": {
            **totals,
            "total_training_runs": total_runs,
            "estimated_gpu_hours_at_2min_per_fold": round(total_runs * 2 / 60, 1),
        },
        "datasets": plan_datasets,
        "status": {
            "code_gaps": [
                "12-dataset rv2 banks not built (only SKCM smoke banks exist)",
                "enqueue scripts for the new inventory banks are not yet the default",
                "search/nested adaptive-strategy formal runs pending frozen strategy",
                "job table does not include experiment-two single-field/deletion/SHAP arms",
            ],
            "environment_blockers": ["Rscript/metafor missing (experiment-two meta summary)"],
            "not_executed": ["no formal queue enqueued", "no GPU training started", "no full 5-fold/nested results"],
        },
    }
    output.mkdir(parents=True, exist_ok=True)
    (output / "job_table.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    lines = [
        "# 正式作业表（规划，2026-12-02）",
        "",
        "只读规划；未入队、未训练。输出路径为建议命名空间。",
        "",
        f"- 数据集：{totals['datasets']}",
        f"- formal 字段单元：{totals['formal_fields']}",
        f"- research 字段单元：{totals['research_fields']}",
        f"- FULL 训练次数：{totals['full_runs']}（5 折 × 3 模型 × 每癌种）",
        f"- 论文投影训练次数：{totals['paper_runs']}（5 折 × 3 模型 × 4 方案）",
        f"- 合计训练次数：{total_runs}；按每折 2 分钟估算约 {report['totals']['estimated_gpu_hours_at_2min_per_fold']} GPU 小时",
        f"- rv2 prompt bank 已存在：{totals['banks_prompt']}/{len(datasets)}；onehot：{totals['banks_onehot']}/{len(datasets)}",
        "",
        "## 每癌种",
        "",
        "| 数据集 | formal | research | prompt bank | onehot bank | FULL runs | paper runs |",
        "|---|---:|---:|---|---|---:|---:|",
    ]
    for item in plan_datasets:
        lines.append(
            f"| {item['dataset']} | {item['formal_fields']} | {item['research_fields']} | "
            f"{'yes' if item['bank_prompt_rv2']['present'] else 'missing'} | "
            f"{'yes' if item['bank_onehot_rv2_fold0']['present'] else 'missing'} | "
            f"{item['planned_runs']['full']} | {item['planned_runs']['paper_projection']} |"
        )
    lines += [
        "",
        "## 论文投影排除摘要",
        "",
    ]
    for item in plan_datasets:
        excluded = sum(len(p["excluded"]) for p in item["paper_projection"].values())
        kept = sum(p["n_kept"] for p in item["paper_projection"].values())
        lines.append(f"- {item['dataset']}: kept {kept}, excluded {excluded}（详见 job_table.json）")
    lines += [
        "",
        "## 状态",
        "",
        "- 代码缺口：12 癌种 rv2 bank 未构建；新 inventory enqueue 未成默认；search/nested 自适应策略正式运行待冻结；单字段/删除/SHAP 作业未纳入本表。",
        "- 环境阻塞：Rscript/metafor 缺失，实验二 meta 汇总 blocked。",
        "- 未执行：未入队、未训练、无正式 5 折/嵌套结果。",
    ]
    (output / "job_table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventory", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    report = plan(args.inventory, args.output)
    print(json.dumps({
        "status": "complete",
        "output": str(args.output),
        "datasets": report["totals"]["datasets"],
        "total_training_runs": report["totals"]["total_training_runs"],
        "banks_prompt": report["totals"]["banks_prompt"],
        "banks_onehot": report["totals"]["banks_onehot"],
    }, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
