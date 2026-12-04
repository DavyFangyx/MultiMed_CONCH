#!/usr/bin/env python3
"""实验一(固定配置 vs 癌种特异配置)的固定臂/表观臂 conf 入队辅助。

四类作业(全部 landmark_0 × seed 0 × max_epochs 12 × 5foldcv × OS 标签):
  snn_full      full_lm0_{ds} × snn_clinic_flatten(prompt bank)
  cox_fixed     work_lm0_{WORK}_{ds} × 4 + full_lm0_{ds} × clinic_cox(onehot bank)
  snn_apparent  greedy_lm0_{ds} × snn_clinic_flatten(prompt bank;FIELD_GREEDY = 新搜索 result.json)
  cox_apparent  greedy_lm0_{ds} × clinic_cox(onehot bank;同上)

conf 家族前缀 exp01_ 防与既有 conf 判重冲突;结果根 = 实验一专用树。
入队到指定(默认私有)队列根,执行用:
  CUDA_VISIBLE_DEVICES=<gpu> WORKERS=<n> python3 scripts/exp_queue.py run --queue_root <root>
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT, ROOT / "src", ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from common.datasets import load_dataset_configs  # noqa: E402
from manual_pipeline.cindex import enqueue_cindex_jobs, iter_cindex_jobs  # noqa: E402

EXP01 = ROOT / "results" / "field_signal" / "Tests" / "exp01_fixed_vs_specific"
OS_DATASETS = [
    "TCGA-BLCA", "TCGA-GBM", "TCGA-HNSC", "TCGA-KIRC", "TCGA-LAML", "TCGA-LUAD",
    "TCGA-LUSC", "TCGA-OV", "TCGA-PAAD", "TCGA-SKCM", "TCGA-STAD", "TCGA_LIHC",
]
WORKS = ["MULTISURV", "SURVPGC", "MMSURV", "INTEGRATIVE_DNN"]


def search_result(ds: str, analyzer: str) -> Path:
    return EXP01 / "search" / ds / analyzer / "seed_0" / "result.json"


def build_jobs(kind: str, datasets: list[str]) -> list[dict]:
    jobs: list[dict] = []
    datasets_cfg = load_dataset_configs(ROOT / "datasets.json")
    for ds in datasets:
        if kind == "snn_full":
            schemes, modalities, encoding, override = [f"full_lm0_{ds}"], ["snn_clinic_flatten"], "text", None
        elif kind == "cox_fixed":
            schemes = [f"work_lm0_{w}_{ds}" for w in WORKS] + [f"full_lm0_{ds}"]
            modalities, encoding, override = ["clinic_cox"], "onehot", None
        elif kind == "snn_apparent":
            schemes, modalities, encoding = [f"greedy_lm0_{ds}"], ["snn_clinic_flatten"], "text"
            override = search_result(ds, "snn_clinic_flatten")
        elif kind == "cox_apparent":
            schemes, modalities, encoding = [f"greedy_lm0_{ds}"], ["clinic_cox"], "onehot"
            override = search_result(ds, "clinic_cox")
        else:
            raise SystemExit(f"未知 kind: {kind}")
        jobs.extend(
            iter_cindex_jobs(
                dataset_name=ds,
                schemes=schemes,
                datasets=datasets_cfg,
                baseline_out=str(ROOT / "outputs"),
                encoding=encoding,
                modalities=modalities,
                conf_prefix="exp01_",
                results_root=EXP01,
                seed=0,
                max_epochs=12,
                landmark_tag="landmark_0",
                landmark_time=0,
                greedy_result_json_override=override,
                identity_tag="auto",
            )
        )
    return jobs


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kind", required=True,
                        choices=["snn_full", "cox_fixed", "snn_apparent", "cox_apparent"])
    parser.add_argument("--datasets", default=None, help="逗号分隔;缺省 = 12 个 OS 主集")
    parser.add_argument("--queue-root", default=None, help="缺省 /tmp/exp01_queue_{kind}")
    args = parser.parse_args(argv)
    datasets = ([x.strip() for x in args.datasets.split(",") if x.strip()]
                if args.datasets else OS_DATASETS)
    queue_root = Path(args.queue_root) if args.queue_root else Path(f"/tmp/exp01_queue_{args.kind}")
    jobs = build_jobs(args.kind, datasets)
    queued = enqueue_cindex_jobs(jobs, queue_root=queue_root)
    print(f"[exp01:{args.kind}] jobs={len(jobs)} created={len(queued['created'])} "
          f"existing={len(queued['existing'])} root={queued['root']}")
    for path in queued["created"]:
        print(f"   + {path.name}")
    print(f"[exp01:{args.kind}] 执行: CUDA_VISIBLE_DEVICES=<gpu> WORKERS=<n> "
          f"python3 scripts/exp_queue.py run --queue_root {queue_root}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
