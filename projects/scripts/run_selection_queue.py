"""Enqueue and drain E2 selection jobs stored as config snapshots."""

from __future__ import annotations

import argparse
import copy
import json
import subprocess
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for item in (ROOT, ROOT / "src"):
    if str(item) not in sys.path:
        sys.path.insert(0, str(item))

from common.datasets import load_dataset_configs, resolve_dataset_names
from common.patient_set import VALID_ENDPOINTS, display_to_study, endpoint_studies, validate_endpoint_for_dataset
from greedy.clinic import parse_modalities
from selection.config import DEFAULT_STOP_MODE, STOP_MODES
from selection.queue import DEFAULT_ROOT, claim, enqueue, move


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Queue-backed E2 subset selection")
    p.add_argument("--dataset", required=True)
    p.add_argument("--endpoint", choices=VALID_ENDPOINTS, default="OS")
    p.add_argument("--landmark_time", required=True)
    p.add_argument("--algo", required=True)
    p.add_argument("--stop_mode", default=DEFAULT_STOP_MODE, choices=STOP_MODES,
                   help="A2_greedy 停止标准:sig=Wilcoxon 显著 + gain(原口径) / gain_only=仅 gain(D4 修订 2026-10-04)")
    p.add_argument("--budget_cap", type=int, default=None,
                   help="Test_6 截断预算上限 min(p(p+1)/2, cap);默认无上限(原全预算口径)")
    p.add_argument("--seed", default="0")
    p.add_argument("--field_bank_dir")
    p.add_argument("--inventory", type=Path, default=None)
    p.add_argument("--pool", choices=("formal", "research"), default="formal")
    p.add_argument("--strategy", type=Path, default=None)
    p.add_argument("--snapshot", type=Path, default=None)
    p.add_argument("--legacy_kept", action="store_true")
    p.add_argument("--splits")
    p.add_argument("--label_file")
    p.add_argument("--results_dir")
    p.add_argument("--out")
    # 统一口径(2026-10-09 用户拍板):全链 max_epochs=12(见 selection/runner.py 同款注释)。
    p.add_argument("--max_epochs", type=int, default=12)
    p.add_argument("--inner_analyzer", default="mlp_clinic_flatten",
                   help="E2 内层 Clinic Analyzer，逗号分隔；每个 analyzer 独立成 conf 与结果目录")
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--univariate_csv")
    p.add_argument("--univariate_config")
    p.add_argument("--semantic_embeddings")
    p.add_argument("--conch_ckpt")
    p.add_argument("--conch_python")
    p.add_argument("--semantic_batch_size", type=int, default=64)
    p.add_argument("--anchor_p", type=int)
    p.add_argument("--queue_root", default=str(DEFAULT_ROOT))
    p.add_argument("--poll_seconds", type=float, default=5.0)
    p.add_argument("--max_jobs", type=int, default=0)
    return p


def _landmarks(raw: str) -> list[str]:
    values = [x.strip() for x in raw.split(",") if x.strip()]
    if not values:
        raise ValueError("--landmark_time must not be empty")
    if values == ["all"]:
        return ["0", "365", "730", "none"]
    return values


LEGACY_ARG_KEYS = {"inner_modality": "inner_analyzer"}


def _command(job: dict) -> list[str]:
    args = job["args"]
    command = [sys.executable, str(ROOT / "scripts/run_selection.py")]
    for key, value in args.items():
        if value is None:
            continue
        flag = f"--{LEGACY_ARG_KEYS.get(key, key)}"
        if isinstance(value, bool):
            if value:
                command.append(flag)
            continue
        command.extend([flag, str(value)])
    return command


def _algorithms(raw: str) -> list[str]:
    values = [value.strip() for value in str(raw).split(",") if value.strip()]
    if not values:
        raise ValueError("--algo must not be empty")
    return list(dict.fromkeys(values))


def main(argv=None) -> int:
    args = parser().parse_args(argv)
    if args.workers < 1:
        parser().error("--workers 必须是正整数")
    datasets = resolve_dataset_names(args.dataset, load_dataset_configs(ROOT / "datasets.json"))
    if args.dataset == "all":
        allowed = endpoint_studies(args.endpoint)
        datasets = [dataset for dataset in datasets if display_to_study(dataset) in allowed]
    if not datasets:
        parser().error("--dataset 解析结果为空（shell 变量未定义时会展开成空串）；请检查 --dataset 取值")
    for dataset in datasets:
        validate_endpoint_for_dataset(dataset, args.endpoint)
    landmarks = _landmarks(args.landmark_time)
    analyzers = parse_modalities(args.inner_analyzer)
    queued = []
    for algorithm in _algorithms(args.algo):
        for analyzer in analyzers:
            algorithm_args = copy.copy(args)
            algorithm_args.algo = algorithm
            algorithm_args.inner_analyzer = analyzer
            queued.append(enqueue(algorithm_args, datasets, landmarks))
    root = Path(queued[0]["root"])
    print(json.dumps({"queue_root": str(root),
                      "job_keys": [item["job_key"] for item in queued],
                      "created": sum(len(item["created"]) for item in queued),
                      "existing": sum(len(item["existing"]) for item in queued)}), flush=True)
    processed = 0
    for item in queued:
        while args.max_jobs <= 0 or processed < args.max_jobs:
            path = claim(root, item["job_key"])
            if path is None:
                break
            try:
                job = json.loads(path.read_text(encoding="utf-8"))
                print(f"[e2] START {path.name}", flush=True)
                # 保险丝:evaluate.py 孙进程若持有 stdout 管道,runner 会永久阻塞在
                # pipe_read(2026-10-06 夜出现过,BLCA/BRCA 挂 10h)。超时判 failed,
                # 由 watch 的 retry + 缓存接力续跑。大预算搜索(如 A1_random × PAAD
                # ≈ 500 评估 × 3 分钟)合法需 24h+,故上限取 48h。
                completed = subprocess.run(_command(job), cwd=ROOT, check=False, timeout=48 * 3600)
                if completed.returncode:
                    raise RuntimeError(f"run_selection.py exited with {completed.returncode}")
            except Exception as exc:
                move(path, "failed")
                (root / "failed" / f"{path.stem}.err").write_text(traceback.format_exc(), encoding="utf-8")
                print(f"[e2] FAIL  {path.name}: {exc}", flush=True)
            else:
                move(path, "done")
                print(f"[e2] OK    {path.name}", flush=True)
            processed += 1
        if args.max_jobs > 0 and processed >= args.max_jobs:
            break
    # A second GPU may still be draining this key. Do not spin forever when this
    # worker sees an empty queue; its jobs are independently claimed atomically.
    print(f"[e2] finished processed={processed}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
