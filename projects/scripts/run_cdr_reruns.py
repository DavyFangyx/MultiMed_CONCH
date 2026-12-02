"""CDR-PFI 标签重跑编排(BRCA + LGG 全链,GPU 0/1/2/3,用户 2026-11-26 拍板)。

依赖顺序:
  1. univariate(CDR 标签+split)-> results_cdr_pfi/single_lm0/univariate/...
  2. search(SEARCH_JOBS 所列作业:--endpoint PFI,其余路径指向 CDR 产物)
  3. 动态枚举并复制 cindex bash conf:FIELD_TEMPLATE 类无搜索依赖,直接入队;
     FIELD_GREEDY 类等 search 完成后入队(引用 results_cdr_pfi 下的新 result.json)

隔离:旧 labels/splits/results 一律不动;新结果全部进 results_cdr_pfi/;
bash 队列用独立根 Clinic_Analyzer/configs/cdr_rerun/{gpuN}/queue。

用法:
  python scripts/run_cdr_reruns.py --plan                    # 只打印计划
  python scripts/run_cdr_reruns.py --phase univariate        # GPU0 上跑 univariate
  python scripts/run_cdr_reruns.py --phase enqueue-search    # 预置搜索作业入队
  python scripts/run_cdr_reruns.py --phase enqueue-cindex    # 复制对应 cindex 配置
  python scripts/run_cdr_reruns.py --phase run-search        # GPU0 上消费 JSON 队列
  python scripts/run_cdr_reruns.py --phase run-schedulers    # 4 张 GPU 各起一个 scheduler
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = PROJECT_ROOT.parent
SRC = PROJECT_ROOT / "src"
for path in (REPO_ROOT, SRC):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

RESULTS = PROJECT_ROOT / "results"
CDR_RESULTS = PROJECT_ROOT / "results_cdr_pfi"
CDR_LABELS = RESULTS / "labels_cdr_pfi"
CDR_SPLITS = PROJECT_ROOT / "Clinic_Analyzer" / "data" / "splits" / "cdr_pfi"
CONFIG_ROOT = PROJECT_ROOT / "Clinic_Analyzer" / "configs"
RERUN_QUEUE_ROOT = CONFIG_ROOT / "cdr_rerun"
STAGING_GREEDY = RERUN_QUEUE_ROOT / "staging_greedy"
GPU_IDS = ["0", "1", "2", "3"]

STUDIES = ["tcga_brca", "tcga_lgg"]
DATASET_BY_STUDY = {"tcga_brca": "TCGA-BRCA", "tcga_lgg": "TCGA-LGG"}

# 重跑搜索清单(2026-11-26 用户拍板:Test_6_search 不重跑,只跑 Test_3_search
# 的 2 个全预算 A2_greedy,它们是 FIELD_GREEDY 评估 conf 的依赖)
SEARCH_JOBS = [
    ("2cf9e6c51aaf", "TCGA-LGG", "A2_greedy", None, f"{RESULTS}/greedy_lm0/search/TCGA-LGG"),
    ("c11cdb9ce2e6", "TCGA-BRCA", "A2_greedy", None, f"{RESULTS}/greedy_lm0/search/TCGA-BRCA"),
]

JOB_KEY_SKIP = {"dataset", "landmark_time"}


def study_of(dataset: str) -> str:
    return "tcga_" + dataset.split("-", 1)[1].lower()


def cdr_out_for(old_out: str) -> str:
    if old_out.startswith("results/"):
        return "results_cdr_pfi/" + old_out[len("results/"):]
    text = str(old_out).replace(str(RESULTS), str(CDR_RESULTS))
    return text


def univariate_paths(dataset: str) -> tuple[Path, Path]:
    # --results_dir 替身布局:{results}/single_lm0/univariate/... 整体搬到
    # {results_dir}/univariate/...(single_lm0 层被剥掉,见 univariate_cli.univariate_out_dir)
    root = CDR_RESULTS / "univariate" / "prompt" / "landmark_0" / dataset / "mlp_clinic_flatten"
    return root / "field_cindex.csv", root / "run_config.json"


def build_search_job(old_job_key: str, dataset: str, algo: str, budget_cap, old_out: str) -> dict:
    study = study_of(dataset)
    uni_csv, uni_cfg = univariate_paths(dataset)
    args = {
        "dataset": dataset,
        "endpoint": "PFI",
        "landmark_time": "0",
        "algo": algo,
        "stop_mode": "gain_only",
        "budget_cap": budget_cap,
        "seed": "0",
        "field_bank_dir": None,
        "splits": str(CDR_SPLITS / study),
        "label_file": str(CDR_LABELS / f"{study}__landmark_0.csv"),
        "results_dir": str(CDR_RESULTS),
        "out": cdr_out_for(old_out),
        "max_epochs": 12,
        "inner_analyzer": "mlp_clinic_flatten",
        "univariate_csv": str(uni_csv),
        "univariate_config": str(uni_cfg),
        "semantic_embeddings": None,
        "conch_ckpt": None,
        "conch_python": None,
        "semantic_batch_size": 64,
        "anchor_p": None,
    }
    key_payload = {k: v for k, v in args.items() if k not in JOB_KEY_SKIP}
    job_key = hashlib.sha1(
        json.dumps(key_payload, sort_keys=True, ensure_ascii=False, default=str).encode()
    ).hexdigest()[:12]
    return {
        "job_key": job_key,
        "old_job_key": old_job_key,
        "dataset": dataset,
        "landmark_time": "0",
        "args": args,
        "enqueued_at": "",
        "kind": "search",
        "label": "cdr_pfi_search",
    }


def replicate_bash_conf(path: Path, study: str) -> tuple[str, bool]:
    """复制一个 cindex bash conf:改写 label/split/results 路径。

    Returns (new_content, needs_greedy). needs_greedy=True 表示引用 FIELD_GREEDY
    (依赖 search 结果),需等 search 完成再入队。
    """
    lines = path.read_text(encoding="utf-8").splitlines()
    out_lines = []
    has_label = False
    needs_greedy = False
    results_base = str(RESULTS)
    results_cdr = str(CDR_RESULTS)
    for line in lines:
        if line.startswith("# claimed_at") or line.startswith("# claimed_pid") or line.startswith("# cuda_visible_devices"):
            continue
        if line.startswith("LABEL_FILE_PATH="):
            has_label = True
            line = line.replace(str(RESULTS / "labels"), str(CDR_LABELS))
            # raw 臂多模态 conf 引用 metadata_slide 原表 -> CDR no_mask slide 变体
            line = line.replace(
                f"{PROJECT_ROOT}/Clinic_Analyzer/data/datasets_csv/metadata_slide/{study}.csv",
                f"{CDR_LABELS}/{study}__no_mask_slide.csv",
            )
        elif line.startswith("SPLIT_DIR_PATH="):
            line = line.replace(
                f"{PROJECT_ROOT}/Clinic_Analyzer/data/splits/5foldcv/",
                f"{PROJECT_ROOT}/Clinic_Analyzer/data/splits/cdr_pfi/",
            )
        elif line.startswith("RESULTS_BASE="):
            line = line.replace(results_base, results_cdr)
        elif line.startswith("FIELD_GREEDY="):
            needs_greedy = True
            line = line.replace(results_base, results_cdr)
        out_lines.append(line)
    if not has_label:
        landmark = "landmark_0" if "landmark_0" in path.name else "no_mask"
        label_line = f"LABEL_FILE_PATH='{CDR_LABELS / f'{study}__{landmark}.csv'}'"
        out_lines.insert(out_lines.index("WANDB_MODE=disabled"), label_line)
    return "\n".join(out_lines) + "\n", needs_greedy


def collect_bash_confs() -> list[tuple[Path, str]]:
    confs = []
    done_dir = CONFIG_ROOT / "done"
    for study in STUDIES:
        dataset = DATASET_BY_STUDY[study]
        for path in sorted(done_dir.glob(f"*.conf")):
            if not path.name.endswith(".conf"):
                continue
            name = path.name
            if name.startswith("tcga_"):
                if study not in name:
                    continue
                confs.append((path, study))
            elif dataset in name:
                # JSON search confs(以 12 位 job_key 开头)由 enqueue-search 处理
                first = name.split("__")[0]
                if len(first) == 12 and all(c in "0123456789abcdef" for c in first):
                    continue
                confs.append((path, study))
    return confs


def phase_plan() -> None:
    bash_confs = collect_bash_confs()
    n_greedy = 0
    for path, study in bash_confs:
        _, needs = replicate_bash_conf(path, study)
        n_greedy += needs
    print(f"[plan] univariate: {STUDIES} (landmark_0, mlp_clinic_flatten, seed 0)")
    print(f"[plan] search: {len(SEARCH_JOBS)} JSON confs")
    print(f"[plan] cindex bash confs: {len(bash_confs)} (FIELD_GREEDY 依赖 search 的 {n_greedy} 个)")
    print(f"[plan] results 隔离根: {CDR_RESULTS}")


def phase_univariate() -> None:
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=GPU_IDS[0])
    for study in STUDIES:
        dataset = DATASET_BY_STUDY[study]
        label = CDR_LABELS / f"{study}__landmark_0.csv"
        splits = CDR_SPLITS / study
        cmd = [
            sys.executable,
            str(PROJECT_ROOT / "scripts/run_univariate_cindex.py"),
            "--dataset", dataset,
            "--endpoint", "PFI",
            "--landmark_time", "0",
            "--analyzer", "mlp_clinic_flatten",
            "--seed", "0",
            "--label_file", str(label),
            "--splits", str(splits),
            "--results_dir", str(CDR_RESULTS),
            "--queue_root", str(RERUN_QUEUE_ROOT / "univariate"),
        ]
        print(f"[univariate] {dataset}: {' '.join(cmd)}")
        completed = subprocess.run(cmd, cwd=PROJECT_ROOT, env=env)
        if completed.returncode:
            raise RuntimeError(f"univariate failed for {dataset} (exit {completed.returncode})")
        csv_path, cfg_path = univariate_paths(dataset)
        print(f"[univariate] ok: {csv_path}")


def phase_enqueue_search() -> None:
    # CDR 搜索 conf 放入隔离队列根,不与共享的 Clinic_Analyzer/configs/{queue,running,done} 混放
    queue_dir = RERUN_QUEUE_ROOT / "search_queue" / "queue"
    queue_dir.mkdir(parents=True, exist_ok=True)
    for old_key, dataset, algo, cap, old_out in SEARCH_JOBS:
        job = build_search_job(old_key, dataset, algo, cap, old_out)
        name = f"{job['job_key']}__{dataset}__landmark_0.conf"
        target = queue_dir / name
        if target.exists():
            print(f"[enqueue-search] 已存在,跳过: {name}")
            continue
        job["enqueued_at"] = "2026-11-26"
        target.write_text(json.dumps(job, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"[enqueue-search] {name} (old {old_key})")


def _existing_bucket(gpu: str, name: str) -> str | None:
    # 跨全部 GPU 目录查重(done 记录可能落在任一卡上,不能只查目标卡)
    for other in GPU_IDS:
        for bucket in ("queue", "running", "done", "failed"):
            if (RERUN_QUEUE_ROOT / f"gpu{other}" / bucket / name).exists():
                return bucket
    return None


def phase_enqueue_cindex() -> None:
    for gpu in GPU_IDS:
        (RERUN_QUEUE_ROOT / f"gpu{gpu}" / "queue").mkdir(parents=True, exist_ok=True)
    STAGING_GREEDY.mkdir(parents=True, exist_ok=True)
    confs = collect_bash_confs()
    greedy, ready = [], []
    for path, study in confs:
        content, needs = replicate_bash_conf(path, study)
        (greedy if needs else ready).append((path, study, content))
    enqueued = skipped = requeued = 0
    for index, (path, study, content) in enumerate(ready):
        gpu = GPU_IDS[index % len(GPU_IDS)]
        name = f"cdr__{path.name}"
        bucket = _existing_bucket(gpu, name)
        if bucket in ("done", "running"):
            skipped += 1
            continue
        if bucket == "failed":
            (RERUN_QUEUE_ROOT / f"gpu{gpu}" / "failed" / name).unlink()
            requeued += 1
        target = RERUN_QUEUE_ROOT / f"gpu{gpu}" / "queue" / name
        target.write_text(content, encoding="utf-8")
        enqueued += 1
    for path, study, content in greedy:
        target = STAGING_GREEDY / f"cdr__{path.name}"
        target.write_text(content, encoding="utf-8")
    print(f"[enqueue-cindex] ready 入队 {enqueued}(其中 failed 重排 {requeued}),跳过已 done/running {skipped}")
    print(f"[enqueue-cindex] greedy(依赖 search) {len(greedy)} 个暂存 {STAGING_GREEDY}")


def _move_staging_to_queues() -> None:
    staging = sorted(STAGING_GREEDY.glob("cdr__*.conf")) if STAGING_GREEDY.exists() else []
    if not staging:
        return
    moved = 0
    for index, path in enumerate(staging):
        gpu = GPU_IDS[index % len(GPU_IDS)]
        target = RERUN_QUEUE_ROOT / f"gpu{gpu}" / "queue" / path.name
        shutil.move(str(path), str(target))
        moved += 1
    print(f"[staging->queue] moved {moved} greedy confs")


def _search_all_done() -> bool:
    """搜索产物是否全部就绪(结果目录出现即视为完成,失败需人工检查 failed 桶)。"""
    for old_key, dataset, algo, cap, old_out in SEARCH_JOBS:
        out = Path(cdr_out_for(old_out))
        # result.json 位于 {out}/mlp_clinic_flatten/seed_0/(与 FIELD_GREEDY 引用路径一致)
        if not (out / "mlp_clinic_flatten" / "seed_0" / "result.json").exists():
            return False
    return True


def _my_search_job_keys() -> list[str]:
    keys = []
    for old_key, dataset, algo, cap, old_out in SEARCH_JOBS:
        keys.append(build_search_job(old_key, dataset, algo, cap, old_out)["job_key"])
    return keys


def phase_run_search() -> None:
    """只认领 SEARCH_JOBS 预置的 CDR 搜索 conf(逐键 claim,不触发入队副作用)。"""
    from queue_core import claim, move

    env = dict(os.environ, CUDA_VISIBLE_DEVICES=GPU_IDS[0])
    root = RERUN_QUEUE_ROOT / "search_queue"
    keys = _my_search_job_keys()
    processed = 0
    for job_key in keys:
        while True:
            path = claim(root, job_key)
            if path is None:
                break
            try:
                job = json.loads(path.read_text(encoding="utf-8"))
                args = job["args"]
                cmd = [sys.executable, str(PROJECT_ROOT / "scripts/run_selection.py")]
                for key, value in args.items():
                    if value is None:
                        continue
                    cmd.extend([f"--{key}", str(value)])
                print(f"[e2] START {path.name}: {' '.join(cmd[:8])} ...", flush=True)
                completed = subprocess.run(cmd, cwd=PROJECT_ROOT, env=env)
                if completed.returncode:
                    raise RuntimeError(f"run_selection.py exited {completed.returncode}")
            except Exception:
                move(path, "failed")
                import traceback
                (root / "failed" / f"{path.stem}.err").write_text(traceback.format_exc(), encoding="utf-8")
                print(f"[e2] FAIL {path.name}", flush=True)
            else:
                move(path, "done")
                print(f"[e2] OK   {path.name}", flush=True)
            processed += 1
    print(f"[run-search] processed {processed} jobs (keys={keys})")


def phase_run_schedulers() -> None:
    procs = []
    for gpu in GPU_IDS:
        queue_dir = RERUN_QUEUE_ROOT / f"gpu{gpu}" / "queue"
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu)
        log = open(RERUN_QUEUE_ROOT / f"gpu{gpu}_scheduler.log", "a", encoding="utf-8")
        proc = subprocess.Popen(
            ["bash", str(PROJECT_ROOT / "Clinic_Analyzer/scheduler.sh"), str(queue_dir)],
            cwd=PROJECT_ROOT / "Clinic_Analyzer",
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
        )
        procs.append((gpu, proc, log))
        print(f"[scheduler] GPU{gpu} pid={proc.pid} queue={queue_dir}")
    for gpu, proc, log in procs:
        proc.wait()
        log.close()
        print(f"[scheduler] GPU{gpu} finished exit={proc.returncode}")


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="CDR-PFI 标签重跑编排(BRCA+LGG)")
    parser.add_argument("--plan", action="store_true", help="只打印重跑计划")
    parser.add_argument("--phase", choices=["univariate", "enqueue-search", "enqueue-cindex",
                                            "run-search", "run-schedulers", "release-greedy"],
                        default=None)
    args = parser.parse_args(argv)

    if args.plan:
        phase_plan()
        return
    if args.phase == "univariate":
        phase_univariate()
    elif args.phase == "enqueue-search":
        phase_enqueue_search()
    elif args.phase == "enqueue-cindex":
        phase_enqueue_cindex()
    elif args.phase == "run-search":
        phase_run_search()
    elif args.phase == "run-schedulers":
        phase_run_schedulers()
    elif args.phase == "release-greedy":
        if not _search_all_done():
            print("[release-greedy] search 产物尚未齐全,拒绝入队")
            return
        _move_staging_to_queues()
    else:
        parser.error("需要 --plan 或 --phase")


if __name__ == "__main__":
    main()
