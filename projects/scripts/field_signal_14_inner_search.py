#!/usr/bin/env python3
"""字段实验 14 阶段 1 内层搜索 + 每折 C_搜索 mlp（Exp03-MM-ext06，防泄露嵌套 CV，纯 CPU）。

规格：experiments/Exp03_编码模型与模态背景对照/Exp03-MM-ext06_多模态在临床基线之上的增量.md（阶段 1）。
要点：
  - 25 任务 = 5 癌种（TCGA-BRCA / TCGA-KIRC / TCGA_LIHC / TCGA-LUAD / TCGA-LUSC）× 5 外层折。
  - 内层搜索：外层训练集（官方 splits_{f}.csv train 列 ∩ label）重划的 5 内层折
    （prep 已落盘 outputs/field_signal/14_inner_search/{DS}/fold{f}/splits_{0..4}.csv）上
    跑 A2_greedy，算法与参数完全复用现有全局搜索口径：
      algo=A2_greedy、stop_mode=gain_only（delta=0.005、patience=3）、budget=p(p+1)/2、
      seed=0、max_epochs=12、modality=mlp_clinic_flatten、encoding=prompt、landmark_0。
    搜索产物与全局结果完全隔离（独立 results_dir_base + 独立 SQLite 缓存），
    绝不复用全局搜索或任何其他 fold 的评估结果（防泄露硬约束）。
  - 每折 C_搜索模型：用 subset_f 的 field_idx，在外层训练列上训练 mlp_clinic_flatten、
    在外层折 f 验证集上评估——evaluate.py 单折运行（--k 1 --k_start 0 --k_end 1；
    任务文本写 --k_end 0，但 analyzer _get_start_end 为 np.arange(start, end) 左闭右开，
    k_end=0 会跑 0 折；此处取 1 保证恰好训练/验证 splits_0.csv，详见 manifest notes）。
  - 训练超参同系列口径（seed=0、max_epochs=12、batch_size=1、radam、lr=5e-4、L2=1e-3、
    nll_surv、n_classes=4、alpha_surv=0.5、cosine、warmup 1、save_best_from_epoch=10、
    num_patches=4096、wandb disabled、encoding_dim=1024）。
  - 纯 CPU：CUDA_VISIBLE_DEVICES=""、OMP/MKL_NUM_THREADS=2、torch.set_num_threads(2)。
  - 验收：逐折重算 C 与 val_result csv ≤1e-8；验证患者 = 外层折 val 列 ∩ label 全集；
    时间/删失与 label 一致（容差 1e-4）；内层搜索轨迹含每个 k 的增益与 p 值；subset_f 非空。

运行（cwd=CONCH-main/projects，全部经 SurvPGC env python）：
  单任务：python scripts/field_signal_14_inner_search.py --job TCGA-BRCA:0
  全部（最多 8 并行 × 每进程 2 线程）：
    python scripts/field_signal_14_inner_search.py --all --workers 8
  汇总：  python scripts/field_signal_14_inner_search.py --aggregate

交付：
  outputs/field_signal/14_inner_search/{DS}/fold{f}/{result.json, job.json, run_config.json,
    fields.json, split_meta.json, evaluations.jsonl}
  results/field_signal/Exp03_context_dependence/multimodal/ext06_base_increment/phase1/runs_csearch/
    {study}__fs14__Csearch_f{f}/mlp_clinic_flatten/（25 个 mlp 结果）
  results/field_signal/Exp03_context_dependence/multimodal/ext06_base_increment/phase1/inner_search/
    {summary.json, manifest.json}
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import pickle
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ANALYZER_DIR = ROOT / "Clinic_Analyzer"
OUT_ROOT = ROOT / "outputs" / "field_signal" / "14_inner_search"
SPLIT_ROOT = ANALYZER_DIR / "data" / "splits" / "5foldcv"
LABEL_DIR = ROOT / "results" / "labels"
CLINICAL_DIR = ANALYZER_DIR / "data" / "datasets_csv" / "clinical_data"
PHASE1 = (ROOT / "results" / "field_signal" / "Exp03_context_dependence"
          / "multimodal" / "ext06_base_increment" / "phase1")
CSEARCH_GROUP = ("field_signal/Exp03_context_dependence/multimodal/"
                 "ext06_base_increment/phase1/runs_csearch")
INNER_SEARCH_OUT = PHASE1 / "inner_search"

SURVPGC_PYTHON = Path("/data/fangyuxuan/miniconda3/envs/SurvPGC/bin/python")

STUDIES = [
    ("TCGA-BRCA", "tcga_brca", "slide"),
    ("TCGA-KIRC", "tcga_kirc", "slide"),
    ("TCGA_LIHC", "tcga_lihc", "slide"),
    ("TCGA-LUAD", "tcga_luad", "patient"),
    ("TCGA-LUSC", "tcga_lusc", "patient"),
]
STUDY_BY_DISPLAY = {d: (s, k) for d, s, k in STUDIES}

MAX_EPOCHS = 12
STOP_MODE = "gain_only"
DELTA = 0.005
PATIENCE = 3
SEED = 0
N_FOLDS = 5
MODALITY = "mlp_clinic_flatten"
ENCODING = "prompt"
LANDMARK_TAG = "landmark_0"
TIME_TOL = 1e-4
MAX_ABS_CSV_DIFF = 1e-8
TIED_TOL = 1e-8
JOB_TIMEOUT_S = 36 * 3600

TRAIN_ARGS = [
    "--task", "survival", "--n_classes", "4", "--type_of_path", "combine",
    "--num_patches", "4096", "--label_col", "survival_months",
    "--max_epochs", str(MAX_EPOCHS), "--lr", "0.0005", "--seed", str(SEED),
    "--opt", "radam", "--reg_type", "L2", "--batch_size", "1",
    "--bag_loss", "nll_surv", "--alpha_surv", "0.5", "--reg", "0.001",
    "--lr_scheduler", "cosine", "--warmup_epochs", "1", "--wandb_mode", "disabled",
    "--encoding_dim", "1024", "--save_best_from_epoch", "10",
]

for _p in (ROOT, ROOT / "src"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from common.paths import conda_env_python  # noqa: E402
from greedy.clinic_evaluator import ClinicSubsetEvaluator  # noqa: E402
from greedy.data import load_field_bank  # noqa: E402
from greedy.embeddings import (  # noqa: E402
    materialize_subset_embeddings_with_python,
    subset_embedding_dir,
    subset_scheme_name,
)
from selection.cache import SQLiteCache  # noqa: E402
from selection.config import budget_cap_for  # noqa: E402
from selection.nested_splits import split_hashes_for  # noqa: E402
from selection.runner import run_one  # noqa: E402

MATERIALIZE_LOCK_TIMEOUT_S = 1200  # 陈旧锁判定（materialize 单子集最多几十秒）


# ----------------------------------------------------------------------------- 工具
def log(msg: str) -> None:
    print(msg, flush=True)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def label_path_of(study: str, kind: str) -> Path:
    suffix = "_slide" if kind == "slide" else ""
    return LABEL_DIR / f"{study}__landmark_0{suffix}.csv"


def bank_fp_of(display: str) -> str:
    index = ROOT / "outputs" / display / "field_bank" / ENCODING / LANDMARK_TAG / "field_index.json"
    fields = json.loads(index.read_text(encoding="utf-8"))["fields"]
    return hashlib.sha256(json.dumps(list(fields), ensure_ascii=False, sort_keys=True)
                          .encode("utf-8")).hexdigest()[:16]


def load_label_by_case(study: str, kind: str) -> dict:
    df = pd.read_csv(label_path_of(study, kind))
    df = df.drop_duplicates("case_id")
    out = {}
    for r in df.itertuples():
        out[str(r.case_id)] = (float(r.survival_months), int(r.censorship) == 0)
    return out


def child_env() -> dict:
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["OMP_NUM_THREADS"] = "2"
    env["MKL_NUM_THREADS"] = "2"
    return env


def parse_job(raw: str) -> tuple[str, int]:
    display, fold = raw.split(":")
    fold = int(fold)
    if display not in STUDY_BY_DISPLAY or not 0 <= fold < 5:
        raise SystemExit(f"非法任务 {raw}（应为 DS:0..4）")
    return display, fold


def job_order() -> list[tuple[str, int]]:
    """按估计成本降序：全局搜索 physical_trains 作代理（LIHC 210 > LUSC 133 > LUAD 74 > KIRC 84 > BRCA 36）。"""
    proxy = {}
    for display, _, _ in STUDIES:
        agg_path = ROOT / "results" / "greedy_lm0" / "search" / display / MODALITY / "aggregate.json"
        try:
            agg = json.loads(agg_path.read_text(encoding="utf-8"))
            proxy[display] = int(agg["seed_results"][0]["physical_trains"])
        except Exception:
            fields = len(json.loads((ROOT / "outputs" / display / "field_bank" / ENCODING
                                     / LANDMARK_TAG / "field_index.json").read_text(encoding="utf-8"))["fields"])
            proxy[display] = fields * (fields + 1) // 2
    jobs = [(d, f) for d, _, _ in STUDIES for f in range(5)]
    jobs.sort(key=lambda j: (-proxy[j[0]], j[0], j[1]))
    return jobs


class LoggedInner:
    """进度打印 + 子集嵌入物化的进程间锁包装。

    锁的必要性：同一癌种不同外层折的 worker 会在相近时刻评估相同子集（搜索顺序一致），
    而 materialize_subset_embeddings 的 torch.save 是非原子直写；并发写同一 {case_id}.pt
    会损坏嵌入文件。物化锁按 scheme（子集指纹）互斥，只覆盖物化阶段（数秒），训练阶段
    各 worker 并行（各自独立 results_dir_base）。全局搜索已物化过的子集目录完整即直接跳过。
    """

    def __init__(self, inner: ClinicSubsetEvaluator, tag: str):
        self._inner = inner
        self.tag = tag

    def __getattr__(self, name):
        return getattr(self._inner, name)

    def _materialize_locked(self, idx: list[int]) -> None:
        inner = self._inner
        scheme = subset_scheme_name(idx)
        clinic_dir = subset_embedding_dir(
            inner.dataset, scheme, inner.embeddings_root,
            encoding=inner.encoding, landmark_tag=inner.landmark_tag,
            experiment=inner.experiment)
        bank = Path(inner.field_bank_dir)
        src_dir = bank / "embeddings" / "pt"
        if not src_dir.is_dir():
            src_dir = bank / "pt"
        if not src_dir.is_dir():
            src_dir = bank
        n_src = len(list(src_dir.glob("*.pt")))

        def complete() -> bool:
            return (n_src > 0 and clinic_dir.is_dir()
                    and len(list(clinic_dir.glob("*.pt"))) == n_src)

        if complete():
            return
        clinic_dir.parent.mkdir(parents=True, exist_ok=True)
        lock = clinic_dir.parent / ".materialize.lock"
        waited = 0.0
        fd = None
        while fd is None:
            try:
                fd = os.open(str(lock), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            except FileExistsError:
                if complete():
                    return
                if waited >= MATERIALIZE_LOCK_TIMEOUT_S:  # 陈旧锁（持锁进程崩溃）
                    try:
                        os.unlink(str(lock))
                    except OSError:
                        pass
                    continue
                time.sleep(2)
                waited += 2
        try:
            if not complete():
                materialize_subset_embeddings_with_python(
                    inner.conch_python, inner.field_bank_dir, idx, clinic_dir,
                    fields=inner.fields, overwrite=False)
        finally:
            try:
                os.close(fd)
            except OSError:
                pass
            try:
                os.unlink(str(lock))
            except OSError:
                pass

    def evaluate(self, subset_idx):
        t0 = time.time()
        idx = [int(i) for i in list(subset_idx)]
        if idx:
            self._materialize_locked(idx)
        raw = self._inner.evaluate(subset_idx)
        log(f"[{self.tag}] eval subset_idx={sorted(idx)} "
            f"cv_c={raw.get('c_index_mean')} ({time.time() - t0:.1f}s)")
        return raw


# ----------------------------------------------------------------------------- 单任务
def run_inner_search(display: str, fold: int, fold_root: Path) -> dict:
    study, kind = STUDY_BY_DISPLAY[display]
    import torch
    torch.set_num_threads(2)

    split_meta = json.loads((fold_root / "split_meta.json").read_text(encoding="utf-8"))
    inner_files = sorted(fold_root.glob("splits_*.csv"))
    if len(inner_files) != N_FOLDS:
        raise RuntimeError(f"{fold_root} 内层 split 文件数 {len(inner_files)} != 5（先跑 prep）")

    bank_dir = ROOT / "outputs" / display / "field_bank" / ENCODING / LANDMARK_TAG
    loaded = load_field_bank(bank_dir, encoding=ENCODING)
    fields = list(loaded["fields"])
    field_indices = tuple(range(len(fields)))
    index_hash = sha256_file(bank_dir / "field_index.json")
    label_path = label_path_of(study, kind)
    label_hash = sha256_file(label_path)
    budget = budget_cap_for(len(fields), None)

    search_base = str((fold_root / "search_runs").resolve())
    train_args_hash = sha256_text(json.dumps(
        {"max_epochs": MAX_EPOCHS, "results_dir": search_base}, sort_keys=True))

    inner = ClinicSubsetEvaluator(
        display, list(fields), None,
        field_bank_dir=bank_dir,
        work_dir=fold_root / "clinic",
        modality=MODALITY, seed=SEED,
        max_epochs=MAX_EPOCHS,
        split_dir=fold_root,
        landmark_tag=LANDMARK_TAG,
        label_file=label_path,
        results_dir_base=search_base,
    )
    logged_inner = LoggedInner(inner, f"{display} fold{fold}")
    cache = SQLiteCache(OUT_ROOT / "cache.sqlite")
    log(f"[{display} fold{fold}] 内层搜索开始: fields={len(fields)} budget={budget} "
        f"stop={STOP_MODE} delta={DELTA} patience={PATIENCE} split_dir={fold_root}")
    result = run_one(
        algo="A2_greedy", seed=SEED, fields=fields, inner=logged_inner,
        output=fold_root, budget=budget, cache=cache,
        field_index_hash=index_hash, split_hashes=split_hashes_for(fold_root),
        train_args_hash=train_args_hash, label_hash=label_hash,
        dataset=display, landmark_tag=LANDMARK_TAG, encoding=ENCODING, modality=MODALITY,
        field_indices=field_indices, stop_mode=STOP_MODE, n_folds=N_FOLDS,
        run_id=f"{display}-fold{fold}",
    )
    (fold_root / "run_config.json").write_text(json.dumps({
        "dataset": display, "study": study, "outer_fold": fold,
        "landmark_tag": LANDMARK_TAG, "encoding": ENCODING, "modality": MODALITY,
        "algo": "A2_greedy", "stop_mode": STOP_MODE, "delta": DELTA, "patience": PATIENCE,
        "budget": budget, "seed": SEED, "n_folds": N_FOLDS, "max_epochs": MAX_EPOCHS,
        "field_bank_dir": str(bank_dir), "field_index_sha256": index_hash,
        "label_file": str(label_path), "label_sha256": label_hash,
        "split_dir": str(fold_root.resolve()), "results_dir_base": search_base,
        "train_args_hash": train_args_hash,
        "cache": str((OUT_ROOT / "cache.sqlite").resolve()),
        "leak_isolation": ("外层 val/test 患者不进入内层划分；搜索评估结果根/缓存与全局搜索"
                           "及其他外层折完全隔离（split hash + label hash 均入缓存 key）"),
        "split_meta": split_meta,
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    payload = json.loads((fold_root / "result.json").read_text(encoding="utf-8"))
    trajectory = (payload.get("metadata") or {}).get("sig_stop_path") or []
    subset = list(payload.get("recommended_subset") or [])
    log(f"[{display} fold{fold}] 内层搜索完成: stop={payload.get('stop_reason')} "
        f"subset=({len(subset)}){subset} cv_c={payload.get('recommended_cv_c_mean')} "
        f"logical={payload.get('logical_evals')} physical={payload.get('physical_trains')} "
        f"wall_ms={payload.get('wall_ms')}")
    return {"search": payload, "trajectory": trajectory, "subset": subset,
            "fields": fields, "budget": budget}


def train_csearch(display: str, fold: int, fold_root: Path, subset: list[str],
                  fields: list[str], bank_dir: Path, label_path: Path,
                  study: str, kind: str) -> dict:
    """evaluate.py 单折运行：外层训练列训练、外层折 f 验证。返回 (run_dir, 命令, 是否复用)。"""
    subset_idx = [fields.index(f) for f in subset]
    template_path = fold_root / "fields.json"
    template_path.write_text(json.dumps({"fields": subset}, ensure_ascii=False, indent=2) + "\n",
                            encoding="utf-8")

    # 隔离 split 目录：内容 = 官方 splits_{f}.csv（字节级复制，保 split hash 稳定）
    csearch_split_dir = fold_root / "csearch_splits"
    csearch_split_dir.mkdir(parents=True, exist_ok=True)
    official_split = SPLIT_ROOT / study / f"splits_{fold}.csv"
    shutil.copyfile(official_split, csearch_split_dir / "splits_0.csv")

    run_name = f"{study}__fs14__Csearch_f{fold}"
    run_dir = ROOT / "results" / Path(CSEARCH_GROUP) / run_name / MODALITY

    # 复用检查：仅当 run 产物齐全且 field_resolution 与本折 subset 完全一致时跳过重训
    reused = False
    fr_path = run_dir / "field_resolution.json"
    if (fr_path.exists() and (run_dir / "val_result_fold0.csv").exists()
            and (run_dir / "split_0_results_val.pkl").exists()):
        fr = json.loads(fr_path.read_text(encoding="utf-8"))
        if list(fr.get("field_idx") or []) == subset_idx and list(fr.get("fields") or []) == subset:
            reused = True
    if reused:
        log(f"[{display} fold{fold}] C_search 复用现有 run（field_resolution 一致）: {run_dir}")
        return {"run_dir": str(run_dir), "cmd": None, "reused": True, "wall_s": None}

    cmd = [str(SURVPGC_PYTHON), str(ANALYZER_DIR / "evaluate.py"),
           "--clinic_dir", str(bank_dir / "embeddings" / "pt"),
           "--modality", MODALITY,
           "--exp_group", CSEARCH_GROUP,
           "--run_name", run_name,
           "--field_template", str(template_path),
           "--bank_fp", bank_fp_of(display),
           "--study", study,
           "--label_file", str(label_path),
           "--clinical_file", str(CLINICAL_DIR / f"{study}_clinical.csv"),
           "--split_dir", str(csearch_split_dir),
           "--k", "1", "--k_start", "0", "--k_end", "1",
           ] + TRAIN_ARGS
    log(f"[{display} fold{fold}] C_search 训练开始: {run_name}")
    log(f"[{display} fold{fold}] C_search cmd: {' '.join(cmd)}")
    t0 = time.time()
    proc = subprocess.run(cmd, cwd=str(ANALYZER_DIR), env=child_env(),
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    wall_s = time.time() - t0
    out_tail = (proc.stdout or "").strip()
    if proc.returncode != 0:
        raise RuntimeError(f"evaluate.py 退出码 {proc.returncode}；尾部输出:\n{out_tail[-3000:]}")
    log(f"[{display} fold{fold}] C_search 训练完成 wall={wall_s:.0f}s")
    return {"run_dir": str(run_dir), "cmd": cmd, "reused": False, "wall_s": wall_s}


def verify_csearch(display: str, fold: int, run_dir: Path, subset: list[str],
                   fields: list[str], label_by_case: dict, official_val: list[str]) -> dict:
    """验收：pkl 患者集 / 时间删失 / 逐折重算 C vs val csv。"""
    from sksurv.metrics import concordance_index_censored
    subset_idx = [fields.index(f) for f in subset]
    out = {"run_dir": str(run_dir)}

    fr = json.loads((run_dir / "field_resolution.json").read_text(encoding="utf-8"))
    out["field_resolution_ok"] = (
        list(fr.get("field_idx") or []) == subset_idx
        and list(fr.get("fields") or []) == list(subset))

    with open(run_dir / "split_0_results_val.pkl", "rb") as f:
        recs = pickle.load(f)
    pkl_ids = {str(p) for p in recs}
    expected = {str(p) for p in official_val} & set(label_by_case)
    out["n_pkl"] = len(pkl_ids)
    out["n_expected"] = len(expected)
    out["pkl_missing"] = sorted(expected - pkl_ids)
    out["pkl_extra"] = sorted(pkl_ids - expected)
    out["patients_ok"] = pkl_ids == expected

    time_ok = True
    cens_ok = True
    max_time_diff = 0.0
    for p in sorted(pkl_ids & expected):
        t_label, ev_label = label_by_case[p]
        t_pkl = float(recs[p]["time"])
        diff = abs(t_pkl - np.float32(t_label))
        max_time_diff = max(max_time_diff, float(diff))
        if diff > TIME_TOL:
            time_ok = False
        if (float(recs[p]["censorship"]) == 0.0) != ev_label:
            cens_ok = False
    out["max_time_diff"] = max_time_diff
    out["time_ok"] = time_ok
    out["cens_ok"] = cens_ok
    out["risks_finite"] = bool(np.all(np.isfinite([float(recs[p]["risk"]) for p in pkl_ids])))

    ids = sorted(pkl_ids & expected)
    events = np.asarray([label_by_case[p][1] for p in ids], dtype=bool)
    times = np.asarray([label_by_case[p][0] for p in ids], dtype=float)
    risks = np.asarray([float(recs[p]["risk"]) for p in ids], dtype=float)
    try:
        c = float(concordance_index_censored(events, times, risks, tied_tol=TIED_TOL)[0])
    except ValueError as exc:
        c = None
        out["c_error"] = str(exc)
    csv_c = float(pd.read_csv(run_dir / "val_result_fold0.csv", index_col=0)["val_cindex"].iloc[0])
    out["recomputed_c"] = c
    out["csv_c"] = csv_c
    out["abs_diff"] = (abs(c - csv_c) if c is not None else None)
    out["c_ok"] = out["abs_diff"] is not None and out["abs_diff"] <= MAX_ABS_CSV_DIFF
    out["n_val"] = len(ids)
    out["n_val_events"] = int(events.sum())
    out["ok"] = bool(out["field_resolution_ok"] and out["patients_ok"] and time_ok
                     and cens_ok and out["risks_finite"] and out["c_ok"])
    return out


def check_trajectory(display: str, fold: int, payload: dict, trajectory: list,
                     subset: list[str]) -> dict:
    """轨迹验收：每个 k 的增益与 p 值齐全；subset_f 非空。"""
    checks = {
        "subset_nonempty": len(subset) > 0,
        "trajectory_nonempty": len(trajectory) > 0,
        "trajectory_has_gain_p": all(
            isinstance(step.get("gain"), (int, float)) and isinstance(step.get("p"), (int, float))
            for step in trajectory),
        "trajectory_k_seq": [step.get("k") for step in trajectory],
        "stop_reason": payload.get("stop_reason"),
        "failure_count": payload.get("failure_count"),
    }
    checks["ok"] = bool(checks["subset_nonempty"] and checks["trajectory_nonempty"]
                        and checks["trajectory_has_gain_p"] and checks["failure_count"] == 0)
    log(f"[{display} fold{fold}] 轨迹验收: k_seq={checks['trajectory_k_seq']} "
        f"failures={checks['failure_count']} ok={checks['ok']}")
    return checks


def run_job(display: str, fold: int, force: bool = False) -> int:
    study, kind = STUDY_BY_DISPLAY[display]
    fold_root = OUT_ROOT / display / f"fold{fold}"
    job_path = fold_root / "job.json"
    if job_path.exists() and not force:
        rec = json.loads(job_path.read_text(encoding="utf-8"))
        if rec.get("status") == "ok":
            log(f"[{display} fold{fold}] 已完成（status=ok），跳过（--force 可重跑）")
            return 0
    fold_root.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    record = {
        "dataset": display, "study": study, "outer_fold": fold,
        "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "status": "failed", "error": None,
    }
    try:
        search = run_inner_search(display, fold, fold_root)
        payload = search["search"]
        subset = search["subset"]
        trajectory = search["trajectory"]
        fields = search["fields"]
        record["trajectory_checks"] = check_trajectory(display, fold, payload, trajectory, subset)

        label_by_case = load_label_by_case(study, kind)
        official = pd.read_csv(SPLIT_ROOT / study / f"splits_{fold}.csv")
        official_val = [str(x) for x in official["val"].dropna().tolist()]

        if not subset:
            record["status"] = "blocked_empty_subset"
            record["error"] = "推荐子集为空，按验收口径不训练 C_search 模型"
            raise SystemExit(1)

        bank_dir = ROOT / "outputs" / display / "field_bank" / ENCODING / LANDMARK_TAG
        label_path = label_path_of(study, kind)
        csearch = train_csearch(display, fold, fold_root, subset, fields, bank_dir,
                                label_path, study, kind)
        verify = verify_csearch(display, fold, Path(csearch["run_dir"]), subset, fields,
                                label_by_case, official_val)
        if not verify["ok"]:
            record["status"] = "failed_verify"
            record["error"] = f"验收未通过: { {k: v for k, v in verify.items() if k not in ('run_dir',)} }"
            raise SystemExit(1)

        record.update({
            "status": "ok",
            "wall_s": time.time() - t0,
            "search": {
                "algo": "A2_greedy", "stop_mode": STOP_MODE, "delta": DELTA,
                "patience": PATIENCE, "budget": search["budget"],
                "subset": subset,
                "recommended_cv_c_mean": payload.get("recommended_cv_c_mean"),
                "recommended_cv_folds": payload.get("recommended_cv_folds"),
                "recommended_k": payload.get("recommended_k"),
                "best_subset": payload.get("best_subset"),
                "best_cv_c_mean": payload.get("best_cv_c_mean"),
                "stop_reason": payload.get("stop_reason"),
                "logical_evals": payload.get("logical_evals"),
                "physical_trains": payload.get("physical_trains"),
                "cache_hits": payload.get("cache_hits"),
                "failure_count": payload.get("failure_count"),
                "wall_ms": payload.get("wall_ms"),
                "trajectory": trajectory,
            },
            "csearch": {
                "run_name": f"{study}__fs14__Csearch_f{fold}",
                "run_dir": csearch["run_dir"],
                "cmd": csearch["cmd"],
                "reused": csearch["reused"],
                "wall_s": csearch["wall_s"],
                "verify": verify,
            },
        })
        log(f"[{display} fold{fold}] 任务完成 status=ok subset=({len(subset)}){subset} "
            f"cv_c={record['search']['recommended_cv_c_mean']} "
            f"val_c={verify['recomputed_c']} wall={time.time() - t0:.0f}s")
    except SystemExit as exc:
        record["error"] = record["error"] or (str(exc) if str(exc) not in ("0", "1") else record["error"])
        if record["status"] == "failed":
            record["error"] = record["error"] or f"SystemExit({exc})"
        log(f"[{display} fold{fold}] 任务结束 status={record['status']} error={record['error']}")
    except Exception as exc:  # noqa: BLE001
        record["status"] = "failed"
        record["error"] = f"{type(exc).__name__}: {exc}"
        log(f"[{display} fold{fold}] 任务失败: {record['error']}")
    record["finished"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    job_path.write_text(json.dumps(record, ensure_ascii=False, indent=2, default=list) + "\n",
                        encoding="utf-8")
    return 0 if record["status"] == "ok" else 1


# ----------------------------------------------------------------------------- 编排
def run_all(workers: int, only: str | None) -> int:
    import torch
    torch.set_num_threads(2)
    jobs = job_order()
    if only:
        d, f = parse_job(only)
        jobs = [j for j in jobs if j == (d, f)]
        if not jobs:
            raise SystemExit(f"任务 {only} 不在清单中")
    pending = list(jobs)
    done = {}
    running = {}

    log_dir = OUT_ROOT / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log(f"[orchestrator] 共 {len(jobs)} 任务，workers={workers}，顺序（成本降序）: {jobs[:8]}...")

    def spawn(display: str, fold: int) -> None:
        log_path = log_dir / f"{display}_fold{fold}.log"
        fh = open(log_path, "a", encoding="utf-8")  # noqa: SIM115
        fh.write(f"\n===== {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} "
                 f"worker 启动 =====\n")
        proc = subprocess.Popen(
            [str(SURVPGC_PYTHON), str(Path(__file__).resolve()), "--job", f"{display}:{fold}"],
            stdout=fh, stderr=subprocess.STDOUT, env=child_env(), cwd=str(ROOT))
        running[(display, fold)] = (proc, time.time())
        log(f"[orchestrator] 启动 {display} fold{fold}（运行中 {len(running)}/{workers}，"
            f"完成 {len(done)}/{len(jobs)}）")

    try:
        while pending or running:
            while pending and len(running) < workers:
                spawn(*pending.pop(0))
            if not running:
                break
            finished = []
            for key, (proc, started) in running.items():
                rc = proc.poll()
                if rc is None:
                    if time.time() - started > JOB_TIMEOUT_S:
                        proc.kill()
                        done[key] = "timeout"
                        log(f"[orchestrator] {key} 超过 {JOB_TIMEOUT_S / 3600:.0f}h 强制结束（timeout）")
                        finished.append(key)
                    continue
                done[key] = "ok" if rc == 0 else f"exit{rc}"
                log(f"[orchestrator] 完成 {key} → {done[key]}（用时 {time.time() - started:.0f}s，"
                    f"累计 {len(done)}/{len(jobs)}）")
                finished.append(key)
            for key in finished:
                running.pop(key, None)
            time.sleep(10)
    except KeyboardInterrupt:
        log("[orchestrator] 中断：workers 继续完成当前任务，可重跑 --all 续跑")
        raise

    n_ok = sum(1 for v in done.values() if v == "ok")
    log(f"[orchestrator] 全部结束: ok={n_ok} 其他={ {k: v for k, v in done.items() if v != 'ok'} }")
    return 0 if n_ok == len(jobs) else 1


# ----------------------------------------------------------------------------- 汇总
def aggregate() -> int:
    INNER_SEARCH_OUT.mkdir(parents=True, exist_ok=True)
    entries = []
    global_refs = {}
    for display, study, _kind in STUDIES:
        agg_path = ROOT / "results" / "greedy_lm0" / "search" / display / MODALITY / "aggregate.json"
        try:
            global_refs[display] = list(json.loads(
                agg_path.read_text(encoding="utf-8"))["seed_results"][0]["recommended_subset"])
        except Exception:
            global_refs[display] = None
        for fold in range(5):
            fold_root = OUT_ROOT / display / f"fold{fold}"
            job_path = fold_root / "job.json"
            if not job_path.exists():
                entries.append({"dataset": display, "outer_fold": fold, "status": "missing"})
                continue
            rec = json.loads(job_path.read_text(encoding="utf-8"))
            search = rec.get("search") or {}
            subset = search.get("subset") or []
            g = global_refs[display] or []
            overlap = sorted(set(subset) & set(g))
            entry = {
                "dataset": display, "study": study, "outer_fold": fold,
                "status": rec.get("status"),
                "error": rec.get("error"),
                "subset": subset,
                "cv_c_mean": search.get("recommended_cv_c_mean"),
                "cv_folds": search.get("recommended_cv_folds"),
                "stop_reason": search.get("stop_reason"),
                "recommended_k": search.get("recommended_k"),
                "trajectory": search.get("trajectory"),
                "csearch_run_name": (rec.get("csearch") or {}).get("run_name"),
                "csearch_run_dir": (rec.get("csearch") or {}).get("run_dir"),
                "csearch_val_c": ((rec.get("csearch") or {}).get("verify") or {}).get("recomputed_c"),
                "csearch_csv_c": ((rec.get("csearch") or {}).get("verify") or {}).get("csv_c"),
                "csearch_verify_ok": ((rec.get("csearch") or {}).get("verify") or {}).get("ok"),
                "vs_global": {
                    "global_subset": g,
                    "overlap": overlap,
                    "jaccard": round(len(overlap) / len(set(subset) | set(g)), 4) if (subset or g) else None,
                    "only_in_fold": sorted(set(subset) - set(g)),
                    "only_in_global": sorted(set(g) - set(subset)),
                },
            }
            entries.append(entry)

    per_ds = {}
    for display, _study, _kind in STUDIES:
        rows = [e for e in entries if e["dataset"] == display and e["status"] == "ok"]
        stability = {}
        for e in rows:
            for name in e["subset"]:
                stability[name] = stability.get(name, 0) + 1
        jac = [e["vs_global"]["jaccard"] for e in rows if e["vs_global"]["jaccard"] is not None]
        per_ds[display] = {
            "n_folds_ok": len(rows),
            "field_stability": dict(sorted(stability.items(), key=lambda kv: (-kv[1], kv[0]))),
            "mean_jaccard_vs_global": round(float(np.mean(jac)), 4) if jac else None,
            "jaccard_list": jac,
            "global_subset": global_refs[display],
        }

    summary = {
        "experiment": "field_signal_14 阶段 1 内层搜索 (Exp03-MM-ext06)",
        "generated": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "n_tasks": len(entries),
        "n_ok": sum(1 for e in entries if e["status"] == "ok"),
        "per_dataset": per_ds,
        "searches": entries,
    }
    (INNER_SEARCH_OUT / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, default=list) + "\n", encoding="utf-8")

    manifest = {
        "experiment": "field_signal_14 阶段 1 内层搜索 (Exp03-MM-ext06)",
        "generated": summary["generated"],
        "algorithm": {
            "algo": "A2_greedy", "stop_mode": STOP_MODE, "delta": DELTA, "patience": PATIENCE,
            "budget": "p(p+1)/2（无截断，同全局搜索口径）",
            "seed": SEED, "n_folds": N_FOLDS, "max_epochs": MAX_EPOCHS,
            "modality": MODALITY, "encoding": ENCODING, "landmark_tag": LANDMARK_TAG,
            "gain_semantics": "gain_only：gain<delta 连续 patience 次停止；k_sig=max(k-patience,0) 前缀为推荐子集",
        },
        "csearch_training": {
            "runner": "Clinic_Analyzer/evaluate.py 单折运行",
            "folds_args": "--k 1 --k_start 0 --k_end 1",
            "folds_note": ("任务文本写 --k_end 0；analyzer _get_start_end 为 np.arange(start,end) "
                           "左闭右开，k_end=0 会跑 0 折；此处取 1 保证恰好训练/验证 splits_0.csv"),
            "split_dir": "隔离目录 outputs/field_signal/14_inner_search/{DS}/fold{f}/csearch_splits/"
                         "splits_0.csv（字节级 = 官方 splits_{f}.csv；官方 test 列=val 列，"
                         "val pkl 即外层折 f 验证风险）",
            "field_selection": "--field_template 指向含 subset_f 的 fields.json；--bank_fp 官方 bank 指纹",
            "train_args": TRAIN_ARGS,
            "exp_group": CSEARCH_GROUP,
            "run_name": "{study}__fs14__Csearch_f{f}",
            "results_root": "results/field_signal/Exp03_context_dependence/multimodal/"
                            "ext06_base_increment/phase1/runs_csearch/",
        },
        "inputs": {
            "labels": {f"{s}": {"file": str(label_path_of(s, k)),
                                "sha256": sha256_file(label_path_of(s, k))}
                       for d, s, k in STUDIES},
            "official_splits_sha256": {
                f"{d}:fold{f}": sha256_file(SPLIT_ROOT / s / f"splits_{f}.csv")
                for d, s, _k in STUDIES for f in range(5)},
            "bank_fp": {d: bank_fp_of(d) for d, _s, _k in STUDIES},
            "prep_manifest": str(OUT_ROOT / "prep_manifest.json"),
            "prep_manifest_sha256": sha256_file(OUT_ROOT / "prep_manifest.json")
            if (OUT_ROOT / "prep_manifest.json").exists() else None,
            "split_meta": [str(OUT_ROOT / d / f"fold{f}" / "split_meta.json")
                           for d, _s, _k in STUDIES for f in range(5)],
        },
        "env": {
            "python": str(SURVPGC_PYTHON),
            "cwd_evaluate_py": str(ANALYZER_DIR),
            "threads": "OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 + torch.set_num_threads(2)",
            "gpu": "CUDA_VISIBLE_DEVICES=\"\"（纯 CPU，未使用任何 GPU）",
            "max_parallel_workers": 8,
        },
        "verification": {
            "criteria": ("逐折重算 C 与 val_result csv ≤1e-8；验证患者 = 外层折 val 列 ∩ label 全集；"
                         "时间/删失与 label 一致（容差 1e-4）；内层搜索轨迹含每 k 的增益与 p 值；"
                         "subset_f 非空"),
            "per_job_record": "outputs/field_signal/14_inner_search/{DS}/fold{f}/job.json",
        },
        "commands": {
            "driver": ("cd {ROOT} && /data/fangyuxuan/miniconda3/envs/SurvPGC/bin/python "
                       "scripts/field_signal_14_inner_search.py --all --workers 8"),
            "per_job_evaluate_py": {
                f"{d}:fold{f}": ((json.loads((OUT_ROOT / d / f"fold{f}" / "job.json")
                                             .read_text(encoding="utf-8")).get("csearch") or {}).get("cmd"))
                for d, _s, _k in STUDIES for f in range(5)
                if (OUT_ROOT / d / f"fold{f}" / "job.json").exists()},
        },
        "notes": [
            "内层搜索与全局搜索唯一差异 = 数据划分（外层训练集重划的 5 内层折）+ 结果隔离；"
            "算法/停止规则/增益阈值/显著性口径/训练超参完全一致。",
            "内层划分沿用官方 generate_5fold_splits.build_stratified_folds 分层口径，"
            "随机源 np.random.default_rng(0)（任务指定）。",
            "防泄露：外层折 f 的 val/test 患者不出现在其内层划分任何集合中；评估结果根与"
            "SQLite 缓存独立（split hash + label hash 入 key），绝不复用全局或其他折结果。",
            "label：brca/kirc/lihc 用 _slide.csv（与官方 split 患者集一致，多 slide 行已核对"
            "时间/删失逐患者一致），luad/lusc 用 _landmark_0.csv。",
        ],
    }
    (INNER_SEARCH_OUT / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, default=list) + "\n", encoding="utf-8")
    log(f"[aggregate] 写入 {INNER_SEARCH_OUT}/summary.json + manifest.json "
        f"(ok={summary['n_ok']}/{summary['n_tasks']})")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Exp03-MM-ext06 阶段 1 内层搜索 + 每折 C_搜索 mlp")
    ap.add_argument("--job", default=None, help="单任务 DS:F（如 TCGA-BRCA:0）")
    ap.add_argument("--all", action="store_true", help="全部 25 任务（最多 --workers 并行）")
    ap.add_argument("--workers", type=int, default=8, help="并行进程数（默认 8，勿超）")
    ap.add_argument("--only", default=None, help="--all 时只跑指定任务（调试）")
    ap.add_argument("--aggregate", action="store_true", help="汇总 summary.json + manifest.json")
    ap.add_argument("--force", action="store_true", help="重跑已完成任务")
    args = ap.parse_args()

    import torch
    log(f"torch={torch.__version__} cuda_available={torch.cuda.is_available()} "
        f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES', '<unset>')}")
    if args.aggregate:
        return aggregate()
    if args.job:
        display, fold = parse_job(args.job)
        return run_job(display, fold, force=args.force)
    if args.all:
        return run_all(min(args.workers, 8), args.only)
    ap.error("需要 --job、--all 或 --aggregate 之一")


if __name__ == "__main__":
    sys.exit(main())
