#!/usr/bin/env python3
"""Exp03-MM-ext07 4a-2 全量交叉拟合内层训练驱动（500 次单折 evaluate.py）。

规格：experiments/Exp03_编码模型与模态背景对照/Exp03-MM-ext07_信息层与实现层拆解.md
（顶部"2026-11-30 修订（4a 交叉拟合修正）"段 + 执行任务 4a-2 第 1-4 步）。

任务：5 癌种 × 5 臂（P/G/PG/C_论文/C_搜索）× 5 外层折 × 4 内层折 = 500 次单折训练。
每 (study, arm, outer fold f, inner fold j)：evaluate.py 单折运行
（--k 1 --k_start 0 --k_end 1，--split_dir 指向只含 splits_0.csv 的隔离目录，
train=其余 3 内层折并集、val=第 j 折；由 field_signal_15_4a2_inner_prep.py 落盘）。

训练口径与 ext06 完全一致（固定评估口径）：
  seed=0、max_epochs=12、batch_size=1、radam、lr=5e-4、L2=1e-3、nll_surv、n_classes=4、
  alpha_surv=0.5、cosine、warmup 1、save_best_from_epoch=10、num_patches=4096、
  wandb disabled、encoding_dim=1024、SurvPGC env python、子进程 cwd=Clinic_Analyzer。
  label：brca/kirc/lihc 用 results/labels/{study}__landmark_0_slide.csv；
  luad/lusc 用 .../ext06_base_increment/phase1/_work/labels/{study}__landmark_0_slide_covered.csv。
  C_论文=mlp_clinic_flatten + templates/manual_schemes/SURVPGC/fields.json；
  C_搜索=mlp_clinic_flatten + outputs/field_signal/14_inner_search/{DS}/fold{f} 的
  防泄露子集（fields_csearch.json = result.json recommended_subset）。
  exp_group=field_signal/Exp03_context_dependence/multimodal/ext07_info_impl/4a2_crossfit/runs_inner
  run_name={study}__fs15__{arm}_f{f}_i{j}（arm ∈ P/G/PG/Cpaper/Csearch）。

GPU 纪律（用户限定 0/1/2，绝不用 3）：每启动一个 P/PG 内层训练前 nvidia-smi 轮询：
  卡 ∈ {0,1,2}、util<25%、空闲 ≥20G、fangyuxuan 进程卡 ∪ {所选卡} ≤ 4（超限 gpu-watch 全杀，
  宁等不超）；无满足条件的卡 sleep 600s 再查；同一（癌种×模态×外层折）的内层训练尽量同卡；
  换卡记录。G/mlp 走 CPU（CUDA_VISIBLE_DEVICES=""、OMP/MKL 2 线程）。
并发：至多 3 个 GPU 组 worker（组=癌种×模态×外层折的 4 个内层折，组内顺序同卡）+ 至多 8 个 CPU worker。

交付：
  results/.../ext07_info_impl/4a2_crossfit/runs_inner/{run_name}/{modality}/  ← 500 组产物
  results/.../ext07_info_impl/4a2_crossfit/logs/{run_name}.log
  results/.../ext07_info_impl/4a2_crossfit/logs/driver.log
  results/.../ext07_info_impl/4a2_crossfit/logs/gpu_poll.log
  results/.../ext07_info_impl/4a2_crossfit/runs_inner/run_records/{run_name}.json（每 run 核验记录）
  results/.../ext07_info_impl/4a2_crossfit/train_manifest.json（合并清单）

用法（cwd=CONCH-main/projects）：
  /data/fangyuxuan/miniconda3/envs/SurvPGC/bin/python scripts/field_signal_15_4a2_train.py --plan
  nohup /data/fangyuxuan/miniconda3/envs/SurvPGC/bin/python -u scripts/field_signal_15_4a2_train.py \
        > results/field_signal/Exp03_context_dependence/multimodal/ext07_info_impl/4a2_crossfit/logs/driver_stdout.log 2>&1 &
  （--skip-existing 幂等；--merge 合并 run_records → train_manifest.json；--only 子集调试）
"""
from __future__ import annotations

import argparse
import calendar
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ANALYZER_DIR = ROOT / "Clinic_Analyzer"
ANALYZER_PYTHON = "/data/fangyuxuan/miniconda3/envs/SurvPGC/bin/python"
LABEL_DIR = ROOT / "results" / "labels"
SPLIT_DIR_BASE = ANALYZER_DIR / "data" / "splits" / "5foldcv"
CLINICAL_DIR = ANALYZER_DIR / "data" / "datasets_csv" / "clinical_data"
BANK_BASE = ROOT / "outputs"
P1 = (ROOT / "results" / "field_signal" / "Exp03_context_dependence"
      / "multimodal" / "ext06_base_increment" / "phase1")
COVERED_LABEL_DIR = P1 / "_work" / "labels"
INNER_OUT = ROOT / "outputs" / "field_signal" / "15_crossfit_inner"
INNER_SEARCH_OUT = ROOT / "outputs" / "field_signal" / "14_inner_search"
PAPER_TEMPLATE = ROOT / "templates" / "manual_schemes" / "SURVPGC" / "fields.json"

OUT = (ROOT / "results" / "field_signal" / "Exp03_context_dependence"
       / "multimodal" / "ext07_info_impl" / "4a2_crossfit")
RUNS_ROOT = OUT / "runs_inner"
RECORD_DIR = RUNS_ROOT / "run_records"
LOG_DIR = OUT / "logs"
MANIFEST_PATH = OUT / "train_manifest.json"
PLAN_PATH = OUT / "plan.json"
GPU_POLL_LOG = LOG_DIR / "gpu_poll.log"

EXP_GROUP = "field_signal/Exp03_context_dependence/multimodal/ext07_info_impl/4a2_crossfit/runs_inner"

# (display, study)
STUDIES = [
    ("TCGA-BRCA", "tcga_brca"),
    ("TCGA-KIRC", "tcga_kirc"),
    ("TCGA_LIHC", "tcga_lihc"),
    ("TCGA-LUAD", "tcga_luad"),
    ("TCGA-LUSC", "tcga_lusc"),
]

ARM_MODALITY = {"P": "survp_f", "G": "survg_f", "PG": "survpg_f",
                "Cpaper": "mlp_clinic_flatten", "Csearch": "mlp_clinic_flatten"}
GPU_ARMS = {"P", "PG"}
CPU_ARMS = {"G", "Cpaper", "Csearch"}

TRAIN_ARGS = [
    "--task", "survival",
    "--n_classes", "4",
    "--type_of_path", "combine",
    "--num_patches", "4096",
    "--label_col", "survival_months",
    "--k", "1",
    "--k_start", "0",
    "--k_end", "1",
    "--which_splits", "5foldcv",
    "--max_epochs", "12",
    "--lr", "0.0005",
    "--seed", "0",
    "--opt", "radam",
    "--reg_type", "L2",
    "--batch_size", "1",
    "--bag_loss", "nll_surv",
    "--alpha_surv", "0.5",
    "--reg", "0.001",
    "--lr_scheduler", "cosine",
    "--warmup_epochs", "1",
    "--wandb_mode", "disabled",
    "--encoding_dim", "1024",
    "--save_best_from_epoch", "10",
]

FAIL_MARKERS = [
    "Traceback (most recent call last)",
    "CUDA error",
    "out of memory",
    "CUDA out of memory",
    "FileNotFoundError",
    "RuntimeError",
    "KeyboardInterrupt",
    "nan loss",
]

POLL_INTERVAL_S = 600
FREE_MEM_MIN_MIB = 20 * 1024
UTIL_MAX = 25
GPU_INDEX_RANGE = (0, 1, 2)  # 用户限定 0/1/2，绝不用 3
MAX_GPU_UNION = 4
GPU_RUN_TIMEOUT_S = 4 * 3600
CPU_RUN_TIMEOUT_S = 3 * 3600
N_GPU_GROUP_WORKERS = 3
N_CPU_WORKERS = 8
TIME_TOL = 1e-4
MAX_ABS_CSV_DIFF = 1e-8


def now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def slide_label_for(study: str) -> Path:
    if study in ("tcga_luad", "tcga_lusc"):
        return COVERED_LABEL_DIR / f"{study}__landmark_0_slide_covered.csv"
    return LABEL_DIR / f"{study}__landmark_0_slide.csv"


def bank_fp_for(ds: str) -> str:
    index_path = BANK_BASE / ds / "field_bank" / "prompt" / "landmark_0" / "field_index.json"
    fields = json.loads(index_path.read_text(encoding="utf-8"))["fields"]
    blob = json.dumps(list(fields), ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]


def build_specs() -> list[dict]:
    specs = []
    for ds, study in STUDIES:
        label = slide_label_for(study)
        for arm in ("P", "G", "PG", "Cpaper", "Csearch"):
            for f in range(5):
                for j in range(4):
                    specs.append(dict(
                        study=study, ds=ds, arm=arm, modality=ARM_MODALITY[arm],
                        fold=f, inner=j,
                        run_name=f"{study}__fs15__{arm}_f{f}_i{j}",
                        label=str(label), label_sha256=sha256_file(label),
                        split_dir=str(INNER_OUT / ds / f"fold{f}" / "run_splits" / f"{arm}_i{j}"),
                    ))
    return specs


def build_command(spec: dict) -> list[str]:
    clinic_dir = str(BANK_BASE / spec["ds"] / "field_bank" / "prompt" / "landmark_0" / "embeddings" / "pt")
    cmd = [ANALYZER_PYTHON, "-u", "evaluate.py",
           "--clinic_dir", clinic_dir,
           "--modality", spec["modality"],
           "--exp_group", EXP_GROUP,
           "--run_name", spec["run_name"],
           "--study", spec["study"],
           "--results_dir", str(ROOT / "results"),
           "--label_file", spec["label"],
           "--clinical_file", str(CLINICAL_DIR / f"{spec['study']}_clinical.csv"),
           "--split_dir", spec["split_dir"],
           ]
    if spec["arm"] == "Cpaper":
        cmd += ["--field_template", str(PAPER_TEMPLATE), "--bank_fp", bank_fp_for(spec["ds"])]
    elif spec["arm"] == "Csearch":
        template = INNER_OUT / spec["ds"] / f"fold{spec['fold']}" / "fields_csearch.json"
        cmd += ["--field_template", str(template), "--bank_fp", bank_fp_for(spec["ds"])]
    cmd += TRAIN_ARGS
    return cmd


def make_plan() -> dict:
    specs = build_specs()
    plan = {
        "experiment": "field_signal_15 4a-2 交叉拟合内层训练 (Exp03-MM-ext07)",
        "generated": now_iso(),
        "exp_group": EXP_GROUP,
        "n_runs": len(specs),
        "gpu_arms": sorted(GPU_ARMS), "cpu_arms": sorted(CPU_ARMS),
        "gpu_range": list(GPU_INDEX_RANGE), "max_gpu_union": MAX_GPU_UNION,
        "label_rule": ("brca/kirc/lihc: results/labels/{study}__landmark_0_slide.csv；"
                       "luad/lusc: ext06 phase1/_work/labels/{study}__landmark_0_slide_covered.csv"),
        "runs": [{k: spec[k] for k in ("study", "ds", "arm", "modality", "fold", "inner", "run_name",
                                       "label", "label_sha256", "split_dir")}
                 | {"command": build_command(spec)} for spec in specs],
    }
    PLAN_PATH.parent.mkdir(parents=True, exist_ok=True)
    PLAN_PATH.write_text(json.dumps(plan, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return plan


def load_plan() -> dict:
    if not PLAN_PATH.is_file():
        return make_plan()
    plan = json.loads(PLAN_PATH.read_text(encoding="utf-8"))
    if len(plan.get("runs", [])) != 500:
        return make_plan()
    return plan


def results_dir_of(spec: dict) -> Path:
    return ROOT / "results" / EXP_GROUP / spec["run_name"] / spec["modality"]


def parse_filter_log(text: str) -> dict:
    info = {}
    for pat, key in ((r"total_cases_before:\s*(\d+)", "wsi_total_cases_before"),
                     (r"kept_cases:\s*(\d+)", "wsi_kept_cases"),
                     (r"removed_cases:\s*(\d+)", "wsi_removed_cases"),
                     (r"total_rows_before:\s*(\d+)", "gt_le_0_rows_before"),
                     (r"kept_rows:\s*(\d+)", "gt_le_0_kept_rows"),
                     (r"removed_rows:\s*(\d+)", "gt_le_0_removed_rows")):
        m = re.search(pat, text)
        if m:
            info[key] = int(m.group(1))
    return info


def load_label_by_case(study: str) -> dict:
    df = pd.read_csv(slide_label_for(study))
    df = df.drop_duplicates("case_id")
    return {str(r.case_id): (float(r.survival_months), int(r.censorship) == 0)
            for r in df.itertuples()}


def verify_run(spec: dict, rc: int, log_text: str, card: str) -> dict:
    import pickle
    d = results_dir_of(spec)
    problems = []
    if rc != 0:
        problems.append(f"returncode={rc}")
    if not d.is_dir():
        problems.append(f"results_dir 不存在: {d}")
    for marker in FAIL_MARKERS:
        if marker in log_text:
            problems.append(f"日志出现失败标记: {marker}")
            break
    info = {"results_dir": str(d), "cuda": card}
    # 期望验证患者 = 内层折 j 全部患者（内层划分由 prep 落盘；train/val 均由外层训练集组成）
    inner_meta = json.loads((INNER_OUT / spec["ds"] / f"fold{spec['fold']}" / "split_meta.json")
                            .read_text(encoding="utf-8"))
    val_col = pd.read_csv(spec["split_dir"] + "/splits_0.csv")["val"].dropna().astype(str).tolist()
    expected_val = set(val_col)
    info["expected_val_n"] = len(expected_val)
    label_by_case = load_label_by_case(spec["study"])
    if d.is_dir():
        pkl = d / "split_0_results_val.pkl"
        csvf = d / "val_result_fold0.csv"
        ckpt = d / "s_0_checkpoint.pt"
        flog = d / "filter.log"
        if not pkl.is_file():
            problems.append("split_0_results_val.pkl 缺失")
        else:
            with open(pkl, "rb") as f:
                recs = pickle.load(f)
            pids = {str(p) for p in recs}
            info["n_pkl"] = len(pids)
            missing = sorted(expected_val - pids)
            extra = sorted(pids - expected_val)
            info["pkl_missing"] = missing
            info["pkl_extra"] = extra
            if missing:
                problems.append(f"val pkl 缺 {len(missing)} 患者: {missing[:5]}...")
            if extra:
                problems.append(f"val pkl 多 {len(extra)} 患者: {extra[:5]}...")
            t_ok = c_ok = True
            max_td = 0.0
            risks_finite = True
            for p in pids & expected_val:
                t_lab, ev_lab = label_by_case.get(p, (None, None))
                if t_lab is None:
                    t_ok = False
                    problems.append(f"患者 {p} 不在 label 中")
                    break
                td = abs(float(recs[p]["time"]) - t_lab)
                max_td = max(max_td, td)
                if td > TIME_TOL:
                    t_ok = False
                if (float(recs[p]["censorship"]) == 0.0) != ev_lab:
                    c_ok = False
                if not np.isfinite(float(recs[p]["risk"])):
                    risks_finite = False
            info["max_time_diff"] = max_td
            info["time_ok"] = t_ok
            info["cens_ok"] = c_ok
            info["risks_finite"] = risks_finite
            if not t_ok:
                problems.append("时间与 label 不一致")
            if not c_ok:
                problems.append("删失与 label 不一致")
            if not risks_finite:
                problems.append("风险含非有限值")
        if not csvf.is_file():
            problems.append("val_result_fold0.csv 缺失")
        else:
            try:
                csv_c = float(pd.read_csv(csvf, index_col=0)["val_cindex"].iloc[0])
                from sksurv.metrics import concordance_index_censored
                ids = sorted(pids & expected_val)
                if ids:
                    events = np.asarray([label_by_case[p][1] for p in ids], dtype=bool)
                    times = np.asarray([label_by_case[p][0] for p in ids], dtype=float)
                    risks = np.asarray([float(recs[p]["risk"]) for p in ids], dtype=float)
                    c = float(concordance_index_censored(events, times, risks, tied_tol=1e-8)[0])
                    diff = abs(c - csv_c)
                    info["recomputed_c"] = c
                    info["csv_c"] = csv_c
                    info["abs_c_diff"] = diff
                    if diff > MAX_ABS_CSV_DIFF:
                        problems.append(f"重算 C 与 csv 差 {diff:.3g} > 1e-8")
            except Exception as exc:  # noqa: BLE001
                problems.append(f"csv C 核验失败: {exc}")
        if not ckpt.is_file():
            problems.append("s_0_checkpoint.pt 缺失")
        else:
            info["checkpoint_sha256"] = sha256_file(ckpt)
        if not flog.is_file():
            problems.append("filter.log 缺失")
        else:
            info["filter"] = parse_filter_log(flog.read_text(encoding="utf-8", errors="replace"))
    ok = not problems
    info["ok"] = ok
    info["problems"] = problems
    return info


# --------------------------------------------------------------------------- GPU 纪律
def nvidia_gpu_states() -> dict[int, dict]:
    out = subprocess.run(
        ["nvidia-smi", "--query-gpu=index,utilization.gpu,memory.used,memory.total", "--format=csv,noheader"],
        capture_output=True, text=True, timeout=60).stdout
    states = {}
    for line in out.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) != 4:
            continue
        idx = int(parts[0])
        if idx in GPU_INDEX_RANGE:
            util = int(parts[1].replace("%", ""))
            used = int(parts[2].replace("MiB", ""))
            total = int(parts[3].replace("MiB", ""))
            states[idx] = dict(util=util, used=used, total=total)
    return states


def uuid_index_map() -> dict[str, int]:
    out = subprocess.run(
        ["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader"],
        capture_output=True, text=True, timeout=60).stdout
    mapping = {}
    for line in out.strip().splitlines():
        idx_s, uuid = [p.strip() for p in line.split(",")]
        mapping[uuid] = int(idx_s)
    return mapping


def user_gpu_cards() -> set[int]:
    """fangyuxuan 的 GPU 进程所在卡（含本实验自己启动的训练进程）。"""
    uuid_map = uuid_index_map()
    out = subprocess.run(
        ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader"],
        capture_output=True, text=True, timeout=60).stdout
    cards = set()
    for line in out.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) != 2:
            continue
        uuid, pid_s = parts
        try:
            user = subprocess.run(["ps", "-o", "user=", "-p", pid_s],
                                  capture_output=True, text=True, timeout=30).stdout.strip()
        except Exception:
            user = ""
        if user == "fangyuxuan" and uuid in uuid_map:
            cards.add(uuid_map[uuid])
    return cards


def fs15_busy_cards() -> set[int]:
    """本实验（4a2_crossfit）自己的 evaluate.py 正在占用的卡（避免多个组堆到同一张卡）。"""
    uuid_map = uuid_index_map()
    out = subprocess.run(
        ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader"],
        capture_output=True, text=True, timeout=60).stdout
    busy = set()
    for line in out.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) != 2:
            continue
        uuid, pid_s = parts
        try:
            with open(f"/proc/{pid_s}/cmdline", "rb") as fh:
                cmd = fh.read().decode("utf-8", errors="replace")
        except OSError:
            continue
        if "4a2_crossfit" in cmd and uuid in uuid_map:
            busy.add(uuid_map[uuid])
    return busy


def pick_gpu(bound_card: int | None, tag: str) -> int:
    """每启动一个 P/PG 内层训练前轮询；无满足条件卡则 sleep 10 分钟再查（可跨多小时等待）。
    候选卡排除本实验其他组正在使用的卡（避免多组堆同一卡）；绑卡被其他组占用则换卡。"""
    GPU_POLL_LOG.parent.mkdir(parents=True, exist_ok=True)
    while True:
        states = nvidia_gpu_states()
        user_cards = user_gpu_cards()
        my_busy = fs15_busy_cards()
        candidates = [i for i in GPU_INDEX_RANGE
                      if i in states
                      and states[i]["util"] < UTIL_MAX
                      and (states[i]["total"] - states[i]["used"]) >= FREE_MEM_MIN_MIB]
        eligible = [c for c in candidates
                    if len(user_cards | {c}) <= MAX_GPU_UNION and c not in my_busy]
        line = (f"{now_iso()} poll [{tag}]: " +
                " ".join(f"g{i}:u{states.get(i, {}).get('util', '?')}% "
                         f"f{(states.get(i, {}).get('total', 0) - states.get(i, {}).get('used', 0)) // 1024}G"
                         for i in GPU_INDEX_RANGE) +
                f" | user_cards={sorted(user_cards)} | fs15_busy={sorted(my_busy)}"
                f" | candidates={candidates} | eligible={eligible}")
        with open(GPU_POLL_LOG, "a", encoding="utf-8") as fh:
            fh.write(line + "\n")
        if bound_card is not None and bound_card in my_busy:
            # 绑卡被其他组占用：换卡（记录）
            with open(GPU_POLL_LOG, "a", encoding="utf-8") as fh:
                fh.write(f"{now_iso()} card_switch group={tag} from={bound_card} "
                         f"to=re-pick（原卡被其他组占用）\n")
            bound_card = None
        if bound_card is not None and bound_card in eligible:
            return bound_card
        if eligible:
            chosen = min(eligible, key=lambda c: states[c]["util"])
            return chosen
        time.sleep(POLL_INTERVAL_S)


# --------------------------------------------------------------------------- 单 run 执行
def claim_run(spec: dict, device: str) -> None:
    """执行前写 running 占位记录（防并发驱动双跑同一 run；pending_runs 跳过 4h 内的 running）。"""
    RECORD_DIR.mkdir(parents=True, exist_ok=True)
    entry = {
        "run_name": spec["run_name"], "study": spec["study"], "ds": spec["ds"],
        "arm": spec["arm"], "modality": spec["modality"], "outer_fold": spec["fold"],
        "inner_fold": spec["inner"], "device": device, "started": now_iso(),
        "status": "running", "pid": os.getpid(),
    }
    write_record(spec, entry)


def execute_run(spec: dict, card: str | None) -> tuple[int, float, str]:
    cmd = build_command(spec)
    env = dict(os.environ)
    if card is None:
        env["CUDA_VISIBLE_DEVICES"] = ""
        env["OMP_NUM_THREADS"] = "2"
        env["MKL_NUM_THREADS"] = "2"
    else:
        env["CUDA_VISIBLE_DEVICES"] = str(card)
        env["OMP_NUM_THREADS"] = "2"
        env["MKL_NUM_THREADS"] = "2"
    log_path = LOG_DIR / f"{spec['run_name']}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    timeout = GPU_RUN_TIMEOUT_S if card is not None else CPU_RUN_TIMEOUT_S
    t0 = time.time()
    with open(log_path, "w", encoding="utf-8") as fh:
        fh.write(f"[cmd] {' '.join(cmd)}\n[env] CUDA_VISIBLE_DEVICES={card}\n[started] {now_iso()}\n")
        fh.flush()
        try:
            proc = subprocess.run(cmd, cwd=ANALYZER_DIR, env=env,
                                  stdout=fh, stderr=subprocess.STDOUT, timeout=timeout)
            rc = proc.returncode
        except subprocess.TimeoutExpired:
            fh.write(f"\n[worker] TIMEOUT after {timeout}s\n")
            rc = -9
    dt = time.time() - t0
    with open(log_path, "a", encoding="utf-8") as fh:
        fh.write(f"[finished] {now_iso()} rc={rc} elapsed={dt:.0f}s\n")
    return rc, dt, log_path.read_text(encoding="utf-8", errors="replace")


def write_record(spec: dict, entry: dict) -> None:
    RECORD_DIR.mkdir(parents=True, exist_ok=True)
    tmp = RECORD_DIR / f"{spec['run_name']}.json.tmp"
    tmp.write_text(json.dumps(entry, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(RECORD_DIR / f"{spec['run_name']}.json")


def record_path_of(run_name: str) -> Path:
    return RECORD_DIR / f"{run_name}.json"


def run_cpu_one(spec: dict) -> int:
    tag = spec["run_name"]
    print(f"[cpu] start {tag}", flush=True)
    claim_run(spec, "CPU")
    rc, dt, log_text = execute_run(spec, None)
    ver = verify_run(spec, rc, log_text, "CPU")
    entry = {
        "run_name": spec["run_name"], "study": spec["study"], "ds": spec["ds"],
        "arm": spec["arm"], "modality": spec["modality"], "outer_fold": spec["fold"],
        "inner_fold": spec["inner"], "device": "CPU",
        "command": build_command(spec), "started": now_iso(),
        "elapsed_s": round(dt, 1), "status": "ok" if ver["ok"] else "fail",
        "verification": ver,
        "label_file": spec["label"], "label_sha256": spec["label_sha256"],
        "log": str(LOG_DIR / f"{spec['run_name']}.log"),
    }
    write_record(spec, entry)
    print(f"[cpu] done {tag} status={entry['status']} elapsed={dt:.0f}s "
          f"problems={ver['problems'] if not ver['ok'] else 'none'}", flush=True)
    return 0 if ver["ok"] else 1


def run_gpu_group(study: str, arm: str, fold: int) -> int:
    """一个 GPU 组 worker：同一 (癌种×模态×外层折) 的 4 个内层折顺序训练，尽量同卡。"""
    plan = load_plan()
    group_specs = [s for s in plan["runs"] if s["study"] == study and s["arm"] == arm
                   and s["fold"] == fold]
    group_specs.sort(key=lambda s: s["inner"])
    tag = f"{study}/{arm}/f{fold}"
    print(f"[gpu-group] start {tag} ({len(group_specs)} runs)", flush=True)
    bound_card: int | None = None
    all_ok = True
    for spec in group_specs:
        card = pick_gpu(bound_card, spec["run_name"])
        if bound_card is not None and card != bound_card:
            print(f"[gpu-group] {tag} 绑卡从 {bound_card} 换到 {card}（原卡不满足条件）", flush=True)
            with open(GPU_POLL_LOG, "a", encoding="utf-8") as fh:
                fh.write(f"{now_iso()} card_switch group={tag} from={bound_card} to={card}\n")
        bound_card = card
        print(f"[gpu] {spec['run_name']} on card {card}", flush=True)
        claim_run(spec, f"GPU{card}")
        rc, dt, log_text = execute_run(spec, card)
        ver = verify_run(spec, rc, log_text, str(card))
        entry = {
            "run_name": spec["run_name"], "study": spec["study"], "ds": spec["ds"],
            "arm": spec["arm"], "modality": spec["modality"], "outer_fold": spec["fold"],
            "inner_fold": spec["inner"], "device": f"GPU{card}",
            "command": build_command(spec), "started": now_iso(),
            "elapsed_s": round(dt, 1), "status": "ok" if ver["ok"] else "fail",
            "verification": ver,
            "label_file": spec["label"], "label_sha256": spec["label_sha256"],
            "log": str(LOG_DIR / f"{spec['run_name']}.log"),
        }
        write_record(spec, entry)
        if ver["ok"]:
            print(f"[gpu] done {spec['run_name']} card={card} elapsed={dt:.0f}s", flush=True)
        else:
            all_ok = False
            print(f"[gpu] FAIL {spec['run_name']} card={card} elapsed={dt:.0f}s "
                  f"problems={ver['problems']}", flush=True)
    print(f"[gpu-group] done {tag} all_ok={all_ok}", flush=True)
    return 0 if all_ok else 1


def merge_records() -> int:
    """合并 run_records/*.json → train_manifest.json。"""
    plan = load_plan()
    entries = []
    for spec in plan["runs"]:
        rp = record_path_of(spec["run_name"])
        if rp.is_file():
            entries.append(json.loads(rp.read_text(encoding="utf-8")))
        else:
            entries.append({"run_name": spec["run_name"], "study": spec["study"],
                            "arm": spec["arm"], "outer_fold": spec["fold"],
                            "inner_fold": spec["inner"], "status": "missing",
                            "verification": {"ok": False, "problems": ["无 run_record（未完成）"]}})
    entries.sort(key=lambda e: e["run_name"])
    n_ok = sum(1 for e in entries if e.get("status") == "ok")
    manifest = {
        "experiment": "field_signal_15 4a-2 交叉拟合内层训练 (Exp03-MM-ext07)",
        "generated": now_iso(),
        "n_runs": len(entries),
        "n_ok": n_ok,
        "n_fail": sum(1 for e in entries if e.get("status") == "fail"),
        "n_missing": sum(1 for e in entries if e.get("status") == "missing"),
        "gpu_discipline": {
            "range": list(GPU_INDEX_RANGE),
            "rule": ("每启动一个 P/PG 内层训练前 nvidia-smi 轮询：卡 ∈ {0,1,2}、util<25%、"
                     "空闲 ≥20G、fangyuxuan 进程卡 ∪ {所选卡} ≤ 4；无满足条件卡 sleep 600s 再查；"
                     "同一（癌种×模态×外层折）内层训练尽量同卡；换卡记录在 gpu_poll.log。"),
            "cpu": "G/C_论文/C_搜索 走 CPU（CUDA_VISIBLE_DEVICES=\"\"、OMP/MKL 2 线程）",
        },
        "runs": entries,
    }
    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST_PATH.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
                             encoding="utf-8")
    print(f"[merge] {n_ok}/{len(entries)} ok → {MANIFEST_PATH}", flush=True)
    return 0 if n_ok == len(entries) else 1


def pending_runs() -> tuple[list[dict], list[dict]]:
    """按记录文件/产物判定待跑：GPU 组（P/PG）与 CPU run（G/Cpaper/Csearch）。
    ok + 产物在 → 跳过；running 且 <4h → 跳过（并发 worker 在跑）；running 超时视为陈旧重跑。"""
    plan = load_plan()
    gpu_pending = []
    cpu_pending = []
    for spec in plan["runs"]:
        rp = record_path_of(spec["run_name"])
        if rp.is_file():
            rec = json.loads(rp.read_text(encoding="utf-8"))
            if rec.get("status") == "ok":
                # 快速复核产物仍在
                if (results_dir_of(spec) / "split_0_results_val.pkl").is_file():
                    continue
            elif rec.get("status") == "running":
                try:
                    t0 = calendar.timegm(time.strptime(rec.get("started", ""), "%Y-%m-%dT%H:%M:%SZ"))
                    if time.time() - t0 < GPU_RUN_TIMEOUT_S:
                        continue  # 并发 worker 在跑
                except (ValueError, TypeError):
                    pass
        if spec["arm"] in GPU_ARMS:
            gpu_pending.append(spec)
        else:
            cpu_pending.append(spec)
    # GPU 按组组织（组内 inner 0..3 顺序）；组顺序按估计成本降序（PG 先于 P；BRCA 最贵）
    order_arm = {"PG": 0, "P": 1}
    cost = {"TCGA-BRCA": 0, "TCGA-KIRC": 1, "TCGA_LIHC": 2, "TCGA-LUAD": 3, "TCGA-LUSC": 4}
    gpu_pending.sort(key=lambda s: (cost[s["ds"]], order_arm[s["arm"]], s["fold"], s["inner"]))
    cpu_pending.sort(key=lambda s: (cost[s["ds"]], s["arm"], s["fold"], s["inner"]))
    return gpu_pending, cpu_pending


def driver() -> int:
    """主驱动：至多 3 个 GPU 组 worker + 8 个 CPU worker，循环调度到全部完成。"""
    # 驱动锁：防止两个驱动同时调度（双跑会重复执行同一 run）
    lock_path = OUT / "driver.pid"
    OUT.mkdir(parents=True, exist_ok=True)
    if lock_path.is_file():
        try:
            old_pid = int(lock_path.read_text(encoding="utf-8").strip())
            os.kill(old_pid, 0)
            raise SystemExit(f"[driver] 另一驱动进程 {old_pid} 仍在运行（{lock_path}），拒绝双跑。"
                             f"确认其已死可删锁文件重试。")
        except ProcessLookupError:
            pass  # 陈旧锁，覆盖
        except ValueError:
            pass
    lock_path.write_text(str(os.getpid()), encoding="utf-8")
    try:
        rc = _driver_loop()
    finally:
        if lock_path.is_file() and lock_path.read_text(encoding="utf-8").strip() == str(os.getpid()):
            lock_path.unlink()
    return rc


def _driver_loop() -> int:
    gpu_pending, cpu_pending = pending_runs()
    # 组顺序 = 在成本降序 pending 列表中的首次出现顺序（PG 先于 P、BRCA 最贵在前）
    gpu_groups = []
    for s in gpu_pending:
        g = (s["study"], s["arm"], s["fold"])
        if g not in gpu_groups:
            gpu_groups.append(g)
    print(f"[driver] 待跑 GPU runs={len(gpu_pending)}（组={len(gpu_groups)}） "
          f"CPU runs={len(cpu_pending)}", flush=True)

    procs = {}  # key -> (proc, kind, info, log_fh, t0)
    cpu_done = 0
    gpu_group_done = 0
    self_py = str(Path(__file__).resolve())

    def reap():
        nonlocal cpu_done, gpu_group_done
        finished = [k for k, (p, *_rest) in procs.items() if p.poll() is not None]
        for k in finished:
            p, kind, info, fh, t0 = procs.pop(k)
            fh.close()
            rc = p.returncode
            if kind == "gpu":
                gpu_group_done += 1
                print(f"[driver] GPU 组完成 {info} rc={rc}（用时 {time.time()-t0:.0f}s，"
                      f"完成 {gpu_group_done}/{len(gpu_groups)}）", flush=True)
            else:
                cpu_done += 1
                print(f"[driver] CPU run 完成 {info} rc={rc}（累计 {cpu_done}）", flush=True)

    # 打开驱动日志
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    driver_log = open(LOG_DIR / "driver.log", "a", encoding="utf-8")  # noqa: SIM115
    driver_log.write(f"\n===== {now_iso()} driver 启动：GPU runs={len(gpu_pending)} "
                     f"CPU runs={len(cpu_pending)} =====\n")
    driver_log.flush()

    cpu_iter = iter(cpu_pending)
    gpu_iter = iter(gpu_groups)
    try:
        while True:
            reap()
            # 启动 GPU 组 worker（先占位组列表；组内 4 runs 由 worker 顺序执行）
            while len([1 for _k, v in procs.items() if v[1] == "gpu"]) < N_GPU_GROUP_WORKERS:
                try:
                    g = next(gpu_iter)
                except StopIteration:
                    break
                log_path = LOG_DIR / f"group_{g[0]}_{g[1]}_f{g[2]}.log"
                fh = open(log_path, "a", encoding="utf-8")  # noqa: SIM115
                fh.write(f"\n===== {now_iso()} GPU 组 worker 启动 =====\n")
                proc = subprocess.Popen(
                    [ANALYZER_PYTHON, "-u", self_py, "--gpu-group",
                     f"{g[0]}:{g[1]}:{g[2]}"],
                    stdout=fh, stderr=subprocess.STDOUT, cwd=str(ROOT))
                procs[proc.pid] = (proc, "gpu", f"{g[0]}/{g[1]}/f{g[2]}", fh, time.time())
                driver_log.write(f"{now_iso()} 启动 GPU 组 {g}（并发 GPU 组 "
                                 f"{len([1 for _k, v in procs.items() if v[1]=='gpu'])}）\n")
                driver_log.flush()
            # 启动 CPU worker
            while len([1 for _k, v in procs.items() if v[1] == "cpu"]) < N_CPU_WORKERS:
                try:
                    s = next(cpu_iter)
                except StopIteration:
                    break
                log_path = LOG_DIR / f"cpu_{s['run_name']}.log"
                fh = open(log_path, "a", encoding="utf-8")  # noqa: SIM115
                fh.write(f"\n===== {now_iso()} CPU run worker 启动 =====\n")
                proc = subprocess.Popen(
                    [ANALYZER_PYTHON, "-u", self_py, "--cpu-run", s["run_name"]],
                    stdout=fh, stderr=subprocess.STDOUT, cwd=str(ROOT))
                procs[proc.pid] = (proc, "cpu", s["run_name"], fh, time.time())
            if not procs:
                break
            time.sleep(10)
    except KeyboardInterrupt:
        driver_log.write(f"{now_iso()} 中断：workers 继续完成当前任务，可重跑续跑\n")
        driver_log.flush()
        raise
    driver_log.write(f"{now_iso()} driver 结束：GPU 组 {gpu_group_done}/{len(gpu_groups)}，"
                     f"CPU {cpu_done}/{len(cpu_pending)}\n")
    driver_log.close()
    return merge_records()


def main() -> int:
    ap = argparse.ArgumentParser(description="Exp03-MM-ext07 4a-2 交叉拟合内层训练驱动")
    ap.add_argument("--plan", action="store_true", help="只生成 plan.json，不训练")
    ap.add_argument("--list", action="store_true", help="只列出计划 run 与命令")
    ap.add_argument("--gpu-group", default=None, help="单个 GPU 组 worker：study:arm:fold")
    ap.add_argument("--cpu-run", default=None, help="单个 CPU run worker：run_name")
    ap.add_argument("--merge", action="store_true", help="合并 run_records → train_manifest.json")
    ap.add_argument("--only", default=None, help="--list/--plan 时只保留逗号分隔 run_name 前缀子集")
    args = ap.parse_args()

    if args.plan:
        make_plan()
        print(f"[plan] 500 runs → {PLAN_PATH}", flush=True)
        return 0
    if args.merge:
        return merge_records()
    if args.gpu_group:
        study, arm, fold = args.gpu_group.split(":")
        return run_gpu_group(study, arm, int(fold))
    if args.cpu_run:
        plan = load_plan()
        spec = next((s for s in plan["runs"] if s["run_name"] == args.cpu_run), None)
        if spec is None:
            raise SystemExit(f"run_name 不在 plan 中: {args.cpu_run}")
        return run_cpu_one(spec)
    if args.list:
        plan = load_plan()
        for r in plan["runs"]:
            if args.only and not any(r["run_name"].startswith(x) for x in args.only.split(",")):
                continue
            print(json.dumps({"run_name": r["run_name"], "arm": r["arm"], "fold": r["fold"],
                              "inner": r["inner"], "device": "GPU" if r["arm"] in GPU_ARMS else "CPU",
                              "command": r["command"]}, ensure_ascii=False))
        return 0

    # ---- 启动前自检（不等 GPU，先失败）
    sys.path.insert(0, str(ANALYZER_DIR))
    from dataset_deployment.registry import ensure_modalities_allowed
    plan = load_plan()
    seen = set()
    for r in plan["runs"]:
        key = (r["study"], r["modality"])
        if key not in seen:
            ensure_modalities_allowed(r["study"], [r["modality"]])
            seen.add(key)
    # label 存在性
    for r in plan["runs"]:
        if not Path(r["label"]).is_file():
            raise SystemExit(f"label 缺失: {r['label']}")
        if not Path(r["split_dir"] + "/splits_0.csv").is_file():
            raise SystemExit(f"run split 缺失: {r['split_dir']}/splits_0.csv（先跑 4a2_inner_prep）")
    print(f"[preflight] registry OK：{len(seen)} (study, modality) 组合，"
          f"500 label/split 全在", flush=True)
    return driver()


if __name__ == "__main__":
    sys.exit(main())
