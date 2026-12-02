#!/usr/bin/env python3
"""字段实验 14 训练（Exp03-MM-ext06 阶段 1 模态训练部分，GPU）。

规格：experiments/Exp03_编码模型与模态背景对照/Exp03-MM-ext06_多模态在临床基线之上的增量.md
  - 任务 B：BRCA/LUAD/LUSC × P/G/PG 新训 9 臂（exp_group .../phase1/runs_modality）
  - 任务 C：survpgc_f 发表架构对照 7 臂（exp_group .../phase1/runs_control，描述性）：
      paper 侧 LUAD/LUSC（--field_template templates/manual_schemes/SURVPGC/fields.json，2 臂）
      search 侧 5 癌种（全局 greedy recommended_subset 生成 fields.json 后 --field_template 传入，
      5 臂，in-sample 标注——偏差方向=高估 C(C_搜索)/低估 ΔC_mm(搜索)）
  - KIRC/LIHC 的 P/G/PG 已有（ext01/ext02）；BRCA/KIRC/LIHC 的 survpgc_f+论文方案已有（M_time），
    本脚本不重训，只新训上述 16 臂。

训练口径与 ext01/ext02 完全一致（固定评估口径）：
  evaluate.py 入口、seed=0、max_epochs=12、batch_size=1、radam、lr=5e-4、L2=1e-3、nll_surv、
  n_classes=4、alpha_surv=0.5、cosine、warmup 1、save_best_from_epoch=10（默认）、num_patches=4096、
  wandb disabled、SurvPGC env python、子进程 cwd=Clinic_Analyzer、split=Clinic_Analyzer/data/splits/5foldcv/{study}、
  clinic_dir=官方 bank outputs/{DS}/field_bank/prompt/landmark_0/embeddings/pt。

Label（阶段 1 硬约束：同癌种全部臂同一患者集与同一 5 折）：
  BRCA/KIRC/LIHC 用 results/labels/{study}__landmark_0_slide.csv（多模态 WSI filter 专用 slide 级 label）。
  LUAD/LUSC：case 级 label（results/labels/{study}__landmark_0.csv）的 slide_id 与 P/uni_v1/*.pt
  命名不匹配（WSI filter kept=0），按仓库既有机制（scripts/build_slide_metadata.py +
  landmark_labels.build_landmark_label_file）派生 slide 级 label，再按 ext06 患者集定义
  "多模态管道实际覆盖集（P/G/label 交集，差集报告不补）" 剔除无 G 特征病例
  （LUAD: TCGA-44-2664/TCGA-44-6144/TCGA-44-A47F/TCGA-MP-A4T2；LUSC: TCGA-34-2604/TCGA-34-2605），
  得 phase1/_work/labels/{study}__landmark_0_slide_covered.csv 作为该癌种全部臂的 label。
  时间/删失语义核对：slide 级 label 每病例 survival_months/censorship 与 case 级官方 label 逐一相等（0 差异）。

GPU 纪律（执行前轮询，宁可等不可超）：
  0-3 中选 util<25% 且空闲内存>=20G 的卡；fangyuxuan 的 GPU 进程卡 ∪ 所选卡 ≤ 4（比字面
  "用户进程卡数+你要用的卡≤4" 更保守，绝不触发 gpu-watch 超限）；绝不 kill/抢占；
  无满足条件的卡则 sleep 600s 再查（可跨多小时等待）；同一癌种全部臂绑定同一张卡
  （记录实际 CUDA_VISIBLE_DEVICES；若中途卡不满足条件导致换卡，已跑臂保持原卡、未跑臂用新卡并记录）。

交付：
  results/field_signal/Exp03_context_dependence/multimodal/ext06_base_increment/phase1/
    runs_modality/{run_name}/{modality}/  ← 任务 B 臂产物（5 折 pkl+csv+checkpoint+filter.log）
    runs_control/{run_name}/{modality}/   ← 任务 C 臂产物
    logs/{run_name}.log                   ← 每臂训练日志（含命令与 CUDA 卡）
    logs/driver.log                       ← 驱动日志（轮询决策、等待、臂生命周期）
    logs/gpu_poll.log                     ← 每次 GPU 轮询结果
    train_manifest.json                   ← 每臂：命令、CUDA 卡、耗时、覆盖患者、checkpoint SHA256、失败原因
    _work/templates/{DS}__greedy_subset.fields.json ← 搜索侧字段模板（由 aggregate.json 生成）

用法（cwd=CONCH-main/projects）：
  /data/fangyuxuan/miniconda3/envs/SurvPGC/bin/python scripts/field_signal_14_train.py --list
  nohup /data/fangyuxuan/miniconda3/envs/SurvPGC/bin/python -u scripts/field_signal_14_train.py \
        > results/field_signal/Exp03_context_dependence/multimodal/ext06_base_increment/phase1/logs/driver_stdout.log 2>&1 &
  （--skip-existing 幂等；--only 可只跑逗号分隔 run_name 子集）
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ANALYZER_DIR = ROOT / "Clinic_Analyzer"
ANALYZER_PYTHON = "/data/fangyuxuan/miniconda3/envs/SurvPGC/bin/python"
LABEL_DIR = ROOT / "results" / "labels"
SPLIT_DIR_BASE = ANALYZER_DIR / "data" / "splits" / "5foldcv"
CLINICAL_DIR = ANALYZER_DIR / "data" / "datasets_csv" / "clinical_data"
BANK_BASE = ROOT / "outputs"
PHASE1 = ROOT / "results" / "field_signal" / "Exp03_context_dependence" / "multimodal" / "ext06_base_increment" / "phase1"
WORK = PHASE1 / "_work"
TEMPLATE_DIR = WORK / "templates"
COVERED_LABEL_DIR = WORK / "labels"
LOG_DIR = PHASE1 / "logs"
MANIFEST_PATH = PHASE1 / "train_manifest.json"
GPU_POLL_LOG = LOG_DIR / "gpu_poll.log"

EXP_GROUP_MODALITY = "field_signal/Exp03_context_dependence/multimodal/ext06_base_increment/phase1/runs_modality"
EXP_GROUP_CONTROL = "field_signal/Exp03_context_dependence/multimodal/ext06_base_increment/phase1/runs_control"

PAPER_TEMPLATE = ROOT / "templates" / "manual_schemes" / "SURVPGC" / "fields.json"
GREEDY_AGGREGATE = ROOT / "results" / "greedy_lm0" / "search"

# 与 ext01/ext02 完全一致的训练超参（固定评估口径）
TRAIN_ARGS = [
    "--task", "survival",
    "--n_classes", "4",
    "--type_of_path", "combine",
    "--num_patches", "4096",
    "--label_col", "survival_months",
    "--k", "5",
    "--k_start", "-1",
    "--k_end", "-1",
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
]

STUDY_OF = {
    "tcga_brca": "TCGA-BRCA",
    "tcga_kirc": "TCGA-KIRC",
    "tcga_lihc": "TCGA_LIHC",
    "tcga_luad": "TCGA-LUAD",
    "tcga_lusc": "TCGA-LUSC",
}

# 差集（有 P+label 但无 G 特征）——ext06 患者集定义：多模态管道实际覆盖集（P/G/label 交集），
# 差集报告不补（不反填、不重建结局）。
GENE_MISSING = {
    "tcga_luad": ["TCGA-44-2664", "TCGA-44-6144", "TCGA-44-A47F", "TCGA-MP-A4T2"],
    "tcga_lusc": ["TCGA-34-2604", "TCGA-34-2605"],
}

# 已有臂（不重训，只读核验）：KIRC/LIHC P/G/PG（ext01/ext02）；
# BRCA/KIRC/LIHC survpgc_f+论文方案（M_time）。
EXISTING_M_TIME = {
    "tcga_brca": "results/Test_5_invariance/M_time/runs/tcga_brca__work_lm0_SURVPGC_TCGA-BRCA__landmark_0/survpgc_f",
    "tcga_kirc": "results/Test_5_invariance/M_time/runs/tcga_kirc__work_lm0_SURVPGC_TCGA-KIRC__landmark_0/survpgc_f",
    "tcga_lihc": "results/Test_5_invariance/M_time/runs/tcga_lihc__work_lm0_SURVPGC_TCGA_LIHC__landmark_0/survpgc_f",
}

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
GPU_INDEX_RANGE = (0, 1, 2, 3)
MAX_GPU_UNION = 4
ARM_TIMEOUT_S = 6 * 3600


def now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def bank_fp_for(ds: str) -> str:
    index_path = BANK_BASE / ds / "field_bank" / "prompt" / "landmark_0" / "field_index.json"
    fields = json.loads(index_path.read_text(encoding="utf-8"))["fields"]
    blob = json.dumps(list(fields), ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]


def generate_search_template(ds: str) -> Path:
    """由全局 greedy aggregate.json 的 recommended_subset 生成 fields.json（in-sample 标注）。"""
    TEMPLATE_DIR.mkdir(parents=True, exist_ok=True)
    agg = json.loads((GREEDY_AGGREGATE / ds / "mlp_clinic_flatten" / "aggregate.json").read_text(encoding="utf-8"))
    subset = [str(f) for f in agg["seed_results"][0]["recommended_subset"]]
    out = TEMPLATE_DIR / f"{ds}__greedy_subset.fields.json"
    out.write_text(json.dumps({"fields": subset, "source": str(GREEDY_AGGREGATE / ds / "mlp_clinic_flatten" / "aggregate.json"),
                               "in_sample": True}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return out


def slide_label_for(study: str) -> Path:
    """该癌种全部臂共用的 slide 级 label（同一患者集与同一 5 折）。"""
    if study in GENE_MISSING:
        p = COVERED_LABEL_DIR / f"{study}__landmark_0_slide_covered.csv"
        assert p.is_file(), f"covered slide label 缺失: {p}（先跑 build_slide_metadata + 派生）"
        return p
    p = LABEL_DIR / f"{study}__landmark_0_slide.csv"
    assert p.is_file(), f"slide label 缺失: {p}"
    return p


def build_arms() -> list[dict]:
    arms = []
    # ---- 任务 B：P/G/PG（runs_modality），顺序 G→PG→P（G 快在前）
    for study in ("tcga_brca", "tcga_luad", "tcga_lusc"):
        ds = STUDY_OF[study]
        label = slide_label_for(study)
        for arm in ("G", "PG", "P"):
            modality = {"G": "survg_f", "PG": "survpg_f", "P": "survp_f"}[arm]
            arms.append(dict(
                task="B", study=study, ds=ds, arm=arm, modality=modality,
                run_name=f"{study}__fs14__{arm}", exp_group=EXP_GROUP_MODALITY,
                label=str(label), template=None,
            ))
    # ---- 任务 C：survpgc_f（runs_control）
    # paper 侧（2 臂）
    for study in ("tcga_luad", "tcga_lusc"):
        ds = STUDY_OF[study]
        arms.append(dict(
            task="C", study=study, ds=ds, arm="PGC_paper", modality="survpgc_f",
            run_name=f"{study}__fs14__PGC_paper", exp_group=EXP_GROUP_CONTROL,
            label=str(slide_label_for(study)), template=str(PAPER_TEMPLATE),
        ))
    # search 侧（5 臂，全局 recommended_subset，in-sample）
    for study in ("tcga_brca", "tcga_kirc", "tcga_lihc", "tcga_luad", "tcga_lusc"):
        ds = STUDY_OF[study]
        arms.append(dict(
            task="C", study=study, ds=ds, arm="PGC_search", modality="survpgc_f",
            run_name=f"{study}__fs14__PGC_search", exp_group=EXP_GROUP_CONTROL,
            label=str(slide_label_for(study)), template=str(generate_search_template(ds)),
        ))
    return arms


def build_command(spec: dict) -> list[str]:
    clinic_dir = str(BANK_BASE / spec["ds"] / "field_bank" / "prompt" / "landmark_0" / "embeddings" / "pt")
    cmd = [ANALYZER_PYTHON, "-u", "evaluate.py",
           "--clinic_dir", clinic_dir,
           "--modality", spec["modality"],
           "--exp_group", spec["exp_group"],
           "--run_name", spec["run_name"],
           "--study", spec["study"],
           "--results_dir", str(ROOT / "results"),
           "--label_file", spec["label"],
           "--clinical_file", str(CLINICAL_DIR / f"{spec['study']}_clinical.csv"),
           "--split_dir", str(SPLIT_DIR_BASE / spec["study"]),
           ]
    cmd += TRAIN_ARGS
    if spec["template"]:
        cmd += ["--field_template", spec["template"], "--bank_fp", bank_fp_for(spec["ds"])]
    return cmd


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
    """fangyuxuan 的 GPU 进程所在卡（含本脚本自己启动的训练进程）。"""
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


def pick_gpu(bound_card: int | None) -> int:
    """每启动一个训练臂前轮询；无满足条件卡则 sleep 10 分钟再查（可跨多小时等待）。"""
    while True:
        states = nvidia_gpu_states()
        user_cards = user_gpu_cards()
        candidates = [i for i in GPU_INDEX_RANGE
                      if i in states
                      and states[i]["util"] < UTIL_MAX
                      and (states[i]["total"] - states[i]["used"]) >= FREE_MEM_MIN_MIB]
        # 更保守口径：用户 GPU 进程卡 ∪ 本卡 ≤ 4（字面规则必然满足）
        eligible = [c for c in candidates if len(user_cards | {c}) <= MAX_GPU_UNION]
        line = (f"{now_iso()} poll: " +
                " ".join(f"g{i}:u{states.get(i, {}).get('util', '?')}% "
                         f"f{(states.get(i, {}).get('total', 0) - states.get(i, {}).get('used', 0)) // 1024}G"
                         for i in GPU_INDEX_RANGE) +
                f" | user_cards={sorted(user_cards)} | candidates={candidates} | eligible={eligible}")
        with open(GPU_POLL_LOG, "a", encoding="utf-8") as fh:
            fh.write(line + "\n")
        if bound_card is not None and bound_card in eligible:
            print(f"[gpu] 绑卡 {bound_card} 可用，使用之", flush=True)
            return bound_card
        if eligible:
            chosen = min(eligible, key=lambda c: states[c]["util"])
            print(f"[gpu] 选择卡 {chosen}（eligible={eligible}）", flush=True)
            return chosen
        print(f"[gpu] 无可用卡，{POLL_INTERVAL_S}s 后再查", flush=True)
        time.sleep(POLL_INTERVAL_S)


# --------------------------------------------------------------------------- 核验
def results_dir_of(spec: dict) -> Path:
    return ROOT / "results" / spec["exp_group"] / spec["run_name"] / spec["modality"]


def arm_complete(spec: dict) -> bool:
    d = results_dir_of(spec)
    if not d.is_dir():
        return False
    for f in range(5):
        if not (d / f"split_{f}_results_val.pkl").is_file():
            return False
        if not (d / f"val_result_fold{f}.csv").is_file():
            return False
    return True


def parse_filter_log(text: str) -> dict:
    info = {}
    m = re.search(r"total_cases_before:\s*(\d+)", text)
    if m:
        info["wsi_total_cases_before"] = int(m.group(1))
    m = re.search(r"kept_cases:\s*(\d+)", text)
    if m:
        info["wsi_kept_cases"] = int(m.group(1))
    m = re.search(r"removed_cases:\s*(\d+)", text)
    if m:
        info["wsi_removed_cases"] = int(m.group(1))
    m = re.search(r"gt<=0 exclusion[\s\S]*?total_rows_before:\s*(\d+)", text)
    if m:
        info["gt_le_0_rows_before"] = int(m.group(1))
    m = re.search(r"gt<=0 exclusion[\s\S]*?kept_rows:\s*(\d+)", text)
    if m:
        info["gt_le_0_kept_rows"] = int(m.group(1))
    m = re.search(r"gt<=0 exclusion[\s\S]*?removed_rows:\s*(\d+)", text)
    if m:
        info["gt_le_0_removed_rows"] = int(m.group(1))
    return info


def covered_patients(results_dir: Path) -> dict:
    """实际覆盖患者 = 各折 run 内 splits_{f}.csv 的 train+val 病例（slide_id 前 12 位）。"""
    per_fold = {}
    all_patients = set()
    for f in range(5):
        p = results_dir / f"splits_{f}.csv"
        if not p.is_file():
            continue
        lines = p.read_text(encoding="utf-8", errors="replace").strip().splitlines()[1:]
        pats = set()
        for line in lines:
            parts = line.split(",")
            for col in (1, 2):  # train, val
                if len(parts) > col and parts[col]:
                    pats.add(parts[col][:12])
        per_fold[str(f)] = len(pats)
        all_patients |= pats
    return {"per_fold_train_val_patients": per_fold, "union_train_val_patients": len(all_patients)}


def verify_arm(spec: dict, rc: int, dt: float, log_text: str) -> dict:
    d = results_dir_of(spec)
    problems = []
    if rc != 0:
        problems.append(f"returncode={rc}")
    if not d.is_dir():
        problems.append(f"results_dir 不存在: {d}")
    n_pkl = n_csv = 0
    if d.is_dir():
        n_pkl = len(list(d.glob("split_*_results_val.pkl")))
        n_csv = len(list(d.glob("val_result_fold*.csv")))
    if n_pkl != 5:
        problems.append(f"val pkl {n_pkl}/5")
    if n_csv != 5:
        problems.append(f"val csv {n_csv}/5")
    for marker in FAIL_MARKERS:
        if marker in log_text:
            problems.append(f"日志出现失败标记: {marker}")
            break
    filter_info = {}
    filter_log = d / "filter.log"
    if filter_log.is_file():
        filter_info = parse_filter_log(filter_log.read_text(encoding="utf-8", errors="replace"))
    else:
        problems.append("filter.log 缺失")
    checkpoints = {}
    if d.is_dir():
        for f in range(5):
            cp = d / f"s_{f}_checkpoint.pt"
            if cp.is_file():
                checkpoints[str(f)] = sha256_file(cp)
            else:
                problems.append(f"s_{f}_checkpoint.pt 缺失")
    coverage = covered_patients(d) if d.is_dir() else {}
    ok = not problems
    return {
        "ok": ok,
        "problems": problems,
        "results_dir": str(d),
        "n_val_pkl": n_pkl,
        "n_val_csv": n_csv,
        "filter": filter_info,
        "coverage": coverage,
        "checkpoint_sha256": checkpoints,
    }


def verify_existing_readonly() -> dict:
    """只读核验已有 survpgc_f+论文方案 M_time 臂（BRCA/KIRC/LIHC），不重训。"""
    out = {}
    for study, rel in EXISTING_M_TIME.items():
        d = ROOT / rel
        n_pkl = len(list(d.glob("split_*_results_val.pkl"))) if d.is_dir() else 0
        n_csv = len(list(d.glob("val_result_fold*.csv"))) if d.is_dir() else 0
        out[study] = {"results_dir": str(d), "n_val_pkl": n_pkl, "n_val_csv": n_csv,
                      "ok": n_pkl == 5 and n_csv == 5}
    return out


# --------------------------------------------------------------------------- 驱动
def load_manifest() -> dict:
    if MANIFEST_PATH.is_file():
        return json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    return {"arms": [], "card_binding": {}}


def save_manifest(manifest: dict) -> None:
    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST_PATH.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def run_arm(spec: dict, card: int) -> tuple[int, float, str]:
    cmd = build_command(spec)
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = str(card)
    log_path = LOG_DIR / f"{spec['run_name']}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with open(log_path, "w", encoding="utf-8") as fh:
        fh.write(f"[cmd] {' '.join(cmd)}\n[env] CUDA_VISIBLE_DEVICES={card}\n[started] {now_iso()}\n")
        fh.flush()
        try:
            proc = subprocess.run(cmd, cwd=ANALYZER_DIR, env=env,
                                  stdout=fh, stderr=subprocess.STDOUT, timeout=ARM_TIMEOUT_S)
            rc = proc.returncode
        except subprocess.TimeoutExpired:
            fh.write(f"\n[driver] TIMEOUT after {ARM_TIMEOUT_S}s\n")
            rc = -9
    dt = time.time() - t0
    with open(log_path, "a", encoding="utf-8") as fh:
        fh.write(f"[finished] {now_iso()} rc={rc} elapsed={dt:.0f}s\n")
    return rc, dt, log_path.read_text(encoding="utf-8", errors="replace")


def main() -> int:
    parser = argparse.ArgumentParser(description="Exp03-MM-ext06 阶段 1 模态训练（GPU）")
    parser.add_argument("--list", action="store_true", help="只列出计划臂与命令，不训练")
    parser.add_argument("--only", default=None, help="只跑逗号分隔的 run_name 子集")
    parser.add_argument("--skip-existing", action="store_true", default=True,
                        help="5 折产物齐全的臂跳过（幂等重跑，默认开）")
    parser.add_argument("--force", action="store_true", help="忽略已有产物强制重跑（--skip-existing 关闭）")
    args = parser.parse_args()

    specs = build_arms()
    if args.only:
        wanted = set(args.only.split(","))
        specs = [s for s in specs if s["run_name"] in wanted]
    if args.list:
        for s in specs:
            print(json.dumps({"run_name": s["run_name"], "modality": s["modality"], "study": s["study"],
                              "label": s["label"], "template": s["template"],
                              "command": build_command(s)}, ensure_ascii=False))
        return 0

    # ---- 启动前自检（不等 GPU，先失败）
    sys.path.insert(0, str(ANALYZER_DIR))
    from dataset_deployment.registry import ensure_modalities_allowed
    for s in specs:
        ensure_modalities_allowed(s["study"], [s["modality"]])
    print(f"[preflight] registry OK for {len(specs)} arms", flush=True)

    manifest = load_manifest()
    if "meta" not in manifest:
        manifest["meta"] = {
            "experiment": "Exp03-MM-ext06 phase1 modality training",
            "script": str(Path(__file__).relative_to(ROOT)),
            "started": now_iso(),
            "label_notes": {
                "luad_lusc": "case 级 label slide_id 与 P/uni_v1 命名不匹配 → 按 build_slide_metadata.py 机制派生 "
                             "slide 级 label（results/labels/{study}__landmark_0_slide.csv），再按 ext06 患者集定义 "
                             "（P/G/label 交集，差集报告不补）剔除无 G 特征病例 → phase1/_work/labels/..._slide_covered.csv",
                "gene_missing_excluded": GENE_MISSING,
            },
            "existing_readonly_verified": verify_existing_readonly(),
        }
    # 记录 label 指纹
    label_fps = {}
    for study in ("tcga_brca", "tcga_kirc", "tcga_lihc", "tcga_luad", "tcga_lusc"):
        p = slide_label_for(study)
        label_fps[study] = {"file": str(p), "sha256": sha256_file(p)}
        if study in GENE_MISSING:
            case_p = LABEL_DIR / f"{study}__landmark_0.csv"
            label_fps[study]["case_label_sha256"] = sha256_file(case_p)
    manifest["meta"]["labels"] = label_fps
    manifest["meta"]["updated"] = now_iso()
    save_manifest(manifest)

    card_binding = manifest.get("card_binding", {})
    pending = []
    for s in specs:
        if args.force:
            pending.append(s)
            continue
        if args.skip_existing and arm_complete(s):
            print(f"[run] 跳过已完成臂 {s['run_name']}（5 折产物齐全）", flush=True)
            continue
        pending.append(s)
    print(f"[run] 待跑 {len(pending)}/{len(specs)} 臂: {[s['run_name'] for s in pending]}", flush=True)

    ok = 0
    for i, s in enumerate(pending, 1):
        print(f"[run] === [{i}/{len(pending)}] {s['run_name']} ({s['modality']}) ===", flush=True)
        card = pick_gpu(card_binding.get(s["study"]))
        prev_card = card_binding.get(s["study"])
        if prev_card is not None and prev_card != card:
            print(f"[run] {s['study']} 绑卡从 {prev_card} 换到 {card}（原卡不满足条件）", flush=True)
            with open(GPU_POLL_LOG, "a", encoding="utf-8") as fh:
                fh.write(f"{now_iso()} card_switch study={s['study']} from={prev_card} to={card}\n")
        card_binding[s["study"]] = card
        manifest["card_binding"] = card_binding
        save_manifest(manifest)

        t0 = time.time()
        rc, dt, log_text = run_arm(s, card)
        ver = verify_arm(s, rc, dt, log_text)
        entry = {
            "run_name": s["run_name"], "task": s["task"], "study": s["study"], "ds": s["ds"],
            "arm": s["arm"], "modality": s["modality"], "exp_group": s["exp_group"],
            "command": build_command(s), "cuda": card, "started": now_iso(),
            "elapsed_s": round(dt, 1), "status": "ok" if ver["ok"] else "fail",
            "label_file": s["label"], "label_sha256": sha256_file(Path(s["label"])),
            "template": s["template"],
            "filter": ver["filter"], "coverage": ver["coverage"],
            "checkpoint_sha256": ver["checkpoint_sha256"],
            "results_dir": ver["results_dir"], "log": str(LOG_DIR / f"{s['run_name']}.log"),
            "failure": None if ver["ok"] else "; ".join(ver["problems"]),
        }
        manifest["arms"] = [a for a in manifest["arms"] if a["run_name"] != s["run_name"]]
        manifest["arms"].append(entry)
        manifest["arms"].sort(key=lambda a: a["run_name"])
        save_manifest(manifest)
        if ver["ok"]:
            ok += 1
            print(f"[run] OK   {s['run_name']} gpu={card} elapsed={dt:.0f}s "
                  f"kept={ver['filter'].get('wsi_kept_cases')} "
                  f"train_val_patients={ver['coverage'].get('union_train_val_patients')}", flush=True)
        else:
            print(f"[run] FAIL {s['run_name']} gpu={card} elapsed={dt:.0f}s "
                  f"problems={ver['problems']}", flush=True)

    print(f"[run] 完成 {ok}/{len(pending)} 臂，manifest={MANIFEST_PATH}", flush=True)
    return 0 if ok == len(pending) else 2


if __name__ == "__main__":
    sys.exit(main())
