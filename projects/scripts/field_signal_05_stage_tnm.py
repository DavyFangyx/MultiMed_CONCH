#!/usr/bin/env python3
"""字段实验 05:总分期之上,T、N、M 是否仍有额外信号。

范围(2026-11-24 用户拍板):全部 10 个可行癌种
  BLCA / BRCA / HNSC / KIRC / LIHC / LUAD / LUSC / PAAD / SKCM / STAD
每癌种 4 臂(A=S / B_T=S+T / B_N=S+N / B_M=S+M)× 5 折,共 200 训练折、30 行比较。
臂 A 每癌种只训练一次,三个比较共享 A 的原始预测。纯 CPU(用户指定)。

字段(只研究同一套病理分期):
  S = diagnoses[].ajcc_pathologic_stage
  T = diagnoses[].ajcc_pathologic_t
  N = diagnoses[].ajcc_pathologic_n
  M = diagnoses[].ajcc_pathologic_m
四字段只从各自现有 t0 prompt bank 切片,保持原模板/原始类别/多值聚合/缺失占位。

复用 ClinicSubsetEvaluator / evaluate_clinic_dir,显式传训练参数与隔离根:
  inputs : outputs/field_signal/05_stage_tnm/
  results: results/field_signal/Exp01_field_effects/extensions/ext04_stage_tnm/

并行:准备阶段按数据集并行;训练阶段按臂并行(每进程 2 线程,纯 CPU)。

产物:
  summary.csv   每个预定比较一行:C_A/C_B 均值±标准差、ΔC、95% bootstrap 区间、判定
  folds.csv     每 (dataset, arm, fold) 一行:人数/事件数、验证 C、与 A 的配对差
  run_config.json  范围/输入 SHA256/参数/差集/每折患者 ID/实际命令
原始预测/checkpoint/日志沿用评估器产物(results/field_signal/Exp01_field_effects/extensions/ext04_stage_tnm/greedy/...)。

运行环境:SurvPGC env python;CUDA_VISIBLE_DEVICES="" 强制纯 CPU。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import pickle
import platform
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = PROJECT_ROOT.parent
SRC = PROJECT_ROOT / "src"
for path in (REPO_ROOT, SRC):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "2")

import numpy as np
import pandas as pd
import torch
from sksurv.metrics import concordance_index_censored

from common.clinical_io import load_clinical_cases
from common.datasets import get_dataset_clinic_files, get_dataset_project_ids, load_dataset_configs
from common.patient_set import restrict_cases_to_label_patients
from discovery.field_bank import extract_field_bank_raw_values
from greedy.clinic import read_cindex
from greedy.clinic_evaluator import (
    DEFAULT_CONCH_PYTHON,
    DEFAULT_SURVPGC_PYTHON,
    ClinicSubsetEvaluator,
)
from greedy.data import default_analyzer_split_dir, load_analyzer_split_dir
from greedy.embeddings import subset_scheme_name

SCOPE = [
    {"dataset": "TCGA-BLCA", "study": "tcga_blca", "raw_json": "ClinicDatasets/gdc_clinical/raw_json/TCGA-BLCA.json"},
    {"dataset": "TCGA-BRCA", "study": "tcga_brca", "raw_json": "ClinicDatasets/gdc_clinical/raw_json/TCGA-BRCA.json"},
    {"dataset": "TCGA-HNSC", "study": "tcga_hnsc", "raw_json": "ClinicDatasets/gdc_clinical/raw_json/TCGA-HNSC.json"},
    {"dataset": "TCGA-KIRC", "study": "tcga_kirc", "raw_json": "ClinicDatasets/gdc_clinical/raw_json/TCGA-KIRC.json"},
    {"dataset": "TCGA_LIHC", "study": "tcga_lihc", "raw_json": "ClinicDatasets/gdc_clinical/raw_json/TCGA-LIHC.json"},
    {"dataset": "TCGA-LUAD", "study": "tcga_luad", "raw_json": "ClinicDatasets/gdc_clinical/raw_json/TCGA-LUAD.json"},
    {"dataset": "TCGA-LUSC", "study": "tcga_lusc", "raw_json": "ClinicDatasets/gdc_clinical/raw_json/TCGA-LUSC.json"},
    {"dataset": "TCGA-PAAD", "study": "tcga_paad", "raw_json": "ClinicDatasets/gdc_clinical/raw_json/TCGA-PAAD.json"},
    {"dataset": "TCGA-SKCM", "study": "tcga_skcm", "raw_json": "ClinicDatasets/gdc_clinical/raw_json/TCGA-SKCM.json"},
    {"dataset": "TCGA-STAD", "study": "tcga_stad", "raw_json": "ClinicDatasets/gdc_clinical/raw_json/TCGA-STAD.json"},
]
FIELDS = {
    "S": "diagnoses[].ajcc_pathologic_stage",
    "T": "diagnoses[].ajcc_pathologic_t",
    "N": "diagnoses[].ajcc_pathologic_n",
    "M": "diagnoses[].ajcc_pathologic_m",
}
ARM_DEFS = {"A": ["S"], "B_T": ["S", "T"], "B_N": ["S", "N"], "B_M": ["S", "M"]}
COMPARISONS = [("T", "A", "B_T"), ("N", "A", "B_N"), ("M", "A", "B_M")]

BANK_DIR_TMPL = "outputs/{dataset}/field_bank/prompt/landmark_0"
KEPT_FIELDS_TMPL = "rawdata_stats/{dataset}/landmark_0/kept_fields.json"
LM0_LABEL_TMPL = "results/labels/{study}__landmark_0.csv"
META_LABEL_TMPL = "Clinic_Analyzer/data/datasets_csv/metadata/{study}.csv"
SPLIT_DIR_TMPL = "Clinic_Analyzer/data/splits/5foldcv/{study}"
INPUT_ROOT = PROJECT_ROOT / "outputs" / "field_signal" / "05_stage_tnm"
RESULT_ROOT = PROJECT_ROOT / "results" / "field_signal" / 'Exp01_field_effects/extensions/ext04_stage_tnm'

TRAIN_PARAMS = {
    "modality": "mlp_clinic_flatten",
    "max_epochs": 12,
    "batch_size": 1,
    "opt": "radam",
    "lr": 0.0005,
    "reg_type": "L2",
    "reg": 0.001,
    "bag_loss": "nll_surv",
    "n_classes": 4,
    "alpha_surv": 0.5,
    "lr_scheduler": "cosine",
    "warmup_epochs": 1,
    "weighted_sample": False,
    "save_best_from_epoch": 10,
    "seed": 0,
    "prefer_val": True,
    "wandb_mode": "disabled",
}
EXTRA_TRAIN_ARGS = [
    "--batch_size", "1",
    "--opt", "radam",
    "--lr", "0.0005",
    "--reg_type", "L2",
    "--reg", "0.001",
    "--bag_loss", "nll_surv",
    "--n_classes", "4",
    "--alpha_surv", "0.5",
    "--lr_scheduler", "cosine",
    "--warmup_epochs", "1",
    "--save_best_from_epoch", "10",
]

TIED_TOL = 1e-8
N_BOOTSTRAP = 2000
BOOTSTRAP_SEED = 0
EPSILON = 0.005
QUANTILES = (0.025, 0.975)


def sha256_file(path: Path) -> str:
    data = Path(path).read_bytes()
    return hashlib.sha256(data).hexdigest()


def sha256_dir_aggregate(dir_path: Path) -> dict:
    digest = hashlib.sha256()
    n = 0
    for path in sorted(Path(dir_path).iterdir()):
        if not path.is_file():
            continue
        digest.update(f"{path.name}\t{sha256_file(path)}\n".encode())
        n += 1
    return {"dir": str(dir_path), "n_files": n, "sha256": digest.hexdigest()}


def c_index(event: np.ndarray, time: np.ndarray, risk: np.ndarray):
    try:
        return float(concordance_index_censored(
            np.asarray(event, dtype=bool), np.asarray(time, dtype=float),
            np.asarray(risk, dtype=float), tied_tol=TIED_TOL)[0])
    except ValueError:
        return None


# ---------------------------------------------------------------- 输入加载与核验

def load_label_lm0(study: str) -> dict:
    lm0_path = PROJECT_ROOT / LM0_LABEL_TMPL.format(study=study)
    meta_path = PROJECT_ROOT / META_LABEL_TMPL.format(study=study)
    lm0 = pd.read_csv(lm0_path)
    meta = pd.read_csv(meta_path)
    for name, df in (("lm0", lm0), ("metadata", meta)):
        if "case_id" not in df.columns:
            raise ValueError(f"{name} label 缺 case_id 列")
    censor_cols_l = [c for c in lm0.columns if c.lower() == "censorship"]
    time_cols_l = [c for c in lm0.columns if c.lower() == "survival_months"]
    censor_cols_m = [c for c in meta.columns if c.lower() == "censorship"]
    time_cols_m = [c for c in meta.columns if c.lower() == "survival_months"]
    if not (censor_cols_l and time_cols_l and censor_cols_m and time_cols_m):
        raise ValueError("label 缺 censorship 或 survival_months 列")

    def to_records(df, ccol, tcol):
        ids = df["case_id"].astype(str)
        if ids.duplicated().any():
            raise ValueError(f"case_id 重复: {sorted(set(ids[ids.duplicated()]))}")
        time = pd.to_numeric(df[tcol], errors="coerce").to_numpy(dtype=float)
        cens = pd.to_numeric(df[ccol], errors="coerce").to_numpy(dtype=float)
        bad = ~np.isfinite(time) | ~np.isfinite(cens) | (time <= 0) | ~np.isin(cens, [0.0, 1.0])
        if bad.any():
            raise ValueError(f"时间或标签非法: {sorted(ids[bad].tolist())[:20]} ... 共 {int(bad.sum())}")
        return {pid: (float(t), bool(c == 0.0)) for pid, t, c in zip(ids, time, cens)}

    rec_lm0 = to_records(lm0, censor_cols_l[0], time_cols_l[0])
    rec_meta = to_records(meta, censor_cols_m[0], time_cols_m[0])
    if set(rec_lm0) != set(rec_meta):
        raise ValueError(
            f"landmark_0 label 与 metadata 患者集不一致: "
            f"lm0_only={sorted(set(rec_lm0) - set(rec_meta))[:10]} meta_only={sorted(set(rec_meta) - set(rec_lm0))[:10]}")
    diffs = [pid for pid in rec_lm0
             if abs(rec_lm0[pid][0] - rec_meta[pid][0]) > 1e-9 or rec_lm0[pid][1] != rec_meta[pid][1]]
    if diffs:
        raise ValueError(f"landmark_0 label 与 metadata 数值不一致: {diffs[:10]} ... 共 {len(diffs)}")
    n_event = sum(1 for _, e in rec_lm0.values() if e)
    return {
        "lm0_path": str(PROJECT_ROOT / LM0_LABEL_TMPL.format(study=study)),
        "meta_path": str(meta_path),
        "label": rec_lm0,
        "n_patients": len(rec_lm0),
        "n_event": n_event,
        "n_censored": len(rec_lm0) - n_event,
    }


def load_splits(study: str, label: dict) -> dict:
    split_dir = PROJECT_ROOT / SPLIT_DIR_TMPL.format(study=study)
    fold_info = []
    coverage = set()
    val_union = set()
    for k in range(5):
        path = split_dir / f"splits_{k}.csv"
        df = pd.read_csv(path)
        for col in ("train", "val", "test"):
            if col not in df.columns:
                raise ValueError(f"{path} 缺少 {col} 列")
        train = df["train"].dropna().astype(str).tolist()
        val = df["val"].dropna().astype(str).tolist()
        test = df["test"].dropna().astype(str).tolist()
        if len(set(train)) != len(train) or len(set(val)) != len(val) or len(set(test)) != len(test):
            raise ValueError(f"{path} 列内患者 ID 重复")
        if test != val:
            raise ValueError(f"{path} test 列与 val 列不一致(预期 test==val)")
        if set(train) & set(val):
            raise ValueError(f"{path} train/val 患者 ID 重叠: {sorted(set(train) & set(val))}")
        unknown = (set(train) | set(val)) - set(label)
        if unknown:
            raise ValueError(f"{path} 存在不在 label 中的患者: {sorted(unknown)[:10]} ... 共 {len(unknown)}")
        fold_info.append({
            "fold": k,
            "split_file": str(path),
            "train": train,
            "val": val,
            "n_train": len(train),
            "n_val": len(val),
            "n_train_event": int(sum(1 for p in train if label[p][1])),
            "n_val_event": int(sum(1 for p in val if label[p][1])),
        })
        coverage |= set(train) | set(val)
        val_union |= set(val)
    if len(val_union) != len(coverage):
        raise ValueError(f"{study} 5 个验证集并未恰好划分覆盖集")
    return {
        "split_dir": str(split_dir),
        "coverage": sorted(coverage),
        "n_coverage": len(coverage),
        "label_not_covered": sorted(set(label) - coverage),
        "folds": fold_info,
    }


def load_bank(dataset: str, coverage: list[str]) -> dict:
    bank_dir = PROJECT_ROOT / BANK_DIR_TMPL.format(dataset=dataset)
    index_path = bank_dir / "field_index.json"
    index = json.loads(index_path.read_text(encoding="utf-8"))
    fields = [str(f) for f in index["fields"]]
    if len(set(fields)) != len(fields):
        raise ValueError(f"{index_path} 字段重复")
    kept_path = PROJECT_ROOT / KEPT_FIELDS_TMPL.format(dataset=dataset)
    kept_payload = json.loads(kept_path.read_text(encoding="utf-8"))
    kept_fields = list(kept_payload.get("fields", kept_payload.get(dataset, {}).get("fields", [])))
    pt_dir = bank_dir / "embeddings" / "pt"
    if not pt_dir.is_dir():
        raise FileNotFoundError(f"t0 bank pt 目录不存在: {pt_dir}")
    masks = {}
    for pid in coverage:
        path = pt_dir / f"{pid}.pt"
        if not path.is_file():
            raise FileNotFoundError(f"覆盖集患者缺 bank 文件(不可靠取交集掩盖): {path}")
        payload = torch.load(path, weights_only=True)
        if str(payload.get("patient_id", "")) != pid:
            raise ValueError(f"{path} 内 patient_id 与文件名不一致: {payload.get('patient_id')}")
        mask = np.asarray(payload["mask"], dtype=bool)
        if mask.shape != (len(fields),):
            raise ValueError(f"{path} mask 长度 {mask.shape} != 字段数 {len(fields)}")
        matrix = np.asarray(payload["matrix"], dtype=np.float32)
        if matrix.shape != (len(fields), 512):
            raise ValueError(f"{path} matrix 形状 {matrix.shape} != ({len(fields)}, 512)")
        masks[pid] = mask
    mask_matrix = np.stack([masks[pid] for pid in coverage], axis=0)
    pos = {}
    for comp, token in FIELDS.items():
        pos[comp] = fields.index(token) if token in fields else None
    return {
        "bank_dir": str(bank_dir),
        "field_index_path": str(index_path),
        "kept_fields_path": str(kept_path),
        "fields": fields,
        "n_fields": len(fields),
        "kept_fields": kept_fields,
        "pos": pos,
        "tokens_admitted": {c: (pos[c] is not None and FIELDS[c] in kept_fields) for c in FIELDS},
        "mask": mask_matrix,
        "landmark_policy": index.get("landmark_policy"),
        "landmark_time": index.get("landmark_time"),
        "template_sha256": index.get("template_sha256"),
        "built_at": index.get("built_at"),
    }


def crosscheck_fields(dataset: str, coverage: list[str], fields: list[str],
                      mask_matrix: np.ndarray) -> dict:
    """逐患者逐字段核对 bank mask 与源提取,并统计有效/缺失人数与唯一取值。"""
    datasets = load_dataset_configs(str(PROJECT_ROOT / "datasets.json"))
    cases = load_clinical_cases(
        get_dataset_clinic_files(dataset, datasets),
        project_ids=get_dataset_project_ids(dataset, datasets),
    )
    cases, _ = restrict_cases_to_label_patients(cases, dataset)
    case_by_pid = {str(c.get("submitter_id", "")).strip(): c for c in cases}
    missing_cases = [pid for pid in coverage if pid not in case_by_pid]
    if missing_cases:
        raise ValueError(f"{dataset} 覆盖集患者缺病例 JSON: {sorted(missing_cases)[:10]} ... 共 {len(missing_cases)}")
    per_field = {}
    any_mismatch = False
    for j, field in enumerate(fields):
        mismatches = []
        value_counter = {}
        n_valid = 0
        for i, pid in enumerate(coverage):
            m_bank = bool(not mask_matrix[i, j])
            valid = extract_field_bank_raw_values(case_by_pid[pid], field, landmark=True, landmark_time=0)
            m_extract = not bool(valid)
            if m_bank != m_extract:
                mismatches.append((pid, bool(m_bank), bool(m_extract)))
            if valid:
                n_valid += 1
                for v in valid:
                    value_counter[str(v)] = value_counter.get(str(v), 0) + 1
        per_field[field] = {
            "n_checked": len(coverage),
            "n_mismatch": len(mismatches),
            "mismatches": mismatches,
            "n_valid": n_valid,
            "n_missing": len(coverage) - n_valid,
            "n_unique": len(value_counter),
            "value_counts": dict(sorted(value_counter.items(), key=lambda kv: -kv[1])[:15]),
        }
        if mismatches:
            any_mismatch = True
    return {"any_mismatch": any_mismatch, "per_field": per_field, "n_cases_loaded": len(cases)}


# ---------------------------------------------------------------- 臂训练

def train_arm_task(task: dict) -> dict:
    torch.set_num_threads(2)
    dataset = task["dataset"]
    arm = task["arm"]
    idx = task["idx"]
    skip_train = task["skip_train"]
    scheme = subset_scheme_name(idx)
    results_dir = RESULT_ROOT / "greedy" / "prompt" / "landmark_0" / dataset / "runs" / scheme / "mlp_clinic_flatten"
    if skip_train:
        payload = read_cindex(results_dir, prefer_val=True)
        payload.update({"skipped": "skip_train", "clinic_dir": None, "run_name": scheme,
                        "results_dir": str(results_dir)})
        print(f"[{dataset} arm {arm}] SKIP-TRAIN 复用 {results_dir} c_index_mean={payload.get('c_index_mean')}", flush=True)
        return {"dataset": dataset, "arm": arm, "scheme": scheme, "results_dir": str(results_dir),
                "idx": idx, "payload": payload, "cmd": None}
    splits = load_analyzer_split_dir(Path(task["split_dir"]))
    evaluator = ClinicSubsetEvaluator(
        dataset=dataset,
        fields=task["bank_fields"],
        splits=splits,
        field_bank_dir=Path(task["bank_dir"]),
        embeddings_root=INPUT_ROOT,
        work_dir=INPUT_ROOT / dataset / "work",
        modality=TRAIN_PARAMS["modality"],
        seed=TRAIN_PARAMS["seed"],
        max_epochs=TRAIN_PARAMS["max_epochs"],
        conch_python=DEFAULT_CONCH_PYTHON,
        analyzer_python=DEFAULT_SURVPGC_PYTHON,
        split_dir=Path(task["split_dir"]),
        landmark_tag="landmark_0",
        label_file=Path(task["label_file"]),
        results_dir_base=RESULT_ROOT,
        extra_args=list(EXTRA_TRAIN_ARGS),
    )
    t0 = time.time()
    payload = evaluator.evaluate(idx)
    dt = time.time() - t0
    job_log = Path(evaluator.work_dir) / "jobs" / f"{scheme}.json"
    cmd = None
    if job_log.exists():
        job = json.loads(job_log.read_text(encoding="utf-8"))
        cmd = job.get("cmd")
    print(f"[{dataset} arm {arm}] scheme={scheme} c_index_mean={payload.get('c_index_mean')} "
          f"per_fold={payload.get('per_fold')} elapsed={dt:.1f}s", flush=True)
    return {"dataset": dataset, "arm": arm, "scheme": scheme, "results_dir": str(results_dir),
            "idx": idx, "payload": payload, "cmd": cmd}


# ---------------------------------------------------------------- bootstrap

def load_fold_risks(results_dir: str, fold: int) -> dict:
    path = Path(results_dir) / f"split_{fold}_results_val.pkl"
    if not path.is_file():
        raise FileNotFoundError(f"缺验证风险 pkl: {path}")
    with open(path, "rb") as f:
        data = pickle.load(f)
    records = {}
    for pid, rec in data.items():
        t = float(rec["time"])
        r = float(rec["risk"])
        c = float(rec["censorship"])
        if not (np.isfinite(t) and np.isfinite(r) and c in (0.0, 1.0)):
            raise ValueError(f"{path} 患者 {pid} 时间/风险/删失非法: {rec}")
        records[str(pid)] = (t, r, c)
    return {"path": str(path), "records": records}


def bootstrap_comparison(fold_data: list[dict]):
    """fold_data: 每折 {fold, time, event, risk_a, risk_b, ev_pos, cen_pos, n_ev, n_cen}。
    返回 (ci_low, ci_high, c_a_folds, c_b_folds, fail_reason)。"""
    c_a_folds = []
    c_b_folds = []
    for f in fold_data:
        ca = c_index(f["event"], f["time"], f["risk_a"])
        cb = c_index(f["event"], f["time"], f["risk_b"])
        if ca is None or cb is None:
            return None, None, None, None, f"fold {f['fold']} 原始折无可比较生存对"
        c_a_folds.append(ca)
        c_b_folds.append(cb)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    dists = np.empty(N_BOOTSTRAP)
    for it in range(N_BOOTSTRAP):
        fold_sum = 0.0
        for f in fold_data:
            ev_idx = rng.integers(0, f["n_ev"], size=f["n_ev"])
            ce_idx = rng.integers(0, f["n_cen"], size=f["n_cen"])
            idx = np.concatenate([f["ev_pos"][ev_idx], f["cen_pos"][ce_idx]])
            ca = c_index(f["event"][idx], f["time"][idx], f["risk_a"][idx])
            cb = c_index(f["event"][idx], f["time"][idx], f["risk_b"][idx])
            if ca is None or cb is None:
                return None, None, None, None, (
                    f"bootstrap 第 {it} 次重采样 fold {f['fold']} 无可比较生存对")
            fold_sum += cb - ca
        dists[it] = fold_sum / 5.0
    lo, hi = np.quantile(dists, QUANTILES, method="linear")
    return float(lo), float(hi), c_a_folds, c_b_folds, None


def verdict_of(ci_low: float, ci_high: float) -> str:
    if ci_low > EPSILON:
        return "有超过预设界值的增益"
    if ci_high < -EPSILON:
        return "性能下降"
    if ci_low >= -EPSILON and ci_high <= EPSILON:
        return "当前评估下未见实质增益"
    return "证据不足/不确定"


# ---------------------------------------------------------------- 数据集准备(无训练)

def prepare_dataset_task(entry: dict) -> dict:
    dataset, study = entry["dataset"], entry["study"]
    label_info = load_label_lm0(study)
    split_info = load_splits(study, label_info["label"])
    bank = load_bank(dataset, split_info["coverage"])
    cross = crosscheck_fields(dataset, split_info["coverage"], bank["fields"], bank["mask"])
    if cross["any_mismatch"]:
        raise ValueError(f"{dataset} bank mask 与源提取不一致(见 per_field mismatches)")

    field_stats = {}
    for comp, token in FIELDS.items():
        j = bank["pos"][comp]
        if j is None:
            field_stats[comp] = {"token": token, "status": "bank 缺少该 token"}
            continue
        info = cross["per_field"][token]
        field_stats[comp] = {
            "token": token,
            "bank_position": j,
            "admitted_in_kept_fields": bank["tokens_admitted"][comp],
            "n_valid": info["n_valid"],
            "n_missing": info["n_missing"],
            "n_unique": info["n_unique"],
            "value_counts": info["value_counts"],
        }

    def comp_block_reason(comp_name: str) -> str | None:
        for comp in [comp_name] + (["S"] if comp_name != "S" else []):
            token = FIELDS[comp]
            j = bank["pos"][comp]
            if j is None:
                return f"{comp}({token}) bank 缺少该 token"
            if not bank["tokens_admitted"][comp]:
                return f"{comp}({token}) 未获现行准入(不在 kept_fields.json)"
            info = cross["per_field"][token]
            if info["n_valid"] == 0:
                return f"{comp}({token}) 覆盖集内无有效值"
            if info["n_unique"] < 2:
                return f"{comp}({token}) 无有效变异(唯一取值 {info['n_unique']})"
        return None

    arm_blocks = {}
    arm_specs = []
    for arm, comps in ARM_DEFS.items():
        reasons = [r for r in (comp_block_reason(c) for c in comps) if r]
        if reasons:
            arm_blocks[arm] = f"臂 {arm} 无法执行: " + "; ".join(reasons)
            print(f"[{dataset} arm {arm}] BLOCKED: {arm_blocks[arm]}", flush=True)
            continue
        arm_specs.append({"dataset": dataset, "arm": arm, "idx": [bank["pos"][c] for c in comps]})

    per_fold_records = [
        {"fold": f["fold"], "n_train": f["n_train"], "n_train_event": f["n_train_event"],
         "n_val": f["n_val"], "n_val_event": f["n_val_event"], "val_ids": f["val"]}
        for f in split_info["folds"]
    ]
    dataset_record = {
        "dataset": dataset,
        "study": study,
        "label": {k: v for k, v in label_info.items() if k != "label"},
        "splits": {k: v for k, v in split_info.items() if k != "folds"},
        "per_fold": per_fold_records,
        "bank": {k: v for k, v in bank.items() if k not in ("mask",)},
        "field_stats": field_stats,
        "crosscheck_n_mismatch": sum(info["n_mismatch"] for info in cross["per_field"].values()),
        "arms": {},
        "comparisons": {},
    }
    return {
        "dataset": dataset,
        "study": study,
        "label": label_info["label"],
        "split_info": split_info,
        "label_file": label_info["lm0_path"],
        "split_dir": split_info["split_dir"],
        "bank_dir": bank["bank_dir"],
        "bank_fields": bank["fields"],
        "arm_specs": arm_specs,
        "arm_blocks": arm_blocks,
        "record": dataset_record,
    }


# ---------------------------------------------------------------- 比较装配 + bootstrap

def assemble_comparisons(prep: dict) -> None:
    dataset = prep["dataset"]
    rec = prep["record"]
    label = prep["label"]
    split_info = prep["split_info"]
    for comp_name, arm_a, arm_b in COMPARISONS:
        key = f"{dataset}::{comp_name}"
        block = prep["arm_blocks"].get(arm_a) or prep["arm_blocks"].get(arm_b)
        if block:
            rec["comparisons"][key] = {
                "component": comp_name, "status": "无法执行", "reason": block,
                "c_a_mean": None, "c_a_std": None, "c_b_mean": None, "c_b_std": None,
                "delta_c": None, "ci_low": None, "ci_high": None, "verdict": "无法执行",
            }
            continue
        rec_a = rec["arms"][arm_a]
        rec_b = rec["arms"][arm_b]
        if len(rec_a["payload"].get("per_fold", [])) != 5 or len(rec_b["payload"].get("per_fold", [])) != 5:
            rec["comparisons"][key] = {
                "component": comp_name, "status": "无法执行",
                "reason": f"臂验证折数不足 5(A={len(rec_a['payload'].get('per_fold', []))}, "
                          f"B={len(rec_b['payload'].get('per_fold', []))})",
                "c_a_mean": None, "c_a_std": None, "c_b_mean": None, "c_b_std": None,
                "delta_c": None, "ci_low": None, "ci_high": None, "verdict": "无法执行",
            }
            continue
        fold_data = []
        ok = True
        fail_reason = None
        for f in split_info["folds"]:
            k = f["fold"]
            try:
                ra = load_fold_risks(rec_a["results_dir"], k)
                rb = load_fold_risks(rec_b["results_dir"], k)
            except FileNotFoundError as exc:
                ok, fail_reason = False, str(exc)
                break
            val_ids = set(f["val"])
            if set(ra["records"]) != val_ids:
                ok, fail_reason = False, (
                    f"fold {k} 臂 A pkl 患者覆盖 != 验证患者: "
                    f"pkl_only={sorted(set(ra['records']) - val_ids)[:5]} val_only={sorted(val_ids - set(ra['records']))[:5]}")
                break
            if set(rb["records"]) != val_ids:
                ok, fail_reason = False, (
                    f"fold {k} 臂 B pkl 患者覆盖 != 验证患者: "
                    f"pkl_only={sorted(set(rb['records']) - val_ids)[:5]} val_only={sorted(val_ids - set(rb['records']))[:5]}")
                break
            ids = sorted(val_ids)
            times = np.asarray([label[p][0] for p in ids], dtype=float)
            events = np.asarray([label[p][1] for p in ids], dtype=bool)
            for p in ids:
                ta, ra_, ca = ra["records"][p]
                tb, rb_, cb = rb["records"][p]
                if ta != tb:
                    ok, fail_reason = False, f"fold {k} 患者 {p} A/B 两臂 pkl 时间不一致({ta} vs {tb})"
                    break
                label_f32 = float(np.float32(label[p][0]))
                if abs(ta - label_f32) > 1e-4 or abs(tb - label_f32) > 1e-4:
                    ok, fail_reason = False, f"fold {k} 患者 {p} pkl 时间与 label 不一致(pkl={ta}, label={label[p][0]})"
                    break
                if (ca == 0.0) != label[p][1] or (cb == 0.0) != label[p][1]:
                    ok, fail_reason = False, f"fold {k} 患者 {p} pkl 删失状态与 label 不一致"
                    break
            if not ok:
                break
            risk_a = np.asarray([ra["records"][p][1] for p in ids], dtype=float)
            risk_b = np.asarray([rb["records"][p][1] for p in ids], dtype=float)
            order = np.lexsort((np.asarray(ids), 1 - events.astype(int)))
            ev_pos = np.flatnonzero(events[order])
            cen_pos = np.flatnonzero(~events[order])
            fold_data.append({
                "fold": k,
                "time": times[order],
                "event": events[order],
                "risk_a": risk_a[order],
                "risk_b": risk_b[order],
                "ev_pos": ev_pos,
                "cen_pos": cen_pos,
                "n_ev": int(ev_pos.size),
                "n_cen": int(cen_pos.size),
            })
        if not ok:
            rec["comparisons"][key] = {
                "component": comp_name, "status": "无法执行", "reason": fail_reason,
                "c_a_mean": None, "c_a_std": None, "c_b_mean": None, "c_b_std": None,
                "delta_c": None, "ci_low": None, "ci_high": None, "verdict": "无法执行",
            }
            continue
        ci_low, ci_high, c_a_folds, c_b_folds, fail_reason = bootstrap_comparison(fold_data)
        c_a_csv = [float(x) for x in rec_a["payload"]["per_fold"]]
        c_b_csv = [float(x) for x in rec_b["payload"]["per_fold"]]
        if fail_reason is None:
            for k, (ca, cb) in enumerate(zip(c_a_folds, c_b_folds)):
                if abs(ca - c_a_csv[k]) > 1e-8 or abs(cb - c_b_csv[k]) > 1e-8:
                    fail_reason = (f"fold {k} pkl 重算 C 与 val_result csv 不一致: "
                                   f"A {ca} vs {c_a_csv[k]}, B {cb} vs {c_b_csv[k]}")
                    break
        if fail_reason is not None:
            rec["comparisons"][key] = {
                "component": comp_name, "status": "区间不验收", "reason": fail_reason,
                "c_a_mean": None, "c_a_std": None, "c_b_mean": None, "c_b_std": None,
                "delta_c": None, "ci_low": None, "ci_high": None, "verdict": "区间不验收",
            }
            continue

        def mean_std(vals):
            vals = [float(v) for v in vals]
            mean = float(np.mean(vals))
            std = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
            return mean, std

        c_a_mean, c_a_std = mean_std(c_a_csv)
        c_b_mean, c_b_std = mean_std(c_b_csv)
        d_folds = [b - a for a, b in zip(c_a_csv, c_b_csv)]
        delta_c = float(np.mean(d_folds))
        rec["comparisons"][key] = {
            "component": comp_name,
            "status": "complete",
            "reason": None,
            "c_a_mean": c_a_mean, "c_a_std": c_a_std,
            "c_b_mean": c_b_mean, "c_b_std": c_b_std,
            "delta_c": delta_c,
            "ci_low": ci_low, "ci_high": ci_high,
            "verdict": verdict_of(ci_low, ci_high),
            "d_folds": d_folds,
        }
        print(f"[{dataset} {comp_name}] C(A)={c_a_mean:.4f}±{c_a_std:.4f} "
              f"C(B)={c_b_mean:.4f}±{c_b_std:.4f} ΔC={delta_c:+.4f} "
              f"95%=[{ci_low:+.4f},{ci_high:+.4f}] → {rec['comparisons'][key]['verdict']}", flush=True)


# ---------------------------------------------------------------- 主流程

def write_deliverables(records: list[dict], started: str) -> None:
    summary_rows = []
    fold_rows = []
    for rec in records:
        dataset = rec["dataset"]
        c_csv = {}
        for arm in ("A", "B_T", "B_N", "B_M"):
            arm_rec = rec["arms"].get(arm)
            c_csv[arm] = (arm_rec["payload"]["per_fold"] if arm_rec and arm_rec["payload"].get("per_fold") else None)
        for f in rec["per_fold"]:
            k = f["fold"]
            for arm in ("A", "B_T", "B_N", "B_M"):
                c_val = None
                paired = None
                if c_csv[arm] is not None and len(c_csv[arm]) == 5:
                    c_val = float(c_csv[arm][k])
                    if arm != "A" and c_csv["A"] is not None and len(c_csv["A"]) == 5:
                        paired = c_val - float(c_csv["A"][k])
                fold_rows.append({
                    "dataset": dataset, "arm": arm, "fold": k,
                    "n_train": f["n_train"], "n_train_event": f["n_train_event"],
                    "n_val": f["n_val"], "n_val_event": f["n_val_event"],
                    "c_val": c_val, "paired_diff": paired,
                })
        for comp_name, _, _ in COMPARISONS:
            key = f"{dataset}::{comp_name}"
            c = rec["comparisons"][key]
            summary_rows.append({
                "dataset": dataset, "component": comp_name,
                "status": c["status"],
                "c_a_mean": c["c_a_mean"], "c_a_std": c["c_a_std"],
                "c_b_mean": c["c_b_mean"], "c_b_std": c["c_b_std"],
                "delta_c": c["delta_c"],
                "ci_low": c["ci_low"], "ci_high": c["ci_high"],
                "verdict": c["verdict"],
                "reason": c.get("reason"),
            })

    RESULT_ROOT.mkdir(parents=True, exist_ok=True)
    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(RESULT_ROOT / "summary.csv", index=False)
    folds_df = pd.DataFrame(fold_rows)
    folds_df.to_csv(RESULT_ROOT / "folds.csv", index=False)
    print(f"[save] {RESULT_ROOT / 'summary.csv'} ({len(summary_df)} 行)")
    print(f"[save] {RESULT_ROOT / 'folds.csv'} ({len(folds_df)} 行)")

    script_path = Path(__file__).resolve()
    run_config = {
        "experiment": "字段实验_05_总分期与TNM",
        "scope_decision": "2026-11-24 用户拍板:全部 10 个可行癌种(BLCA/BRCA/HNSC/KIRC/LIHC/LUAD/LUSC/PAAD/SKCM/STAD),"
                          "每癌种 4 臂×5 折,共 200 训练折、30 行比较;纯 CPU",
        "proposition": "总分期已吸收 T、N、M 的主要预测信号;只研究同一套病理分期(ajcc_pathologic_*),不加入临床分期",
        "started_at": started,
        "finished_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "environment": {
            "python": sys.executable,
            "python_version": platform.python_version(),
            "torch": torch.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
            "thread_caps": {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")},
            "host": platform.node(),
        },
        "params": {
            "metric": f"concordance_index_censored(event, time, risk, tied_tol={TIED_TOL})[0]",
            "endpoint": "Clinic_Analyzer/data/datasets_csv/metadata/{study}.csv 的 OS(survival_months 月,"
                        "censorship 0=事件/1=删失);经核对 results/labels/{study}__landmark_0.csv 与其逐患者一致,"
                        "训练使用 landmark_0 label(沿用现有 t0 派生)",
            "landmark": "仅 landmark_0,沿用现有 t0 取值门控、风险集与 label 派生",
            "patients": "有效 label 与既有 split 的固定覆盖集(含缺失与有值患者,不按字段是否有值删人)",
            "splits": "原样使用 Clinic_Analyzer/data/splits/5foldcv/{study}/splits_{0..4}.csv,不重生成",
            "arms": {"A": ["S"], "B_T": ["S", "T"], "B_N": ["S", "N"], "B_M": ["S", "M"]},
            "fields": FIELDS,
            "arm_note": "A 每癌种只训练一次,三个比较共享 A 的原始预测;ΔC_k = C(B,k) - C(A,k) 逐折配对",
            "train": TRAIN_PARAMS,
            "checkpoint": "save_best_from_epoch=10,按现有代码在零基 epoch 10、11 中取验证 C 最大者",
            "summary": "5 折验证 C 等权算术平均及样本标准差(ddof=1);不跨折合并风险另算 C",
            "bootstrap": {
                "n_iterations": N_BOOTSTRAP,
                "rng": f"每个比较单独重置 numpy.random.default_rng({BOOTSTRAP_SEED})",
                "sort": "按 dataset、fold、事件状态、patient_id 排序(组内 patient_id 字典序,事件组在前)",
                "resample": "每折验证集内事件/删失分别有放回抽取原组人数;同一患者的时间、事件与 A/B 风险一起抽取",
                "statistic": "每次重算 5 折 C 的等权平均差 ΔC=mean(d_0..d_4)",
                "quantile": f"numpy.quantile(method='linear'), q={list(QUANTILES)}",
                "scope": "固定预测下、条件于现有训练与 checkpoint 选择的描述性区间;"
                         "任一原始折或重采样无可比较生存对时该比较区间不验收",
            },
            "epsilon": EPSILON,
            "verdict_rule": "区间下界>ε→有超过预设界值的增益;区间完整落在[-ε,ε]→当前评估下未见实质增益;"
                            "上界<-ε→性能下降;其余→证据不足/不确定",
        },
        "inputs_sha256": {
            "script": sha256_file(script_path),
            "datasets_config": sha256_file(PROJECT_ROOT / "datasets.json"),
            "label_lm0": {e["study"]: sha256_file(PROJECT_ROOT / LM0_LABEL_TMPL.format(study=e["study"])) for e in SCOPE},
            "label_metadata": {e["study"]: sha256_file(PROJECT_ROOT / META_LABEL_TMPL.format(study=e["study"])) for e in SCOPE},
            "split_csvs": {e["study"]: {f"splits_{k}.csv": sha256_file(PROJECT_ROOT / SPLIT_DIR_TMPL.format(study=e["study"]) / f"splits_{k}.csv") for k in range(5)} for e in SCOPE},
            "bank_field_index": {e["dataset"]: sha256_file(PROJECT_ROOT / BANK_DIR_TMPL.format(dataset=e["dataset"]) / "field_index.json") for e in SCOPE},
            "kept_fields": {e["dataset"]: sha256_file(PROJECT_ROOT / KEPT_FIELDS_TMPL.format(dataset=e["dataset"])) for e in SCOPE},
            "raw_json": {e["dataset"]: sha256_file(PROJECT_ROOT / e["raw_json"]) for e in SCOPE},
            "bank_pt_dirs": {e["dataset"]: sha256_dir_aggregate(PROJECT_ROOT / BANK_DIR_TMPL.format(dataset=e["dataset"]) / "embeddings" / "pt") for e in SCOPE},
        },
        "datasets": records,
        "reproducible_command": f"{sys.executable} {script_path} --workers 1",
    }
    with open(RESULT_ROOT / "run_config.json", "w", encoding="utf-8") as f:
        json.dump(run_config, f, ensure_ascii=False, indent=2, default=str)
        f.write("\n")
    print(f"[save] {RESULT_ROOT / 'run_config.json'}")


def run(args) -> int:
    started = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    print(f"[run] python={sys.executable} {platform.python_version()} torch={torch.__version__}")
    print(f"[run] CUDA_VISIBLE_DEVICES='{os.environ.get('CUDA_VISIBLE_DEVICES')}' (纯 CPU)")
    RESULT_ROOT.mkdir(parents=True, exist_ok=True)
    scope = [e for e in SCOPE if not args.datasets or e["dataset"] in args.datasets]
    unknown = (set(args.datasets or []) - {e["dataset"] for e in SCOPE})
    if unknown:
        raise SystemExit(f"unknown datasets: {sorted(unknown)}")
    print(f"[run] 范围: {[e['dataset'] for e in scope]} (共 {len(scope)} 癌种, "
          f"{len(scope) * 4} 臂, {len(scope) * 20} 训练折, {len(scope) * 3} 行比较)")

    # 阶段 1:数据集准备(并行)
    prep_workers = min(len(scope), max(1, args.workers))
    preps = []
    if prep_workers == 1:
        for entry in scope:
            preps.append(prepare_dataset_task(entry))
    else:
        with ProcessPoolExecutor(max_workers=prep_workers) as pool:
            futures = {pool.submit(prepare_dataset_task, entry): entry for entry in scope}
            for fut in as_completed(futures):
                entry = futures[fut]
                try:
                    preps.append(fut.result())
                except Exception as exc:
                    print(f"[PREP-FAILED] {entry['dataset']}: {type(exc).__name__}: {exc}", flush=True)
    preps.sort(key=lambda p: {e["dataset"]: i for i, e in enumerate(SCOPE)}[p["dataset"]])

    # 阶段 2:臂训练(按臂并行)
    arm_tasks = []
    for prep in preps:
        for spec in prep["arm_specs"]:
            arm_tasks.append({
                "dataset": prep["dataset"], "arm": spec["arm"], "idx": spec["idx"],
                "bank_dir": prep["bank_dir"], "bank_fields": prep["bank_fields"],
                "split_dir": prep["split_dir"], "label_file": prep["label_file"],
                "skip_train": args.skip_train,
            })
    print(f"[run] 阶段 2: {len(arm_tasks)} 个臂训练任务, workers={min(len(arm_tasks), args.workers)}", flush=True)
    if args.workers == 1 or len(arm_tasks) == 1:
        arm_results = [train_arm_task(t) for t in arm_tasks]
    else:
        arm_results = []
        with ProcessPoolExecutor(max_workers=min(len(arm_tasks), args.workers)) as pool:
            futures = {pool.submit(train_arm_task, t): t for t in arm_tasks}
            for fut in as_completed(futures):
                try:
                    arm_results.append(fut.result())
                except Exception as exc:
                    t = futures[fut]
                    print(f"[ARM-FAILED] {t['dataset']} arm {t['arm']}: {type(exc).__name__}: {exc}", flush=True)
                    arm_results.append({"dataset": t["dataset"], "arm": t["arm"], "error": str(exc),
                                        "payload": {}, "results_dir": None, "scheme": None, "idx": t["idx"], "cmd": None})
    for prep in preps:
        for arm_res in arm_results:
            if arm_res["dataset"] == prep["dataset"] and not arm_res.get("error"):
                prep["record"]["arms"][arm_res["arm"]] = arm_res

    # 阶段 3:比较装配 + bootstrap(父进程)
    for prep in preps:
        assemble_comparisons(prep)

    records = [p["record"] for p in preps]
    write_deliverables(records, started)

    n_ok = sum(1 for r in records for c in r["comparisons"].values() if c["status"] == "complete")
    n_blocked = len(records) * 3 - n_ok
    print(f"\n[run] 完成: {len(records)} 癌种, {n_ok}/30 个比较 complete, {n_blocked} 个无法执行/区间不验收")
    for r in records:
        for key, c in r["comparisons"].items():
            if c["status"] != "complete":
                print(f"  - {key}: {c['status']} — {c.get('reason')}")
    return 0 if n_ok == 30 else 2


# ---------------------------------------------------------------- 验收

def verify() -> int:
    print(f"[verify] python={sys.executable}")
    cfg = json.loads((RESULT_ROOT / "run_config.json").read_text(encoding="utf-8"))
    summary = pd.read_csv(RESULT_ROOT / "summary.csv")
    folds = pd.read_csv(RESULT_ROOT / "folds.csv")
    problems = []

    print(f"[verify] summary 行数={len(summary)} (预期 30);folds 行数={len(folds)} (预期 200)")
    if len(summary) != 30:
        problems.append(f"summary 行数 {len(summary)} != 30")
    if len(folds) != 200:
        problems.append(f"folds 行数 {len(folds)} != 200")
    if folds.duplicated(subset=["dataset", "arm", "fold"]).any():
        problems.append("folds.csv 存在重复 (dataset,arm,fold)")
    if summary.duplicated(subset=["dataset", "component"]).any():
        problems.append("summary.csv 存在重复 (dataset,component)")

    label_cache = {}
    for rec in cfg["datasets"]:
        dataset = rec["dataset"]
        label_cache[dataset] = load_label_lm0(rec["study"])["label"]
        arm_csv = {}
        for arm in ("A", "B_T", "B_N", "B_M"):
            arm_rec = rec["arms"].get(arm)
            if not arm_rec or not arm_rec["payload"].get("per_fold"):
                continue
            arm_csv[arm] = [float(x) for x in arm_rec["payload"]["per_fold"]]

        for arm, c_vals in arm_csv.items():
            arm_rec = rec["arms"][arm]
            for f in rec["per_fold"]:
                k = f["fold"]
                try:
                    r = load_fold_risks(arm_rec["results_dir"], k)
                except FileNotFoundError as exc:
                    problems.append(f"{dataset} {arm} fold {k}: {exc}")
                    continue
                val_ids = set(f["val_ids"])
                if set(r["records"]) != val_ids:
                    problems.append(f"{dataset} {arm} fold {k} pkl 患者覆盖 != 验证患者")
                    continue
                ids = sorted(val_ids)
                label = label_cache[dataset]
                times = np.asarray([label[p][0] for p in ids], dtype=float)
                events = np.asarray([label[p][1] for p in ids], dtype=bool)
                risks = np.asarray([r["records"][p][1] for p in ids], dtype=float)
                c_recomp = c_index(events, times, risks)
                if c_recomp is None:
                    problems.append(f"{dataset} {arm} fold {k} 重算 C=None")
                    continue
                if abs(c_recomp - c_vals[k]) > 1e-8:
                    problems.append(f"{dataset} {arm} fold {k} C 不可复算: {c_recomp} vs {c_vals[k]}")
        for arm in ("A", "B_T", "B_N", "B_M"):
            for f in rec["per_fold"]:
                row = folds[(folds.dataset == dataset) & (folds.arm == arm) & (folds.fold == f["fold"])]
                if row.empty:
                    problems.append(f"{dataset} {arm} fold {f['fold']} 缺 folds.csv 行")
                    continue
                if arm in arm_csv:
                    if pd.isna(row.iloc[0]["c_val"]) or abs(float(row.iloc[0]["c_val"]) - arm_csv[arm][f["fold"]]) > 1e-12:
                        problems.append(f"{dataset} {arm} fold {f['fold']} folds.csv c_val 与 run_config 不一致")
                if row.iloc[0]["n_val"] != f["n_val"] or row.iloc[0]["n_val_event"] != f["n_val_event"]:
                    problems.append(f"{dataset} {arm} fold {f['fold']} folds.csv 人数/事件数与 run_config 不一致")

        for comp_name, arm_a, arm_b in COMPARISONS:
            srow = summary[(summary.dataset == dataset) & (summary.component == comp_name)]
            if srow.empty:
                problems.append(f"{dataset} {comp_name} 缺 summary 行")
                continue
            c = rec["comparisons"].get(f"{dataset}::{comp_name}", {})
            if c.get("status") != "complete":
                if str(srow.iloc[0]["status"]) != "complete":
                    continue
                problems.append(f"{dataset} {comp_name} summary 标记 complete 但 run_config 非 complete")
                continue
            fold_data = []
            for f in rec["per_fold"]:
                k = f["fold"]
                ra = load_fold_risks(rec["arms"][arm_a]["results_dir"], k)
                rb = load_fold_risks(rec["arms"][arm_b]["results_dir"], k)
                ids = sorted(set(f["val_ids"]))
                label = label_cache[dataset]
                times = np.asarray([label[p][0] for p in ids], dtype=float)
                events = np.asarray([label[p][1] for p in ids], dtype=bool)
                risk_a = np.asarray([ra["records"][p][1] for p in ids], dtype=float)
                risk_b = np.asarray([rb["records"][p][1] for p in ids], dtype=float)
                order = np.lexsort((np.asarray(ids), 1 - events.astype(int)))
                fold_data.append({
                    "fold": k, "time": times[order], "event": events[order],
                    "risk_a": risk_a[order], "risk_b": risk_b[order],
                    "ev_pos": np.flatnonzero(events[order]), "cen_pos": np.flatnonzero(~events[order]),
                    "n_ev": int(np.flatnonzero(events[order]).size),
                    "n_cen": int(np.flatnonzero(~events[order]).size),
                })
            lo, hi, c_a_folds, c_b_folds, fail = bootstrap_comparison(fold_data)
            if fail:
                problems.append(f"{dataset} {comp_name} 验收重跑 bootstrap 失败: {fail}")
                continue
            delta = float(np.mean([b - a for a, b in zip(c_a_folds, c_b_folds)]))
            if abs(delta - float(srow.iloc[0]["delta_c"])) > 1e-9:
                problems.append(f"{dataset} {comp_name} ΔC 不一致: 重算 {delta} vs summary {srow.iloc[0]['delta_c']}")
            if abs(lo - float(srow.iloc[0]["ci_low"])) > 1e-9 or abs(hi - float(srow.iloc[0]["ci_high"])) > 1e-9:
                problems.append(f"{dataset} {comp_name} bootstrap 区间不一致: 重算 [{lo},{hi}] "
                                f"vs summary [{srow.iloc[0]['ci_low']},{srow.iloc[0]['ci_high']}]")
            verdict = verdict_of(lo, hi)
            if verdict != str(srow.iloc[0]["verdict"]):
                problems.append(f"{dataset} {comp_name} 判定不一致: 重算 {verdict} vs summary {srow.iloc[0]['verdict']}")

    if problems:
        print(f"[verify] 发现 {len(problems)} 个问题:")
        for p in problems:
            print(f"  - {p}")
        return 1
    print("[verify] 验收通过:30 行比较、200 折;C 逐折可复算(≤1e-8);bootstrap 区间与判定可复现")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="字段实验 05:总分期之上,T、N、M 是否仍有额外信号")
    parser.add_argument("--datasets", default=None, help="逗号分隔,默认全部 10 个癌种")
    parser.add_argument("--workers", type=int, default=24, help="并行进程数(准备与臂训练共用,默认 24)")
    parser.add_argument("--skip-train", action="store_true", help="不训练,直接读已有臂结果(调试用)")
    parser.add_argument("--verify", action="store_true", help="只跑验收核验,不重算")
    args = parser.parse_args()
    if args.datasets:
        args.datasets = [d.strip() for d in args.datasets.split(",") if d.strip()]
    return verify() if args.verify else run(args)


if __name__ == "__main__":
    sys.exit(main())
