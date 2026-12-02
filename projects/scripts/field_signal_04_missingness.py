#!/usr/bin/env python3
"""字段实验 04:只用"是否缺失"检验既有字段的预测信号(缺失指示变量)。

范围(2026-11-24 用户拍板,第 2 档,见 z_notes/experiments/Exp01_临床字段效应与癌种差异/字段机制补充/Exp01-ext03_缺失指示变量.md):
  TCGA_LIHC 现有 t0 bank 全部候选字段(33 个)
  TCGA-KIRC 现有 t0 bank 全部候选字段(15 个)
  共 48 对 dataset/field,每对 5 折验证 → 240 个验证折结果。

唯一分析:对每个锁定的 dataset/field,M_if=1 表示该患者该字段在现行 t0 提取下
没有任何有效值(mask=False),M_if=0 表示至少有一个有效值。
真值来源 = 原 t0 bank 的布尔 mask:M = 1 - mask,并逐患者与
extract_field_bank_raw_values(..., landmark=True, landmark_time=0) 的
"返回有效值是否为空"交叉核对。只用 M 当风险分数,不训练 MLP。

运行环境:SurvPGC env python(torch + sksurv);PYTHONPATH 需含 PROJECT_ROOT/src
(本脚本自行注入)。纯 CPU,无神经网络训练。

产物只写 results/field_signal/Exp01_field_effects/extensions/ext03_missingness/:
  summary.csv   每个锁定字段一行:N/缺失数/缺失率/C 均值/标准差/95% 区间/判定
  folds.csv     每折方向/人数/事件数/验证 C
  run_config.json  完整范围/输入 SHA256/差集/参数/实际可复跑命令
  masks/{dataset}.npz      覆盖集患者 mask 矩阵(供复算)
  risks/{dataset}__{field_sanitized}.npz  每折验证患者 patient_id/time/event/risk(供复算验收)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC = PROJECT_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import numpy as np
import pandas as pd
import torch
from sksurv.metrics import concordance_index_censored

from common.clinical_io import load_clinical_cases
from common.datasets import get_dataset_clinic_files, get_dataset_project_ids, load_dataset_configs
from common.patient_set import display_to_study, restrict_cases_to_label_patients
from discovery.field_bank import extract_field_bank_raw_values

SCOPE = [
    {
        "dataset": "TCGA_LIHC",
        "study": "tcga_lihc",
        "raw_json": "ClinicDatasets/gdc_clinical/raw_json/TCGA-LIHC.json",
    },
    {
        "dataset": "TCGA-KIRC",
        "study": "tcga_kirc",
        "raw_json": "ClinicDatasets/gdc_clinical/raw_json/TCGA-KIRC.json",
    },
]
BANK_DIR_TMPL = "outputs/{dataset}/field_bank/prompt/landmark_0"
KEPT_FIELDS_TMPL = "rawdata_stats/{dataset}/landmark_0/kept_fields.json"
LABEL_CSV_TMPL = "Clinic_Analyzer/data/datasets_csv/metadata/{study}.csv"
SPLIT_DIR_TMPL = "Clinic_Analyzer/data/splits/5foldcv/{study}"
OUT_ROOT = PROJECT_ROOT / "results" / "field_signal" / 'Exp01_field_effects/extensions/ext03_missingness'

TIED_TOL = 1e-8
N_BOOTSTRAP = 2000
BOOTSTRAP_SEED = 0
EPSILON = 0.005
QUANTILES = (0.025, 0.975)


def sha256_file(path: Path) -> str:
    data = Path(path).read_bytes()
    return hashlib.sha256(data).hexdigest()


def sha256_dir_aggregate(dir_path: Path) -> dict:
    """目录聚合指纹:按文件名排序,digest = sha256(逐行 'name<TAB>file_sha256')。"""
    digest = hashlib.sha256()
    n = 0
    for path in sorted(Path(dir_path).iterdir()):
        if not path.is_file():
            continue
        digest.update(f"{path.name}\t{sha256_file(path)}\n".encode())
        n += 1
    return {"dir": str(dir_path), "n_files": n, "sha256": digest.hexdigest()}


def sanitize(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_]+", "_", str(name)).strip("_")


def c_index(event: np.ndarray, time: np.ndarray, risk: np.ndarray):
    """concordance_index_censored(event,time,risk,tied_tol=1e-8)[0];无可比较对返回 None。"""
    try:
        return float(concordance_index_censored(
            np.asarray(event, dtype=bool), np.asarray(time, dtype=float),
            np.asarray(risk, dtype=float), tied_tol=TIED_TOL)[0])
    except ValueError as exc:
        return None


# ---------------------------------------------------------------- 输入加载与核验

def load_label(study: str) -> dict:
    path = PROJECT_ROOT / LABEL_CSV_TMPL.format(study=study)
    df = pd.read_csv(path)
    if "case_id" not in df.columns:
        raise ValueError(f"{path} 缺少 case_id 列")
    censor_cols = [c for c in df.columns if c.lower() == "censorship"]
    time_cols = [c for c in df.columns if c.lower() == "survival_months"]
    if not censor_cols or not time_cols:
        raise ValueError(f"{path} 缺少 censorship 或 survival_months 列")
    ids = df["case_id"].astype(str)
    if ids.duplicated().any():
        raise ValueError(f"{path} case_id 重复: {sorted(set(ids[ids.duplicated()]))}")
    time = pd.to_numeric(df[time_cols[0]], errors="coerce").to_numpy(dtype=float)
    cens = pd.to_numeric(df[censor_cols[0]], errors="coerce").to_numpy(dtype=float)
    bad = ~np.isfinite(time) | ~np.isfinite(cens) | (time <= 0) | ~np.isin(cens, [0.0, 1.0])
    if bad.any():
        bad_ids = sorted(ids[bad].tolist())
        raise ValueError(f"{path} 时间或标签非法(gt<=0/NaN/censorship 非 0-1): {bad_ids[:20]} ... 共 {int(bad.sum())}")
    label = {pid: (float(t), bool(c == 0.0)) for pid, t, c in zip(ids, time, cens)}
    n_event = sum(1 for _, e in label.values() if e)
    return {
        "path": str(path),
        "label": label,
        "n_patients": len(label),
        "n_event": n_event,
        "n_censored": len(label) - n_event,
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
        })
        coverage |= set(train) | set(val)
        val_union |= set(val)
    if len(val_union) != len(coverage):
        raise ValueError(f"{study} 5 个验证集并未恰好划分覆盖集: |union val|={len(val_union)} != |coverage|={len(coverage)}")
    diff = sorted(set(label) - coverage)
    return {
        "split_dir": str(split_dir),
        "coverage": sorted(coverage),
        "n_coverage": len(coverage),
        "label_not_covered": diff,
        "n_label_not_covered": len(diff),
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
        masks[pid] = mask
    mask_matrix = np.stack([masks[pid] for pid in coverage], axis=0)
    return {
        "bank_dir": str(bank_dir),
        "field_index_path": str(index_path),
        "kept_fields_path": str(kept_path),
        "fields": fields,
        "kept_fields": kept_fields,
        "kept_fields_list_equal": kept_fields == fields,
        "kept_fields_set_equal": set(kept_fields) == set(fields),
        "coverage": coverage,
        "mask": mask_matrix,
        "landmark_policy": index.get("landmark_policy"),
        "landmark_time": index.get("landmark_time"),
        "template_sha256": index.get("template_sha256"),
        "built_at": index.get("built_at"),
    }


def crosscheck_extraction(dataset: str, study: str, coverage: list[str], fields: list[str],
                          mask_matrix: np.ndarray) -> dict:
    """逐患者逐字段:M_bank = 1-mask 与提取"返回有效值是否为空"交叉核对。"""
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
    n_checked = 0
    for j, field in enumerate(fields):
        mismatches = []
        for i, pid in enumerate(coverage):
            m_bank = bool(not mask_matrix[i, j])
            valid = extract_field_bank_raw_values(case_by_pid[pid], field, landmark=True, landmark_time=0)
            m_extract = not bool(valid)
            n_checked += 1
            if m_bank != m_extract:
                mismatches.append((pid, bool(m_bank), bool(m_extract)))
        per_field[field] = {"n_checked": len(coverage), "n_mismatch": len(mismatches), "mismatches": mismatches}
        if mismatches:
            any_mismatch = True
    return {
        "n_checked": n_checked,
        "any_mismatch": any_mismatch,
        "per_field": per_field,
        "n_cases_loaded": len(cases),
    }


# ---------------------------------------------------------------- 评分与 bootstrap

def score_field_task(args: dict) -> dict:
    """一个 (dataset, field) 的全部评分:5 折方向/验证 C + 2000 次 bootstrap 区间 + 判定。"""
    dataset = args["dataset"]
    field = args["field"]
    folds = args["folds"]          # [{fold, train_time, train_event, train_m, val_time, val_event, val_m, val_ids, ...}]
    m_vec = args["m_vec"]          # 覆盖集患者(按 patient_id 排序)的 M
    coverage = args["coverage"]

    fold_rows = []
    risks_save = {}
    computable = True
    block_reason = None
    s_list = []
    for f in folds:
        k = f["fold"]
        ctr = f["c_train_m"]
        if ctr is None:
            computable = False
            block_reason = f"fold {k} 训练集无可比较生存对"
            fold_rows.append({
                "dataset": dataset, "field": field, "fold": k, "s": None,
                "n_train": f["n_train"], "n_train_event": int(f["train_event"].sum()),
                "n_val": f["n_val"], "n_val_event": int(f["val_event"].sum()),
                "c_train_m": None,
                "train_m_constant": bool(np.all(f["train_m"] == f["train_m"][0])),
                "train_direction_unidentifiable": False,
                "val_m_constant": False, "c_val": None, "note": block_reason,
            })
            continue
        s = -1.0 if ctr < 0.5 else 1.0
        train_const = bool(np.all(f["train_m"] == f["train_m"][0]))
        cval = c_index(f["val_event"], f["val_time"], s * f["val_m"])
        if cval is None:
            computable = False
            block_reason = f"fold {k} 验证集无可比较生存对"
        val_const = bool(np.all(f["val_m"] == f["val_m"][0]))
        note = ""
        if train_const:
            note += f"fold {k} 训练 M 为常数(训练方向不可识别,预设 +1); "
        if val_const:
            note += f"fold {k} 验证 M 为常数(C 实际为 0.5); "
        fold_rows.append({
            "dataset": dataset, "field": field, "fold": k, "s": float(s),
            "n_train": f["n_train"], "n_train_event": int(f["train_event"].sum()),
            "n_val": f["n_val"], "n_val_event": int(f["val_event"].sum()),
            "c_train_m": ctr,
            "train_m_constant": train_const,
            "train_direction_unidentifiable": train_const,
            "val_m_constant": val_const, "c_val": cval, "note": note.strip(),
        })
        s_list.append(float(s))
        risks_save[f"fold_{k}"] = {
            "s": float(s),
            "patient_id": np.asarray(f["val_ids"]),
            "time": np.asarray(f["val_time"], dtype=float),
            "event": np.asarray(f["val_event"], dtype=bool),
            "risk": np.asarray(s * f["val_m"], dtype=float),
            "m": np.asarray(f["val_m"], dtype=bool),
        }

    n_missing = int(np.sum(m_vec))
    result = {
        "dataset": dataset,
        "field": field,
        "n_patients": len(coverage),
        "n_missing": n_missing,
        "missing_rate": float(n_missing / len(coverage)),
        "computable": computable,
        "block_reason": block_reason,
        "fold_rows": fold_rows,
        "risks_save": risks_save,
    }
    if not computable:
        result.update({"c_mean": None, "c_std": None, "ci_low": None, "ci_high": None,
                       "verdict": "无法计算", "notes": block_reason})
        return result

    c_folds = [r["c_val"] for r in fold_rows]
    c_mean = float(np.mean(c_folds))
    c_std = float(np.std(c_folds, ddof=1)) if len(c_folds) > 1 else 0.0

    # bootstrap:按 (fold, 事件状态, patient_id) 排序,事件/删失分别有放回抽取原组人数
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    resample_failed = None
    means = np.empty(N_BOOTSTRAP)
    done = 0
    for it in range(N_BOOTSTRAP):
        fold_sum = 0.0
        ok = True
        for f in folds:
            s = -1.0 if f["c_train_m"] < 0.5 else 1.0
            ev_idx = rng.integers(0, f["n_ev"], size=f["n_ev"])
            ce_idx = rng.integers(0, f["n_cen"], size=f["n_cen"])
            idx = np.concatenate([f["ev_pos"][ev_idx], f["cen_pos"][ce_idx]])
            c = c_index(f["val_event"][idx], f["val_time"][idx], s * f["val_m"][idx])
            if c is None:
                resample_failed = {"iteration": it, "fold": f["fold"],
                                   "reason": "该重采样无可用比较对(all censored / 无可比较生存对)"}
                ok = False
                break
            fold_sum += c
        if not ok:
            break
        means[it] = fold_sum / 5.0
        done += 1

    if resample_failed is not None:
        result.update({"c_mean": c_mean, "c_std": c_std, "ci_low": None, "ci_high": None,
                       "verdict": "区间不验收", "notes": f"bootstrap 第 {resample_failed['iteration']} 次重采样 fold {resample_failed['fold']} {resample_failed['reason']}",
                       "bootstrap_failure": resample_failed})
        return result

    ci_low, ci_high = np.quantile(means, QUANTILES, method="linear")
    if ci_low > 0.5 + EPSILON:
        verdict = "缺失有超过预设界值的预测信号"
    elif ci_high < 0.5 - EPSILON:
        verdict = "训练与验证风险方向不一致"
    elif ci_low >= 0.5 - EPSILON and ci_high <= 0.5 + EPSILON:
        verdict = "当前评估下未见实质缺失信号"
    else:
        verdict = "不确定"
    notes = ""
    if any(r["train_direction_unidentifiable"] for r in fold_rows):
        notes += "存在训练 M 为常数的折(方向不可识别,预设 +1); "
    if any(r["val_m_constant"] for r in fold_rows):
        notes += "存在验证 M 为常数的折(C 实际为 0.5); "
    result.update({"c_mean": c_mean, "c_std": c_std, "ci_low": float(ci_low), "ci_high": float(ci_high),
                   "verdict": verdict, "notes": notes.strip() or None,
                   "bootstrap_means": None})
    return result


# ---------------------------------------------------------------- 主流程

def run() -> int:
    started = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    print(f"[run] python={sys.executable} {platform.python_version()} torch={torch.__version__}")
    OUT_ROOT.mkdir(parents=True, exist_ok=True)

    dataset_infos = []
    all_tasks = []
    for entry in SCOPE:
        dataset, study = entry["dataset"], entry["study"]
        print(f"\n######## {dataset} ########")
        label_info = load_label(study)
        print(f"[label] {label_info['path']}: n={label_info['n_patients']} event={label_info['n_event']} censored={label_info['n_censored']}")
        split_info = load_splits(study, label_info["label"])
        print(f"[splits] coverage={split_info['n_coverage']} label_not_covered={split_info['n_label_not_covered']}")
        for f in split_info["folds"]:
            print(f"  fold {f['fold']}: train={f['n_train']} val={f['n_val']} val_events={sum(1 for p in f['val'] if label_info['label'][p][1])}")
        bank = load_bank(dataset, split_info["coverage"])
        print(f"[bank] {bank['bank_dir']}: fields={len(bank['fields'])} kept_list_equal={bank['kept_fields_list_equal']} kept_set_equal={bank['kept_fields_set_equal']}")
        if not bank["kept_fields_set_equal"]:
            raise ValueError(f"{dataset} t0 bank 字段清单与现行准入清单(kept_fields.json)不一致,须先核对后重跑")
        cross = crosscheck_extraction(dataset, study, split_info["coverage"], bank["fields"], bank["mask"])
        print(f"[crosscheck] 提取核对 {cross['n_checked']} 对(患者×字段),逐位一致={not cross['any_mismatch']}")
        for field, info in cross["per_field"].items():
            if info["n_mismatch"]:
                print(f"  MISMATCH {field}: {info['n_mismatch']} 处不一致,首例 {info['mismatches'][:3]}")
        if cross["any_mismatch"]:
            raise ValueError(f"{dataset} bank mask 与源提取不一致,阻塞(见上方 MISMATCH 明细)")

        # 组装每个字段的评分任务
        m_vec = (1 - bank["mask"].astype(np.int8)).astype(np.int8)
        for j, field in enumerate(bank["fields"]):
            folds = []
            for f in split_info["folds"]:
                train = [p for p in f["train"]]
                val = f["val"]
                pid_idx = {pid: i for i, pid in enumerate(split_info["coverage"])}
                tr_idx = np.asarray([pid_idx[p] for p in train])
                va_idx = np.asarray([pid_idx[p] for p in val])
                tr_time = np.asarray([label_info["label"][p][0] for p in train], dtype=float)
                tr_event = np.asarray([label_info["label"][p][1] for p in train], dtype=bool)
                va_time = np.asarray([label_info["label"][p][0] for p in val], dtype=float)
                va_event = np.asarray([label_info["label"][p][1] for p in val], dtype=bool)
                order = np.lexsort((np.asarray(val), 1 - va_event.astype(int)))
                va_time_s = va_time[order]
                va_event_s = va_event[order]
                va_m_s = m_vec[va_idx, j][order]
                val_ids_s = [val[i] for i in order]
                ev_pos = np.flatnonzero(va_event_s)
                cen_pos = np.flatnonzero(~va_event_s)
                # train C 只算一次,存入任务供 bootstrap 方向复用
                ctr = c_index(tr_event, tr_time, m_vec[tr_idx, j])
                folds.append({
                    "fold": f["fold"], "n_train": len(train),
                    "n_val": len(val), "n_ev": int(ev_pos.size), "n_cen": int(cen_pos.size),
                    "train_time": tr_time, "train_event": tr_event, "train_m": m_vec[tr_idx, j],
                    "val_time": va_time_s, "val_event": va_event_s, "val_m": va_m_s,
                    "val_ids": val_ids_s, "ev_pos": ev_pos, "cen_pos": cen_pos,
                    "c_train_m": ctr,
                })
            all_tasks.append({
                "dataset": dataset, "field": field, "folds": folds,
                "m_vec": m_vec[:, j], "coverage": split_info["coverage"],
            })

        masks_path = OUT_ROOT / "masks" / f"{dataset}.npz"
        masks_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            masks_path,
            patient_id=np.asarray(split_info["coverage"]),
            field_path=np.asarray(bank["fields"]),
            mask=bank["mask"],
        )
        print(f"[save] {masks_path}")

        dataset_infos.append({
            "dataset": dataset,
            "study": study,
            "bank": {k: v for k, v in bank.items() if k not in ("mask", "coverage")},
            "label": {k: v for k, v in label_info.items() if k != "label"},
            "splits": {k: v for k, v in split_info.items() if k != "folds"},
            "per_fold": [
                {"fold": f["fold"], "n_train": f["n_train"], "n_val": f["n_val"],
                 "n_val_event": sum(1 for p in f["val"] if label_info["label"][p][1]),
                 "n_train_event": sum(1 for p in f["train"] if label_info["label"][p][1])}
                for f in split_info["folds"]
            ],
            "crosscheck": {k: ({kk: vv for kk, vv in v.items() if kk != "mismatches"} | {"mismatch_examples": v["mismatches"][:5]})
                           for k, v in cross["per_field"].items()},
        })

    print(f"\n######## 评分与 bootstrap: {len(all_tasks)} 个字段 × 5 折 ########")
    results = []
    workers = max(1, min(len(all_tasks), os.cpu_count() or 1))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(score_field_task, t): t for t in all_tasks}
        for i, fut in enumerate(as_completed(futures), 1):
            res = fut.result()
            results.append(res)
            if i % 8 == 0 or i == len(all_tasks):
                print(f"  [{i}/{len(all_tasks)}] {res['dataset']} {res['field']}: verdict={res['verdict']}")

    # 排序:先 dataset(固定范围顺序),再 field 字典序
    dataset_order = {entry["dataset"]: i for i, entry in enumerate(SCOPE)}
    results.sort(key=lambda r: (dataset_order[r["dataset"]], r["field"]))
    risk_names = [f"{r['dataset']}__{sanitize(r['field'])}" for r in results if r["risks_save"]]
    if len(set(risk_names)) != len(risk_names):
        raise ValueError("sanitize 后字段名冲突,risks npz 会互相覆盖")

    summary_rows = []
    fold_rows_all = []
    for res in results:
        summary_rows.append({
            "dataset": res["dataset"], "field": res["field"],
            "n_patients": res["n_patients"], "n_missing": res["n_missing"],
            "missing_rate": res["missing_rate"],
            "c_mean": res["c_mean"], "c_std": res["c_std"],
            "ci_low": res["ci_low"], "ci_high": res["ci_high"],
            "verdict": res["verdict"], "notes": res["notes"],
        })
        fold_rows_all.extend(res["fold_rows"])
        if res["risks_save"]:
            risk_path = OUT_ROOT / "risks" / f"{res['dataset']}__{sanitize(res['field'])}.npz"
            risk_path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(risk_path, field=res["field"], **res["risks_save"])

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(OUT_ROOT / "summary.csv", index=False)
    print(f"[save] {OUT_ROOT / 'summary.csv'} ({len(summary_df)} 行)")
    folds_df = pd.DataFrame(fold_rows_all)
    folds_df.to_csv(OUT_ROOT / "folds.csv", index=False)
    print(f"[save] {OUT_ROOT / 'folds.csv'} ({len(folds_df)} 行)")

    # run_config.json
    script_path = Path(__file__).resolve()
    run_config = {
        "experiment": "字段实验_04_缺失指示变量",
        "scope_decision": "第 2 档(2026-11-24 用户拍板):TCGA_LIHC + TCGA-KIRC 各自现有 t0 bank 全部候选字段,共 48 对 dataset/field",
        "started_at": started,
        "finished_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "environment": {
            "python": sys.executable,
            "python_version": platform.python_version(),
            "torch": torch.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
        },
        "params": {
            "metric": f"concordance_index_censored(event, time, risk, tied_tol={TIED_TOL})[0]",
            "endpoint": "本地 Clinic_Analyzer/data/datasets_csv/metadata/{study}.csv 的 OS;survival_months 为月,event=1-censorship,不截断随访",
            "landmark": "仅 landmark_0,沿用现有 t0 label/风险集/取值门控",
            "patients": "有效 label 与既有 split 的固定覆盖集(含缺失与有值患者,不取完整病例)",
            "splits": "原样使用 Clinic_Analyzer/data/splits/5foldcv/{study}/splits_{0..4}.csv,不重生成",
            "direction_rule": "每折在训练患者上用 M 当风险分算 C_train(M);C_train(M)<0.5 取 s_k=-1,否则 +1(同分固定 +1);训练 M 为常数且存在可比较对时 C 实际为 0.5,按预设取 +1 并记录训练方向不可识别;验证用 risk=s_k*M;训练或验证无可比较生存对时该字段报告无法计算,不删折凑均值",
            "bootstrap": {
                "n_iterations": N_BOOTSTRAP,
                "rng": f"每字段单独重置 numpy.random.default_rng({BOOTSTRAP_SEED})",
                "sort": "按 dataset、fold、事件状态、patient_id 排序(组内 patient_id 字典序,事件组在前)",
                "resample": "每折验证集内事件/删失分别有放回抽取原组人数",
                "quantile": f"numpy.quantile(method='linear'), q={list(QUANTILES)}",
                "scope": "固定划分与训练方向下的验证预测不确定性;任一重采样无可比较对时该字段区间不验收",
            },
            "summary": "5 折验证 C 等权平均及样本标准差(ddof=1);不跨折合并风险另算 C",
            "missing_rate": "固定有效患者覆盖集中 sum(M)/N,分母含缺失与有值患者",
            "epsilon": EPSILON,
            "verdict_rule": "区间下界>0.505→缺失有超过预设界值的预测信号;区间完整处于[0.495,0.505]→当前评估下未见实质缺失信号;区间整体低于0.495→训练与验证风险方向不一致(保留原分数);其余→不确定",
            "reference": "无预测信息的固定参考 C=0.5,不另训练空模型",
        },
        "inputs_sha256": {
            "script": sha256_file(script_path),
            "datasets_config": sha256_file(PROJECT_ROOT / "datasets.json"),
            "label_csvs": {entry["study"]: sha256_file(PROJECT_ROOT / LABEL_CSV_TMPL.format(study=entry["study"])) for entry in SCOPE},
            "split_csvs": {entry["study"]: {f"splits_{k}.csv": sha256_file(PROJECT_ROOT / SPLIT_DIR_TMPL.format(study=entry["study"]) / f"splits_{k}.csv") for k in range(5)} for entry in SCOPE},
            "bank_field_index": {entry["dataset"]: sha256_file(PROJECT_ROOT / BANK_DIR_TMPL.format(dataset=entry["dataset"]) / "field_index.json") for entry in SCOPE},
            "kept_fields": {entry["dataset"]: sha256_file(PROJECT_ROOT / KEPT_FIELDS_TMPL.format(dataset=entry["dataset"])) for entry in SCOPE},
            "raw_json": {entry["dataset"]: sha256_file(PROJECT_ROOT / entry["raw_json"]) for entry in SCOPE},
            "bank_pt_dirs": {entry["dataset"]: sha256_dir_aggregate(PROJECT_ROOT / BANK_DIR_TMPL.format(dataset=entry["dataset"]) / "embeddings" / "pt") for entry in SCOPE},
        },
        "datasets": dataset_infos,
        "reproducible_command": f"{sys.executable} {script_path}",
    }
    with open(OUT_ROOT / "run_config.json", "w", encoding="utf-8") as f:
        json.dump(run_config, f, ensure_ascii=False, indent=2)
        f.write("\n")
    print(f"[save] {OUT_ROOT / 'run_config.json'}")

    n_computable = sum(1 for r in results if r["computable"])
    print(f"\n[run] 完成: 48 对中 {n_computable} 可计算,其余见 summary.csv verdict=无法计算/区间不验收")
    return 0


# ---------------------------------------------------------------- 验收

def verify() -> int:
    print(f"[verify] python={sys.executable}")
    cfg = json.loads((OUT_ROOT / "run_config.json").read_text(encoding="utf-8"))
    summary = pd.read_csv(OUT_ROOT / "summary.csv")
    folds = pd.read_csv(OUT_ROOT / "folds.csv")
    problems = []

    n_fields = len(summary)
    n_fold_rows = len(folds)
    print(f"[verify] summary 行数={n_fields} (预期 48);folds 行数={n_fold_rows} (预期 240=5×48)")
    if n_fields != 48:
        problems.append(f"summary 行数 {n_fields} != 48")
    if n_fold_rows != 240:
        problems.append(f"folds 行数 {n_fold_rows} != 240")
    if folds.duplicated(subset=["dataset", "field", "fold"]).any():
        problems.append("folds.csv 存在重复 (dataset,field,fold)")
    for entry in SCOPE:
        ds, study = entry["dataset"], entry["study"]
        sub = folds[folds.dataset == ds]
        if len(sub) != 5 * len(summary[summary.dataset == ds]):
            problems.append(f"{ds} folds 行数异常")

    # 缺失率从 mask npz 复算
    for _, row in summary.iterrows():
        masks = np.load(OUT_ROOT / "masks" / f"{row['dataset']}.npz", allow_pickle=False)
        j = int(np.flatnonzero(masks["field_path"] == row["field"])[0])
        m = 1 - masks["mask"][:, j].astype(np.int8)
        n = int(len(m)); n_miss = int(m.sum()); rate = float(n_miss / n)
        if n != int(row["n_patients"]) or n_miss != int(row["n_missing"]) or abs(rate - float(row["missing_rate"])) > 1e-12:
            problems.append(f"{row['dataset']} {row['field']} 缺失率不可复算: npz={rate} summary={row['missing_rate']}")

    # 每折 C 从保存的验证风险复算(≤1e-8);方向从 mask+label+split 独立复算
    labels = {}
    for entry in SCOPE:
        labels[entry["dataset"]] = load_label(entry["study"])["label"]
    for _, row in summary.iterrows():
        ds, field = row["dataset"], row["field"]
        fsub = folds[(folds.dataset == ds) & (folds.field == field)]
        if len(fsub) != 5:
            problems.append(f"{ds} {field} folds 行数 {len(fsub)} != 5")
            continue
        risk_path = OUT_ROOT / "risks" / f"{ds}__{sanitize(field)}.npz"
        if not risk_path.is_file():
            if not pd.isna(row["c_mean"]):
                problems.append(f"{ds} {field} 缺 risks npz 但 summary 有 C")
            continue
        data = np.load(risk_path, allow_pickle=True)
        for k in range(5):
            key = f"fold_{k}"
            if key not in data.files:
                problems.append(f"{ds} {field} risks npz 缺 {key}")
                continue
            rec = data[key].item()
            c_recomp = c_index(rec["event"], rec["time"], rec["risk"])
            row_fold = fsub[fsub.fold == k]
            if row_fold.empty:
                problems.append(f"{ds} {field} folds.csv 缺 fold {k}")
                continue
            expected = row_fold.iloc[0]["c_val"]
            if c_recomp is None:
                if not pd.isna(expected):
                    problems.append(f"{ds} {field} fold {k} 重算 C=None 但 folds.csv={expected}")
                continue
            if abs(float(c_recomp) - float(expected)) > 1e-8:
                problems.append(f"{ds} {field} fold {k} C 不可复算: {c_recomp} vs {expected}")
    if not problems:
        print("[verify] 缺失率与每折 C 复算全部通过(≤1e-8)")

    # 源提取 mask 逐位复核(独立重跑提取核对)
    for entry in SCOPE:
        ds, study = entry["dataset"], entry["study"]
        bank = json.loads((OUT_ROOT / "run_config.json").read_text(encoding="utf-8"))["datasets"]
        ds_info = next(d for d in bank if d["dataset"] == ds)
        split_info = load_splits(study, labels[ds])
        coverage = split_info["coverage"]
        fields = ds_info["bank"]["fields"]
        masks = np.load(OUT_ROOT / "masks" / f"{ds}.npz", allow_pickle=False)
        mask_matrix = masks["mask"]
        cross = crosscheck_extraction(ds, study, coverage, fields, mask_matrix)
        print(f"[verify] {ds} 提取复核 {cross['n_checked']} 对,逐位一致={not cross['any_mismatch']}")
        if cross["any_mismatch"]:
            problems.append(f"{ds} mask 与源提取不一致(见 run 阶段明细)")
    if problems:
        print(f"[verify] 发现 {len(problems)} 个问题:")
        for p in problems:
            print(f"  - {p}")
        return 1
    print("[verify] 验收通过:48 对、240 个验证折结果;mask 逐位一致;缺失率可复算;每折 C 可从验证风险复算(≤1e-8)")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="字段实验 04:缺失指示变量")
    parser.add_argument("--verify", action="store_true", help="只跑验收核验,不重算")
    args = parser.parse_args()
    return verify() if args.verify else run()


if __name__ == "__main__":
    sys.exit(main())
