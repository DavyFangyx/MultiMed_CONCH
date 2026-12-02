#!/usr/bin/env python3
"""Exp01-ext11:缺失代理信号全癌种扩展(档 B = 12 个 OS 主集 × 268 个 t0 bank 字段)。

计划文档(唯一权威口径,2026-12-01 用户拍板):
  experiments/Exp01_临床字段效应与癌种差异/Exp01-ext11_缺失代理信号全癌种扩展.md

范围:数据集派生自 src/common/patient_set.py::main_datasets_by_label_events(100)
(不硬编码),12 个 OS 主集 × 各自 t0 bank 全部字段 = 268 对 (dataset, field),
每对 5 折 → 1340 个验证折结果。PAAD 为泄露排除后的 31 字段 bank。
特有字段专项:12 主集口径 36 个(只出现在 1 个数据集 bank 的字段),全部出图。

方法二(完全沿用 ext03 口径,scripts/field_signal_04_missingness.py 为只读参考):
  M = 1 − t0 bank mask;不训练 MLP;landmark_0;5 折;训练折定方向 s_k(同分 +1,
  训练常数折预设 +1 并记录);2000 次患者级 bootstrap(每字段 rng(0)、quantile
  linear);ε=0.005;常数 M 折按口径记录不填 0.5 冒充;覆盖集与既有 split 原样;
  指标 concordance_index_censored(tied_tol=1e-8)[0];5 折等权 C±sd 与 95% 区间。

方法一(新增):覆盖集按 M=0/M=1 两组 KM + sksurv.compare.compare_survival
(返回 (chi2, pvalue));方向 = 缺失组 O−E 自算(两样本 log-rank 同分口径,
O−E>0 → 缺失→风险更高);任一组患者 <5 或 M 恒定 → "组退化不适用";
多重比较报原始 p 与 BH-FDR q(Bonferroni 不做)。

交叉判定(计划文档表格):方法二有信号(CI 下界 > 0.505)且 log-rank p<0.05 且
方向一致 = 强证据;单方法 = 弱证据;负方向如实报告不翻转。

运行环境:SurvPGC env python;纯 CPU,不训练任何模型,不碰 GPU。
产物只写 results/field_signal/Exp01_field_effects/extensions/ext03_missingness/extension_all_datasets/
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import re
import sys
import textwrap
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC = PROJECT_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sksurv.compare import compare_survival
from sksurv.metrics import concordance_index_censored
from sksurv.nonparametric import kaplan_meier_estimator

from common.clinical_io import load_clinical_cases
from common.datasets import get_dataset_clinic_files, get_dataset_project_ids, load_dataset_configs
from common.patient_set import display_to_study, main_datasets_by_label_events, restrict_cases_to_label_patients
from discovery.field_bank import extract_field_bank_raw_values

CJK_TTC = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
CJK_FACE = "Noto Sans CJK SC"


def setup_cjk_font():
    """KM 图含中文标注:从系统 Noto TTC 提取 SC face 到 matplotlib 缓存并注册。"""
    from matplotlib import font_manager

    loaded = {f.name for f in font_manager.fontManager.ttflist if "CJK" in f.name}
    if CJK_FACE in loaded:
        plt.rcParams["font.family"] = [CJK_FACE, "DejaVu Sans"]
        plt.rcParams["axes.unicode_minus"] = False
        return
    cache = matplotlib.get_cachedir()
    out = os.path.join(cache, "NotoSansCJKsc-Regular.otf")
    if not os.path.exists(out):
        if not os.path.exists(CJK_TTC):
            raise FileNotFoundError(f"系统 CJK 字体不存在: {CJK_TTC}")
        from fontTools.ttLib import TTCollection

        coll = TTCollection(CJK_TTC, lazy=True)
        for f in coll.fonts:
            nm = f["name"].getDebugName(4) or ""
            if nm == CJK_FACE:
                f.save(out)
                break
        else:
            raise RuntimeError(f"{CJK_TTC} 中未找到 {CJK_FACE} face")
    font_manager.fontManager.addfont(out)
    plt.rcParams["font.family"] = [CJK_FACE, "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

OUT_ROOT = PROJECT_ROOT / "results" / "field_signal" / "Exp01_field_effects" / "extensions" / "ext03_missingness" / "extension_all_datasets"

BANK_DIR_TMPL = "outputs/{dataset}/field_bank/prompt/landmark_0"
KEPT_FIELDS_TMPL = "rawdata_stats/{dataset}/landmark_0/kept_fields.json"
FIELD_STATS_TMPL = "rawdata_stats/{dataset}/landmark_0/field_stats.csv"
PAAD_FIELD_STATS = "z_notes/backup/paad_leak_fix_20261126/rawdata_stats_landmark_0/field_stats.csv"
LABEL_CSV_TMPL = "Clinic_Analyzer/data/datasets_csv/metadata/{study}.csv"
SPLIT_DIR_TMPL = "Clinic_Analyzer/data/splits/5foldcv/{study}"

TIED_TOL = 1e-8
N_BOOTSTRAP = 2000
BOOTSTRAP_SEED = 0
EPSILON = 0.005
QUANTILES = (0.025, 0.975)
LOGRANK_P_THRESHOLD = 0.05
DEGENERATE_GROUP_MIN = 5

# 计划文档 §3 的 12 主集口径特有字段清单(36 个),供运行/验收交叉核对。
EXPECTED_SPECIFIC = {
    "TCGA-BLCA": [
        "diagnoses[].pathology_details[].extracapsular_extension_present",
        "exposures[].age_at_onset",
        "exposures[].occupation_type",
        "family_histories[].relationship_type",
    ],
    "TCGA-HNSC": [
        "diagnoses[].ajcc_clinical_m",
        "diagnoses[].ajcc_clinical_n",
        "diagnoses[].ajcc_clinical_stage",
        "diagnoses[].pathology_details[].extranodal_extension",
        "diagnoses[].pathology_details[].lymph_node_dissection_method",
        "diagnoses[].pathology_details[].lymph_node_dissection_site",
        "diagnoses[].pathology_details[].margin_status",
        "diagnoses[].pathology_details[].perineural_invasion_present",
        "exposures[].alcohol_days_per_week",
        "exposures[].alcohol_drinks_per_day",
    ],
    "TCGA-LAML": [
        "diagnoses[].calgb_risk_group",
        "diagnoses[].fab_morphology_code",
        "follow_ups[].molecular_tests[].antigen",
        "follow_ups[].molecular_tests[].chromosome",
        "follow_ups[].molecular_tests[].gene_symbol",
        "follow_ups[].molecular_tests[].molecular_analysis_method",
        "follow_ups[].molecular_tests[].second_gene_symbol",
        "follow_ups[].molecular_tests[].variant_type",
    ],
    "TCGA-OV": ["diagnoses[].figo_stage"],
    "TCGA-PAAD": [
        "diagnoses[].pathology_details[].tumor_largest_dimension_diameter",
        "diagnoses[].tumor_grade_category",
        "exposures[].alcohol_intensity",
    ],
    "TCGA-SKCM": ["diagnoses[].melanoma_known_primary"],
    "TCGA-STAD": ["diagnoses[].pathology_details[].consistent_pathology_review"],
    "TCGA_LIHC": [
        "diagnoses[].child_pugh_classification",
        "diagnoses[].ishak_fibrosis_score",
        "diagnoses[].pathology_details[].vascular_invasion_type",
        "follow_ups[].molecular_tests[].blood_test_normal_range_lower",
        "follow_ups[].molecular_tests[].blood_test_normal_range_upper",
        "follow_ups[].molecular_tests[].test_units",
        "follow_ups[].other_clinical_attributes[].risk_factors",
        "follow_ups[].other_clinical_attributes[].viral_hepatitis_serology_tests",
    ],
}


# ---------------------------------------------------------------- 工具函数

def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def sha256_dir_aggregate(dir_path: Path) -> dict:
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
    try:
        return float(concordance_index_censored(
            np.asarray(event, dtype=bool), np.asarray(time, dtype=float),
            np.asarray(risk, dtype=float), tied_tol=TIED_TOL)[0])
    except ValueError:
        return None


def derive_scope() -> list[dict]:
    """12 个 OS 主集:main_datasets_by_label_events(100) 派生,不硬编码。"""
    datasets_cfg = load_dataset_configs(str(PROJECT_ROOT / "datasets.json"))
    scope = []
    for dataset in main_datasets_by_label_events(100):
        study = display_to_study(dataset)
        clinic_files = get_dataset_clinic_files(dataset, datasets_cfg)
        scope.append({
            "dataset": dataset,
            "study": study,
            "raw_json": clinic_files[0],
        })
    return scope


def bh_fdr(pvals: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg FDR q(p 升序 × n / rank,再单调化)。"""
    p = np.asarray(pvals, dtype=float)
    n = len(p)
    if n == 0:
        return p
    order = np.argsort(p, kind="stable")
    ranks = np.empty(n)
    ranks[order] = np.arange(1, n + 1)
    q = p * n / ranks
    q_sorted = q[order]
    q_sorted = np.minimum.accumulate(q_sorted[::-1])[::-1]
    out = np.empty(n)
    out[order] = q_sorted
    return out


# ---------------------------------------------------------------- 输入加载与核验(沿用 ext03)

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
        raise ValueError(f"{path} 时间或标签非法: {bad_ids[:20]} ... 共 {int(bad.sum())}")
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


def load_bank_stats(dataset: str) -> dict:
    """bank 全量口径缺失率来源: field_stats.csv(PAAD 用泄露排除修复备份)。"""
    rel = PAAD_FIELD_STATS if dataset == "TCGA-PAAD" else FIELD_STATS_TMPL.format(dataset=dataset)
    path = PROJECT_ROOT / rel
    if not path.is_file():
        raise FileNotFoundError(f"field_stats.csv 不存在: {path}")
    df = pd.read_csv(path)
    if "field_path" not in df.columns or "missing_rate" not in df.columns:
        raise ValueError(f"{path} 缺少 field_path 或 missing_rate 列")
    rates = {}
    for _, row in df.iterrows():
        f = str(row["field_path"])
        raw = str(row["missing_rate"]).strip()
        if raw.endswith("%"):
            raw = raw[:-1]
        try:
            rate = float(raw) / 100.0
        except ValueError:
            raise ValueError(f"{path} {f} missing_rate 无法解析: {row['missing_rate']!r}")
        rates[f] = rate
    return {"path": str(path), "missing_rate": rates}


def crosscheck_extraction(dataset: str, study: str, coverage: list[str], fields: list[str],
                          mask_matrix: np.ndarray) -> dict:
    """逐患者逐字段:M_bank = 1-mask 与提取"返回有效值是否为空"交叉核对(沿用 ext03)。"""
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


def compute_specific_fields(fields_by_dataset: dict) -> dict:
    """12 主集口径特有字段:只出现在 1 个数据集 bank 的字段。"""
    counter = Counter()
    for fields in fields_by_dataset.values():
        counter.update(set(fields))
    return {f for f, c in counter.items() if c == 1}


# ---------------------------------------------------------------- 方法一:log-rank 与 O−E

def logrank_missing(time: np.ndarray, event: np.ndarray, group: np.ndarray) -> dict:
    """覆盖集两样本 log-rank(M=0 vs M=1)+ 缺失组 O−E(两样本同分口径)。

    group=True 表示缺失(M=1)。任一组患者 < DEGENERATE_GROUP_MIN 或 M 恒定 →
    组退化不适用(不填 p 值)。chi2 与 sksurv.compare.compare_survival 同源;
    O−E 为缺失组"观察事件 − 期望事件",(O−E)²/V == chi2(已对 500 组随机
    数据验证相对误差 < 2e-12)。
    """
    g = np.asarray(group, dtype=bool)
    n = len(g)
    n_missing = int(g.sum())
    n_present = n - n_missing
    if n_missing < DEGENERATE_GROUP_MIN or n_present < DEGENERATE_GROUP_MIN:
        return {"chi2": None, "p": None, "oe": None, "v": None,
                "direction": None, "degenerate": "组退化不适用",
                "reason": f"任一组患者 <{DEGENERATE_GROUP_MIN}(缺失 {n_missing} / 有值 {n_present})"}
    if n_missing == 0 or n_present == 0:
        return {"chi2": None, "p": None, "oe": None, "v": None,
                "direction": None, "degenerate": "组退化不适用",
                "reason": "M 在该覆盖集上恒定"}
    y = np.array([(bool(e), float(t)) for t, e in zip(time, event)],
                 dtype=[("event", bool), ("time", float)])
    chi2, p = compare_survival(y, g.astype(int))
    chi2 = float(chi2)
    p = float(p)
    t = np.asarray(time, dtype=float)
    e = np.asarray(event, dtype=bool)
    order = np.argsort(t, kind="stable")
    t, e, g = t[order], e[order], g[order]
    o_sum = 0.0
    e_sum = 0.0
    v_sum = 0.0
    i = 0
    while i < n:
        j = i
        while j < n and t[j] == t[i]:
            j += 1
        d = int(e[i:j].sum())
        if d > 0:
            n_at = n - i
            n1_at = int(g[i:].sum())
            o_sum += int((e[i:j] & g[i:j]).sum())
            e_sum += d * (n1_at / n_at)
            if n_at > 1:
                v_sum += n1_at * (n_at - n1_at) * d * (n_at - d) / (n_at * n_at * (n_at - 1))
        i = j
    oe = o_sum - e_sum
    if v_sum > 0:
        chi2_manual = (oe ** 2) / v_sum
        rel = abs(chi2 - chi2_manual) / max(chi2, 1e-12)
        if rel > 1e-4:
            raise RuntimeError(f"O−E 手工口径与 sksurv chi2 不一致: {chi2} vs {chi2_manual} (rel {rel})")
    direction = 0 if oe == 0 else (1 if oe > 0 else -1)
    return {"chi2": chi2, "p": p, "oe": float(oe), "v": float(v_sum),
            "direction": direction, "degenerate": None, "reason": None}


# ---------------------------------------------------------------- 方法二:ext03 评分(bootstrap 口径逐行沿用)

def score_field_task(args: dict) -> dict:
    """一个 (dataset, field) 的全部评分:5 折方向/验证 C + 2000 次 bootstrap + 方法一 + 交叉判定。"""
    dataset = args["dataset"]
    field = args["field"]
    folds = args["folds"]
    m_vec = args["m_vec"]
    coverage = args["coverage"]
    is_specific = args["is_specific"]
    missing_rate_bank = args["missing_rate_bank"]
    cov_time = args["cov_time"]
    cov_event = args["cov_event"]

    fold_rows = []
    risks_save = {}
    computable = True
    block_reason = None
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
        "is_specific": bool(is_specific),
        "missing_rate_bank": float(missing_rate_bank),
        "n_patients": len(coverage),
        "n_missing": n_missing,
        "missing_rate_coverage": float(n_missing / len(coverage)),
        "computable": computable,
        "block_reason": block_reason,
        "fold_rows": fold_rows,
        "risks_save": risks_save,
    }

    # 方法一:覆盖集 log-rank + O−E 方向
    lr = logrank_missing(cov_time, cov_event, m_vec)
    result.update({
        "logrank_chi2": lr["chi2"], "logrank_p": lr["p"], "logrank_oe": lr["oe"],
        "logrank_v": lr["v"], "km_direction": lr["direction"], "km_degenerate": lr["degenerate"],
        "km_degenerate_reason": lr["reason"],
    })

    if not computable:
        result.update({"c_mean": None, "c_std": None, "ci_low": None, "ci_high": None,
                       "verdict": "无法计算", "notes": block_reason,
                       "cross_verdict": _cross_verdict(None, False, lr)})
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
                       "bootstrap_failure": resample_failed,
                       "cross_verdict": _cross_verdict(None, False, lr)})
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
    if lr["degenerate"]:
        notes += f"方法一:{lr['degenerate']}({lr['reason']}); "
    m2_signal = bool(ci_low is not None and ci_low > 0.5 + EPSILON)
    result.update({"c_mean": c_mean, "c_std": c_std, "ci_low": float(ci_low), "ci_high": float(ci_high),
                   "verdict": verdict, "notes": notes.strip() or None,
                   "cross_verdict": _cross_verdict(c_mean, m2_signal, lr),
                   "m2_direction": (0 if c_mean == 0.5 else (1 if c_mean > 0.5 else -1)),
                   "bootstrap_means": None})
    return result


def _cross_verdict(c_mean, m2_signal: bool, lr: dict) -> str:
    """计划文档交叉判定表。方法二方向 = sign(5 折等权 C − 0.5);一致 = 与 O−E 同号。"""
    m1_sig = bool(lr["p"] is not None and lr["p"] < LOGRANK_P_THRESHOLD)
    m2_dir = None if c_mean is None else (0 if c_mean == 0.5 else (1 if c_mean > 0.5 else -1))
    dir_consistent = bool(
        m1_sig and lr["direction"] is not None and lr["direction"] != 0
        and m2_dir is not None and m2_dir != 0 and m2_dir == lr["direction"]
    )
    if m2_signal and m1_sig and dir_consistent:
        return "强证据"
    if m2_signal:
        return "弱证据(方向存疑)"
    if m1_sig:
        return "弱证据(仅人群层)"
    return "无信号"


# ---------------------------------------------------------------- KM 出图

def draw_km_axes(ax, field, m_vec, time, event, lr, verdict, cross_verdict):
    """在一组 axes 上画 M=0/M=1 两组 KM 曲线(组人数 <1 不画)与标注。"""
    for gval, label, color in ((0, "M=0 (present)", "#1f77b4"), (1, "M=1 (missing)", "#d62728")):
        sel = np.asarray(m_vec, dtype=bool) == bool(gval)
        n_g = int(sel.sum())
        if n_g == 0:
            continue
        t, s = kaplan_meier_estimator(np.asarray(event, dtype=bool)[sel], np.asarray(time, dtype=float)[sel])
        t_plot = np.concatenate([[0.0], np.asarray(t, dtype=float)])
        s_plot = np.concatenate([[1.0], np.asarray(s, dtype=float)])
        ax.step(t_plot, s_plot, where="post", color=color, linewidth=1.6, label=f"{label}, n={n_g}")
    ax.set_ylim(-0.03, 1.03)
    ax.set_xlabel("Time (months)")
    ax.set_ylabel("Survival probability")
    ax.set_title(textwrap.fill(str(field), 46), fontsize=7)
    lines = []
    if lr["degenerate"]:
        lines.append(f"log-rank: {lr['degenerate']}")
    else:
        lines.append(f"log-rank p={lr['p']:.4g}  chi2={lr['chi2']:.3f}")
        lines.append(f"missing O-E={lr['oe']:+.3f}  ({'missing=higher risk' if lr['direction'] == 1 else 'missing=lower risk' if lr['direction'] == -1 else 'O-E=0'})")
    lines.append(f"method2: {verdict}")
    lines.append(f"cross: {cross_verdict}")
    ax.text(0.02, 0.02, "\n".join(lines), transform=ax.transAxes, fontsize=6.2,
            va="bottom", ha="left",
            bbox=dict(boxstyle="round,pad=0.25", facecolor="white", alpha=0.75))
    if lr["degenerate"] is None:
        ax.legend(loc="upper right", fontsize=6.5, framealpha=0.85)
    else:
        ax.legend(loc="upper right", fontsize=6.5, framealpha=0.85)


def plot_pair_png(dataset: str, field: str, m_vec, time, event, lr, verdict, cross_verdict) -> Path:
    out = OUT_ROOT / "km_curves" / f"{dataset}__{sanitize(field)}.png"
    fig, ax = plt.subplots(figsize=(6.8, 5.0))
    draw_km_axes(ax, field, m_vec, time, event, lr, verdict, cross_verdict)
    fig.suptitle(f"{dataset}  {field}", fontsize=9)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(out, dpi=130)
    plt.close(fig)
    return out


def plot_specific_grid(dataset: str, fields: list[str], rows: list[dict]) -> Path:
    """该数据集全部特有字段合并小图集(一页 grid PDF)。"""
    out_dir = OUT_ROOT / "km_curves" / "specific"
    out = out_dir / f"{dataset}_grid.pdf"
    n = len(fields)
    cols = int(math.ceil(math.sqrt(n)))
    rows_n = int(math.ceil(n / cols))
    fig, axes = plt.subplots(rows_n, cols, figsize=(4.6 * cols, 3.1 * rows_n))
    axes = np.atleast_1d(axes).ravel()
    by_field = {r["field"]: r for r in rows}
    for ax, field in zip(axes, fields):
        r = by_field[field]
        draw_km_axes(ax, field, r["m_vec"], r["cov_time"], r["cov_event"],
                     r["lr"], r["verdict"], r["cross_verdict"])
        if r["constant_fold"]:
            ax.text(0.98, 0.98, "constant-fold recorded per ext03", transform=ax.transAxes,
                    fontsize=5.5, ha="right", va="top", color="#7f7f7f")
    for ax in axes[n:]:
        ax.axis("off")
    fig.suptitle(f"{dataset}  dataset-specific fields ({n})", fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(out)
    plt.close(fig)
    return out


# ---------------------------------------------------------------- 主流程

def run() -> int:
    started = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    print(f"[run] python={sys.executable} {platform.python_version()} torch={torch.__version__}")
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    setup_cjk_font()

    SCOPE = derive_scope()
    print(f"[scope] {len(SCOPE)} 个 OS 主集(events>=100): {[e['dataset'] for e in SCOPE]}")

    fields_by_dataset = {}
    dataset_infos = []
    all_tasks = []
    plot_rows = []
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
        fields_by_dataset[dataset] = bank["fields"]
        print(f"[bank] {bank['bank_dir']}: fields={len(bank['fields'])} kept_list_equal={bank['kept_fields_list_equal']} kept_set_equal={bank['kept_fields_set_equal']}")
        if not bank["kept_fields_set_equal"]:
            raise ValueError(f"{dataset} t0 bank 字段清单与现行准入清单(kept_fields.json)不一致,须先核对后重跑")
        stats = load_bank_stats(dataset)
        missing_stats = [f for f in bank["fields"] if f not in stats["missing_rate"]]
        if missing_stats:
            raise ValueError(f"{dataset} 字段在 field_stats.csv 无缺失率记录: {missing_stats}")
        print(f"[bank_stats] {stats['path']} (bank 口径缺失率)")
        cross = crosscheck_extraction(dataset, study, split_info["coverage"], bank["fields"], bank["mask"])
        print(f"[crosscheck] 提取核对 {cross['n_checked']} 对(患者×字段),逐位一致={not cross['any_mismatch']}")
        for field, info in cross["per_field"].items():
            if info["n_mismatch"]:
                print(f"  MISMATCH {field}: {info['n_mismatch']} 处不一致,首例 {info['mismatches'][:3]}")
        if cross["any_mismatch"]:
            raise ValueError(f"{dataset} bank mask 与源提取不一致,阻塞(见上方 MISMATCH 明细)")

        m_vec_all = (1 - bank["mask"].astype(np.int8)).astype(np.int8)
        cov_time = np.asarray([label_info["label"][p][0] for p in split_info["coverage"]], dtype=float)
        cov_event = np.asarray([label_info["label"][p][1] for p in split_info["coverage"]], dtype=bool)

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
                va_m_s = m_vec_all[va_idx, j][order]
                val_ids_s = [val[i] for i in order]
                ev_pos = np.flatnonzero(va_event_s)
                cen_pos = np.flatnonzero(~va_event_s)
                ctr = c_index(tr_event, tr_time, m_vec_all[tr_idx, j])
                folds.append({
                    "fold": f["fold"], "n_train": len(train),
                    "n_val": len(val), "n_ev": int(ev_pos.size), "n_cen": int(cen_pos.size),
                    "train_time": tr_time, "train_event": tr_event, "train_m": m_vec_all[tr_idx, j],
                    "val_time": va_time_s, "val_event": va_event_s, "val_m": va_m_s,
                    "val_ids": val_ids_s, "ev_pos": ev_pos, "cen_pos": cen_pos,
                    "c_train_m": ctr,
                })
            all_tasks.append({
                "dataset": dataset, "field": field, "folds": folds,
                "m_vec": m_vec_all[:, j], "coverage": split_info["coverage"],
                "is_specific": False,  # 主进程统一标定后覆盖
                "missing_rate_bank": stats["missing_rate"][field],
                "cov_time": cov_time, "cov_event": cov_event,
            })
            plot_rows.append({
                "dataset": dataset, "field": field,
                "m_vec": m_vec_all[:, j], "cov_time": cov_time, "cov_event": cov_event,
                "constant_fold": False,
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
            "bank_stats_path": stats["path"],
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

    # 特有字段标定(12 主集口径)
    specific_set = compute_specific_fields(fields_by_dataset)
    expected = {f for lst in EXPECTED_SPECIFIC.values() for f in lst}
    print(f"\n[specific] 计算得特有字段 {len(specific_set)} 个;计划文档清单 {len(expected)} 个;一致={specific_set == expected}")
    if specific_set != expected:
        only_calc = sorted(specific_set - expected)
        only_doc = sorted(expected - specific_set)
        raise ValueError(f"特有字段清单与计划文档不一致: 仅计算 {only_calc} / 仅文档 {only_doc}")
    for t in all_tasks:
        t["is_specific"] = t["field"] in specific_set

    print(f"\n######## 评分与 bootstrap: {len(all_tasks)} 个字段 × 5 折 ########")
    results = []
    workers = max(1, min(len(all_tasks), os.cpu_count() or 1))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(score_field_task, t): t for t in all_tasks}
        for i, fut in enumerate(as_completed(futures), 1):
            res = fut.result()
            results.append(res)
            if i % 16 == 0 or i == len(all_tasks):
                print(f"  [{i}/{len(all_tasks)}] {res['dataset']} {res['field']}: verdict={res['verdict']} cross={res['cross_verdict']}")

    dataset_order = {entry["dataset"]: i for i, entry in enumerate(SCOPE)}
    results.sort(key=lambda r: (dataset_order[r["dataset"]], r["field"]))
    risk_names = [f"{r['dataset']}__{sanitize(r['field'])}" for r in results if r["risks_save"]]
    if len(set(risk_names)) != len(risk_names):
        raise ValueError("sanitize 后字段名冲突,risks npz 会互相覆盖")

    # BH-FDR q:268 对中可测 log-rank 为一个 family
    p_all = np.asarray([r["logrank_p"] if r["logrank_p"] is not None else np.nan for r in results])
    measurable = ~np.isnan(p_all)
    q_all = np.full(len(results), np.nan)
    if measurable.any():
        q_all[measurable] = bh_fdr(p_all[measurable])
    for res, q in zip(results, q_all):
        res["fdr_q"] = (None if np.isnan(q) else float(q))

    # 常数折标记(供出图与 specific_fields.csv 标注)
    const_by = {}
    for res in results:
        const_by[(res["dataset"], res["field"])] = any(
            r["train_m_constant"] or r["val_m_constant"] for r in res["fold_rows"]
        )

    # 出图集:方法二有信号 ∪ log-rank p<0.05 ∪ 特有字段
    plot_set = set()
    for res in results:
        m2_signal = bool(res["ci_low"] is not None and res["ci_low"] > 0.5 + EPSILON)
        m1_sig = bool(res["logrank_p"] is not None and res["logrank_p"] < LOGRANK_P_THRESHOLD)
        if m2_signal or m1_sig or res["is_specific"]:
            plot_set.add((res["dataset"], res["field"]))
    print(f"\n[plots] 出图对 {len(plot_set)} 个(方法二有信号 ∪ p<0.05 ∪ 特有字段)")
    (OUT_ROOT / "km_curves" / "specific").mkdir(parents=True, exist_ok=True)

    # 写表格 + risks + 出图
    plot_rows_by_key = {(r["dataset"], r["field"]): r for r in plot_rows}
    summary_rows = []
    fold_rows_all = []
    specific_rows = []
    for res in results:
        summary_rows.append({
            "dataset": res["dataset"], "field": res["field"], "is_specific": res["is_specific"],
            "missing_rate_bank": res["missing_rate_bank"],
            "missing_rate_coverage": res["missing_rate_coverage"],
            "n_patients": res["n_patients"], "n_missing": res["n_missing"],
            "c_mean": res["c_mean"], "c_std": res["c_std"],
            "ci_low": res["ci_low"], "ci_high": res["ci_high"],
            "verdict": res["verdict"],
            "logrank_chi2": res["logrank_chi2"], "logrank_p": res["logrank_p"],
            "logrank_oe": res["logrank_oe"], "fdr_q": res["fdr_q"],
            "km_direction": (None if res["km_direction"] is None else str(res["km_direction"])),
            "cross_verdict": res["cross_verdict"],
            "notes": res["notes"],
        })
        for r in res["fold_rows"]:
            fold_rows_all.append({**r, "is_specific": res["is_specific"]})
        if res["is_specific"]:
            specific_rows.append({
                "dataset": res["dataset"], "field": res["field"],
                "missing_rate_bank": res["missing_rate_bank"],
                "missing_rate_coverage": res["missing_rate_coverage"],
                "n_patients": res["n_patients"], "n_missing": res["n_missing"],
                "c_mean": res["c_mean"], "c_std": res["c_std"],
                "ci_low": res["ci_low"], "ci_high": res["ci_high"],
                "verdict": res["verdict"],
                "logrank_chi2": res["logrank_chi2"], "logrank_p": res["logrank_p"],
                "fdr_q": res["fdr_q"],
                "km_direction": (None if res["km_direction"] is None else str(res["km_direction"])),
                "cross_verdict": res["cross_verdict"],
                "constant_fold_recorded": bool(const_by[(res["dataset"], res["field"])]),
                "notes": res["notes"],
            })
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
    specific_df = pd.DataFrame(specific_rows)
    specific_df.to_csv(OUT_ROOT / "specific_fields.csv", index=False)
    print(f"[save] {OUT_ROOT / 'specific_fields.csv'} ({len(specific_df)} 行)")

    n_plotted = 0
    for res in results:
        key = (res["dataset"], res["field"])
        if key not in plot_set:
            continue
        prow = plot_rows_by_key[key]
        lr = {"degenerate": res["km_degenerate"], "reason": res["km_degenerate_reason"],
              "p": res["logrank_p"], "chi2": res["logrank_chi2"], "oe": res["logrank_oe"],
              "direction": res["km_direction"]}
        plot_pair_png(res["dataset"], res["field"], prow["m_vec"], prow["cov_time"], prow["cov_event"],
                      lr, res["verdict"], res["cross_verdict"])
        n_plotted += 1
    print(f"[save] km_curves/*.png × {n_plotted}")

    for entry in SCOPE:
        dataset = entry["dataset"]
        spec_fields = sorted(EXPECTED_SPECIFIC.get(dataset, []))
        if not spec_fields:
            continue
        rows_for_grid = []
        for res in results:
            if res["dataset"] != dataset or res["field"] not in spec_fields:
                continue
            prow = plot_rows_by_key[(res["dataset"], res["field"])]
            rows_for_grid.append({
                "field": res["field"], "m_vec": prow["m_vec"],
                "cov_time": prow["cov_time"], "cov_event": prow["cov_event"],
                "lr": {"degenerate": res["km_degenerate"], "reason": res["km_degenerate_reason"],
                       "p": res["logrank_p"], "chi2": res["logrank_chi2"], "oe": res["logrank_oe"],
                       "direction": res["km_direction"]},
                "verdict": res["verdict"], "cross_verdict": res["cross_verdict"],
                "constant_fold": bool(const_by[(res["dataset"], res["field"])]),
            })
        out = plot_specific_grid(dataset, spec_fields, rows_for_grid)
        print(f"[save] {out} ({len(spec_fields)} 个特有字段)")

    # run_config.json
    script_path = Path(__file__).resolve()
    run_config = {
        "experiment": "Exp01-ext11_缺失代理信号全癌种扩展",
        "scope_decision": "档 B(2026-12-01 用户拍板):12 个 OS 主集(events>=100,main_datasets_by_label_events(100) 派生)× 各自 t0 bank 全部字段,共 268 对;特有字段专项 = 12 主集口径 36 个",
        "started_at": started,
        "finished_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "environment": {
            "python": sys.executable,
            "python_version": platform.python_version(),
            "torch": torch.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "matplotlib": matplotlib.__version__,
        },
        "params": {
            "method2": {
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
                "constant_fold_rule": "训练/验证折 M 为常数按 ext03 惯例记录(方向预设 +1 或 C=0.5),不填 0.5 冒充",
            },
            "method1": {
                "grouping": "覆盖集内按 M=0(有值)vs M=1(缺失)两组;M=1−t0 bank mask,与 ext03 同源",
                "test": "sksurv.compare.compare_survival(y, group_indicator) 返回 (chi2, pvalue)",
                "direction": f"缺失组 O−E 自算(两样本 log-rank 同分口径:O=Σ 缺失组事件,E=Σ d·n1/n,V=Σ n1·n2·d·(n−d)/(n²(n−1)));O−E>0 → 缺失→风险更高;(O−E)²/V==chi2 已对 500 组随机数据验证相对误差<2e-12",
                "degenerate_rule": f"任一组患者 <{DEGENERATE_GROUP_MIN} 人或 M 在覆盖集上恒定 → 记组退化不适用,不填 p 值;此类对只有方法二结果",
                "multiple_comparison": "268 对中可测 log-rank 为一个 family,报原始 p 与 BH-FDR q(Bonferroni 不做);log-rank 为边际比较,解读为描述性定位",
            },
            "cross_verdict": {
                "rule": "方法二有信号(CI 下界>0.505)且 log-rank p<0.05 且 O−E 方向与 C 方向一致=强证据;有信号但方向不一致/p≥0.05/组退化=弱证据(方向存疑);无信号/不确定且 p<0.05=弱证据(仅人群层);其余=无信号",
                "method2_direction": "sign(5 折等权 C − 0.5)(各折已按训练方向定向);一致 = 与 O−E 符号同号",
                "negative_direction": "区间整体 <0.495 按 ext03 记训练与验证风险方向不一致并保留原分数,交叉表单列不翻转",
            },
            "specific_fields": {
                "definition": "只出现在 1 个数据集 bank 的字段(12 主集口径)",
                "n_expected": len(expected),
                "list": sorted(expected),
                "deliverables": "specific_fields.csv(36 行,含退化者并标注常数折按口径记录)+ km_curves/specific/{dataset}_grid.pdf 全部出图",
            },
            "plot_set_rule": "出图对 = 方法二判定有信号 ∪ log-rank 原始 p<0.05 ∪ 数据集特有字段;每对一张 km_curves/{dataset}__{field}.png",
            "bank_missing_rate_source": "field_stats.csv 的 missing_rate 列(百分比;PAAD 用 z_notes/backup/paad_leak_fix_20261126/rawdata_stats_landmark_0/field_stats.csv);覆盖集口径缺失率由 mask 在覆盖集上重算",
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
            "field_stats_csvs": {entry["dataset"]: sha256_file(PROJECT_ROOT / (PAAD_FIELD_STATS if entry["dataset"] == "TCGA-PAAD" else FIELD_STATS_TMPL.format(dataset=entry["dataset"]))) for entry in SCOPE},
        },
        "datasets": dataset_infos,
        "n_pairs": len(all_tasks),
        "n_pairs_expected": 268,
        "reproducible_command": f"{sys.executable} {script_path}",
    }
    with open(OUT_ROOT / "run_config.json", "w", encoding="utf-8") as f:
        json.dump(run_config, f, ensure_ascii=False, indent=2)
        f.write("\n")
    print(f"[save] {OUT_ROOT / 'run_config.json'}")

    n_computable = sum(1 for r in results if r["computable"])
    print(f"\n[run] 完成: {len(results)} 对中 {n_computable} 可计算;出图 {n_plotted} 张")
    return 0


# ---------------------------------------------------------------- 验收

def verify() -> int:
    print(f"[verify] python={sys.executable}")
    cfg = json.loads((OUT_ROOT / "run_config.json").read_text(encoding="utf-8"))
    summary = pd.read_csv(OUT_ROOT / "summary.csv")
    folds = pd.read_csv(OUT_ROOT / "folds.csv")
    specific_df = pd.read_csv(OUT_ROOT / "specific_fields.csv")
    problems = []

    SCOPE = derive_scope()
    n_pairs = len(summary)
    n_fold_rows = len(folds)
    print(f"[verify] summary 行数={n_pairs} (预期 268);folds 行数={n_fold_rows} (预期 1340=5×268)")
    if n_pairs != 268:
        problems.append(f"summary 行数 {n_pairs} != 268")
    if n_fold_rows != 1340:
        problems.append(f"folds 行数 {n_fold_rows} != 1340")
    if summary.duplicated(subset=["dataset", "field"]).any():
        problems.append("summary.csv 存在重复 (dataset, field)")
    if folds.duplicated(subset=["dataset", "field", "fold"]).any():
        problems.append("folds.csv 存在重复 (dataset,field,fold)")
    for entry in SCOPE:
        ds = entry["dataset"]
        sub = folds[folds.dataset == ds]
        if len(sub) != 5 * len(summary[summary.dataset == ds]):
            problems.append(f"{ds} folds 行数异常")

    # 缺失率从 mask npz 复算(覆盖集口径);bank 口径从 field_stats 复算
    for _, row in summary.iterrows():
        masks = np.load(OUT_ROOT / "masks" / f"{row['dataset']}.npz", allow_pickle=False)
        j = int(np.flatnonzero(masks["field_path"] == row["field"])[0])
        m = 1 - masks["mask"][:, j].astype(np.int8)
        n = int(len(m)); n_miss = int(m.sum()); rate = float(n_miss / n)
        if n != int(row["n_patients"]) or n_miss != int(row["n_missing"]) or abs(rate - float(row["missing_rate_coverage"])) > 1e-12:
            problems.append(f"{row['dataset']} {row['field']} 覆盖集缺失率不可复算: npz={rate} summary={row['missing_rate_coverage']}")
        stats = load_bank_stats(row["dataset"])
        if abs(stats["missing_rate"][row["field"]] - float(row["missing_rate_bank"])) > 1e-12:
            problems.append(f"{row['dataset']} {row['field']} bank 缺失率不可复算")

    # 每折 C 从保存的验证风险复算(≤1e-8);每折患者集与 splits 一致;pkl 时间事件与 label 一致(1e-4)
    labels = {}
    splits_cache = {}
    for entry in SCOPE:
        labels[entry["dataset"]] = load_label(entry["study"])["label"]
        splits_cache[entry["dataset"]] = load_splits(entry["study"], labels[entry["dataset"]])
    # masks npz 患者清单/字段清单与覆盖集/bank 一致
    for entry in SCOPE:
        ds = entry["dataset"]
        masks = np.load(OUT_ROOT / "masks" / f"{ds}.npz", allow_pickle=False)
        npz_ids = [str(p) for p in masks["patient_id"]]
        if npz_ids != splits_cache[ds]["coverage"]:
            problems.append(f"{ds} masks npz 患者清单与覆盖集不一致")
        bank_info = next(d["bank"] for d in cfg["datasets"] if d["dataset"] == ds)
        if list(masks["field_path"]) != [str(f) for f in bank_info["fields"]]:
            problems.append(f"{ds} masks npz 字段清单与 bank 不一致")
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
            row_fold = fsub[fsub.fold == k]
            if row_fold.empty:
                problems.append(f"{ds} {field} folds.csv 缺 fold {k}")
                continue
            expected = row_fold.iloc[0]["c_val"]
            if key not in data.files:
                if not pd.isna(expected):
                    problems.append(f"{ds} {field} fold {k} risks npz 缺 {key} 但 folds.csv 有 C")
                continue
            rec = data[key].item()
            c_recomp = c_index(rec["event"], rec["time"], rec["risk"])
            if c_recomp is None:
                if not pd.isna(expected):
                    problems.append(f"{ds} {field} fold {k} 重算 C=None 但 folds.csv={expected}")
                continue
            if abs(float(c_recomp) - float(expected)) > 1e-8:
                problems.append(f"{ds} {field} fold {k} C 不可复算: {c_recomp} vs {expected}")
            # 每折患者集与 splits 一致(集合口径,排序在 risks 内为事件优先)
            split_val = set(splits_cache[ds]["folds"][k]["val"])
            npz_val = set(str(p) for p in rec["patient_id"])
            if npz_val != split_val:
                problems.append(f"{ds} {field} fold {k} risks 患者集与 splits 不一致")
            # pkl(risks npz)时间事件与 label 一致(时间 1e-4,事件精确)
            for pid, t, e in zip(rec["patient_id"], rec["time"], rec["event"]):
                lt, le = labels[ds][str(pid)]
                if abs(float(t) - lt) > 1e-4 or bool(e) != bool(le):
                    problems.append(f"{ds} {field} fold {k} 患者 {pid} 时间/事件与 label 不一致")
    if not problems:
        print("[verify] 缺失率、每折 C 复算(≤1e-8)、折患者集、时间事件(1e-4)全部通过")

    # log-rank 从 mask+label 独立重算:p/chi2/O−E 与 summary 一致;(O−E)²/V==chi2
    for _, row in summary.iterrows():
        ds, field = row["dataset"], row["field"]
        masks = np.load(OUT_ROOT / "masks" / f"{ds}.npz", allow_pickle=False)
        j = int(np.flatnonzero(masks["field_path"] == field)[0])
        m_vec = (1 - masks["mask"][:, j].astype(np.int8)).astype(np.int8)
        coverage = [str(p) for p in masks["patient_id"]]
        time = np.asarray([labels[ds][p][0] for p in coverage], dtype=float)
        event = np.asarray([labels[ds][p][1] for p in coverage], dtype=bool)
        lr = logrank_missing(time, event, m_vec)
        chi2_s, p_s = row["logrank_chi2"], row["logrank_p"]
        if lr["degenerate"]:
            if not pd.isna(chi2_s) or not pd.isna(p_s):
                problems.append(f"{ds} {field} 独立重算为组退化但 summary 有 p/chi2")
            if not pd.isna(row["km_direction"]):
                problems.append(f"{ds} {field} 组退化但 km_direction 非空: {row['km_direction']}")
            continue
        if pd.isna(chi2_s) or pd.isna(p_s):
            problems.append(f"{ds} {field} 独立重算可测但 summary 无 p/chi2")
            continue
        if abs(float(lr["chi2"]) - float(chi2_s)) / max(float(chi2_s), 1e-12) > 1e-6:
            problems.append(f"{ds} {field} chi2 不可复算: {lr['chi2']} vs {chi2_s}")
        if abs(float(lr["p"]) - float(p_s)) > 1e-12:
            problems.append(f"{ds} {field} log-rank p 不可复算: {lr['p']} vs {p_s}")
        if abs(float(lr["oe"]) - float(row["logrank_oe"])) > 1e-6:
            problems.append(f"{ds} {field} O−E 不可复算: {lr['oe']} vs {row['logrank_oe']}")
        if lr["v"] > 0 and float(lr["chi2"]) > 0:
            rel = abs((lr["oe"] ** 2 / lr["v"]) - lr["chi2"]) / lr["chi2"]
            if rel > 1e-4:
                problems.append(f"{ds} {field} (O−E)²/V 与 chi2 不一致 (rel {rel})")
        expect_dir = lr["direction"]
        row_dir = row["km_direction"]
        if expect_dir is None:
            if not pd.isna(row_dir):
                problems.append(f"{ds} {field} km_direction 不一致: summary={row_dir} 重算=None")
        elif pd.isna(row_dir) or int(float(row_dir)) != expect_dir:
            problems.append(f"{ds} {field} km_direction 不一致: summary={row_dir} 重算={expect_dir}")
    if not problems:
        print("[verify] log-rank p/chi2/O−E 独立重算全部通过;(O−E)²/V==chi2 一致")

    # 特有字段:无一漏算;specific_fields.csv 36 行;常数折标注与 folds.csv 一致
    fields_by_dataset = {}
    for entry in SCOPE:
        ds = entry["dataset"]
        bank_info = next(d["bank"] for d in cfg["datasets"] if d["dataset"] == ds)
        fields_by_dataset[ds] = [str(f) for f in bank_info["fields"]]
    specific_set = compute_specific_fields(fields_by_dataset)
    expected = {f for lst in EXPECTED_SPECIFIC.values() for f in lst}
    if specific_set != expected:
        problems.append(f"特有字段清单与计划文档不一致: {sorted(specific_set ^ expected)}")
    if len(specific_df) != 36:
        problems.append(f"specific_fields.csv 行数 {len(specific_df)} != 36")
    spec_keys = set(zip(summary[summary.is_specific == True]["dataset"], summary[summary.is_specific == True]["field"]))
    expected_keys = {(ds, f) for ds, lst in EXPECTED_SPECIFIC.items() for f in lst}
    if spec_keys != expected_keys:
        problems.append(f"summary is_specific 与计划文档 36 个不一致: 仅 summary {sorted(spec_keys - expected_keys)} / 仅文档 {sorted(expected_keys - spec_keys)}")
    for _, row in specific_df.iterrows():
        fsub = folds[(folds.dataset == row["dataset"]) & (folds.field == row["field"])]
        has_const = bool(fsub["train_m_constant"].any() or fsub["val_m_constant"].any())
        if has_const != bool(row["constant_fold_recorded"]):
            problems.append(f"{row['dataset']} {row['field']} 常数折标注与 folds.csv 不一致")
        if has_const and not pd.isna(row["c_mean"]) and "常数" not in str(row["notes"]):
            problems.append(f"{row['dataset']} {row['field']} 有常数折但 notes 未按口径记录")
    if not problems:
        print("[verify] 特有字段 36 个与计划文档完全一致,specific_fields.csv 通过")

    # 出图清单与判定表一致
    plot_set = set()
    for _, row in summary.iterrows():
        m2_signal = bool(not pd.isna(row["ci_low"]) and float(row["ci_low"]) > 0.5 + EPSILON)
        m1_sig = bool(not pd.isna(row["logrank_p"]) and float(row["logrank_p"]) < LOGRANK_P_THRESHOLD)
        if m2_signal or m1_sig or bool(row["is_specific"]):
            plot_set.add((row["dataset"], sanitize(row["field"])))
    km_dir = OUT_ROOT / "km_curves"
    on_disk = set()
    for p in km_dir.glob("*.png"):
        stem = p.stem
        ds, _, fld = stem.partition("__")
        on_disk.add((ds, fld))
    if on_disk != plot_set:
        problems.append(f"出图清单与判定表不一致: 缺图 {sorted(plot_set - on_disk)[:10]} / 多图 {sorted(on_disk - plot_set)[:10]}")
    grid_dir = km_dir / "specific"
    for entry in SCOPE:
        ds = entry["dataset"]
        n_spec = len(EXPECTED_SPECIFIC.get(ds, []))
        pdf = grid_dir / f"{ds}_grid.pdf"
        if n_spec and not pdf.is_file():
            problems.append(f"{ds} 特有字段 grid PDF 缺失")
        if not n_spec and pdf.is_file():
            problems.append(f"{ds} 无特有字段但存在 grid PDF")
    if not problems:
        print("[verify] 出图清单与判定表一致")

    # 源提取 mask 逐位复核(独立重跑提取核对)
    for entry in SCOPE:
        ds, study = entry["dataset"], entry["study"]
        split_info = splits_cache[ds]
        coverage = split_info["coverage"]
        fields = [str(f) for f in next(d["bank"]["fields"] for d in cfg["datasets"] if d["dataset"] == ds)]
        masks = np.load(OUT_ROOT / "masks" / f"{ds}.npz", allow_pickle=False)
        mask_matrix = masks["mask"]
        cross = crosscheck_extraction(ds, study, coverage, fields, mask_matrix)
        print(f"[verify] {ds} 提取复核 {cross['n_checked']} 对,逐位一致={not cross['any_mismatch']}")
        if cross["any_mismatch"]:
            problems.append(f"{ds} mask 与源提取不一致(见 run 阶段明细)")

    # 交叉判定表复核
    for _, row in summary.iterrows():
        m2_signal = bool(not pd.isna(row["ci_low"]) and float(row["ci_low"]) > 0.5 + EPSILON)
        m1_sig = bool(not pd.isna(row["logrank_p"]) and float(row["logrank_p"]) < LOGRANK_P_THRESHOLD)
        c_mean = row["c_mean"]
        m2_dir = None if pd.isna(c_mean) else (0 if float(c_mean) == 0.5 else (1 if float(c_mean) > 0.5 else -1))
        km_dir = row["km_direction"]
        km_dir_val = None if pd.isna(km_dir) else int(float(km_dir))
        dir_consistent = bool(m1_sig and km_dir_val in (1, -1) and m2_dir in (1, -1) and m2_dir == km_dir_val)
        if m2_signal and m1_sig and dir_consistent:
            want = "强证据"
        elif m2_signal:
            want = "弱证据(方向存疑)"
        elif m1_sig:
            want = "弱证据(仅人群层)"
        else:
            want = "无信号"
        if str(row["cross_verdict"]) != want:
            problems.append(f"{row['dataset']} {row['field']} 交叉判定不可复算: summary={row['cross_verdict']} 重算={want}")

    if problems:
        print(f"[verify] 发现 {len(problems)} 个问题:")
        for p in problems[:60]:
            print(f"  - {p}")
        return 1
    print("[verify] 验收通过:268 对、1340 个验证折结果;mask 逐位一致;缺失率可复算;每折 C 可从验证风险复算(≤1e-8);log-rank/O−E 可手工复算;特有字段 36 个无一漏算;出图清单与判定表一致")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Exp01-ext11:缺失代理信号全癌种扩展(档 B)")
    parser.add_argument("--verify", action="store_true", help="只跑验收核验,不重算")
    args = parser.parse_args()
    return verify() if args.verify else run()


if __name__ == "__main__":
    sys.exit(main())
