#!/usr/bin/env python3
"""Exp03-MM-ext07 4a-2 定稿：全量交叉拟合 stacking 分析与增量（信息层）。

规格：experiments/Exp03_编码模型与模态背景对照/Exp03-MM-ext07_信息层与实现层拆解.md
（顶部"2026-11-30 修订（4a 交叉拟合修正）"段 + 执行任务 4a-2 第 5-7 步）。

方法（每癌种 × C 集 × 外层折 f，口径与 4a-1 完全一致，仅训练折 OOF 风险来源不同）：
  - 训练折 OOF 风险（交叉拟合，无泄露）：对外层折 f 的训练患者 p（官方 splits_{f}.csv
    train 列 ∩ label 重划的 4 内层折，rng(0) 分层；p 恰属一个内层折 j），取内层模型
    {study}__fs15__{arm}_f{f}_i{j} 的 val pkl 风险（该模型训练时不含 p；其训练集为
    其余 3 内层折 ⊂ 外层训练集，绝不含外层测试折患者）。
  - 测试折风险：沿用现有 5 折 CV 折 f 模型的 val pkl 风险（= 在全部外层训练病人上训练
    的模型，无需新训；与 4a-1 完全相同）。
  - Stacking：与 4a-1 同库 {C,P,G,PG 单} + {P+C,G+C,PG+C,P+G,P+G+C 组合}
    （组合 alpha∈{0,0.01}，ties=efron），β 在交叉拟合 OOF 训练风险上拟合；
    组合 α 每折 per-learner 内层 4 折 CV 选（固定种子置换 1234 + 4 连续块，同 4a-1）。
  - 6 个关键增量：逐折配对差均值 + 2000 次患者级配对 bootstrap（每比较单独重置
    np.random.default_rng(0)、逐折事件/删失分抽、同一患者 time/event/各风险一起抽、
    np.quantile linear 2.5%/97.5%、ε=0.005 三档语言）；任一折 Cox 失败/病态或
    重采样无可比较对 → 该行不验收并报告。
  - 自检（用户规则）：每个组合 vs 其单协变量子模型的配对 bootstrap 区间上界 < 0 →
    "自检失败（疑仍有泄露）"并报告。
  - 与 4a-1 对照：60 行增量逐行并列 4a-1 值（4a1_quickcheck/summary.csv），标注方向/
    显著性变化；C_context 行与 4a-1 逐位一致（同为现有 val pkl 原始风险 c-index）；
    对齐（removed 名单）与 n_train 与 4a-1 一致（训练折拟合患者集同口径）。
  - 内层训练完成度：读 4a2_crossfit/train_manifest.json，500/500 必须 status=ok。
  - OOF 组装核验：50/50 折 0 缺失、每患者恰一次来源（内层折唯一）。
  - 交付：results/.../ext07_info_impl/4a2_crossfit/{summary.csv, folds.csv,
    run_config.json, run_output.log}。文档顶部由 4a-2 完成后统一更新。

性能：bootstrap 的 c-index 用多重性矩阵向量化实现（与 4a-1/初版位级一致），脚本内
逐组自验（与 sksurv 直算比对前 100 次重采样，max|Δ| 必须为 0，否则中止）。

运行（cwd=CONCH-main/projects，纯 CPU）：
  CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
  /data/fangyuxuan/miniconda3/envs/SurvPGC/bin/python scripts/field_signal_15_4a2_analyze.py
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
import pickle
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

from sksurv.metrics import concordance_index_censored  # noqa: E402
from sksurv.linear_model import CoxPHSurvivalAnalysis  # noqa: E402
from sksurv.util import Surv  # noqa: E402

try:
    from sksurv.linear_model import ConvergenceWarning as _SksurvConvergenceWarning
except Exception:  # pragma: no cover
    _SksurvConvergenceWarning = None

# ----------------------------------------------------------------------------- 常量
R01 = ROOT / "results" / "field_signal" / "Exp03_context_dependence/multimodal/ext01_background"
R02 = ROOT / "results" / "field_signal" / "Exp03_context_dependence/multimodal/ext02_pgc"
RPL = ROOT / "results" / "paper_lm0" / "runs"
EXT06 = ROOT / "results" / "field_signal" / "Exp03_context_dependence/multimodal/ext06_base_increment"
P1 = EXT06 / "phase1"
EXT07 = ROOT / "results" / "field_signal" / "Exp03_context_dependence/multimodal/ext07_info_impl"
EXT07_REGEN = EXT07 / "_work" / "regen"
A41_OUT = EXT07 / "4a1_quickcheck"
OUT = EXT07 / "4a2_crossfit"
RUNS_INNER = OUT / "runs_inner"
LOG_DIR = OUT / "logs"
INNER_OUT = ROOT / "outputs" / "field_signal" / "15_crossfit_inner"
LABEL_DIR = ROOT / "results" / "labels"
SPLIT_DIR = ROOT / "Clinic_Analyzer" / "data" / "splits" / "5foldcv"

LOG_FILE: Path | None = None

# (显示名, study, C_搜索 label kind) —— 与 4a-1/初版脚本一致
STUDIES = [
    ("TCGA-BRCA", "tcga_brca", "slide"),
    ("TCGA-KIRC", "tcga_kirc", "slide"),
    ("TCGA_LIHC", "tcga_lihc", "slide"),
    ("TCGA-LUAD", "tcga_luad", "patient"),
    ("TCGA-LUSC", "tcga_lusc", "patient"),
]
M_ARMS = ["P", "G", "PG"]
C_ARMS = ["C_论文", "C_搜索"]
CLINICALS = ["论文", "搜索"]
MODALITY_OF = {"P": "survp_f", "G": "survg_f", "PG": "survpg_f",
               "C_论文": "mlp_clinic_flatten", "C_搜索": "mlp_clinic_flatten"}

SINGLES = ["C", "P", "G", "PG"]
COMBOS = ["P+C", "G+C", "PG+C", "P+G", "P+G+C"]
LEARNER_COVS = {
    "C": ["C"], "P": ["P"], "G": ["G"], "PG": ["PG"],
    "P+C": ["P", "C"], "G+C": ["G", "C"], "PG+C": ["PG", "C"],
    "P+G": ["P", "G"], "P+G+C": ["P", "G", "C"],
}
ALPHAS = [0.0, 0.01]
CAND_ORDER = [(name, 0.0) for name in SINGLES] + \
             [(name, a) for name in COMBOS for a in ALPHAS]

INCREMENTS = [
    ("P超出C", "P+C", "C"),
    ("G超出C", "G+C", "C"),
    ("PG超出C", "PG+C", "C"),
    ("P+G超出C", "P+G+C", "C"),
    ("C超出P", "P+C", "P"),
    ("C超出G", "G+C", "G"),
]

SELFCHECK_PAIRS = [
    ("P+C", "C"), ("P+C", "P"),
    ("G+C", "C"), ("G+C", "G"),
    ("PG+C", "C"), ("PG+C", "PG"),
    ("P+G", "P"), ("P+G", "G"),
    ("P+G+C", "P"), ("P+G+C", "G"), ("P+G+C", "C"),
]

N_BOOTSTRAP = 2000
BOOTSTRAP_SEED = 0
QUANTILES = [0.025, 0.975]
TIED_TOL = 1e-8
EPSILON = 0.005
TIME_TOL = 1e-4
MAX_ABS_CSV_DIFF = 1e-8
MAX_ABS_BETA = 50.0
INNER_K = 4
INNER_SEED = 1234
VERIFY_N_ITERS = 100


# ----------------------------------------------------------------------------- 臂定义（与 4a-1 一致）
def label_file_of(study: str, kind: str) -> Path:
    if kind == "slide":
        if study in ("tcga_luad", "tcga_lusc"):
            return P1 / "_work" / "labels" / f"{study}__landmark_0_slide_covered.csv"
        return LABEL_DIR / f"{study}__landmark_0_slide.csv"
    return LABEL_DIR / f"{study}__landmark_0.csv"


def arm_info(study: str, ds: str, arm: str, fold: int) -> dict:
    """各臂每折的 run_dir/pkl 文件名（测试折风险，与 4a-1 完全一致）。"""
    if arm == "P":
        if study in ("tcga_kirc", "tcga_lihc"):
            run_dir = R01 / "runs" / f"{study}__fs07__P" / "survp_f"
        else:
            run_dir = P1 / "runs_modality" / f"{study}__fs14__P" / "survp_f"
        return dict(run_dir=run_dir, pkl=f"split_{fold}_results_val.pkl",
                    ckpt=f"s_{fold}_checkpoint.pt")
    if arm == "G":
        if study in ("tcga_kirc", "tcga_lihc"):
            run_dir = R01 / "runs" / f"{study}__fs07__G" / "survg_f"
        else:
            run_dir = P1 / "runs_modality" / f"{study}__fs14__G" / "survg_f"
        return dict(run_dir=run_dir, pkl=f"split_{fold}_results_val.pkl",
                    ckpt=f"s_{fold}_checkpoint.pt")
    if arm == "PG":
        if study in ("tcga_kirc", "tcga_lihc"):
            run_dir = R02 / "runs" / f"{study}__fs08__PG" / "survpg_f"
        else:
            run_dir = P1 / "runs_modality" / f"{study}__fs14__PG" / "survpg_f"
        return dict(run_dir=run_dir, pkl=f"split_{fold}_results_val.pkl",
                    ckpt=f"s_{fold}_checkpoint.pt")
    if arm == "C_论文":
        return dict(run_dir=RPL / f"{study}__work_lm0_SURVPGC_{ds}__landmark_0" / "mlp_clinic_flatten",
                    pkl=f"split_{fold}_results_val.pkl", ckpt=f"s_{fold}_checkpoint.pt")
    if arm == "C_搜索":
        return dict(run_dir=P1 / "runs_csearch" / f"{study}__fs14__Csearch_f{fold}" / "mlp_clinic_flatten",
                    pkl="split_0_results_val.pkl", ckpt="s_0_checkpoint.pt")
    raise KeyError(arm)


# 训练 run_name 用的 arm 令牌（ASCII；C 臂与臂名不同）
ARM_TOKEN = {"P": "P", "G": "G", "PG": "PG", "C_论文": "Cpaper", "C_搜索": "Csearch"}


def inner_pkl_path(study: str, arm: str, fold: int, j: int) -> Path:
    """4a-2 内层交叉拟合 run 的 val pkl。"""
    return (RUNS_INNER / f"{study}__fs15__{ARM_TOKEN[arm]}_f{fold}_i{j}"
            / MODALITY_OF[arm] / "split_0_results_val.pkl")


# ----------------------------------------------------------------------------- 工具（与 4a-1 一致）
def log(msg: str) -> None:
    print(msg, flush=True)
    if LOG_FILE is not None:
        with open(LOG_FILE, "a", encoding="utf-8") as fh:
            fh.write(msg + "\n")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def cidx(event, time, risk):
    try:
        return float(concordance_index_censored(
            np.asarray(event, dtype=bool), np.asarray(time, dtype=float),
            np.asarray(risk, dtype=float), tied_tol=TIED_TOL)[0])
    except ValueError:
        return None


def load_label(study: str, kind: str) -> dict:
    df = pd.read_csv(label_file_of(study, kind))
    df = df.drop_duplicates("case_id")
    return {str(r.case_id): (float(r.survival_months), int(r.censorship) == 0)
            for r in df.itertuples()}


def load_pkl_records(pkl_path: Path) -> dict:
    with open(pkl_path, "rb") as f:
        data = pickle.load(f)
    return {str(pid): (float(r["time"]), float(r["risk"]), float(r["censorship"]))
            for pid, r in data.items()}


def fit_cox_checked(X: np.ndarray, events: np.ndarray, times: np.ndarray, alpha: float):
    """拟合 CoxPHSurvivalAnalysis(alpha, ties=efron)。返回 (beta|None, n, n_ev, err|None, warnings)。"""
    n = len(times)
    n_ev = int(events.sum())
    if n < 2:
        return None, n, n_ev, f"样本数 {n} < 2", []
    if n_ev < 1:
        return None, n, n_ev, "无事件", []
    if not np.all(np.isfinite(X)):
        return None, n, n_ev, "协变量含非有限值", []
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            est = CoxPHSurvivalAnalysis(alpha=alpha)
            est.fit(X, Surv.from_arrays(events, times))
        msgs = []
        for w in caught:
            if _SksurvConvergenceWarning is not None and issubclass(w.category, _SksurvConvergenceWarning):
                return None, n, n_ev, f"CoxPH 不收敛: {w.message}", msgs
            if "onvergence" in str(w.message):
                return None, n, n_ev, f"CoxPH 不收敛: {w.message}", msgs
            msgs.append(str(w.message))
    except Exception as exc:
        return None, n, n_ev, f"CoxPH 拟合失败: {type(exc).__name__}: {exc}", []
    beta = np.asarray(est.coef_, dtype=float)
    if not np.all(np.isfinite(beta)):
        return None, n, n_ev, f"CoxPH 系数非有限: {beta}", []
    if np.max(np.abs(beta)) > MAX_ABS_BETA:
        return None, n, n_ev, f"CoxPH 系数病态 |β|max={np.max(np.abs(beta)):.3g} > {MAX_ABS_BETA}", []
    return beta, n, n_ev, None, msgs


def inner_cv_scores(ids: list, X_all: dict, events: np.ndarray, times: np.ndarray) -> tuple:
    """每外层折训练折内 4 折内层 CV（固定种子置换 + 4 连续块，与 4a-1/初版一致）。
    scores[(name, alpha)] = 内层平均 C（失败为 None）。"""
    n = len(ids)
    rng = np.random.default_rng(INNER_SEED)
    perm = rng.permutation(n)
    blocks = np.array_split(perm, INNER_K)
    scores = {}
    errs = {}
    for name, alpha in CAND_ORDER:
        X = np.column_stack([X_all[c] for c in LEARNER_COVS[name]])
        fold_cs = []
        err = None
        for i in range(INNER_K):
            te = blocks[i]
            tr = np.concatenate([b for j, b in enumerate(blocks) if j != i])
            beta, _n, _ne, err_i, _w = fit_cox_checked(X[tr], events[tr], times[tr], alpha)
            if err_i is not None:
                err = f"内层折{i}: {err_i}"
                break
            c = cidx(events[te], times[te], X[te] @ beta)
            if c is None:
                err = f"内层折{i}: 无可比较生存对"
                break
            fold_cs.append(c)
        if err is not None:
            scores[(name, alpha)] = None
            errs[(name, alpha)] = err
        else:
            scores[(name, alpha)] = float(np.mean(fold_cs))
    return scores, errs


def select_winner(scores: dict) -> tuple:
    best = None
    best_s = -np.inf
    for name, alpha in CAND_ORDER:
        s = scores.get((name, alpha))
        if s is None:
            continue
        if s > best_s:
            best_s = s
            best = (name, alpha)
    return best


def select_alpha_for_learner(scores: dict, name: str) -> float | None:
    valid = [(a, scores[(name, a)]) for a in ALPHAS if scores.get((name, a)) is not None]
    if not valid:
        return None
    return max(valid, key=lambda t: (t[1], -ALPHAS.index(t[0])))[0]


def resample_positions(rng, fd: dict) -> np.ndarray:
    ev_idx = rng.integers(0, fd["n_ev"], size=fd["n_ev"])
    ce_idx = rng.integers(0, fd["n_cen"], size=fd["n_cen"])
    return np.concatenate([fd["ev_pos"][ev_idx], fd["cen_pos"][ce_idx]])


def verdict_delta(lo, hi):
    if lo > EPSILON:
        return "有超过预设界值的增益"
    if hi < -EPSILON:
        return "性能下降"
    if lo >= -EPSILON and hi <= EPSILON:
        return "当前评估下未见实质增益"
    return "证据不足/不确定"


def winner_class(name: str) -> str:
    if name == "C":
        return "单临床"
    if name == "P":
        return "单病理"
    if name == "G":
        return "单基因"
    if name == "PG":
        return "单病理基因联合"
    return "组合"


# ----------------------------------------------------------------------------- 向量化 bootstrap c-index（与 4a-1 位级一致）
def cidx_batch(e: np.ndarray, t: np.ndarray, r: np.ndarray, M: np.ndarray,
               tol: float = TIED_TOL):
    tdiff = t[None, :] - t[:, None]
    comp = e[:, None] & ((tdiff > 0) | ((tdiff == 0) & (~e[None, :])))
    rdiff = r[:, None] - r[None, :]
    con = comp & (rdiff > tol)
    tie = comp & (np.abs(rdiff) <= tol)
    S = con.astype(np.float64) + 0.5 * tie.astype(np.float64)
    B = comp.astype(np.float64)
    V_S = S @ M.T
    V_B = B @ M.T
    num = (M * V_S.T).sum(axis=1)
    den = (M * V_B.T).sum(axis=1)
    bad = den <= 0
    out = np.empty(M.shape[0], dtype=np.float64)
    out[bad] = 0.0
    out[~bad] = num[~bad] / den[~bad]
    return out, bad


def multiplicity_matrix(fold_data: list) -> list:
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    Ms = [np.zeros((N_BOOTSTRAP, f["n"]), dtype=np.int32) for f in fold_data]
    for it in range(N_BOOTSTRAP):
        for fi, f in enumerate(fold_data):
            ev_idx = rng.integers(0, f["n_ev"], size=f["n_ev"])
            ce_idx = rng.integers(0, f["n_cen"], size=f["n_cen"])
            pos = np.concatenate([f["ev_pos"][ev_idx], f["cen_pos"][ce_idx]])
            Ms[fi][it] = np.bincount(pos, minlength=f["n"])
    return Ms


def bootstrap_delta_fast(fold_data: list, Ms: list, key_a: str, key_b: str):
    outs = []
    for fi, f in enumerate(fold_data):
        out_a, bad_a = cidx_batch(f["event"], f["time"], f["risks"][key_a], Ms[fi])
        out_b, bad_b = cidx_batch(f["event"], f["time"], f["risks"][key_b], Ms[fi])
        bad = bad_a | bad_b
        if bad.any():
            it0 = int(np.flatnonzero(bad)[0])
            return None, None, (f"bootstrap 第 {it0} 次重采样 fold {f['fold']} 无可比较生存对")
        outs.append(out_a - out_b)
    dists = sum(outs) / 5.0
    lo, hi = np.quantile(dists, QUANTILES, method="linear")
    return float(lo), float(hi), None


def verify_fast_bootstrap(fold_data: list, Ms: list, key_a: str, key_b: str,
                          n_check: int = VERIFY_N_ITERS):
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    outs = []
    for fi, f in enumerate(fold_data):
        out_a, bad_a = cidx_batch(f["event"], f["time"], f["risks"][key_a], Ms[fi])
        out_b, bad_b = cidx_batch(f["event"], f["time"], f["risks"][key_b], Ms[fi])
        outs.append((out_a, out_b, bad_a | bad_b))
    max_d = 0.0
    for it in range(n_check):
        s_s = 0.0
        for fi, f in enumerate(fold_data):
            idx = resample_positions(rng, f)
            ca = cidx(f["event"][idx], f["time"][idx], f["risks"][key_a][idx])
            cb = cidx(f["event"][idx], f["time"][idx], f["risks"][key_b][idx])
            direct_bad = (ca is None) or (cb is None)
            if direct_bad != bool(outs[fi][2][it]):
                return None, (f"fold{fi} 第 {it} 次重采样可比性不一致："
                              f"直算bad={direct_bad} 快路径bad={bool(outs[fi][2][it])}")
            if not direct_bad:
                s_s += ca - cb
        if not any(bool(outs[fi][2][it]) for fi in range(5)):
            s_f = sum(outs[fi][0][it] - outs[fi][1][it] for fi in range(5))
            max_d = max(max_d, abs(s_s - s_f))
    return float(max_d), None


# ----------------------------------------------------------------------------- 缓存复验（与 4a-1 同口径）
def _verify_cache_against_disk(cache: dict, study: str, ds: str, arm: str) -> str | None:
    if not cache.get("arm_ok"):
        return f"缓存 arm_ok=False: {cache.get('arm_reason')}"
    for f in range(5):
        fd = cache.get("folds", {}).get(str(f))
        if fd is None or not fd.get("ok"):
            return f"fold{f} 缓存不 ok"
        if "train_records" not in fd:
            return f"fold{f} 缓存缺 train_records"
        if str(f) not in cache.get("checkpoint_sha256", {}) or str(f) not in cache.get("val_pkl_sha256", {}):
            return f"fold{f} 缓存缺 SHA256 记录"
        info = arm_info(study, ds, arm, f)
        ck = info["run_dir"] / info["ckpt"]
        pk = info["run_dir"] / info["pkl"]
        if not ck.is_file() or not pk.is_file():
            return f"fold{f} 磁盘 checkpoint/val pkl 缺失"
        if cache["checkpoint_sha256"][str(f)] != sha256_file(ck):
            return f"fold{f} checkpoint SHA256 与磁盘不一致"
        if cache["val_pkl_sha256"][str(f)] != sha256_file(pk):
            return f"fold{f} val pkl SHA256 与磁盘不一致"
    return None


# ----------------------------------------------------------------------------- 内层交叉拟合读入
def load_inner_assignment(study: str, ds: str, fold: int) -> dict:
    """外层折 f 的患者 → 内层折 j 映射（官方 train ∩ label 恰属一个内层折）。"""
    root = INNER_OUT / ds / f"fold{fold}"
    assignment = {}
    for j in range(4):
        df = pd.read_csv(root / f"splits_{j}.csv")
        for x in df["val"].dropna():
            p = str(x)
            if p in assignment:
                raise RuntimeError(f"{ds} fold{fold}: 患者 {p} 出现在多个内层折")
            assignment[p] = j
    return assignment


def load_inner_oof_risks(studies: list) -> dict:
    """读全部 500 个内层 run 的 val pkl 风险。
    inner_risks[study][arm][fold] = {patient: (time, risk, cens)}。"""
    inner_risks = {}
    for _ds, study, _kind in studies:
        inner_risks[study] = {}
        for arm in M_ARMS + C_ARMS:
            inner_risks[study][arm] = {}
            for f in range(5):
                per_fold = {}
                for j in range(4):
                    p = inner_pkl_path(study, arm, f, j)
                    if not p.is_file():
                        raise RuntimeError(f"内层 pkl 缺失: {p}")
                    recs = load_pkl_records(p)
                    for pid, r in recs.items():
                        if pid in per_fold:
                            raise RuntimeError(f"患者 {pid} 在 {study} {arm} fold{f} 多内层折 pkl 出现")
                        per_fold[pid] = (j, r)
                inner_risks[study][arm][f] = per_fold
    return inner_risks


def load_train_manifest() -> dict:
    p = OUT / "train_manifest.json"
    if not p.is_file():
        raise RuntimeError(f"train_manifest 缺失: {p}（先跑 field_signal_15_4a2_train.py --merge）")
    return json.loads(p.read_text(encoding="utf-8"))


# ----------------------------------------------------------------------------- 主流程
def main() -> int:
    global LOG_FILE
    ap = argparse.ArgumentParser()
    ap.add_argument("--studies", default=None, help="只处理逗号分隔的 study 子集（调试用）")
    ap.add_argument("--no-bootstrap", action="store_true", help="跳过 bootstrap（调试用）")
    args_cli = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    LOG_FILE = OUT / "run_output.log"
    if LOG_FILE.exists():
        LOG_FILE.unlink()

    log(f"===== Exp03-MM-ext07 4a-2 定稿：交叉拟合 OOF stacking 分析 =====")
    import sksurv
    log(f"numpy={np.__version__} pandas={pd.__version__} sksurv={sksurv.__version__}")
    log(f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES', '<unset>')} "
        f"OMP_NUM_THREADS={os.environ.get('OMP_NUM_THREADS', '<unset>')} "
        f"MKL_NUM_THREADS={os.environ.get('MKL_NUM_THREADS', '<unset>')}")

    studies = STUDIES
    if args_cli.studies:
        wanted = set(args_cli.studies.split(","))
        studies = [(d, s, k) for d, s, k in STUDIES if s in wanted]

    # ---- 阶段 0：slide label + 官方划分
    labels = {study: load_label(study, "slide") for _d, study, _k in studies}
    splits_val = {}
    for _d, study, _k in studies:
        splits_val[study] = {}
        for f in range(5):
            df = pd.read_csv(SPLIT_DIR / study / f"splits_{f}.csv")
            splits_val[study][f] = {str(x) for x in df["val"].dropna().tolist()}

    # ---- 阶段 1：验证 pkl 读数（测试折风险，与 4a-1 完全一致）
    pkl_risks = {}
    for ds, study, kind in studies:
        pkl_risks[study] = {}
        for arm in M_ARMS + C_ARMS:
            pkl_risks[study][arm] = {}
            for f in range(5):
                info = arm_info(study, ds, arm, f)
                pkl_risks[study][arm][f] = load_pkl_records(info["run_dir"] / info["pkl"])
        log(f"[pkl] {study}: 5 臂 × 5 折验证 pkl 已读入")

    # ---- 阶段 2：复用 4a-1/初版 ext07 _work/regen 缓存（逐折 SHA256 复验）
    regen = {}
    cache_reuse = {}
    cache_ok = True
    for ds, study, kind in studies:
        for arm in M_ARMS + C_ARMS:
            p = EXT07_REGEN / f"{study}__fs15__{arm}.pkl"
            if not p.is_file():
                cache_ok = False
                log(f"[cache] {study} {arm}: 缓存缺失 {p}")
                continue
            with open(p, "rb") as f:
                d = pickle.load(f)
            err = _verify_cache_against_disk(d, study, ds, arm)
            if err is not None:
                cache_ok = False
                log(f"[cache] {study} {arm}: SHA256 复验失败({err})")
            regen[(study, arm)] = d
            cache_reuse[f"{study}__{arm}"] = {
                "source": d.get("_cache_source"),
                "note": d.get("_cache_note"),
                "arm_ok": d.get("arm_ok"), "arm_reason": d.get("arm_reason"),
                "label_kind": d.get("label_kind"),
                "sha256_reverified_against_disk": err is None,
                "verify_err": err,
            }
            log(f"[cache] {study} {arm}: source={d.get('_cache_source')} "
                f"arm_ok={d.get('arm_ok')} sha256_ok={err is None}")
    if cache_ok:
        log(f"[cache] {len(regen)} 臂缓存逐折 SHA256 复验一致")
    else:
        log("[cache] 存在缓存缺失/复验失败（见上）")

    # ---- 阶段 2.5：内层训练清单（500/500）+ 内层 OOF 风险
    tmanifest = load_train_manifest()
    truns = tmanifest["runs"]
    n_ok = sum(1 for r in truns if r.get("status") == "ok")
    n_fail = sum(1 for r in truns if r.get("status") == "fail")
    n_missing = sum(1 for r in truns if r.get("status") == "missing")
    log(f"[train] 内层训练清单: total={len(truns)} ok={n_ok} fail={n_fail} missing={n_missing}")
    training_summary = {}
    for r in truns:
        key = f"{r.get('study')}__{r.get('arm')}_f{r.get('outer_fold')}_i{r.get('inner_fold')}"
        training_summary[key] = {
            "status": r.get("status"),
            "device": r.get("device"),
            "elapsed_s": r.get("elapsed_s"),
            "command": r.get("command"),
            "problems": (r.get("verification") or {}).get("problems"),
        }
    if n_ok != 500:
        log(f"[train] FATAL: 内层训练 {n_ok}/500 ok（fail={n_fail} missing={n_missing}），"
            f"不满足定稿口径（必须 500/500），先修复训练再重跑分析。")
        raise SystemExit("内层训练未全部完成（须 500/500 ok）")
    inner_risks = load_inner_oof_risks(studies)
    inner_assign = {}
    for ds, study, _kind in studies:
        for f in range(5):
            inner_assign[(study, f)] = load_inner_assignment(study, ds, f)
    log(f"[inner] 500 个内层 pkl 已读入；内层折分配已载入")

    # ---- 阶段 2.6：4a-1 结果读入（对照基准）
    a41_summary = pd.read_csv(A41_OUT / "summary.csv")
    a41_folds = pd.read_csv(A41_OUT / "folds.csv")
    a41_inc_map = {(r.dataset, r.comparison): r
                   for r in a41_summary[a41_summary["kind"] == "ΔC_info"].itertuples()}
    a41_ctx_map = {(r.dataset, r.clinical, r.comparison): r
                   for r in a41_summary[a41_summary["kind"] == "C_context"].itertuples()}
    a41_align_map = {}
    for r in a41_folds[a41_folds["kind"] == "align"].itertuples():
        a41_align_map[(r.dataset, r.clinical, r.fold)] = r
    a41_ntrain_map = {}
    for r in a41_folds[a41_folds["kind"] == "learner"].itertuples():
        a41_ntrain_map.setdefault((r.dataset, r.clinical, r.fold), (r.n_train, r.n_train_events))
    a41_beta_map = {}
    for r in a41_folds[a41_folds["kind"] == "learner"].itertuples():
        a41_beta_map[(r.dataset, r.clinical, r.fold, r.candidate)] = r.beta
    log(f"[a41] 4a-1 ΔC_info 行数={len(a41_inc_map)} align 行数={len(a41_align_map)}")

    # ---- 阶段 3：逐组（癌种 × C 集）交叉拟合 OOF 组装 + stacking + 增量 + 自检
    summary_rows = []
    fold_rows = []
    verify_report = {
        "cache_reuse": cache_reuse,
        "training_manifest": {"n_total": len(truns), "n_ok": n_ok, "n_fail": n_fail,
                              "n_missing": n_missing},
        "ctx_vs_a41": {}, "align_vs_a41": {}, "ntrain_vs_a41": {},
        "oof_assembly": {}, "inner_pkl_coverage": {},
        "fast_bootstrap_verify": {},
    }
    info_detail = {}
    selfcheck_detail = {}
    beta_report = {}

    for ds, study, kind in studies:
        slide_label = labels[study]
        for clinical in CLINICALS:
            c_arm = f"C_{clinical}"
            tag = f"{ds}__{clinical}"
            log(f"\n===== [{tag}] 交叉拟合 OOF 组装 + stacking =====")
            info_detail[tag] = {"folds": {}, "increments": {}}
            fold_data = {}
            all_folds_ok = True
            fold_err = {}
            oof_summary = {}
            sl_info = {}

            for f in range(5):
                arms_here = {"P": pkl_risks[study]["P"][f], "G": pkl_risks[study]["G"][f],
                             "PG": pkl_risks[study]["PG"][f], "C": pkl_risks[study][c_arm][f]}
                val_ids = sorted(set.intersection(*[set(v) for v in arms_here.values()]))
                removed = {a: sorted(set(arms_here[a]) - set(val_ids)) for a in arms_here}
                if not val_ids:
                    all_folds_ok = False
                    fold_err[f] = "验证折四臂交集为空"
                    continue
                ok_val = True
                max_td = 0.0
                for p in val_ids:
                    for a in arms_here:
                        td = abs(arms_here[a][p][0] - slide_label[p][0])
                        max_td = max(max_td, td)
                        if td > TIME_TOL:
                            ok_val = False
                            fold_err[f] = f"患者 {p} {a} 臂 pkl 时间与 label 不一致"
                            break
                        if (arms_here[a][p][2] == 0.0) != slide_label[p][1]:
                            ok_val = False
                            fold_err[f] = f"患者 {p} {a} 臂 pkl 删失与 label 不一致"
                            break
                    if not ok_val:
                        break
                if not ok_val:
                    all_folds_ok = False
                    continue

                # ---- 训练侧：四臂 train_records 交集（同 4a-1 口径）
                tr_sets = {a: set(regen[(study, a)]["folds"][str(f)]["train_records"])
                           for a in ("P", "G", "PG")}
                tr_sets["C"] = set(regen[(study, c_arm)]["folds"][str(f)]["train_records"])
                train_ids = sorted(set.intersection(*tr_sets.values()))
                removed_tr = {a: sorted(tr_sets[a] - set(train_ids)) for a in tr_sets}
                if len(train_ids) < 2:
                    all_folds_ok = False
                    fold_err[f] = f"训练折四臂交集患者数 {len(train_ids)} < 2"
                    continue

                # ---- 内层折查找（官方 train ∩ label 恰属一个内层折 j）
                assign = inner_assign[(study, f)]
                oof_fold = {}
                oof_dist = {}
                ok_oof = True
                for p in train_ids:
                    j = assign.get(p)
                    if j is None:
                        ok_oof = False
                        fold_err[f] = f"患者 {p} 不在 fold{f} 内层划分中（官方 train ∩ label 缺失）"
                        break
                    oof_fold[p] = j
                    oof_dist[j] = oof_dist.get(j, 0) + 1
                if not ok_oof:
                    all_folds_ok = False
                    continue

                # ---- OOF 风险组装（内层交叉拟合）+ 时间/事件一致性（同 4a-1：取 P 臂记录）
                ok_tr = True
                times_tr = []
                events_tr = []
                X_tr = {c: [] for c in ("C", "P", "G", "PG")}
                oof_missing = []
                oof_sources = {}
                max_td_oof = 0.0
                for p in train_ids:
                    j = oof_fold[p]
                    recs = {a: regen[(study, a)]["folds"][str(f)]["train_records"][p]
                            for a in ("P", "G", "PG")}
                    recs["C"] = regen[(study, c_arm)]["folds"][str(f)]["train_records"][p]
                    t0 = recs["P"]["time"]
                    for a in ("G", "PG", "C"):
                        if abs(recs[a]["time"] - t0) > TIME_TOL:
                            ok_tr = False
                            fold_err[f] = f"训练折患者 {p} 臂间时间不一致"
                            break
                        if (recs[a]["censorship"] == 0.0) != (recs["P"]["censorship"] == 0.0):
                            ok_tr = False
                            fold_err[f] = f"训练折患者 {p} 臂间删失不一致"
                            break
                    if not ok_tr:
                        break
                    times_tr.append(t0)
                    events_tr.append(recs["P"]["censorship"] == 0.0)
                    for a_key, arm in (("P", "P"), ("G", "G"), ("PG", "PG"), ("C", c_arm)):
                        hit = inner_risks[study][arm][f].get(p)
                        if hit is None:
                            oof_missing.append((p, arm))
                            ok_tr = False
                            fold_err[f] = f"患者 {p} 在 {arm} fold{f} 内层 val pkl 缺失（OOF 组装失败）"
                            break
                        jj, r = hit
                        if jj != j:
                            ok_tr = False
                            fold_err[f] = f"患者 {p} 内层折记录 {jj} 与划分 {j} 不一致"
                            break
                        X_tr[a_key].append(r[1])
                        oof_sources[p] = oof_sources.get(p, set()) | {f"{arm}:i{jj}"}
                        max_td_oof = max(max_td_oof, abs(r[0] - t0))
                    if not ok_tr:
                        break
                if not ok_tr:
                    all_folds_ok = False
                    continue
                events_tr = np.asarray(events_tr, dtype=bool)
                times_tr = np.asarray(times_tr, dtype=float)
                X_tr = {c: np.asarray(v, dtype=float) for c, v in X_tr.items()}
                if events_tr.sum() < 1:
                    all_folds_ok = False
                    fold_err[f] = "训练折对齐集无事件"
                    continue
                if not np.all(np.isfinite(np.column_stack([X_tr[c] for c in ("C", "P", "G", "PG")]))):
                    all_folds_ok = False
                    fold_err[f] = "训练折 OOF 组装风险含非有限值"
                    continue
                # 每患者恰一次来源（各臂各自一个内层折，且与划分一致）
                multi_src = {p: s for p, s in oof_sources.items() if len(s) != 4}
                if multi_src:
                    all_folds_ok = False
                    fold_err[f] = f"训练折患者多/少来源: {list(multi_src.items())[:5]}"
                    continue

                # ---- 内层 4 折 CV（OOF 风险上，固定种子置换，同 4a-1）
                scores, inner_errs = inner_cv_scores(train_ids, X_tr, events_tr, times_tr)

                # ---- 外层拟合全部候选（交叉拟合 OOF 训练风险）+ 验证折 C（现有 val pkl 风险）
                val_times = np.asarray([slide_label[p][0] for p in val_ids], dtype=float)
                val_events = np.asarray([slide_label[p][1] for p in val_ids], dtype=bool)
                raw_val = {c: np.asarray([arms_here[c][p][1] for p in val_ids], dtype=float)
                           for c in ("C", "P", "G", "PG")}
                X_val = {name: np.column_stack([raw_val[c] for c in LEARNER_COVS[name]])
                         for name in SINGLES + COMBOS}
                X_tr_learner = {name: np.column_stack([X_tr[c] for c in LEARNER_COVS[name]])
                                for name in SINGLES + COMBOS}
                outer = {}
                for name, alpha in CAND_ORDER:
                    beta, n_tr, n_ev_tr, err, msgs = fit_cox_checked(
                        X_tr_learner[name], events_tr, times_tr, alpha)
                    rec = {"beta": [float(b) for b in beta] if beta is not None else None,
                           "err": err, "converged": err is None,
                           "n_train": n_tr, "n_train_events": n_ev_tr,
                           "warnings": msgs, "inner_c_mean": scores.get((name, alpha)),
                           "inner_err": inner_errs.get((name, alpha)),
                           "outer_c": None, "risk_val": None}
                    if err is None:
                        risk_val = X_val[name] @ beta
                        rec["risk_val"] = risk_val
                        rec["outer_c"] = cidx(val_events, val_times, risk_val)
                    outer[(name, alpha)] = rec

                sel_alpha = {}
                for name in COMBOS:
                    sel_alpha[name] = select_alpha_for_learner(scores, name)

                winner = select_winner(scores)
                c_sl = None
                risk_sl = None
                if winner is None:
                    all_folds_ok = False
                    fold_err[f] = "内层 CV 全部候选失败，无可用 super learner"
                else:
                    wname, walpha = winner
                    wrec = outer[(wname, walpha)]
                    if wrec["err"] is not None:
                        all_folds_ok = False
                        fold_err[f] = f"内层最优 ({wname}, α={walpha}) 外层拟合失败: {wrec['err']}"
                    elif wrec["outer_c"] is None:
                        all_folds_ok = False
                        fold_err[f] = f"内层最优 ({wname}, α={walpha}) 验证折无可比较对"
                    else:
                        c_sl = wrec["outer_c"]
                        risk_sl = wrec["risk_val"]

                raw_c = {}
                for c in ("C", "P", "G", "PG"):
                    raw_c[c] = cidx(val_events, val_times, raw_val[c])

                order = np.lexsort((np.asarray(val_ids), 1 - val_events.astype(int)))
                ev_pos = np.flatnonzero(val_events[order])
                cen_pos = np.flatnonzero(~val_events[order])
                risks_fd = {"C": raw_val["C"][order], "P": raw_val["P"][order],
                            "G": raw_val["G"][order], "PG": raw_val["PG"][order]}
                for name in COMBOS:
                    for alpha in ALPHAS:
                        rec = outer[(name, alpha)]
                        if rec["risk_val"] is not None:
                            risks_fd[f"{name}@{alpha}"] = rec["risk_val"][order]
                fd = {"fold": f, "time": val_times[order], "event": val_events[order],
                      "ev_pos": ev_pos, "cen_pos": cen_pos,
                      "n_ev": int(ev_pos.size), "n_cen": int(cen_pos.size),
                      "n": len(val_ids), "n_events": int(val_events.sum()),
                      "n_train": len(train_ids), "n_train_events": int(events_tr.sum()),
                      "risks": risks_fd, "ids": np.asarray(val_ids, dtype=object)[order],
                      "raw_c": raw_c, "max_time_diff": max_td,
                      "removed": removed, "removed_tr": removed_tr,
                      "oof_fold_dist": oof_dist, "oof_missing": oof_missing,
                      "max_time_diff_oof": max_td_oof}
                if c_sl is not None:
                    fd["risks"]["SL"] = risk_sl[order]
                    fd["c_sl"] = c_sl
                fold_data[f] = fd
                sl_info[f] = {"c_sl": c_sl, "risk_sl": risk_sl, "ids": val_ids,
                              "winner": winner}
                oof_summary[str(f)] = {
                    "n_train": fd["n_train"], "n_train_events": fd["n_train_events"],
                    "oof_fold_dist": {str(k): v for k, v in sorted(oof_dist.items())},
                    "n_oof_missing": len(oof_missing), "oof_missing": oof_missing,
                    "max_time_diff_oof": float(max_td_oof),
                }
                info_detail[tag]["folds"][str(f)] = {
                    "n": fd["n"], "n_events": fd["n_events"],
                    "n_train": fd["n_train"], "n_train_events": fd["n_train_events"],
                    "max_time_diff_val": fd["max_time_diff"],
                    "removed_val": {a: removed[a] for a in removed},
                    "removed_train_n": {a: len(removed_tr[a]) for a in removed_tr},
                    "oof_fold_dist": {str(k): v for k, v in sorted(oof_dist.items())},
                    "n_oof_missing": len(oof_missing),
                    "max_time_diff_oof": float(max_td_oof),
                    "inner_scores": {f"{n}@α={a}": scores.get((n, a)) for n, a in CAND_ORDER},
                    "winner": None if winner is None else f"{winner[0]}@α={winner[1]}",
                    "sel_alpha_by_learner": {n: sel_alpha[n] for n in COMBOS},
                    "outer": {f"{n}@α={a}": {"beta": outer[(n, a)]["beta"],
                                            "converged": outer[(n, a)]["converged"],
                                            "err": outer[(n, a)]["err"],
                                            "outer_c": outer[(n, a)]["outer_c"],
                                            "inner_c_mean": outer[(n, a)]["inner_c_mean"]}
                              for n, a in CAND_ORDER},
                    "c_sl": c_sl,
                }
                beta_report[f"{tag}__fold{f}"] = {
                    f"{n}@α={a}": {"beta": outer[(n, a)]["beta"], "converged": outer[(n, a)]["converged"],
                                  "err": outer[(n, a)]["err"]}
                    for n, a in CAND_ORDER}

                # ---- folds.csv 行：align / oof / learner / sl
                ikey = (ds, clinical, f)
                irow = a41_align_map.get(ikey)
                align_match = None
                if irow is None:
                    align_match = "4a-1 folds.csv 缺 align 行"
                else:
                    for col, mylist in (("removed_from_P", removed["P"]),
                                        ("removed_from_G", removed["G"]),
                                        ("removed_from_PG", removed["PG"]),
                                        ("removed_from_C", removed["C"])):
                        init_list = str(irow.__getattribute__(col))
                        init_list = [x for x in init_list.split(";") if x != "" and x != "nan"]
                        if init_list != mylist:
                            align_match = f"{col} 与 4a-1 不一致"
                            break
                    if align_match is None and int(irow.n) != fd["n"]:
                        align_match = f"n 与 4a-1 不一致: 新={fd['n']} 4a-1={irow.n}"
                verify_report["align_vs_a41"][f"{tag}__fold{f}"] = {
                    "ok": align_match is None, "reason": align_match,
                    "n": fd["n"], "a41_n": None if irow is None else int(irow.n)}
                init_nt = a41_ntrain_map.get((ds, clinical, f))
                ntrain_match = None
                if init_nt is None:
                    ntrain_match = "4a-1 folds.csv 缺 learner 行"
                elif int(init_nt[0]) != fd["n_train"] or float(init_nt[1]) != fd["n_train_events"]:
                    ntrain_match = (f"n_train 与 4a-1 不一致: 新={fd['n_train']}/{fd['n_train_events']} "
                                    f"4a-1={init_nt[0]}/{init_nt[1]}")
                verify_report["ntrain_vs_a41"][f"{tag}__fold{f}"] = {
                    "ok": ntrain_match is None, "reason": ntrain_match,
                    "n_train": fd["n_train"], "n_train_events": fd["n_train_events"],
                    "a41": init_nt}

                fold_rows.append({
                    "dataset": ds, "clinical": clinical, "kind": "align",
                    "candidate": "", "learner": "", "alpha": None,
                    "fold": f, "n": fd["n"], "n_events": fd["n_events"],
                    "n_train": fd["n_train"], "n_train_events": fd["n_train_events"],
                    "beta": "", "converged": 0, "err": "",
                    "inner_c_mean": None, "outer_c": None,
                    "is_winner": 0, "sel_alpha_for_learner": 0,
                    "status": "complete" if fold_err.get(f) is None else "不验收",
                    "removed_from_P": ";".join(removed["P"]),
                    "removed_from_G": ";".join(removed["G"]),
                    "removed_from_PG": ";".join(removed["PG"]),
                    "removed_from_C": ";".join(removed["C"]),
                    "max_time_diff": max_td,
                    "train_risk": "内层交叉拟合OOF（4a-2 定稿）",
                    "oof_missing": ";".join(f"{p}:{a}" for p, a in oof_missing),
                    "oof_max_time_diff": max_td_oof,
                    "oof_fold_dist": ";".join(f"j{k}={v}" for k, v in sorted(oof_dist.items())),
                })
                for name, alpha in CAND_ORDER:
                    rec = outer[(name, alpha)]
                    fold_rows.append({
                        "dataset": ds, "clinical": clinical, "kind": "learner",
                        "candidate": f"{name}@α={alpha}", "learner": name, "alpha": alpha,
                        "fold": f, "n": fd["n"], "n_events": fd["n_events"],
                        "n_train": fd["n_train"], "n_train_events": fd["n_train_events"],
                        "beta": ";".join(f"{b:.12g}" for b in rec["beta"]) if rec["beta"] else "",
                        "converged": int(rec["converged"]), "err": rec["err"] or "",
                        "inner_c_mean": rec["inner_c_mean"], "outer_c": rec["outer_c"],
                        "is_winner": int(winner is not None and (name, alpha) == winner),
                        "sel_alpha_for_learner": int(name in COMBOS and sel_alpha[name] == alpha),
                        "status": "complete" if rec["converged"] else "不验收",
                        "train_risk": "内层交叉拟合OOF",
                    })
                fold_rows.append({
                    "dataset": ds, "clinical": clinical, "kind": "sl",
                    "candidate": "", "learner": (winner[0] if winner else ""),
                    "alpha": (winner[1] if winner else None),
                    "fold": f, "n": fd["n"], "n_events": fd["n_events"],
                    "n_train": fd["n_train"], "n_train_events": fd["n_train_events"],
                    "beta": ((";".join(f"{b:.12g}" for b in outer[winner]["beta"])) if winner else ""),
                    "converged": (1 if (winner and outer[winner]["converged"]) else 0),
                    "err": fold_err.get(f, ""),
                    "inner_c_mean": (scores.get(winner) if winner else None),
                    "outer_c": c_sl,
                    "is_winner": 1, "sel_alpha_for_learner": 0,
                    "status": "complete" if (winner and c_sl is not None) else "不验收",
                    "train_risk": "内层交叉拟合OOF",
                })
                log(f"[{tag}] fold{f}: n_train={fd['n_train']} (交叉拟合 OOF, 内层折分布={oof_dist}) "
                    f"n_val={fd['n']} winner={winner} C_SL={c_sl} align_match={align_match} "
                    f"ntrain_match={ntrain_match}")

            verify_report["oof_assembly"][tag] = oof_summary

            # ---------- 汇总行
            if all_folds_ok:
                # C_context（同 4a-1 口径；与 4a-1 d_folds 逐位对照 =0）
                for c in ("C", "P", "G", "PG"):
                    c_folds = [fold_data[f]["raw_c"][c] for f in range(5)]
                    ctx_key = (ds, clinical, f"C({c})")
                    irow = a41_ctx_map.get(ctx_key)
                    ctx_ok = True
                    ctx_diff = None
                    if irow is None:
                        ctx_ok = False
                        ctx_diff = "4a-1 summary 缺该 C_context 行"
                    else:
                        ext_d = ast.literal_eval(irow.d_folds)
                        diffs = [abs(a - b) for a, b in zip(c_folds, ext_d)]
                        ctx_diff = float(max(diffs)) if diffs else None
                        if len(diffs) != 5 or ctx_diff > MAX_ABS_CSV_DIFF:
                            ctx_ok = False
                    verify_report["ctx_vs_a41"][f"{tag}__{c}"] = {
                        "ok": ctx_ok, "max_abs_diff": ctx_diff,
                        "c_folds": c_folds,
                        "a41_d_folds": None if irow is None else ast.literal_eval(irow.d_folds)}
                    summary_rows.append({
                        "dataset": ds, "comparison": f"C({c})", "kind": "C_context",
                        "modality": "", "clinical": clinical,
                        "in_sample": "否（每折内层搜索防泄露）" if clinical == "搜索" else "否",
                        "arm_a": f"{c}({c_arm})", "arm_b": "",
                        "status": "complete", "reason": "",
                        "c_a_mean": float(np.mean(c_folds)), "c_a_std": float(np.std(c_folds, ddof=1)),
                        "c_b_mean": None, "c_b_std": None,
                        "delta_c": None, "ci_low": None, "ci_high": None,
                        "verdict": "上下文描述", "d_folds": str(c_folds),
                        "note": (f"四臂（P/G/PG/{c_arm}）验证 pkl 交集口径，"
                                 f"n={[fold_data[f]['n'] for f in range(5)]}，"
                                 f"n_events={[fold_data[f]['n_events'] for f in range(5)]}；"
                                 f"原始风险 c-index；与 4a-1 d_folds 对照 max|Δ|={ctx_diff}"),
                    })
                for name in COMBOS:
                    for alpha in ALPHAS:
                        c_folds = [info_detail[tag]["folds"][str(f)]["outer"][f"{name}@α={alpha}"]["outer_c"]
                                   for f in range(5)]
                        ok = all(x is not None for x in c_folds)
                        sel_by_fold = [sel_alpha_of(info_detail[tag], f, name) for f in range(5)]
                        selected = ok and all(a == alpha for a in sel_by_fold)
                        summary_rows.append({
                            "dataset": ds, "comparison": f"C_stack({name},α={alpha})", "kind": "C_stack",
                            "modality": "", "clinical": clinical,
                            "in_sample": "否（内层交叉拟合OOF）",
                            "arm_a": f"stack({name},α={alpha})", "arm_b": "",
                            "status": "complete" if ok else "不验收",
                            "reason": "" if ok else "某折 Cox 失败/无 C",
                            "c_a_mean": float(np.mean(c_folds)) if ok else None,
                            "c_a_std": float(np.std(c_folds, ddof=1)) if ok else None,
                            "c_b_mean": None, "c_b_std": None,
                            "delta_c": None, "ci_low": None, "ci_high": None,
                            "verdict": "上下文描述", "d_folds": str(c_folds),
                            "note": ("β 在训练折内层交叉拟合 OOF 风险上拟合（4a-2 定稿，无泄露）；"
                                     "该变体为增量口径（per-learner 内层选 α 逐折全为该值）"
                                     if selected else ""),
                        })
                sl_folds = [fold_data[f]["c_sl"] for f in range(5)]
                winners = [sl_info[f]["winner"] for f in range(5)]
                wc = {}
                for w in winners:
                    wc[winner_class(w[0])] = wc.get(winner_class(w[0]), 0) + 1
                summary_rows.append({
                    "dataset": ds, "comparison": "C_SL", "kind": "C_SL",
                    "modality": "", "clinical": clinical,
                    "in_sample": "否（内层交叉拟合OOF）",
                    "arm_a": "离散 super learner", "arm_b": "",
                    "status": "complete", "reason": "",
                    "c_a_mean": float(np.mean(sl_folds)), "c_a_std": float(np.std(sl_folds, ddof=1)),
                    "c_b_mean": None, "c_b_std": None,
                    "delta_c": None, "ci_low": None, "ci_high": None,
                    "verdict": "信息层保守上界（4a-2 定稿口径）", "d_folds": str(sl_folds),
                    "note": "逐折最优: " + ", ".join(f"fold{f}={n}(α={a})" for f, (n, a) in enumerate(winners)),
                })
                summary_rows.append({
                    "dataset": ds, "comparison": "每折最优学习器分布", "kind": "SL_winner",
                    "modality": "", "clinical": clinical,
                    "in_sample": "否（内层交叉拟合OOF）",
                    "arm_a": "离散 super learner", "arm_b": "",
                    "status": "complete", "reason": "",
                    "c_a_mean": None, "c_a_std": None, "c_b_mean": None, "c_b_std": None,
                    "delta_c": None, "ci_low": None, "ci_high": None,
                    "verdict": "每折最优学习器清单（OOF 内层选择）", "d_folds": None,
                    "note": "分布: " + ", ".join(f"{k}={v}" for k, v in sorted(wc.items())) +
                            "；逐折: " + ", ".join(f"fold{f}={n}(α={a})" for f, (n, a) in enumerate(winners)),
                })

                # ---------- bootstrap 准备：多重性矩阵 + 快路径自验
                Ms = multiplicity_matrix(list(fold_data[f] for f in range(5)))
                max_vd, verr = verify_fast_bootstrap(
                    list(fold_data[f] for f in range(5)), Ms, "C", "P")
                verify_report["fast_bootstrap_verify"][tag] = {
                    "ok": verr is None and max_vd == 0.0,
                    "max_abs_diff_vs_sksurv": max_vd, "err": verr,
                    "n_checked_iters": VERIFY_N_ITERS}
                if verr is not None or max_vd != 0.0:
                    log(f"[verify] {tag}: 快路径自验失败 verr={verr} max_d={max_vd} → 中止")
                    raise SystemExit(f"fast bootstrap 自验失败: {tag} {verr} {max_vd}")
                log(f"[verify] {tag}: 快路径自验通过（前 {VERIFY_N_ITERS} 次重采样与 sksurv 直算 "
                    f"max|Δ|={max_vd}）")

                # ---------- 6 个关键增量（交叉拟合 OOF 拟合 → 与 4a-1 逐行对照）
                for inc_name, combo, base in INCREMENTS:
                    status = "complete"
                    reason = ""
                    d_folds = []
                    stack_c_folds = []
                    base_c_folds = []
                    for f in range(5):
                        fd = fold_data[f]
                        alpha_f = sel_alpha_of(info_detail[tag], f, combo)
                        if alpha_f is None:
                            status, reason = "不验收", f"fold{f}: {combo} 无可用 alpha（内层全失败）"
                            break
                        key_a = f"{combo}@{alpha_f}"
                        if key_a not in fd["risks"]:
                            status, reason = "不验收", f"fold{f}: {combo}(α={alpha_f}) 外层风险缺失（Cox 失败/病态）"
                            break
                        c_a = cidx(fd["event"], fd["time"], fd["risks"][key_a])
                        c_b = fd["raw_c"].get(base)
                        if c_a is None or c_b is None:
                            status, reason = "不验收", f"fold{f}: 原始折无可比较生存对"
                            break
                        stack_c_folds.append(c_a)
                        base_c_folds.append(c_b)
                        d_folds.append(c_a - c_b)
                    lo, hi, berr = None, None, None
                    if status == "complete" and not args_cli.no_bootstrap:
                        flist = []
                        for f in range(5):
                            fd = fold_data[f]
                            fd_aug = dict(fd)
                            fd_aug["risks"] = dict(fd["risks"])
                            alpha_f = sel_alpha_of(info_detail[tag], f, combo)
                            fd_aug["risks"]["A"] = fd["risks"][f"{combo}@{alpha_f}"]
                            fd_aug["risks"]["B"] = fd["risks"][base]
                            flist.append(fd_aug)
                        lo, hi, berr = bootstrap_delta_fast(flist, Ms, "A", "B")
                        if berr:
                            status, reason = "不验收", berr
                    if status == "complete":
                        d_mean = float(np.mean(d_folds))
                        alpha_str = ",".join(f"fold{f}={sel_alpha_of(info_detail[tag], f, combo)}"
                                             for f in range(5))
                        irow = a41_inc_map.get((ds, f"{inc_name}({clinical})"))
                        init_cols = {}
                        if irow is None:
                            init_cols = {"init_status": "4a-1缺行", "init_delta_c": None,
                                         "init_ci_low": None, "init_ci_high": None,
                                         "init_verdict": None, "sign_change": "4a-1缺行",
                                         "sig_change": "4a-1缺行"}
                        else:
                            init_cols = {
                                "init_status": str(irow.status), "init_delta_c": float(irow.delta_c),
                                "init_ci_low": float(irow.ci_low), "init_ci_high": float(irow.ci_high),
                                "init_verdict": str(irow.verdict),
                                "sign_change": sign_change_str(float(irow.delta_c), d_mean),
                                "sig_change": (sig_change_str(float(irow.ci_low), float(irow.ci_high),
                                                             lo, hi)
                                               if lo is not None else ""),
                            }
                        summary_rows.append({
                            "dataset": ds, "comparison": f"{inc_name}({clinical})", "kind": "ΔC_info",
                            "modality": combo, "clinical": clinical,
                            "in_sample": "否（内层交叉拟合OOF）",
                            "arm_a": f"stack({combo})", "arm_b": base,
                            "status": "complete", "reason": "",
                            "c_a_mean": float(np.mean(stack_c_folds)),
                            "c_a_std": float(np.std(stack_c_folds, ddof=1)),
                            "c_b_mean": float(np.mean(base_c_folds)),
                            "c_b_std": float(np.std(base_c_folds, ddof=1)),
                            "delta_c": d_mean, "ci_low": lo, "ci_high": hi,
                            "verdict": verdict_delta(lo, hi) if lo is not None else "描述性",
                            "d_folds": str(d_folds),
                            "note": (f"{combo} α 逐折={alpha_str}（per-learner 内层选 α，交叉拟合 OOF 风险）；"
                                     f"训练折交叉拟合 OOF（n_train={[fold_data[f]['n_train'] for f in range(5)]}）；"
                                     f"四臂验证交集口径 n={[fold_data[f]['n'] for f in range(5)]}"),
                            **init_cols,
                        })
                    else:
                        summary_rows.append({
                            "dataset": ds, "comparison": f"{inc_name}({clinical})", "kind": "ΔC_info",
                            "modality": combo, "clinical": clinical,
                            "in_sample": "否（内层交叉拟合OOF）",
                            "arm_a": f"stack({combo})", "arm_b": base,
                            "status": status, "reason": reason,
                            "c_a_mean": None, "c_a_std": None, "c_b_mean": None, "c_b_std": None,
                            "delta_c": None, "ci_low": None, "ci_high": None,
                            "verdict": None, "d_folds": None, "note": "",
                            "init_status": None, "init_delta_c": None,
                            "init_ci_low": None, "init_ci_high": None,
                            "init_verdict": None, "sign_change": "", "sig_change": "",
                        })
                    info_detail[tag]["increments"][inc_name] = {
                        "status": status, "reason": reason,
                        "alpha_by_fold": {str(f): sel_alpha_of(info_detail[tag], f, combo) for f in range(5)},
                    }

                # ---------- 自检：组合 vs 其单协变量子模型
                selfcheck_detail[tag] = {}
                for combo, single in SELFCHECK_PAIRS:
                    status = "complete"
                    reason = ""
                    for f in range(5):
                        fd = fold_data[f]
                        alpha_f = sel_alpha_of(info_detail[tag], f, combo)
                        if alpha_f is None:
                            status, reason = "不验收", f"fold{f}: {combo} 无可用 alpha"
                            break
                        if f"{combo}@{alpha_f}" not in fd["risks"]:
                            status, reason = "不验收", f"fold{f}: {combo} 外层风险缺失"
                            break
                    lo, hi, berr = None, None, None
                    if status == "complete" and not args_cli.no_bootstrap:
                        flist = []
                        for f in range(5):
                            fd = fold_data[f]
                            fd_aug = dict(fd)
                            fd_aug["risks"] = dict(fd["risks"])
                            alpha_f = sel_alpha_of(info_detail[tag], f, combo)
                            fd_aug["risks"]["A"] = fd["risks"][f"{combo}@{alpha_f}"]
                            fd_aug["risks"]["B"] = fd["risks"][single]
                            flist.append(fd_aug)
                        lo, hi, berr = bootstrap_delta_fast(flist, Ms, "A", "B")
                        if berr:
                            status, reason = "不验收", berr
                    failed = (lo is not None) and (hi < 0)
                    if status == "complete":
                        combo_c_folds = []
                        d_folds_sc = []
                        for f in range(5):
                            fd = fold_data[f]
                            alpha_f = sel_alpha_of(info_detail[tag], f, combo)
                            c_comb = cidx(fd["event"], fd["time"], fd["risks"][f"{combo}@{alpha_f}"])
                            combo_c_folds.append(c_comb)
                            d_folds_sc.append(c_comb - fd["raw_c"][single])
                        alpha_str = ",".join(f"fold{f}={sel_alpha_of(info_detail[tag], f, combo)}"
                                             for f in range(5))
                        summary_rows.append({
                            "dataset": ds, "comparison": f"自检 {combo}−{single}({clinical})",
                            "kind": "selfcheck",
                            "modality": combo, "clinical": clinical,
                            "in_sample": "否（内层交叉拟合OOF）",
                            "arm_a": f"stack({combo})", "arm_b": single,
                            "status": "complete", "reason": "",
                            "c_a_mean": float(np.mean(combo_c_folds)),
                            "c_a_std": float(np.std(combo_c_folds, ddof=1)),
                            "c_b_mean": float(np.mean([fold_data[f]["raw_c"][single] for f in range(5)])),
                            "c_b_std": float(np.std([fold_data[f]["raw_c"][single] for f in range(5)], ddof=1)),
                            "delta_c": float(np.mean(d_folds_sc)), "ci_low": lo, "ci_high": hi,
                            "verdict": verdict_delta(lo, hi) if lo is not None else "描述性",
                            "d_folds": str(d_folds_sc),
                            "note": ("自检失败（疑仍有泄露）：C(组合) 显著低于单协变量子模型" if failed
                                     else "自检通过") + f"；{combo} α 逐折={alpha_str}",
                        })
                        selfcheck_detail[tag][f"{combo}−{single}"] = {
                            "status": status, "delta": float(np.mean(d_folds_sc)),
                            "ci_low": lo, "ci_high": hi, "failed": bool(failed)}
                    else:
                        summary_rows.append({
                            "dataset": ds, "comparison": f"自检 {combo}−{single}({clinical})",
                            "kind": "selfcheck",
                            "modality": combo, "clinical": clinical,
                            "in_sample": "否（内层交叉拟合OOF）",
                            "arm_a": f"stack({combo})", "arm_b": single,
                            "status": status, "reason": reason,
                            "c_a_mean": None, "c_a_std": None, "c_b_mean": None, "c_b_std": None,
                            "delta_c": None, "ci_low": None, "ci_high": None,
                            "verdict": None, "d_folds": None, "note": "",
                        })
                        selfcheck_detail[tag][f"{combo}−{single}"] = {
                            "status": status, "reason": reason}
                n_fail = sum(1 for v in selfcheck_detail[tag].values() if v.get("failed"))
                log(f"[selfcheck] {tag}: 11 对中自检失败 {n_fail} 对："
                    f"{[k for k, v in selfcheck_detail[tag].items() if v.get('failed')]}")

                # ---------- β_C 分布对照（4a-1 OOF组装 vs 4a-2 交叉拟合）
                for combo in ("P+C", "G+C", "PG+C", "P+G+C"):
                    for alpha in ALPHAS:
                        new_bc = []
                        init_bc = []
                        for f in range(5):
                            rec = info_detail[tag]["folds"][str(f)]["outer"][f"{combo}@α={alpha}"]
                            new_bc.append(rec["beta"][-1] if rec["beta"] else None)
                            ib = a41_beta_map.get((ds, clinical, f, f"{combo}@α={alpha}"))
                            if ib and str(ib) != "nan":
                                parts = [float(x) for x in str(ib).split(";")]
                                init_bc.append(parts[-1])
                            else:
                                init_bc.append(None)
                        ok = all(x is not None for x in new_bc)
                        summary_rows.append({
                            "dataset": ds, "comparison": f"β_C分布 {combo}@α={alpha}({clinical})",
                            "kind": "beta_ctx",
                            "modality": combo, "clinical": clinical,
                            "in_sample": "否（内层交叉拟合OOF）",
                            "arm_a": "4a-2交叉拟合", "arm_b": "4a-1(OOF组装)",
                            "status": "complete" if ok else "不验收",
                            "reason": "" if ok else "某折 β 缺失",
                            "c_a_mean": float(np.mean(new_bc)) if ok else None,
                            "c_a_std": float(np.std(new_bc, ddof=1)) if ok else None,
                            "c_b_mean": float(np.mean([x for x in init_bc if x is not None])) if any(x is not None for x in init_bc) else None,
                            "c_b_std": float(np.std([x for x in init_bc if x is not None], ddof=1)) if sum(x is not None for x in init_bc) > 1 else None,
                            "delta_c": None, "ci_low": None, "ci_high": None,
                            "verdict": "β_C 分布对照", "d_folds": None,
                            "note": (f"逐折 β_C 4a-2={[None if x is None else round(x, 4) for x in new_bc]}；"
                                     f"4a-1={[None if x is None else round(x, 4) for x in init_bc]}"),
                        })
            else:
                for c in ("C", "P", "G", "PG"):
                    summary_rows.append({
                        "dataset": ds, "comparison": f"C({c})", "kind": "C_context",
                        "modality": "", "clinical": clinical,
                        "in_sample": "否（每折内层搜索防泄露）" if clinical == "搜索" else "否",
                        "arm_a": f"{c}({c_arm})", "arm_b": "",
                        "status": "不验收", "reason": str(fold_err),
                        "c_a_mean": None, "c_a_std": None, "c_b_mean": None, "c_b_std": None,
                        "delta_c": None, "ci_low": None, "ci_high": None,
                        "verdict": None, "d_folds": None, "note": "",
                    })
                for name in COMBOS:
                    for alpha in ALPHAS:
                        summary_rows.append({
                            "dataset": ds, "comparison": f"C_stack({name},α={alpha})",
                            "kind": "C_stack", "modality": "", "clinical": clinical,
                            "in_sample": "否（内层交叉拟合OOF）",
                            "arm_a": f"stack({name},α={alpha})", "arm_b": "",
                            "status": "不验收", "reason": str(fold_err),
                            "c_a_mean": None, "c_a_std": None, "c_b_mean": None, "c_b_std": None,
                            "delta_c": None, "ci_low": None, "ci_high": None,
                            "verdict": None, "d_folds": None, "note": "",
                        })
                for inc_name, combo, base in INCREMENTS:
                    summary_rows.append({
                        "dataset": ds, "comparison": f"{inc_name}({clinical})", "kind": "ΔC_info",
                        "modality": combo, "clinical": clinical,
                        "in_sample": "否（内层交叉拟合OOF）",
                        "arm_a": f"stack({combo})", "arm_b": base,
                        "status": "不验收", "reason": str(fold_err),
                        "c_a_mean": None, "c_a_std": None, "c_b_mean": None, "c_b_std": None,
                        "delta_c": None, "ci_low": None, "ci_high": None,
                        "verdict": None, "d_folds": None, "note": "",
                        "init_status": None, "init_delta_c": None,
                        "init_ci_low": None, "init_ci_high": None,
                        "init_verdict": None, "sign_change": "", "sig_change": "",
                    })
                for combo, single in SELFCHECK_PAIRS:
                    summary_rows.append({
                        "dataset": ds, "comparison": f"自检 {combo}−{single}({clinical})",
                        "kind": "selfcheck",
                        "modality": combo, "clinical": clinical,
                        "in_sample": "否（内层交叉拟合OOF）",
                        "arm_a": f"stack({combo})", "arm_b": single,
                        "status": "不验收", "reason": str(fold_err),
                        "c_a_mean": None, "c_a_std": None, "c_b_mean": None, "c_b_std": None,
                        "delta_c": None, "ci_low": None, "ci_high": None,
                        "verdict": None, "d_folds": None, "note": "",
                    })
                log(f"[info] {tag}: 不验收（{fold_err}）")

    # ---- 阶段 4：交付
    summary_df = pd.DataFrame(summary_rows)
    folds_df = pd.DataFrame(fold_rows)
    summary_df.to_csv(OUT / "summary.csv", index=False)
    folds_df.to_csv(OUT / "folds.csv", index=False)

    # ---- 内层 pkl 覆盖核验（每臂每折：内层 val 并集 = 官方 train ∩ label）
    coverage_report = {}
    for ds, study, _kind in studies:
        for arm in M_ARMS + C_ARMS:
            for f in range(5):
                union = set()
                total = 0
                for j in range(4):
                    recs = load_pkl_records(inner_pkl_path(study, arm, f, j))
                    union |= set(recs)
                    total += len(recs)
                assign = inner_assign[(study, f)]
                expected = set(assign)
                coverage_report[f"{study}__{arm}_f{f}"] = {
                    "n_inner_val_total": total,
                    "n_union": len(union),
                    "n_expected_outer_train": len(expected),
                    "missing_vs_outer_train": sorted(expected - union),
                    "extra": sorted(union - expected),
                }
    verify_report["inner_pkl_coverage"] = coverage_report
    cov_problems = {k: v for k, v in coverage_report.items()
                    if v["missing_vs_outer_train"] or v["extra"]}
    log(f"[inner-cov] 内层 pkl 覆盖: 125 (arm,fold) 组，"
        f"有缺失/多出 {len(cov_problems)} 组：{list(cov_problems)[:10]}")

    # ---- 与 4a-1 对照统计 + run_config
    inc_new = summary_df[summary_df["kind"] == "ΔC_info"]
    comp_stats = {"n_rows": int(len(inc_new)), "n_complete": int((inc_new["status"] == "complete").sum()),
                  "n_failed": int((inc_new["status"] != "complete").sum()),
                  "sign_flips": {}, "sig_changes": {}, "a41_negative": [], "new_negative": [],
                  "a41_negative_resolved": [], "new_negative_new": []}
    for r in inc_new.itertuples():
        if r.status != "complete" or pd.isna(r.delta_c) or pd.isna(r.init_delta_c):
            continue
        sc = str(r.sign_change)
        comp_stats["sign_flips"][sc] = comp_stats["sign_flips"].get(sc, 0) + 1
        if str(r.sig_change) not in ("", "nan") and not str(r.sig_change).startswith("无"):
            comp_stats["sig_changes"][str(r.sig_change)] = comp_stats["sig_changes"].get(str(r.sig_change), 0) + 1
        init_tier = tier_of(r.init_ci_low, r.init_ci_high)
        new_tier = tier_of(r.ci_low, r.ci_high)
        if init_tier is None or new_tier is None:
            continue
        key = f"{r.dataset} {r.comparison}"
        if init_tier < 0:
            comp_stats["a41_negative"].append(key)
            if new_tier >= 0:
                comp_stats["a41_negative_resolved"].append(key)
        if new_tier < 0:
            comp_stats["new_negative"].append(key)
            if init_tier >= 0:
                comp_stats["new_negative_new"].append(key)
    log(f"\n[对比] 4a-1 负增量行={len(comp_stats['a41_negative'])}，其中 4a-2 后消失/减弱={len(comp_stats['a41_negative_resolved'])}")
    log(f"[对比] 符号翻转统计={comp_stats['sign_flips']}")
    log(f"[对比] 显著性变化统计={comp_stats['sig_changes']}")
    if comp_stats["a41_negative"]:
        log(f"[对比] 4a-1 负增量（性能下降）行: {comp_stats['a41_negative']}")
    if comp_stats["a41_negative_resolved"]:
        log(f"[对比] 4a-2 后不再显著为负: {comp_stats['a41_negative_resolved']}")
    if comp_stats["new_negative"]:
        log(f"[对比] 4a-2 仍/新为负: {comp_stats['new_negative']}")

    # β_C 分布汇总（跨 10 组，组合含 C 的逐折 β_C）
    beta_dist = {"per_group": {}, "global": {}}
    new_all = []
    init_all = []
    for r in summary_df[summary_df["kind"] == "beta_ctx"].itertuples():
        if r.status != "complete":
            continue
        key = f"{r.dataset} {r.comparison}"
        beta_dist["per_group"][key] = {"new_mean": r.c_a_mean, "new_std": r.c_a_std,
                                       "init_mean": r.c_b_mean, "init_std": r.c_b_std,
                                       "note": r.note}
        new_all.append(r.c_a_mean)
        if r.c_b_mean is not None:
            init_all.append(r.c_b_mean)
    beta_dist["global"] = {
        "n_group_alpha_rows": len(new_all),
        "new_median_beta_c": float(np.median(new_all)) if new_all else None,
        "init_median_beta_c": float(np.median(init_all)) if init_all else None,
        "new_mean_abs_beta_c": float(np.mean(np.abs(new_all))) if new_all else None,
        "init_mean_abs_beta_c": float(np.mean(np.abs(init_all))) if init_all else None,
        "new_n_near_zero_lt_005": int(sum(1 for x in new_all if abs(x) < 0.05)),
        "init_n_near_zero_lt_005": int(sum(1 for x in init_all if abs(x) < 0.05)),
    }
    log(f"[β_C] 跨组均值: 4a-2交叉拟合={beta_dist['global']['new_median_beta_c']} "
        f"4a-1={beta_dist['global']['init_median_beta_c']}；"
        f"|β_C|<0.05 的组-α 行: 4a-2={beta_dist['global']['new_n_near_zero_lt_005']} "
        f"4a-1={beta_dist['global']['init_n_near_zero_lt_005']}")

    # 训练执行摘要（命令/卡号/耗时）
    training_runs_detail = {}
    device_hist = {}
    for r in truns:
        key = r.get("run_name")
        training_runs_detail[key] = {
            "status": r.get("status"), "device": r.get("device"),
            "elapsed_s": r.get("elapsed_s"), "command": r.get("command"),
        }
        if r.get("status") == "ok":
            device_hist[r.get("device")] = device_hist.get(r.get("device"), 0) + 1
    card_switches = []
    if (LOG_DIR / "gpu_poll.log").is_file():
        for line in (LOG_DIR / "gpu_poll.log").read_text(encoding="utf-8").splitlines():
            if "card_switch" in line:
                card_switches.append(line.strip())

    run_config = {
        "experiment": "field_signal_15_4a2 (Exp03-MM-ext07 4a-2 定稿：全量交叉拟合 stacking)",
        "spec": "experiments/Exp03_编码模型与模态背景对照/Exp03-MM-ext07_信息层与实现层拆解.md（2026-11-30 修订（4a 交叉拟合修正）段）",
        "generated": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "scope": ("5 癌种（BRCA/KIRC/LIHC/LUAD/LUSC）× 2 临床集（论文/搜索）× 6 关键增量 = 60 行 "
                  "（逐行并列 4a-1 值）+ 11 对/组自检 = 110 行 + C_context/C_stack/C_SL 上下文行 + "
                  "β_C 分布对照；训练折 β 全部在内层交叉拟合 OOF 风险上拟合（无泄露），"
                  "测试折风险沿用现有 val pkl（与 4a-1 逐位一致）。"),
        "params": {
            "n_bootstrap": N_BOOTSTRAP, "bootstrap_seed": BOOTSTRAP_SEED,
            "quantiles": QUANTILES, "quantile_method": "linear",
            "tied_tol": TIED_TOL, "epsilon_delta_c": EPSILON,
            "time_tol": TIME_TOL, "max_abs_csv_diff": MAX_ABS_CSV_DIFF,
            "max_abs_beta": MAX_ABS_BETA,
            "cox": "sksurv.linear_model.CoxPHSurvivalAnalysis(alpha∈{0,0.01}, ties='efron')",
            "learner_library": {"singles": SINGLES, "combos": COMBOS, "alphas": ALPHAS,
                                "covariates": LEARNER_COVS,
                                "note": "与 4a-1/初版同库：4 单 + 5 组合 = 9 学习器、14 个 (学习器, alpha) 候选。"},
            "inner_cv": {
                "k": INNER_K, "seed": INNER_SEED,
                "split": "固定种子置换（np.random.default_rng(1234)）+ 4 连续块（与 4a-1/初版一致）",
                "selection": "按内层平均 C 在 14 个候选中取最大（并列取靠前）；内层在交叉拟合 OOF 风险上进行",
                "per_learner_alpha": "增量行 C_stack(组合) 使用 per-learner 内层选 α（与 4a-1 一致）",
            },
            "increments": [f"{n}: C_stack({c}) − C({b})" for n, c, b in INCREMENTS],
            "bootstrap_note": ("患者级配对 bootstrap：每比较单独 np.random.default_rng(0)；逐折事件/删失分抽；"
                               "同一患者 time/event/各风险一起抽；d=逐折配对差 2000 次取 5 折平均差的 "
                               "2.5%/97.5% 分位。抽样序列与 4a-1 逐位一致（同 rng、同逐折先事件后删失，"
                               "测试折患者与顺序完全相同）。"),
            "fast_bootstrap": ("c-index 用多重性矩阵向量化实现（cidx_batch）：可比/一致/平局定义与 "
                               "sksurv.concordance_index_censored(tied_tol=1e-8) 完全一致，分子/分母为 "
                               "整数与 0.5 的精确和 → 与 sksurv 逐次调用位级相同；脚本内每组用同一 "
                               "default_rng(0) 抽样序列对前 100 次重采样与 sksurv 直算比对，"
                               "max|Δ| 必须为 0（见 verification.fast_bootstrap_verify）。"),
            "device": "纯 CPU（CUDA_VISIBLE_DEVICES=\"\"、OMP/MKL 2 线程；本脚本不导入 torch）",
            "versions": {
                "numpy": np.__version__, "pandas": pd.__version__,
                "sksurv": __import__("sksurv").__version__,
            },
        },
        "crossfit_training": {
            "n_runs": len(truns), "n_ok": n_ok, "n_fail": n_fail, "n_missing": n_missing,
            "run_name_rule": "{study}__fs15__{arm}_f{f}_i{j}（arm ∈ P/G/PG/Cpaper/Csearch）",
            "exp_group": "field_signal/Exp03_context_dependence/multimodal/ext07_info_impl/4a2_crossfit/runs_inner",
            "modality_of": MODALITY_OF,
            "single_fold_args": "--k 1 --k_start 0 --k_end 1（--split_dir 只含 splits_0.csv，"
                                "train=3 内折并集、val=第 j 折）",
            "train_args": ("seed=0、max_epochs=12、batch_size=1、radam、lr=5e-4、L2=1e-3、nll_surv、"
                           "n_classes=4、alpha_surv=0.5、cosine、warmup 1、save_best_from_epoch=10、"
                           "num_patches=4096、wandb disabled、encoding_dim=1024、"
                           "SurvPGC env python、子进程 cwd=Clinic_Analyzer（与 ext06 完全一致）"),
            "labels": ("brca/kirc/lihc: results/labels/{study}__landmark_0_slide.csv；"
                       "luad/lusc: ext06 phase1/_work/labels/{study}__landmark_0_slide_covered.csv"),
            "c_paper": "mlp_clinic_flatten + templates/manual_schemes/SURVPGC/fields.json",
            "c_search": ("mlp_clinic_flatten + outputs/field_signal/14_inner_search/{DS}/fold{f}/"
                         "fields.json（= result.json recommended_subset，防泄露子集）"),
            "gpu_discipline": {
                "range": [0, 1, 2], "never": 3,
                "rule": ("每启动一个 P/PG 内层训练前 nvidia-smi 轮询：卡 ∈ {0,1,2}、util<25%、"
                         "空闲 ≥20G、fangyuxuan 进程卡 ∪ {所选卡} ≤ 4；无满足条件卡 sleep 600s 再查；"
                         "同一（癌种×模态×外层折）内层训练尽量同卡；换卡记录于 gpu_poll.log"),
                "gpu_runs": int(sum(1 for r in truns if r.get("device", "").startswith("GPU"))),
                "cpu_runs": int(sum(1 for r in truns if r.get("device") == "CPU")),
                "device_histogram": device_hist,
                "card_switches": card_switches,
                "poll_log": str(LOG_DIR / "gpu_poll.log"),
            },
            "manifest": str(OUT / "train_manifest.json"),
            "inner_split_manifest": str(INNER_OUT / "prep_manifest.json"),
        },
        "inner_split": {
            "rule": ("外层折 f 训练集 = 官方 5foldcv splits_{f}.csv train 列 ∩ label；"
                     "重划 4 内层折（事件/删失分组、组内 sorted 后 shuffle、round-robin 轮转，"
                     "官方 build_stratified_folds 口径；随机源 np.random.default_rng(0)；"
                     "与 field_signal_14_inner_prep.py 同族，k 从 5 改 4）"),
            "outputs": str(INNER_OUT),
        },
        "oof_assembly": {
            "rule": ("对训练折患者 p（四臂 train_records 交集，与 4a-1/初版训练对齐口径一致；"
                     "p ∈ 官方 train ∩ label，恰属一个内层折 j），取内层模型 "
                     "{study}__fs15__{arm}_f{f}_i{j} 的 val pkl 风险作为 p 的 OOF 风险"
                     "（该模型在其余 3 内层折上训练，训练集 ⊂ 外层训练集，绝不含外层测试折患者 → 无泄露）。"
                     "训练拟合的 time/event 沿用 4a-1 口径（四臂 train_records 交叉一致、"
                     "容差 1e-4，取 P 臂记录），OOF 组装只替换风险值。"),
            "leakage_note": ("无泄露（4a-2 定稿口径）。4a-1 的轻微泄露（用外层验证折模型风险组装）"
                             "在本口径下已消除。"),
            "verification": ("50/50 折 0 缺失、每患者恰一次来源（内层折唯一、四臂各一个来源）；"
                             "内层 val pkl 并集 = 官方 train ∩ label（125 (arm,fold) 组全核对）；"
                             "详见 verification.oof_assembly 与 verification.inner_pkl_coverage。"),
        },
        "selfcheck": {
            "rule": ("含某模态的 stacking 不应显著差于其单协变量子模型。对每个组合学习器"
                     "（per-learner 内层选 α）与其每个单协变量子模型做配对差 bootstrap"
                     "（与增量同口径、同抽样序列）；区间上界 hi < 0 → 自检失败（疑仍有泄露）。"),
            "pairs": [f"{c}−{s}" for c, s in SELFCHECK_PAIRS],
            "results": selfcheck_detail,
        },
        "patient_alignment": {
            "rule": ("验证折患者集 = P/G/PG/C 四臂验证 pkl 交集（对称剔除并记录，与 4a-1 同口径）；"
                     "训练折 = 四臂 train_records 交集（与 4a-1 同口径）；"
                     "luad/lusc 剔除名单与 4a-1 folds.csv removed_from_* 列逐字核对"
                     "（见 verification.align_vs_a41）。"),
        },
        "inputs": {
            "labels_sha256": {study: sha256_file(label_file_of(study, "slide"))
                              for _d, study, _k in studies},
            "splits_sha256": {study: {f: sha256_file(SPLIT_DIR / study / f"splits_{f}.csv")
                                      for f in range(5)} for _d, study, _k in studies},
            "a41_summary": str((A41_OUT / "summary.csv").relative_to(ROOT)),
            "a41_summary_sha256": sha256_file(A41_OUT / "summary.csv"),
            "a41_folds_sha256": sha256_file(A41_OUT / "folds.csv"),
            "train_manifest_sha256": sha256_file(OUT / "train_manifest.json"),
            "inner_prep_manifest_sha256": sha256_file(INNER_OUT / "prep_manifest.json"),
        },
        "cache_reuse": cache_reuse,
        "verification": {
            "cache_sha256": ("25 臂 ext07 _work/regen 缓存逐折 checkpoint/val pkl SHA256 "
                             "与磁盘复验；全部通过才用于 train_records（覆盖/时间/事件口径）。"),
            "training_manifest": verify_report["training_manifest"],
            "inner_pkl_coverage": verify_report["inner_pkl_coverage"],
            "ctx_vs_a41": verify_report["ctx_vs_a41"],
            "align_vs_a41": verify_report["align_vs_a41"],
            "ntrain_vs_a41": verify_report["ntrain_vs_a41"],
            "oof_assembly": verify_report["oof_assembly"],
            "fast_bootstrap_verify": verify_report["fast_bootstrap_verify"],
            "beta_convergence": {
                k: {"n_fits": len(v), "n_converged": sum(1 for x in v.values() if x["converged"]),
                    "failed": [n for n, x in v.items() if not x["converged"]] or None}
                for k, v in beta_report.items()},
        },
        "comparison_vs_4a1": comp_stats,
        "beta_distribution": beta_dist,
        "info_layer": info_detail,
        "training_runs_detail": training_runs_detail,
        "command": (
            "cd /data/fangyuxuan/projects/medical_dl/trident_project/CONCH-main/projects && "
            "CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 "
            "/data/fangyuxuan/miniconda3/envs/SurvPGC/bin/python scripts/field_signal_15_4a2_analyze.py"
        ),
        "rerun_commands": {
            "inner_prep": ("cd {ROOT} && /data/fangyuxuan/miniconda3/envs/SurvPGC/bin/python "
                           "scripts/field_signal_15_4a2_inner_prep.py").replace("{ROOT}", str(ROOT)),
            "train_driver": ("cd {ROOT} && /data/fangyuxuan/miniconda3/envs/SurvPGC/bin/python "
                             "scripts/field_signal_15_4a2_train.py").replace("{ROOT}", str(ROOT)),
            "per_run_evaluate_py": ("见 train_manifest.json 每 run 的 command 字段；"
                                    "evaluate.py 单折运行（--k 1 --k_start 0 --k_end 1）"),
            "analyze": ("cd {ROOT} && CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 "
                        "/data/fangyuxuan/miniconda3/envs/SurvPGC/bin/python "
                        "scripts/field_signal_15_4a2_analyze.py").replace("{ROOT}", str(ROOT)),
        },
        "note": ("4a-2 为定稿口径：训练折 β 在内层交叉拟合 OOF 风险上拟合（无泄露），"
                 "测试折风险沿用现有 5 折 CV 折 f 模型 val pkl（= 外层全训练模型，无需新训）。"
                 "summary.csv 的 ΔC_info 行含 4a-1 对照列（init_*）与方向变化标注（sign_change/"
                 "sig_change）；selfcheck 行 kind=selfcheck；β_C 分布对照行 kind=beta_ctx。"),
    }
    (OUT / "run_config.json").write_text(
        json.dumps(run_config, ensure_ascii=False, indent=2, default=list) + "\n", encoding="utf-8")

    def fmt(x):
        return "     None" if x is None else f"{x:+.4f}"

    log("\n===== 60 行增量（4a-2 交叉拟合定稿）与 4a-1 对照 =====")
    for r in summary_rows:
        if r["kind"] == "ΔC_info" and r["status"] == "complete":
            log(f"{r['dataset']:10s} {r['comparison']:16s} 新={fmt(r['delta_c'])} "
                f"[{fmt(r['ci_low'])},{fmt(r['ci_high'])}] {r['verdict']} | "
                f"4a-1={fmt(r['init_delta_c'])} [{fmt(r['init_ci_low'])},{fmt(r['init_ci_high'])}] "
                f"{r['init_verdict']} | 符号:{r['sign_change']} 显著性:{r['sig_change']}")
    n_fail_sc = sum(1 for v in selfcheck_detail.values()
                    for x in v.values() if x.get("failed"))
    log(f"\n===== 自检：{n_fail_sc} 对失败 =====")
    for tag, pairs in selfcheck_detail.items():
        for k, v in pairs.items():
            if v.get("failed"):
                log(f"[自检失败] {tag} {k}: Δ={fmt(v.get('delta'))} "
                    f"CI=[{fmt(v.get('ci_low'))},{fmt(v.get('ci_high'))}]")
    log("\n===== 交付完成 =====")
    for p in [OUT / "summary.csv", OUT / "folds.csv", OUT / "run_config.json", OUT / "run_output.log"]:
        if p.exists():
            log(f"{p}  ({p.stat().st_size} bytes)")
    return 0


def sel_alpha_of(info_tag: dict, f: int, combo: str):
    return info_tag["folds"][str(f)]["sel_alpha_by_learner"].get(combo)


def sign_of(x):
    if x is None or (isinstance(x, float) and (np.isnan(x))):
        return None
    return 1 if x > 1e-12 else (-1 if x < -1e-12 else 0)


def sign_change_str(d_init: float, d_new: float) -> str:
    s_i, s_n = sign_of(d_init), sign_of(d_new)
    if s_i is None or s_n is None:
        return ""
    name = {-1: "负", 0: "零", 1: "正"}
    if s_i == s_n:
        return f"{name[s_i]}→{name[s_n]}"
    return f"{name[s_i]}→{name[s_n]}"


def tier_of(lo, hi):
    if lo is None or hi is None:
        return None
    if (isinstance(lo, float) and np.isnan(lo)) or (isinstance(hi, float) and np.isnan(hi)):
        return None
    if lo > EPSILON:
        return 1
    if hi < -EPSILON:
        return -1
    return 0


def sig_change_str(lo_i, hi_i, lo_n, hi_n) -> str:
    t_i, t_n = tier_of(lo_i, hi_i), tier_of(lo_n, hi_n)
    if t_i is None or t_n is None:
        return ""
    name = {-1: "下降", 0: "不显著", 1: "增益"}
    if t_i == t_n:
        return f"无（{name[t_i]}）"
    return f"{name[t_i]}→{name[t_n]}"


if __name__ == "__main__":
    sys.exit(main())
