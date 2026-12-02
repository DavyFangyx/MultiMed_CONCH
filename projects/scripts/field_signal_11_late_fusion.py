#!/usr/bin/env python3
"""字段实验 11：晚期融合对照——07 的字段组增益里，相加与交互各占多少（修订版 2026-11-26）。

规格：z_notes/experiments/Exp03_编码模型与模态背景对照/多模态机制补充/Exp03-MM-ext03_晚期融合对照_相加与交互.md（修订版）。
要点：
  - 零新训练：只读 07 产物；训练折风险由 07 选定 checkpoint s_{f}_checkpoint.pt
    以 07 同款数据装载（官方 t0 bank + 07 组文件 field_idx、同 label/split/num_patches、
    seed=0）做 return_attn=False 前向推理重生成（仅 P/G/C_k 6 臂×2 癌种）。
  - 装载验收锚点（修订）：同一管线重生成验证折风险与 07 split_{f}_results_val.pkl
    逐患者误差 <= 1e-5；不齐则该臂不验收、不用于 β 拟合。
  - 每折训练折患者上 CoxPHSurvivalAnalysis(alpha=0, efron) 拟合 (r_base, r_clinic) -> β；
    验证折 r_LF = β_base*r_base + β_clinic*r_clinic；C 用 tied_tol=1e-8。
  - 2000 次患者级配对 bootstrap，每比较单独 rng(0)；ΔC_late 用 ε=0.005 三档语言，
    int 不套 ε 按符号区间判定。
  - 纯 CPU（GPU 0-3 被占用时不争卡；CUDA_VISIBLE_DEVICES=，OMP/MKL 2 线程）。

运行（cwd=Clinic_Analyzer，同 07）：
  CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
  /data/fangyuxuan/miniconda3/envs/SurvPGC/bin/python \
  ../scripts/field_signal_11_late_fusion.py [--only P,G,C_stage] [--skip-existing]

交付：results/field_signal/Exp03_context_dependence/multimodal/ext03_fusion/{summary.csv,folds.csv,run_config.json,run_output.log}
"""
from __future__ import annotations

import argparse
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
import torch

ROOT = Path(__file__).resolve().parents[1]
ANALYZER_DIR = ROOT / "Clinic_Analyzer"
sys.path.insert(0, str(ANALYZER_DIR))

from datasets.dataset_survival import SurvivalDatasetFactory  # noqa: E402
from utils.process_args import _process_args  # noqa: E402
from utils.general_utils import _prepare_for_experiment  # noqa: E402
from utils.core_utils import _calculate_risk  # noqa: E402

from sksurv.metrics import concordance_index_censored  # noqa: E402
from sksurv.linear_model import CoxPHSurvivalAnalysis  # noqa: E402
from sksurv.util import Surv  # noqa: E402

try:
    from sksurv.linear_model import ConvergenceWarning as _SksurvConvergenceWarning
except Exception:  # pragma: no cover
    _SksurvConvergenceWarning = None

# ----------------------------------------------------------------------------- 常量
R07 = ROOT / "results" / "field_signal" / 'Exp03_context_dependence/multimodal/ext01_background'
R11 = ROOT / "results" / "field_signal" / 'Exp03_context_dependence/multimodal/ext03_fusion'
WORK = R11 / "_work"
LABEL_DIR = ROOT / "results" / "labels"
SPLIT_DIR = ROOT / "Clinic_Analyzer" / "data" / "splits" / "5foldcv"
CLINICAL_DIR = ROOT / "Clinic_Analyzer" / "data" / "datasets_csv" / "clinical_data"
INPUT_ROOT = ROOT / "outputs" / "field_signal" / "07_modality_background"

STUDIES = [("TCGA-KIRC", "tcga_kirc"), ("TCGA_LIHC", "tcga_lihc")]
GROUPS = ("stage", "grade", "age", "mol")
NEEDED_ARMS = ["P", "G"] + [f"C_{g}" for g in GROUPS]
MODALITY_OF = {
    "P": "survp_f", "G": "survg_f",
    **{f"C_{g}": "mlp_clinic_flatten" for g in GROUPS},
}

N_BOOTSTRAP = 2000
BOOTSTRAP_SEED = 0
QUANTILES = [0.025, 0.975]
TIED_TOL = 1e-8
EPSILON = 0.005
REGEN_TOL = 1e-5
TIME_TOL = 1e-4
MAX_ABS_CSV_DIFF = 1e-8
MAX_ABS_BETA = 50.0

# 07 的 TRAIN_ARGS（field_signal_07_run.py）
TRAIN_ARGS = [
    "--task", "survival", "--n_classes", "4", "--type_of_path", "combine",
    "--num_patches", "4096", "--label_col", "survival_months",
    "--k", "5", "--k_start", "-1", "--k_end", "-1", "--which_splits", "5foldcv",
    "--max_epochs", "12", "--lr", "0.0005", "--seed", "0", "--opt", "radam",
    "--reg_type", "L2", "--batch_size", "1", "--bag_loss", "nll_surv",
    "--alpha_surv", "0.5", "--reg", "0.001", "--lr_scheduler", "cosine",
    "--warmup_epochs", "1", "--wandb_mode", "disabled", "--encoding_dim", "1024",
]


# ----------------------------------------------------------------------------- 工具
def log(msg: str) -> None:
    print(msg, flush=True)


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


def load_label(study: str) -> dict:
    df = pd.read_csv(LABEL_DIR / f"{study}__landmark_0_slide.csv")
    return {str(r.case_id): (float(r.survival_months), int(r.censorship) == 0)
            for r in df.itertuples()}


def load_split_ids(study: str, fold: int) -> tuple[list, list]:
    df = pd.read_csv(SPLIT_DIR / study / f"splits_{fold}.csv")
    train = [str(x) for x in df["train"].dropna().tolist()]
    val = [str(x) for x in df["val"].dropna().tolist()]
    return train, val


def load_07_val_records(arm_dir: Path, fold: int) -> dict:
    with open(arm_dir / f"split_{fold}_results_val.pkl", "rb") as f:
        data = pickle.load(f)
    return {str(pid): (float(r["time"]), float(r["risk"]), float(r["censorship"]))
            for pid, r in data.items()}


def resolve_field_indices(clinic_dir: str, fields_json: Path, bank_fp: str):
    """与 evaluate.py resolve_field_indices 同语义：名单 ∩ bank 字段 -> 位号。"""
    index_path = Path(clinic_dir).parent.parent / "field_index.json"
    bank_fields = json.loads(index_path.read_text(encoding="utf-8"))["fields"]
    blob = json.dumps(list(bank_fields), ensure_ascii=False, sort_keys=True)
    fp = hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]
    if bank_fp and bank_fp != fp:
        raise SystemExit(f"bank 指纹不一致: conf={bank_fp} disk={fp} ({index_path})")
    wanted = [str(f) for f in json.loads(fields_json.read_text(encoding="utf-8"))["fields"]]
    keep = [f for f in wanted if f in bank_fields]
    idx = [bank_fields.index(f) for f in keep]
    return idx, keep, fp


def build_argv(study_ds: str, study: str, arm: str, modality: str) -> tuple[list, dict]:
    manifest = json.loads((INPUT_ROOT / study_ds / "arm_manifest.json").read_text(encoding="utf-8"))
    bank_dir = manifest["bank_dir"]
    bank_fp = manifest["bank_fp"]
    clinic_dir = str(Path(bank_dir) / "embeddings" / "pt")
    argv = list(TRAIN_ARGS) + [
        "--study", study,
        "--results_dir", str(WORK),
        "--exp_group", "runs",
        "--run_name", f"{study}__fs11__{arm}",
        "--modality", modality,
        "--label_file", str(LABEL_DIR / f"{study}__landmark_0_slide.csv"),
        "--clinical_file", str(CLINICAL_DIR / f"{study}_clinical.csv"),
        "--split_dir", str(SPLIT_DIR / study),
        "--clinic_dir", clinic_dir,
    ]
    if arm.startswith("C_"):
        group = arm[2:]
        field_idx, _keep, _fp = resolve_field_indices(
            clinic_dir, INPUT_ROOT / study_ds / f"{group}.fields.json", bank_fp)
        argv += ["--field_idx", ",".join(str(i) for i in field_idx)]
    return argv, manifest


def forward_risk(model, modality: str, data) -> float:
    """与 07 评估路径同款：batch_size=1 时 collate 给 x 加 batch 维
    （_collate_survp_f/_collate_survg_f torch.stack；MLPClinic 内部对 2D 输入自加 batch 维，
    但此处仍按 collate 后的形状 (1,k,512) 传入）。"""
    with torch.no_grad():
        if modality == "survp_f":
            h = model(x_path=data[0].unsqueeze(0), return_attn=False)
        elif modality == "survg_f":
            h = model(x_omic=data[0].unsqueeze(0), return_attn=False)
        elif modality == "mlp_clinic_flatten":
            h = model(x_path=data[0], x_clinic=data[1].unsqueeze(0), return_attn=False)
        else:
            raise ValueError(f"unsupported modality: {modality}")
    if h.dim() == 1:
        h = h.unsqueeze(0)
    risk, _ = _calculate_risk(h, "nll_surv")
    return float(risk[0])


# ----------------------------------------------------------------------------- 阶段 1：推理重生成 + 装载验收
def regenerate_arm(study_ds: str, study: str, arm: str, label: dict):
    modality = MODALITY_OF[arm]
    arm_dir = R07 / "runs" / f"{study}__fs07__{arm}" / modality
    argv, _manifest = build_argv(study_ds, study, arm, modality)
    args = _process_args(argv)
    args = _prepare_for_experiment(args)  # seed=0 同款初始化；写 experiment.txt 到 WORK 划痕
    args.dataset_factory = SurvivalDatasetFactory(
        study=args.study, label_file=args.label_file, omics_dir=args.omics_dir,
        data_dir=args.data_root_dir, clinical_file=args.clinical_file,
        seed=args.seed, print_info=True, n_bins=args.n_classes,
        label_col=args.label_col, eps=1e-6, num_patches=args.num_patches,
        type_of_pathway=args.type_of_path, modality=args.modality,
        gene_dir=args.gene_dir,
    )
    out = {
        "study": study, "arm": arm, "modality": modality,
        "folds": {}, "arm_ok": True, "arm_reason": None,
        "val_pkl_sha256": {}, "checkpoint_sha256": {},
    }
    for f in range(5):
        t0 = time.time()
        datasets = args.dataset_factory.return_splits(
            args, csv_path=f"{args.split_dir}/splits_{f}.csv", fold=f)
        train_split, val_split, _test_split = datasets
        ckpt_path = arm_dir / f"s_{f}_checkpoint.pt"
        model = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
        model.eval()

        # --- 验证折重生成（sample=False，全 patch，无随机性）
        val_risks = {}
        for i in range(len(val_split)):
            case_id = str(val_split.metadata["case_id"][i])
            val_risks[case_id] = forward_risk(model, modality, val_split[i])

        # --- 训练折重生成（sample=True，np.random 已由 seed=0 初始化）
        train_records = {}
        for i in range(len(train_split)):
            case_id = str(train_split.metadata["case_id"][i])
            train_records[case_id] = {
                "time": float(train_split.metadata[args.label_col][i]),
                "censorship": float(train_split.metadata[args.dataset_factory.censorship_var][i]),
                "risk": forward_risk(model, modality, train_split[i]),
            }

        # --- 装载验收（修订锚点）：重生成验证风险 vs 07 pkl 逐患者 <= 1e-5
        pkl_recs = load_07_val_records(arm_dir, f)
        _tr, val_ids_list = load_split_ids(study, f)
        val_ids = set(val_ids_list)
        fold = {"n_val": len(val_risks), "n_train": len(train_records),
                "max_abs_diff": None, "ok": True, "reason": None}
        if set(val_risks) != set(pkl_recs) or set(val_risks) != val_ids:
            fold["ok"] = False
            fold["reason"] = (f"验证患者覆盖不一致: regen={len(val_risks)} "
                              f"pkl={len(pkl_recs)} val_ids={len(val_ids)}")
        else:
            diffs = [abs(val_risks[p] - pkl_recs[p][1]) for p in sorted(val_ids)]
            fold["max_abs_diff"] = float(max(diffs))
            if fold["max_abs_diff"] > REGEN_TOL:
                fold["ok"] = False
                fold["reason"] = f"重生成验证风险与 07 pkl 最大误差 {fold['max_abs_diff']:.3e} > {REGEN_TOL}"
            for p in sorted(val_ids):
                if abs(pkl_recs[p][0] - np.float32(label[p][0])) > TIME_TOL:
                    fold["ok"] = False
                    fold["reason"] = f"患者 {p} pkl 时间与 label 不一致"
                    break
                if (pkl_recs[p][2] == 0.0) != label[p][1]:
                    fold["ok"] = False
                    fold["reason"] = f"患者 {p} pkl 删失状态与 label 不一致"
                    break
        # 训练覆盖报告
        train_ids_set = set(_tr)
        train_label_set = train_ids_set & set(label)
        missing = sorted(train_label_set - set(train_records))
        extra = sorted(set(train_records) - train_label_set)
        fold["n_train_label"] = len(train_label_set)
        fold["train_missing"] = missing
        fold["train_extra"] = extra
        fold["train_risks_finite"] = bool(
            np.all(np.isfinite([r["risk"] for r in train_records.values()])))
        if not fold["train_risks_finite"]:
            fold["ok"] = False
            fold["reason"] = (fold["reason"] or "") + " 训练折重生成风险含非有限值"
        if fold["ok"] is False and fold["reason"] is None:
            fold["reason"] = "未知原因"
        if not fold["ok"]:
            out["arm_ok"] = False
            out["arm_reason"] = f"fold {f}: {fold['reason']}"
        fold["train_records"] = train_records
        out["folds"][str(f)] = fold
        out["val_pkl_sha256"][str(f)] = sha256_file(arm_dir / f"split_{f}_results_val.pkl")
        out["checkpoint_sha256"][str(f)] = sha256_file(ckpt_path)
        log(f"[regen] {study} {arm} fold{f}: n_val={fold['n_val']} n_train={fold['n_train']} "
            f"max_diff={fold['max_abs_diff']} ok={fold['ok']} ({time.time()-t0:.1f}s)")
    return out


# ----------------------------------------------------------------------------- 阶段 2：07 输入读数验收（约束 #4）
def verify_07_val_c(study_ds: str, study: str, label: dict, report: dict) -> None:
    """逐折重算 07 各臂验证 C：P/G/PC_k/GC_k vs folds.csv <=1e-8；全部臂 vs val_result csv <=1e-8。"""
    folds07 = pd.read_csv(R07 / "folds.csv")
    report["folds_csv_check"] = {}
    report["global_max_diff"] = 0.0
    report["all_ok"] = True
    for arm, modality in MODALITY_OF.items():
        d = R07 / "runs" / f"{study}__fs07__{arm}" / modality
        for f in range(5):
            recs = load_07_val_records(d, f)
            ids = sorted(set(recs))
            times = np.asarray([recs[p][0] for p in ids], dtype=float)
            risks = np.asarray([recs[p][1] for p in ids], dtype=float)
            events = np.asarray([label[p][1] for p in ids], dtype=bool)
            c = cidx(events, times, risks)
            key = f"{study}__fs07__{arm}__fold{f}"
            entry = {"c": c, "checks": []}
            csv_c = float(pd.read_csv(d / f"val_result_fold{f}.csv", index_col=0)["val_cindex"].iloc[0])
            entry["checks"].append({"ref": "val_result_csv", "abs_diff": float(abs(c - csv_c))})
            if arm == "P" or arm == "G" or arm.startswith("PC_") or arm.startswith("GC_"):
                side = arm[0]
                for g in GROUPS:
                    comp = f"ΔC_{side}({g})"
                    row = folds07[(folds07.dataset == study_ds)
                                  & (folds07.comparison == comp) & (folds07.fold == f)]
                    if row.empty:
                        continue
                    ref = float(row["c_a"].iloc[0]) if arm in ("P", "G") else float(row["c_b"].iloc[0])
                    entry["checks"].append({"ref": f"folds07_{comp}", "abs_diff": float(abs(c - ref))})
            entry["max_diff"] = max(chk["abs_diff"] for chk in entry["checks"])
            entry["ok"] = entry["max_diff"] <= MAX_ABS_CSV_DIFF
            if not entry["ok"]:
                report["all_ok"] = False
            report["global_max_diff"] = max(report["global_max_diff"], entry["max_diff"])
            report["folds_csv_check"][key] = entry
    report["n_fold_arms_checked"] = len(report["folds_csv_check"])


# ----------------------------------------------------------------------------- 阶段 3：β 拟合 / C_LF / bootstrap / 交付
def fit_beta(train_base: dict, train_clinic: dict):
    """训练折交集患者上拟合 CoxPH(alpha=0, efron)。返回 (beta_base, beta_clinic, n, n_ev, err)。"""
    common = sorted(set(train_base) & set(train_clinic))
    if len(common) < 2:
        return None, None, len(common), 0, f"训练折交集患者数 {len(common)} < 2"
    times = np.asarray([train_base[p]["time"] for p in common], dtype=float)
    cens = np.asarray([train_base[p]["censorship"] for p in common], dtype=float)
    rb = np.asarray([train_base[p]["risk"] for p in common], dtype=float)
    rc = np.asarray([train_clinic[p]["risk"] for p in common], dtype=float)
    events = (1.0 - cens) > 0.5
    if events.sum() < 1:
        return None, None, len(common), int(events.sum()), "训练折交集无事件"
    X = np.column_stack([rb, rc])
    if not np.all(np.isfinite(X)):
        return None, None, len(common), int(events.sum()), "训练折风险含非有限值"
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            est = CoxPHSurvivalAnalysis(alpha=0.0)
            est.fit(X, Surv.from_arrays(events, times))
        for w in caught:
            if _SksurvConvergenceWarning is not None and issubclass(w.category, _SksurvConvergenceWarning):
                return None, None, len(common), int(events.sum()), f"CoxPH 不收敛: {w.message}"
            if "onvergence" in str(w.message):
                return None, None, len(common), int(events.sum()), f"CoxPH 不收敛: {w.message}"
    except Exception as exc:
        return None, None, len(common), int(events.sum()), f"CoxPH 拟合失败: {type(exc).__name__}: {exc}"
    beta = np.asarray(est.coef_, dtype=float)
    if not np.all(np.isfinite(beta)):
        return None, None, len(common), int(events.sum()), f"CoxPH 系数非有限: {beta}"
    if np.max(np.abs(beta)) > MAX_ABS_BETA:
        return None, None, len(common), int(events.sum()), f"CoxPH 系数病态 |β|max={np.max(np.abs(beta)):.3g} > {MAX_ABS_BETA}"
    return float(beta[0]), float(beta[1]), len(common), int(events.sum()), None


def resample_positions(rng, fd: dict) -> np.ndarray:
    ev_idx = rng.integers(0, fd["n_ev"], size=fd["n_ev"])
    ce_idx = rng.integers(0, fd["n_cen"], size=fd["n_cen"])
    return np.concatenate([fd["ev_pos"][ev_idx], fd["cen_pos"][ce_idx]])


def bootstrap_delta(fold_data, key_lf, key_base):
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    dists = np.empty(N_BOOTSTRAP)
    for it in range(N_BOOTSTRAP):
        s = 0.0
        for f in fold_data:
            idx = resample_positions(rng, f)
            cb = cidx(f["event"][idx], f["time"][idx], f[key_base][idx])
            cl = cidx(f["event"][idx], f["time"][idx], f[key_lf][idx])
            if cb is None or cl is None:
                return None, None, f"bootstrap 第 {it} 次重采样 fold {f['fold']} 无可比较生存对"
            s += cl - cb
        dists[it] = s / 5.0
    lo, hi = np.quantile(dists, QUANTILES, method="linear")
    return float(lo), float(hi), None


def bootstrap_int(fold_data, key_lf, key_base, d07_const):
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    dists = np.empty(N_BOOTSTRAP)
    for it in range(N_BOOTSTRAP):
        s = 0.0
        for f in fold_data:
            idx = resample_positions(rng, f)
            cb = cidx(f["event"][idx], f["time"][idx], f[key_base][idx])
            cl = cidx(f["event"][idx], f["time"][idx], f[key_lf][idx])
            if cb is None or cl is None:
                return None, None, f"bootstrap 第 {it} 次重采样 fold {f['fold']} 无可比较生存对"
            s += cl - cb
        dists[it] = d07_const - s / 5.0
    lo, hi = np.quantile(dists, QUANTILES, method="linear")
    return float(lo), float(hi), None


def verdict_delta(lo, hi):
    if lo > EPSILON:
        return "有超过预设界值的增益"
    if hi < -EPSILON:
        return "性能下降"
    if lo >= -EPSILON and hi <= EPSILON:
        return "当前评估下未见实质增益"
    return "证据不足/不确定"


def verdict_int(lo, hi):
    if lo > 0:
        return "该组在交互融合下有超出晚期相加的增益（交互为正）"
    if hi < 0:
        return "交互融合相对晚期相加反而损失"
    return "证据不足/不确定"


# ----------------------------------------------------------------------------- 主流程
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default=None, help="只重生成逗号分隔的臂子集(调试)")
    ap.add_argument("--skip-existing", action="store_true", help="已有重生成缓存的臂跳过")
    args_cli = ap.parse_args()

    R11.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)

    # 07 对照值
    summary07 = pd.read_csv(R07 / "summary.csv")
    folds07 = pd.read_csv(R07 / "folds.csv")
    d07_of = {}
    d07_ci_of = {}
    d07_folds_of = {}
    for r in summary07.itertuples():
        if r.kind == "ΔC_P":
            d07_of[(r.dataset, "P", r.group)] = float(r.delta_c)
            d07_ci_of[(r.dataset, "P", r.group)] = (float(r.ci_low), float(r.ci_high))
        elif r.kind == "ΔC_G":
            d07_of[(r.dataset, "G", r.group)] = float(r.delta_c)
            d07_ci_of[(r.dataset, "G", r.group)] = (float(r.ci_low), float(r.ci_high))
    for r in folds07.itertuples():
        comp = str(r.comparison)
        if comp.startswith(("ΔC_P(", "ΔC_G(")):
            side = "P" if comp.startswith("ΔC_P(") else "G"
            group = comp.split("(")[1].rstrip(")")
            d07_folds_of[(r.dataset, side, group, r.fold)] = float(r.d)

    labels = {study: load_label(study) for _ds, study in STUDIES}

    # ---- 阶段 1：重生成（每臂缓存到 WORK/regen）
    regen_dir = WORK / "regen"
    regen_dir.mkdir(parents=True, exist_ok=True)
    want_arms = args_cli.only.split(",") if args_cli.only else None
    regen = {}
    for study_ds, study in STUDIES:
        for arm in NEEDED_ARMS:
            if want_arms and arm not in want_arms:
                continue
            cache_path = regen_dir / f"{study}__fs11__{arm}.pkl"
            if args_cli.skip_existing and cache_path.is_file():
                with open(cache_path, "rb") as f:
                    regen[(study, arm)] = pickle.load(f)
                log(f"[regen] 跳过已缓存 {study} {arm}")
                continue
            out = regenerate_arm(study_ds, study, arm, labels[study])
            regen[(study, arm)] = out
            with open(cache_path, "wb") as f:
                pickle.dump(out, f)
            log(f"[regen] 完成 {study} {arm} arm_ok={out['arm_ok']}")

    # ---- 阶段 2：07 输入读数验收（约束 #4）
    verify_report = {}
    for study_ds, study in STUDIES:
        verify_report[study] = {}
        verify_07_val_c(study_ds, study, labels[study], verify_report[study])

    # ---- 阶段 3：16 行比较
    summary_rows = []
    fold_rows = []
    beta_report = {}
    hashes_in = {}

    for study_ds, study in STUDIES:
        label = labels[study]
        # 07 pkl 风险（原值）：本实验只用 P/G/C_k（PC_k/GC_k 不用，ΔC07 直接读 07 folds.csv）
        pkl_risks = {}
        for arm in ["P", "G"] + [f"C_{g}" for g in GROUPS]:
            arm_dir = R07 / "runs" / f"{study}__fs07__{arm}" / MODALITY_OF[arm]
            pkl_risks[arm] = {f: load_07_val_records(arm_dir, f) for f in range(5)}

        for side in ("P", "G"):
            base_arm = side
            for g in GROUPS:
                comp = f"{side}({g})"
                key = (study_ds, side, g)
                clinic_arm = f"C_{g}"
                if (study, base_arm) not in regen or (study, clinic_arm) not in regen:
                    summary_rows.append({
                        "dataset": study_ds, "side": side, "group": g,
                        "d07": d07_of.get(key), "d07_ci_low": None, "d07_ci_high": None,
                        "dlate": None, "dlate_std": None,
                        "dlate_ci_low": None, "dlate_ci_high": None, "dlate_verdict": None,
                        "int": None, "int_std": None,
                        "int_ci_low": None, "int_ci_high": None, "int_verdict": None,
                        "status": "不验收", "reason": "臂未重生成（--only 子集运行）",
                    })
                    continue
                base_regen = regen[(study, base_arm)]
                clinic_regen = regen[(study, clinic_arm)]
                status = "complete"
                reason = None
                beta_folds = {}
                fold_data = []
                fold_row_data = []
                if not base_regen["arm_ok"]:
                    status = "不验收"
                    reason = f"臂 {base_arm} 装载验收失败: {base_regen['arm_reason']}"
                elif not clinic_regen["arm_ok"]:
                    status = "不验收"
                    reason = f"臂 {clinic_arm} 装载验收失败: {clinic_regen['arm_reason']}"
                else:
                    for f in range(5):
                        bf = base_regen["folds"][str(f)]
                        cf = clinic_regen["folds"][str(f)]
                        if not (bf["ok"] and cf["ok"]):
                            status = "不验收"
                            reason = f"fold {f} 装载验收失败"
                            break
                        train_base = base_regen["folds"][str(f)]["train_records"]
                        train_clinic = clinic_regen["folds"][str(f)]["train_records"]
                        bb, bc, n_tr, n_ev, err = fit_beta(train_base, train_clinic)
                        if err is not None:
                            status = "不验收"
                            reason = f"fold {f}: {err}"
                            break
                        beta_folds[f] = {"beta_base": bb, "beta_clinic": bc,
                                         "n_train": n_tr, "n_train_events": n_ev}
                        # 验证折 fold_data
                        ids = sorted(set(pkl_risks[base_arm][f]) & set(pkl_risks[clinic_arm][f]))
                        if set(pkl_risks[base_arm][f]) != set(pkl_risks[clinic_arm][f]):
                            status = "不验收"
                            reason = f"fold {f}: {base_arm}/{clinic_arm} 验证患者不一致"
                            break
                        times = np.asarray([label[p][0] for p in ids], dtype=float)
                        events = np.asarray([label[p][1] for p in ids], dtype=bool)
                        order = np.lexsort((np.asarray(ids), 1 - events.astype(int)))
                        ev_pos = np.flatnonzero(events[order])
                        cen_pos = np.flatnonzero(~events[order])
                        rb = np.asarray([pkl_risks[base_arm][f][p][1] for p in ids], dtype=float)[order]
                        rc = np.asarray([pkl_risks[clinic_arm][f][p][1] for p in ids], dtype=float)[order]
                        rlf = bb * rb + bc * rc
                        fd = {"fold": f, "time": times[order], "event": events[order],
                              "ev_pos": ev_pos, "cen_pos": cen_pos,
                              "n_ev": int(ev_pos.size), "n_cen": int(cen_pos.size),
                              "risk_base": rb, "risk_clinic": rc, "risk_lf": rlf,
                              "ids": np.asarray(ids, dtype=object)[order]}
                        c_base = cidx(fd["event"], fd["time"], fd["risk_base"])
                        c_clinic = cidx(fd["event"], fd["time"], fd["risk_clinic"])
                        c_lf = cidx(fd["event"], fd["time"], fd["risk_lf"])
                        if c_base is None or c_clinic is None or c_lf is None:
                            status = "不验收"
                            reason = f"fold {f} 原始折无可比较生存对"
                            break
                        d07_f = d07_folds_of.get((study_ds, side, g, f))
                        if d07_f is None:
                            status = "不验收"
                            reason = f"fold {f}: 07 folds.csv 缺 {comp} 行"
                            break
                        fd["c_base"], fd["c_clinic"], fd["c_lf"] = c_base, c_clinic, c_lf
                        fd["d_late"] = c_lf - c_base
                        fd["d07"] = d07_f
                        fd["int"] = d07_f - (c_lf - c_base)
                        fold_data.append(fd)
                        fold_row_data.append(fd)

                if status == "complete":
                    d_late_folds = [fd["d_late"] for fd in fold_data]
                    int_folds = [fd["int"] for fd in fold_data]
                    d_late = float(np.mean(d_late_folds))
                    int_est = float(np.mean(int_folds))
                    d_late_std = float(np.std(d_late_folds, ddof=1)) if len(d_late_folds) > 1 else 0.0
                    int_std = float(np.std(int_folds, ddof=1)) if len(int_folds) > 1 else 0.0
                    d07_pt = d07_of[key]
                    lo_dl, hi_dl, err = bootstrap_delta(fold_data, "risk_lf", "risk_base")
                    if err:
                        status, reason = "不验收", err
                    lo_int, hi_int, err = bootstrap_int(fold_data, "risk_lf", "risk_base", d07_pt)
                    if err:
                        status, reason = "不验收", err
                if status == "complete":
                    summary_rows.append({
                        "dataset": study_ds, "side": side, "group": g,
                        "d07": d07_pt, "d07_ci_low": d07_ci_of[key][0], "d07_ci_high": d07_ci_of[key][1],
                        "dlate": d_late, "dlate_std": d_late_std,
                        "dlate_ci_low": lo_dl, "dlate_ci_high": hi_dl,
                        "dlate_verdict": verdict_delta(lo_dl, hi_dl),
                        "int": int_est, "int_std": int_std,
                        "int_ci_low": lo_int, "int_ci_high": hi_int,
                        "int_verdict": verdict_int(lo_int, hi_int),
                        "status": status, "reason": "",
                    })
                else:
                    summary_rows.append({
                        "dataset": study_ds, "side": side, "group": g,
                        "d07": d07_of.get(key), "d07_ci_low": None, "d07_ci_high": None,
                        "dlate": None, "dlate_std": None,
                        "dlate_ci_low": None, "dlate_ci_high": None, "dlate_verdict": None,
                        "int": None, "int_std": None,
                        "int_ci_low": None, "int_ci_high": None, "int_verdict": None,
                        "status": status, "reason": reason,
                    })
                for fd in fold_row_data:
                    bf = beta_folds.get(fd["fold"], {})
                    fold_rows.append({
                        "dataset": study_ds, "side": side, "group": g, "fold": fd["fold"],
                        "n": int(fd["n_ev"] + fd["n_cen"]), "n_events": int(fd["n_ev"]),
                        "c_base": fd["c_base"], "c_clinic": fd["c_clinic"], "c_lf": fd["c_lf"],
                        "d_late": fd["d_late"], "d07": fd["d07"], "int": fd["int"],
                        "beta_base": bf.get("beta_base"), "beta_clinic": bf.get("beta_clinic"),
                        "n_train": bf.get("n_train"), "n_train_events": bf.get("n_train_events"),
                        "status": status, "reason": reason or "",
                    })
                beta_report[f"{study_ds}__{comp}"] = beta_folds
                hashes_in[f"{study_ds}__{comp}"] = {
                    "base_arm": base_arm,
                    "clinic_arm": clinic_arm,
                    "base_val_pkl_sha256": base_regen["val_pkl_sha256"],
                    "base_checkpoint_sha256": base_regen["checkpoint_sha256"],
                    "clinic_val_pkl_sha256": clinic_regen["val_pkl_sha256"],
                    "clinic_checkpoint_sha256": clinic_regen["checkpoint_sha256"],
                }

    # ---- 交付
    summary_df = pd.DataFrame(summary_rows)
    folds_df = pd.DataFrame(fold_rows)
    summary_df.to_csv(R11 / "summary.csv", index=False)
    folds_df.to_csv(R11 / "folds.csv", index=False)

    run_config = {
        "experiment": "field_signal_11_late_fusion",
        "spec": "z_notes/experiments/Exp03_编码模型与模态背景对照/多模态机制补充/Exp03-MM-ext03_晚期融合对照_相加与交互.md (修订版 2026-11-26)",
        "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "params": {
            "n_bootstrap": N_BOOTSTRAP, "bootstrap_seed": BOOTSTRAP_SEED,
            "quantiles": QUANTILES, "quantile_method": "linear",
            "tied_tol": TIED_TOL, "epsilon_delta_c": EPSILON,
            "regen_tol": REGEN_TOL, "time_tol": TIME_TOL,
            "max_abs_csv_diff": MAX_ABS_CSV_DIFF, "max_abs_beta": MAX_ABS_BETA,
            "cox": "sksurv.linear_model.CoxPHSurvivalAnalysis(alpha=0, ties='efron')",
            "beta_fixed": "beta 仅在训练折拟合一次，验证折不再拟合",
            "device": "纯 CPU（GPU 0-3 均被占用，未使用）",
            "env": "CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 MKL_NUM_THREADS=2",
        },
        "inputs": {
            "label_sha256": {study: sha256_file(LABEL_DIR / f"{study}__landmark_0_slide.csv")
                             for _ds, study in STUDIES},
            "splits_sha256": {study: {f: sha256_file(SPLIT_DIR / study / f"splits_{f}.csv")
                                      for f in range(5)} for _ds, study in STUDIES},
            "summary07_sha256": sha256_file(R07 / "summary.csv"),
            "folds07_sha256": sha256_file(R07 / "folds.csv"),
            "comparison_inputs": hashes_in,
        },
        "verification": {
            "regen_val_acceptance": {
                f"{study}__fs07__{arm}": {
                    "arm_ok": regen[(study, arm)]["arm_ok"],
                    "arm_reason": regen[(study, arm)]["arm_reason"],
                    "folds": {
                        f: {k: v for k, v in fd.items() if k != "train_records"}
                        for f, fd in regen[(study, arm)]["folds"].items()
                    },
                }
                for _ds, study in STUDIES for arm in NEEDED_ARMS
            },
            "folds07_c_recompute": verify_report,
        },
        "betas": beta_report,
        "command": (
            "CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 "
            "/data/fangyuxuan/miniconda3/envs/SurvPGC/bin/python "
            "../scripts/field_signal_11_late_fusion.py"
        ),
        "note": "训练折风险 = 07 选定 checkpoint 推理重生成（seed=0、同款装载、return_attn=False、"
                "_calculate_risk 同款公式）；装载验收 = 重生成验证折风险 vs 07 pkl 逐患者 <=1e-5。",
    }
    (R11 / "run_config.json").write_text(
        json.dumps(run_config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    log("\n===== summary.csv =====")
    log(summary_df.to_string(index=False))
    log("\n===== 交付完成 =====")
    for p in [R11 / "summary.csv", R11 / "folds.csv", R11 / "run_config.json"]:
        log(f"{p}  ({p.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
