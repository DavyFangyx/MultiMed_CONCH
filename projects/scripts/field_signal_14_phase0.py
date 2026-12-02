#!/usr/bin/env python3
"""字段实验 14 阶段 0（Exp03-MM-ext06）：多模态在临床基线之上的增量——KIRC+LIHC 快速看效果。

规格：experiments/Exp03_编码模型与模态背景对照/Exp03-MM-ext06_多模态在临床基线之上的增量.md（阶段 0）。
要点：
  - 零新训练。冻结风险源（checkpoint 全部现成，先核对存在与 field_resolution 再使用）：
      P/G:  ext01  survp_f/survg_f checkpoint（重生成缓存复用 ext03 _work/regen，SHA256 复验后才用）
      PG:   ext02  survpg_f checkpoint（新重生成）
      C_论文: paper_lm0 work_lm0_SURVPGC_{DS} mlp_clinic_flatten（field_idx 读各 run 自己的 field_resolution.json）
      C_搜索: paper_lm0 greedy_lm0_{DS} mlp_clinic_flatten（in-sample 全局子集，偏差方向=高估 C(C_搜索)/低估 ΔC_mm(搜索)）
  - 晚期融合机制同 ext03（field_signal_11_late_fusion.py 修订口径）：
      训练折风险由选定 checkpoint 前向重生成（同款数据装载、seed=0 初始化、风险公式同
      core_utils._calculate_risk）；装载验收锚点 = 同一管线重生成验证折风险与各臂
      split_{f}_results_val.pkl 逐患者误差 <=1e-5（不齐则该臂不验收不使用）；
      每折训练折上 CoxPHSurvivalAnalysis(alpha=0, efron) 拟合 β=(β_M, β_C)，
      验证折 r_LF = β_M·r_M + β_C·r_C，c-index tied_tol=1e-8。
  - 12 行比较 ΔC_mm(临床, M)：5 折逐折配对差均值；2000 次患者级配对 bootstrap
    （每个比较单独重置 np.random.default_rng(0)、逐折事件/删失分抽、
    同一患者 time/event/r_M/r_C/r_LF 一起抽、np.quantile method="linear" 2.5%/97.5%）；
    ε=0.005 三档语言。另 10 行上下文（描述）：C(P)/C(G)/C(PG)/C(C_论文)/C(C_搜索)。
  - 任一折 CoxPH 失败/病态、或重采样无可比较对 → 该比较不验收并报告。
  - 纯 CPU（GPU 0-3 被他人占用，绝对不用 GPU）：CUDA_VISIBLE_DEVICES= OMP/MKL 2 线程。

运行（cwd=CONCH-main/projects，同 ext03）：
  CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
  /data/fangyuxuan/miniconda3/envs/SurvPGC/bin/python scripts/field_signal_14_phase0.py [--skip-existing]

交付：results/field_signal/Exp03_context_dependence/multimodal/ext06_base_increment/phase0/
      {summary.csv, folds.csv, run_config.json, run_output.log}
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
R01 = ROOT / "results" / "field_signal" / "Exp03_context_dependence/multimodal/ext01_background"
R02 = ROOT / "results" / "field_signal" / "Exp03_context_dependence/multimodal/ext02_pgc"
R03 = ROOT / "results" / "field_signal" / "Exp03_context_dependence/multimodal/ext03_fusion"
RPL = ROOT / "results" / "paper_lm0" / "runs"
OUT = ROOT / "results" / "field_signal" / "Exp03_context_dependence/multimodal/ext06_base_increment" / "phase0"
WORK = OUT / "_work"
REGEN_CACHE = WORK / "regen"
LABEL_DIR = ROOT / "results" / "labels"
SPLIT_DIR = ROOT / "Clinic_Analyzer" / "data" / "splits" / "5foldcv"
CLINICAL_DIR = ROOT / "Clinic_Analyzer" / "data" / "datasets_csv" / "clinical_data"
SURVPGC_ROOT = Path("/data/fangyuxuan/projects/medical_dl/SurvPGC_github_init")

STUDIES = [("TCGA-KIRC", "tcga_kirc"), ("TCGA_LIHC", "tcga_lihc")]
M_ARMS = ["P", "G", "PG"]
C_ARMS = ["C_论文", "C_搜索"]

N_BOOTSTRAP = 2000
BOOTSTRAP_SEED = 0
QUANTILES = [0.025, 0.975]
TIED_TOL = 1e-8
EPSILON = 0.005
REGEN_TOL = 1e-5
TIME_TOL = 1e-4
MAX_ABS_CSV_DIFF = 1e-8
MAX_ABS_BETA = 50.0

# 07/08/paper_lm0 各臂共同的训练超参（固定评估口径；ext01/ext02 experiment.txt 与
# paper_lm0 effective_config.txt 已逐一核对一致）
TRAIN_ARGS = [
    "--task", "survival", "--n_classes", "4", "--type_of_path", "combine",
    "--num_patches", "4096", "--label_col", "survival_months",
    "--k", "5", "--k_start", "-1", "--k_end", "-1", "--which_splits", "5foldcv",
    "--max_epochs", "12", "--lr", "0.0005", "--seed", "0", "--opt", "radam",
    "--reg_type", "L2", "--batch_size", "1", "--bag_loss", "nll_surv",
    "--alpha_surv", "0.5", "--reg", "0.001", "--lr_scheduler", "cosine",
    "--warmup_epochs", "1", "--wandb_mode", "disabled", "--encoding_dim", "1024",
]


def arm_spec(study: str, ds: str, arm: str) -> dict:
    """各臂的 run 目录/模态/标签文件/数据目录（路径逐项来自各臂 experiment.txt）。"""
    if arm == "P":
        return dict(run_dir=R01 / "runs" / f"{study}__fs07__P" / "survp_f",
                    modality="survp_f", label="slide")
    if arm == "G":
        return dict(run_dir=R01 / "runs" / f"{study}__fs07__G" / "survg_f",
                    modality="survg_f", label="slide")
    if arm == "PG":
        return dict(run_dir=R02 / "runs" / f"{study}__fs08__PG" / "survpg_f",
                    modality="survpg_f", label="slide")
    if arm == "C_论文":
        return dict(run_dir=RPL / f"{study}__work_lm0_SURVPGC_{ds}__landmark_0" / "mlp_clinic_flatten",
                    modality="mlp_clinic_flatten", label="patient")
    if arm == "C_搜索":
        return dict(run_dir=RPL / f"{study}__greedy_lm0_{ds}__landmark_0" / "mlp_clinic_flatten",
                    modality="mlp_clinic_flatten", label="patient")
    raise KeyError(arm)


def study_dirs(study: str, ds: str) -> dict:
    """各 study 的数据目录（来自 ext01/ext02/paper_lm0 各臂 experiment.txt）。"""
    tag = "kirc" if study == "tcga_kirc" else "lihc"
    return dict(
        omics_dir=SURVPGC_ROOT / "datasets_csv" / "raw_rna_data" / "combine" / tag,
        data_root_dir=SURVPGC_ROOT / "SurvPGC_Workspace" / study / "P" / "uni_v1",
        gene_dir=SURVPGC_ROOT / "SurvPGC_Workspace" / study / "G" / "scFoundation_embedding_gene_raw",
        clinic_dir=ROOT / "outputs" / ds / "field_bank" / "prompt" / "landmark_0" / "embeddings" / "pt",
    )


def label_file_of(study: str, kind: str) -> Path:
    return LABEL_DIR / (f"{study}__landmark_0_slide.csv" if kind == "slide"
                        else f"{study}__landmark_0.csv")


def load_field_resolution(run_dir: Path) -> dict:
    """读 C 臂 run 自带的 field_resolution.json（field_idx/fields/bank_fp/来源）。"""
    return json.loads((run_dir / "field_resolution.json").read_text(encoding="utf-8"))


def bank_fp_on_disk(ds: str) -> str:
    """与 ext03 resolve_field_indices 同语义：官方 t0 bank 字段名单指纹（前 16 位）。"""
    index_path = ROOT / "outputs" / ds / "field_bank" / "prompt" / "landmark_0" / "field_index.json"
    bank_fields = json.loads(index_path.read_text(encoding="utf-8"))["fields"]
    blob = json.dumps(list(bank_fields), ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]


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


def load_label(study: str, kind: str = "slide") -> dict:
    df = pd.read_csv(label_file_of(study, kind))
    return {str(r.case_id): (float(r.survival_months), int(r.censorship) == 0)
            for r in df.itertuples()}


def load_split_ids(study: str, fold: int) -> tuple[list, list]:
    df = pd.read_csv(SPLIT_DIR / study / f"splits_{fold}.csv")
    train = [str(x) for x in df["train"].dropna().tolist()]
    val = [str(x) for x in df["val"].dropna().tolist()]
    return train, val


def load_pkl_records(arm_dir: Path, fold: int) -> dict:
    with open(arm_dir / f"split_{fold}_results_val.pkl", "rb") as f:
        data = pickle.load(f)
    return {str(pid): (float(r["time"]), float(r["risk"]), float(r["censorship"]))
            for pid, r in data.items()}


def forward_risk(model, modality: str, data) -> float:
    """与训练时评估路径同款（batch_size=1 collate 后形状一致）：
    survp_f:   model(x_path=data[0].unsqueeze(0), return_attn=False)
    survg_f:   model(x_omic=data[0].unsqueeze(0), return_attn=False)
    survpg_f:  model(x_path=data[0].unsqueeze(0), x_omic=data[1].unsqueeze(0), return_attn=False)
    mlp_clinic_flatten: model(x_path=data[0], x_clinic=data[1].unsqueeze(0), return_attn=False)"""
    with torch.no_grad():
        if modality == "survp_f":
            h = model(x_path=data[0].unsqueeze(0), return_attn=False)
        elif modality == "survg_f":
            h = model(x_omic=data[0].unsqueeze(0), return_attn=False)
        elif modality == "survpg_f":
            h = model(x_path=data[0].unsqueeze(0), x_omic=data[1].unsqueeze(0),
                      return_attn=False)
        elif modality == "mlp_clinic_flatten":
            h = model(x_path=data[0], x_clinic=data[1].unsqueeze(0), return_attn=False)
        else:
            raise ValueError(f"unsupported modality: {modality}")
    if h.dim() == 1:
        h = h.unsqueeze(0)
    risk, _ = _calculate_risk(h, "nll_surv")
    return float(risk[0])


def build_argv(study: str, ds: str, arm: str, field_idx: list | None) -> list:
    spec = arm_spec(study, ds, arm)
    dirs = study_dirs(study, ds)
    argv = list(TRAIN_ARGS) + [
        "--study", study,
        "--results_dir", str(WORK),
        "--exp_group", "runs",
        "--run_name", f"{study}__fs14__{arm}",
        "--modality", spec["modality"],
        "--label_file", str(label_file_of(study, spec["label"])),
        "--clinical_file", str(CLINICAL_DIR / f"{study}_clinical.csv"),
        "--split_dir", str(SPLIT_DIR / study),
        "--clinic_dir", str(dirs["clinic_dir"]),
    ]
    if spec["modality"] in ("survp_f", "survg_f", "survpg_f"):
        argv += [
            "--omics_dir", str(dirs["omics_dir"]),
            "--data_root_dir", str(dirs["data_root_dir"]),
            "--gene_dir", str(dirs["gene_dir"]),
        ]
    if field_idx is not None:
        argv += ["--field_idx", ",".join(str(i) for i in field_idx)]
    return argv


# ----------------------------------------------------------------------------- 重生成 + 装载验收
def regenerate_arm_fresh(study: str, ds: str, arm: str, slide_label: dict) -> dict:
    """同一管线重生成（同款数据装载、seed=0、_calculate_risk 同款公式）+ 装载验收。"""
    spec = arm_spec(study, ds, arm)
    modality = spec["modality"]
    arm_dir = spec["run_dir"]
    field_idx = None
    if arm.startswith("C_"):
        res = load_field_resolution(arm_dir)
        field_idx = res["field_idx"]
        disk_fp = bank_fp_on_disk(ds)
        if res["bank_fp"] != disk_fp:
            raise SystemExit(f"[{study} {arm}] field_resolution bank_fp={res['bank_fp']} "
                             f"与磁盘 {disk_fp} 不一致")
        log(f"[field] {study} {arm}: field_idx={field_idx} bank_fp 核对一致 {disk_fp}")
    argv = build_argv(study, ds, arm, field_idx)
    args = _process_args(argv)
    args = _prepare_for_experiment(args)  # seed=0 同款初始化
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

        # --- 装载验收（修订锚点）：重生成验证风险 vs 本臂 pkl 逐患者 <= 1e-5
        pkl_recs = load_pkl_records(arm_dir, f)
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
                fold["reason"] = f"重生成验证风险与本臂 pkl 最大误差 {fold['max_abs_diff']:.3e} > {REGEN_TOL}"
            # pkl 时间/事件 vs slide 级 label（时间容差 1e-4）
            not_in_label = sorted(set(val_ids) - set(slide_label))
            if not_in_label:
                fold["ok"] = False
                fold["reason"] = f"pkl 患者不在 slide label: {not_in_label[:3]}..."
            else:
                for p in sorted(val_ids):
                    if abs(pkl_recs[p][0] - np.float32(slide_label[p][0])) > TIME_TOL:
                        fold["ok"] = False
                        fold["reason"] = f"患者 {p} pkl 时间与 slide label 不一致"
                        break
                    if (pkl_recs[p][2] == 0.0) != slide_label[p][1]:
                        fold["ok"] = False
                        fold["reason"] = f"患者 {p} pkl 删失状态与 slide label 不一致"
                        break
        # 训练覆盖报告（train 列 ∩ slide label vs 重生成训练患者）
        train_ids_set = set(_tr)
        train_label_set = train_ids_set & set(slide_label)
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


def reuse_ext03_cache(study: str, arm: str) -> dict | None:
    """P/G 臂复用 ext03 的同一管线重生成缓存；SHA256（checkpoint/pkl）复验后才接受。"""
    cache_path = R03 / "_work" / "regen" / f"{study}__fs11__{arm}.pkl"
    if not cache_path.is_file():
        return None
    with open(cache_path, "rb") as f:
        cache = pickle.load(f)
    if not cache.get("arm_ok"):
        return None
    spec = arm_spec(study, {"tcga_kirc": "TCGA-KIRC", "tcga_lihc": "TCGA_LIHC"}[study], arm)
    arm_dir = spec["run_dir"]
    for f in range(5):
        if str(f) not in cache["folds"] or not cache["folds"][str(f)].get("ok"):
            return None
        if cache["checkpoint_sha256"].get(str(f)) != sha256_file(arm_dir / f"s_{f}_checkpoint.pt"):
            return None
        if cache["val_pkl_sha256"].get(str(f)) != sha256_file(arm_dir / f"split_{f}_results_val.pkl"):
            return None
        if "train_records" not in cache["folds"][str(f)]:
            return None
    cache["_reuse_note"] = ("复用 ext03(field_signal_11) _work/regen 缓存的同一管线重生成："
                             "checkpoint 与 val pkl 的 SHA256 逐折与磁盘复验一致；"
                             "验收锚点 max_abs_diff 为该缓存记录值（同一管线原始输出）。")
    return cache


# ----------------------------------------------------------------------------- 验证：逐折重算 C 与 csv 对照（07 口径）
def verify_val_c_csv(study: str, arm: str, slide_label: dict, report: dict) -> None:
    spec = arm_spec(study, {"tcga_kirc": "TCGA-KIRC", "tcga_lihc": "TCGA_LIHC"}[study], arm)
    arm_dir = spec["run_dir"]
    for f in range(5):
        recs = load_pkl_records(arm_dir, f)
        ids = sorted(set(recs))
        missing = sorted(set(ids) - set(slide_label))
        ids = sorted(set(ids) & set(slide_label))
        times = np.asarray([recs[p][0] for p in ids], dtype=float)
        risks = np.asarray([recs[p][1] for p in ids], dtype=float)
        events = np.asarray([slide_label[p][1] for p in ids], dtype=bool)
        c = cidx(events, times, risks)
        csv_c = float(pd.read_csv(arm_dir / f"val_result_fold{f}.csv", index_col=0)["val_cindex"].iloc[0])
        diff = abs(c - csv_c) if c is not None else None
        report[f"{study}__{arm}__fold{f}"] = {"c": c, "csv_c": csv_c, "abs_diff": diff,
                                              "pkl_ids_not_in_slide_label": missing,
                                              "ok": diff is not None and diff <= MAX_ABS_CSV_DIFF}


def verify_cross_ref(study: str, ds: str, arm: str, slide_label: dict, report: dict) -> None:
    """P/G 与 ext01 folds.csv c_a、PG 与 ext02 folds.csv c_a 逐折对照（<=1e-8）。"""
    spec = arm_spec(study, ds, arm)
    arm_dir = spec["run_dir"]
    if arm in ("P", "G"):
        folds_ref = pd.read_csv(R01 / "folds.csv")
        comp_prefix = f"ΔC_{arm}("
    else:
        folds_ref = pd.read_csv(R02 / "folds.csv")
        comp_prefix = "ΔC_PG("
    for f in range(5):
        recs = load_pkl_records(arm_dir, f)
        ids = sorted(set(recs))
        times = np.asarray([recs[p][0] for p in ids], dtype=float)
        risks = np.asarray([recs[p][1] for p in ids], dtype=float)
        events = np.asarray([slide_label[p][1] for p in ids], dtype=bool)
        c = cidx(events, times, risks)
        rows = folds_ref[(folds_ref.dataset == ds)
                         & (folds_ref.comparison.str.startswith(comp_prefix))
                         & (folds_ref.fold == f)]
        if rows.empty:
            report[f"{study}__{arm}__fold{f}__cross"] = {"ref": None, "abs_diff": None, "ok": False}
            continue
        ref = float(rows["c_a"].iloc[0])
        diff = abs(c - ref)
        report[f"{study}__{arm}__fold{f}__cross"] = {
            "ref": str(rows["comparison"].iloc[0]), "c": c, "ref_c_a": ref,
            "abs_diff": diff, "ok": diff <= MAX_ABS_CSV_DIFF}


# ----------------------------------------------------------------------------- β 拟合 / bootstrap
def fit_beta(train_m: dict, train_c: dict):
    """训练折交集患者上拟合 CoxPH(alpha=0, efron)。返回 (beta_m, beta_c, n, n_ev, err)。"""
    common = sorted(set(train_m) & set(train_c))
    if len(common) < 2:
        return None, None, len(common), 0, f"训练折交集患者数 {len(common)} < 2"
    # 交集患者两臂时间/删失一致性
    for p in common:
        if abs(train_m[p]["time"] - train_c[p]["time"]) > TIME_TOL:
            return None, None, len(common), 0, f"训练折患者 {p} 两臂时间不一致"
        if (train_m[p]["censorship"] == 0.0) != (train_c[p]["censorship"] == 0.0):
            return None, None, len(common), 0, f"训练折患者 {p} 两臂删失状态不一致"
    times = np.asarray([train_m[p]["time"] for p in common], dtype=float)
    cens = np.asarray([train_m[p]["censorship"] for p in common], dtype=float)
    rm = np.asarray([train_m[p]["risk"] for p in common], dtype=float)
    rc = np.asarray([train_c[p]["risk"] for p in common], dtype=float)
    events = (1.0 - cens) > 0.5
    if events.sum() < 1:
        return None, None, len(common), int(events.sum()), "训练折交集无事件"
    X = np.column_stack([rm, rc])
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


def verdict_delta(lo, hi):
    if lo > EPSILON:
        return "有超过预设界值的增益"
    if hi < -EPSILON:
        return "性能下降"
    if lo >= -EPSILON and hi <= EPSILON:
        return "当前评估下未见实质增益"
    return "证据不足/不确定"


# ----------------------------------------------------------------------------- 主流程
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-existing", action="store_true", help="已有重生成缓存的臂跳过")
    args_cli = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    REGEN_CACHE.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)

    log(f"torch={torch.__version__}")
    import sksurv
    log(f"sksurv={sksurv.__version__}")
    log(f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES', '<unset>')} "
        f"cuda_available={torch.cuda.is_available()}")

    labels = {study: load_label(study, "slide") for _ds, study in STUDIES}

    # ---- 阶段 1：重生成（P/G 复用 ext03 缓存，其余新重生成）
    regen = {}
    reuse_flag = {}
    for ds, study in STUDIES:
        for arm in M_ARMS + C_ARMS:
            cache_path = REGEN_CACHE / f"{study}__fs14__{arm}.pkl"
            if args_cli.skip_existing and cache_path.is_file():
                with open(cache_path, "rb") as f:
                    regen[(study, arm)] = pickle.load(f)
                log(f"[regen] 跳过已缓存 {study} {arm}")
                continue
            if arm in ("P", "G"):
                cached = reuse_ext03_cache(study, arm)
                if cached is not None:
                    regen[(study, arm)] = cached
                    reuse_flag[(study, arm)] = True
                    log(f"[regen] {study} {arm}: 复用 ext03 缓存（SHA256 复验一致） "
                        f"arm_ok={cached['arm_ok']}")
                    with open(cache_path, "wb") as f:
                        pickle.dump(cached, f)
                    continue
                log(f"[regen] {study} {arm}: ext03 缓存不可用，改为新重生成")
            out = regenerate_arm_fresh(study, ds, arm, labels[study])
            regen[(study, arm)] = out
            with open(cache_path, "wb") as f:
                pickle.dump(out, f)
            log(f"[regen] 完成 {study} {arm} arm_ok={out['arm_ok']}")

    # ---- 阶段 2：验证（逐折重算 C vs csv；ext01/ext02 folds 对照；两臂配对核验）
    verify_report = {"val_c_csv": {}, "cross_ref": {}, "pairwise": {}}
    for ds, study in STUDIES:
        for arm in M_ARMS + C_ARMS:
            verify_val_c_csv(study, arm, labels[study], verify_report["val_c_csv"])
            if arm in ("P", "G", "PG"):
                verify_cross_ref(study, ds, arm, labels[study], verify_report["cross_ref"])

    pkl_risks = {}
    for ds, study in STUDIES:
        pkl_risks[study] = {}
        for arm in M_ARMS + C_ARMS:
            spec = arm_spec(study, ds, arm)
            pkl_risks[study][arm] = {f: load_pkl_records(spec["run_dir"], f) for f in range(5)}
        # 配对核验：M 与 C 两臂同折验证患者/时间/事件一致
        for f in range(5):
            base = set(pkl_risks[study]["C_论文"][f])
            for arm in M_ARMS + ["C_搜索"]:
                s = set(pkl_risks[study][arm][f])
                key = f"{study}__{arm}__fold{f}"
                if s != base:
                    verify_report["pairwise"][key] = {"ok": False, "reason": f"验证患者集与 C_论文 不一致: {len(s)} vs {len(base)}"}
                    continue
                time_diffs = [abs(pkl_risks[study][arm][f][p][0] - pkl_risks[study]["C_论文"][f][p][0])
                              for p in base]
                cens_match = all((pkl_risks[study][arm][f][p][2] == 0.0)
                                 == (pkl_risks[study]["C_论文"][f][p][2] == 0.0) for p in base)
                verify_report["pairwise"][key] = {
                    "ok": bool(max(time_diffs) <= TIME_TOL) and cens_match,
                    "max_time_diff": float(max(time_diffs)), "cens_match": cens_match,
                }

    # ---- 阶段 3：12 行比较 + 上下文行 + ext01 对照
    summary_rows = []
    fold_rows = []
    beta_report = {}
    hashes_in = {}

    # 上下文行：C(P)/C(G)/C(PG)/C(C_论文)/C(C_搜索)（描述，不 bootstrap）
    for ds, study in STUDIES:
        for arm in M_ARMS + C_ARMS:
            recs = regen.get((study, arm))
            arm_ok = bool(recs and recs.get("arm_ok"))
            c_folds = []
            for f in range(5):
                r = pkl_risks[study][arm][f]
                ids = sorted(set(r) & set(labels[study]))
                c = cidx(np.asarray([labels[study][p][1] for p in ids], dtype=bool),
                         np.asarray([labels[study][p][0] for p in ids], dtype=float),
                         np.asarray([r[p][1] for p in ids], dtype=float))
                c_folds.append(c)
            c_mean = float(np.mean(c_folds)) if all(x is not None for x in c_folds) else None
            c_std = float(np.std(c_folds, ddof=1)) if (c_mean is not None and len(c_folds) > 1) else None
            summary_rows.append({
                "dataset": ds, "comparison": f"C({arm})", "kind": "C_context",
                "modality": "", "clinical": "", "in_sample": "",
                "arm_a": arm, "arm_b": "",
                "status": "complete" if arm_ok else "不验收",
                "reason": "" if arm_ok else (recs.get("arm_reason") if recs else "臂未重生成"),
                "c_a_mean": c_mean, "c_a_std": c_std,
                "c_b_mean": None, "c_b_std": None,
                "delta_c": None, "ci_low": None, "ci_high": None,
                "verdict": "上下文描述", "d_folds": str(c_folds),
            })

    for ds, study in STUDIES:
        for clinical in ("论文", "搜索"):
            c_arm = f"C_{clinical}"
            for m in M_ARMS:
                comp = f"ΔC_mm({clinical},{m})"
                m_regen = regen.get((study, m))
                c_regen = regen.get((study, c_arm))
                status = "complete"
                reason = None
                beta_folds = {}
                fold_data = []
                fold_row_data = []
                if m_regen is None or c_regen is None:
                    status = "不验收"
                    reason = "臂未重生成"
                elif not m_regen.get("arm_ok"):
                    status = "不验收"
                    reason = f"臂 {m} 装载验收失败: {m_regen.get('arm_reason')}"
                elif not c_regen.get("arm_ok"):
                    status = "不验收"
                    reason = f"臂 {c_arm} 装载验收失败: {c_regen.get('arm_reason')}"
                else:
                    for f in range(5):
                        mf = m_regen["folds"][str(f)]
                        cf = c_regen["folds"][str(f)]
                        if not (mf.get("ok") and cf.get("ok")):
                            status = "不验收"
                            reason = f"fold {f} 装载验收失败"
                            break
                        bm, bc, n_tr, n_ev, err = fit_beta(
                            mf["train_records"], cf["train_records"])
                        if err is not None:
                            status = "不验收"
                            reason = f"fold {f}: {err}"
                            break
                        beta_folds[f] = {"beta_m": bm, "beta_c": bc,
                                         "n_train": n_tr, "n_train_events": n_ev}
                        ids = sorted(set(pkl_risks[study][m][f]) & set(pkl_risks[study][c_arm][f]))
                        if set(pkl_risks[study][m][f]) != set(pkl_risks[study][c_arm][f]):
                            status = "不验收"
                            reason = f"fold {f}: {m}/{c_arm} 验证患者不一致"
                            break
                        times = np.asarray([labels[study][p][0] for p in ids], dtype=float)
                        events = np.asarray([labels[study][p][1] for p in ids], dtype=bool)
                        order = np.lexsort((np.asarray(ids), 1 - events.astype(int)))
                        ev_pos = np.flatnonzero(events[order])
                        cen_pos = np.flatnonzero(~events[order])
                        rm = np.asarray([pkl_risks[study][m][f][p][1] for p in ids], dtype=float)[order]
                        rc = np.asarray([pkl_risks[study][c_arm][f][p][1] for p in ids], dtype=float)[order]
                        rlf = bm * rm + bc * rc
                        fd = {"fold": f, "time": times[order], "event": events[order],
                              "ev_pos": ev_pos, "cen_pos": cen_pos,
                              "n_ev": int(ev_pos.size), "n_cen": int(cen_pos.size),
                              "risk_m": rm, "risk_c": rc, "risk_lf": rlf,
                              "ids": np.asarray(ids, dtype=object)[order]}
                        c_m = cidx(fd["event"], fd["time"], fd["risk_m"])
                        c_c = cidx(fd["event"], fd["time"], fd["risk_c"])
                        c_lf = cidx(fd["event"], fd["time"], fd["risk_lf"])
                        if c_m is None or c_c is None or c_lf is None:
                            status = "不验收"
                            reason = f"fold {f} 原始折无可比较生存对"
                            break
                        fd["c_m"], fd["c_c"], fd["c_lf"] = c_m, c_c, c_lf
                        fd["d"] = c_lf - c_c
                        fold_data.append(fd)
                        fold_row_data.append(fd)

                if status == "complete":
                    d_folds = [fd["d"] for fd in fold_data]
                    d_mm = float(np.mean(d_folds))
                    d_std = float(np.std(d_folds, ddof=1)) if len(d_folds) > 1 else 0.0
                    c_lf_mean = float(np.mean([fd["c_lf"] for fd in fold_data]))
                    c_lf_std = float(np.std([fd["c_lf"] for fd in fold_data], ddof=1))
                    c_c_mean = float(np.mean([fd["c_c"] for fd in fold_data]))
                    c_c_std = float(np.std([fd["c_c"] for fd in fold_data], ddof=1))
                    lo, hi, err = bootstrap_delta(fold_data, "risk_lf", "risk_c")
                    if err:
                        status, reason = "不验收", err
                if status == "complete":
                    summary_rows.append({
                        "dataset": ds, "comparison": comp, "kind": "ΔC_mm",
                        "modality": m, "clinical": clinical,
                        "in_sample": "是(in-sample)" if clinical == "搜索" else "否",
                        "arm_a": f"LF({m},{c_arm})", "arm_b": c_arm,
                        "status": status, "reason": "",
                        "c_a_mean": c_lf_mean, "c_a_std": c_lf_std,
                        "c_b_mean": c_c_mean, "c_b_std": c_c_std,
                        "delta_c": d_mm, "ci_low": lo, "ci_high": hi,
                        "verdict": verdict_delta(lo, hi),
                        "d_folds": str(d_folds),
                    })
                else:
                    summary_rows.append({
                        "dataset": ds, "comparison": comp, "kind": "ΔC_mm",
                        "modality": m, "clinical": clinical,
                        "in_sample": "是(in-sample)" if clinical == "搜索" else "否",
                        "arm_a": f"LF({m},{c_arm})", "arm_b": c_arm,
                        "status": status, "reason": reason,
                        "c_a_mean": None, "c_a_std": None,
                        "c_b_mean": None, "c_b_std": None,
                        "delta_c": None, "ci_low": None, "ci_high": None,
                        "verdict": None, "d_folds": None,
                    })
                for fd in fold_row_data:
                    bf = beta_folds.get(fd["fold"], {})
                    fold_rows.append({
                        "dataset": ds, "comparison": comp, "clinical": clinical,
                        "modality": m, "fold": fd["fold"],
                        "n": int(fd["n_ev"] + fd["n_cen"]), "n_events": int(fd["n_ev"]),
                        "c_base": fd["c_c"], "c_lf": fd["c_lf"], "d": fd["d"],
                        "beta_m": bf.get("beta_m"), "beta_c": bf.get("beta_c"),
                        "n_train": bf.get("n_train"), "n_train_events": bf.get("n_train_events"),
                        "status": status, "reason": reason or "",
                    })
                beta_report[f"{ds}__{comp}"] = beta_folds
                hashes_in[f"{ds}__{comp}"] = {
                    "m_arm": m, "clinical_arm": c_arm,
                    "m_reuse_ext03_cache": bool(reuse_flag.get((study, m))),
                    "m_checkpoint_sha256": m_regen["checkpoint_sha256"] if m_regen else None,
                    "m_val_pkl_sha256": m_regen["val_pkl_sha256"] if m_regen else None,
                    "c_checkpoint_sha256": c_regen["checkpoint_sha256"] if c_regen else None,
                    "c_val_pkl_sha256": c_regen["val_pkl_sha256"] if c_regen else None,
                }

    # ext01 对照（描述，直接读 ext01 summary.csv）
    ext01_summary = pd.read_csv(R01 / "summary.csv")
    for r in ext01_summary.itertuples():
        if r.kind in ("ΔC_P", "ΔC_G"):
            summary_rows.append({
                "dataset": r.dataset, "comparison": str(r.comparison), "kind": "ext01_ref",
                "modality": "", "clinical": "", "in_sample": "",
                "arm_a": str(r.arm_a), "arm_b": str(r.arm_b),
                "status": "参考", "reason": f"来源:{R01.relative_to(ROOT)}/summary.csv",
                "c_a_mean": float(r.c_a_mean), "c_a_std": float(r.c_a_std),
                "c_b_mean": float(r.c_b_mean), "c_b_std": float(r.c_b_std),
                "delta_c": float(r.delta_c), "ci_low": float(r.ci_low), "ci_high": float(r.ci_high),
                "verdict": str(r.verdict), "d_folds": str(r.d_folds),
            })

    # ---- 交付
    summary_df = pd.DataFrame(summary_rows)
    folds_df = pd.DataFrame(fold_rows)
    summary_df.to_csv(OUT / "summary.csv", index=False)
    folds_df.to_csv(OUT / "folds.csv", index=False)

    # C_搜索 in-sample 标注材料
    greedy_info = {}
    for ds, study in STUDIES:
        c_dir = arm_spec(study, ds, "C_搜索")["run_dir"]
        res = load_field_resolution(c_dir)
        agg_path = ROOT / "results" / "greedy_lm0" / "search" / ds / "mlp_clinic_flatten" / "aggregate.json"
        agg = json.loads(agg_path.read_text(encoding="utf-8"))
        recommended = agg["seed_results"][0]["recommended_subset"]
        greedy_info[ds] = {
            "field_resolution_field_idx": res["field_idx"],
            "field_resolution_fields": res["fields"],
            "field_greedy": res.get("field_greedy"),
            "aggregate_json": str(agg_path.relative_to(ROOT)),
            "aggregate_sha256": sha256_file(agg_path),
            "recommended_subset": recommended,
            "recommended_subset_matches_field_resolution": list(recommended) == list(res["fields"]),
            "cv_c_mean": agg["seed_results"][0].get("cv_c_mean"),
        }

    run_config = {
        "experiment": "field_signal_14_phase0 (Exp03-MM-ext06 阶段 0)",
        "spec": "experiments/Exp03_编码模型与模态背景对照/Exp03-MM-ext06_多模态在临床基线之上的增量.md（阶段 0；阶段 1 另行执行）",
        "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "scope": "KIRC + LIHC；零新训练；纯 CPU",
        "params": {
            "n_bootstrap": N_BOOTSTRAP, "bootstrap_seed": BOOTSTRAP_SEED,
            "quantiles": QUANTILES, "quantile_method": "linear",
            "tied_tol": TIED_TOL, "epsilon_delta_c": EPSILON,
            "regen_tol": REGEN_TOL, "time_tol": TIME_TOL,
            "max_abs_csv_diff": MAX_ABS_CSV_DIFF, "max_abs_beta": MAX_ABS_BETA,
            "cox": "sksurv.linear_model.CoxPHSurvivalAnalysis(alpha=0, ties='efron')",
            "beta_fixed": "beta 仅在训练折拟合一次，验证折不再拟合",
            "bootstrap_note": ("患者级配对 bootstrap：每比较单独 np.random.default_rng(0)；逐折事件/删失分抽；"
                               "同一患者 time/event/r_M/r_C/r_LF 一起抽；d = C(LF)−C(C) 逐折配对差，"
                               "2000 次取 5 折平均差的 2.5%/97.5% 分位"),
            "device": "纯 CPU（GPU 0-3 均被他人占用，未使用）",
            "env": "CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 MKL_NUM_THREADS=2",
            "torch": torch.__version__,
            "sksurv": __import__("sksurv").__version__,
        },
        "in_sample_annotation": {
            "C_搜索": ("阶段 0 使用现有全局推荐子集（greedy 在全部 5 折验证集上搜索，in-sample 选择）。"
                       "偏差方向：高估 C(C_搜索)、低估 ΔC_mm(搜索)。阶段 1 将按外层折内层搜索（无泄露）重做。"),
            "greedy_info": greedy_info,
        },
        "inputs": {
            "slide_label_sha256": {study: sha256_file(LABEL_DIR / f"{study}__landmark_0_slide.csv")
                                   for _ds, study in STUDIES},
            "patient_label_sha256": {study: sha256_file(LABEL_DIR / f"{study}__landmark_0.csv")
                                     for _ds, study in STUDIES},
            "splits_sha256": {study: {f: sha256_file(SPLIT_DIR / study / f"splits_{f}.csv")
                                      for f in range(5)} for _ds, study in STUDIES},
            "bank_fp_on_disk": {ds: bank_fp_on_disk(ds) for ds, study in STUDIES},
            "comparison_inputs": hashes_in,
        },
        "verification": {
            "regen_val_acceptance": {
                f"{study}__{arm}": {
                    "source": ("ext03 _work/regen 缓存(SHA256 复验)" if reuse_flag.get((study, arm))
                               else "本脚本新重生成"),
                    "arm_ok": regen[(study, arm)]["arm_ok"],
                    "arm_reason": regen[(study, arm)]["arm_reason"],
                    "folds": {
                        f: {k: v for k, v in fd.items() if k != "train_records"}
                        for f, fd in regen[(study, arm)]["folds"].items()
                    },
                }
                for _ds, study in STUDIES for arm in M_ARMS + C_ARMS
            },
            "val_c_csv_recompute": verify_report["val_c_csv"],
            "cross_ref_folds_csv": verify_report["cross_ref"],
            "pairwise_m_c": verify_report["pairwise"],
        },
        "betas": beta_report,
        "command": (
            "cd /data/fangyuxuan/projects/medical_dl/trident_project/CONCH-main/projects && "
            "CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 "
            "/data/fangyuxuan/miniconda3/envs/SurvPGC/bin/python scripts/field_signal_14_phase0.py"
        ),
        "note": ("训练折风险 = 各臂选定 checkpoint 推理重生成（同款数据装载、seed=0、return_attn=False、"
                 "_calculate_risk 同款公式）；装载验收 = 重生成验证折风险 vs 各臂 split_{f}_results_val.pkl "
                 "逐患者 <=1e-5；验证折比较用各臂 pkl 记录风险（验收锚点保证与重生成一致）。"
                 "P/G 臂重生成缓存复用 ext03（field_signal_11，同一管线同一 checkpoint，SHA256 逐折复验）。"),
    }
    (OUT / "run_config.json").write_text(
        json.dumps(run_config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    log("\n===== summary.csv =====")
    log(summary_df.to_string(index=False))
    log("\n===== 交付完成 =====")
    for p in [OUT / "summary.csv", OUT / "folds.csv", OUT / "run_config.json"]:
        log(f"{p}  ({p.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
