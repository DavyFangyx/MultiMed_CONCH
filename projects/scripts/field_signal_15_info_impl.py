#!/usr/bin/env python3
"""字段实验 15 信息层与实现层拆解（Exp03-MM-ext07）：stacking 保守信息增量 vs 架构融合效率损失。

规格：experiments/Exp03_编码模型与模态背景对照/Exp03-MM-ext07_信息层与实现层拆解.md。
要点：
  - 零新训练、纯 CPU。全部风险分数来自现有产物：
      r_C_论文: results/paper_lm0/runs/{study}__work_lm0_SURVPGC_{DS}__landmark_0/mlp_clinic_flatten/；
      r_C_搜索: ext06 phase1/runs_csearch/{study}__fs14__Csearch_f{f}/mlp_clinic_flatten/（每折专属）；
      r_P/r_G/r_PG: ext01/ext02（kirc/lihc）、ext06 phase1/runs_modality（brca/luad/lusc）。
  - 训练折风险优先复用 ext06 final/_work/regen 与 11_late_fusion/_work/regen 的重生成缓存
    （逐折核对 checkpoint 与 val pkl 的 SHA256 与磁盘一致才复用）；缺的按 ext03/ext06
    修订锚点重生成（同款数据装载、seed=0、验证折重生成风险 vs 各臂 pkl 逐患者 <=1e-5）。
  - 信息层（super learner 风格）：学习器库 = 单协变量 {C, P, G, PG}（alpha=0）+
    组合 {P+C, G+C, PG+C, P+G, P+G+C} × alpha∈{0, 0.01}（共 14 个候选）。
    PG+C 未列在学习器库的组合表内，但增量表明确要求 C_stack(PG+C)，按增量定义补入
    （2 协变量 Cox(r_PG, r_C)），详见 run_config 说明。
    每外层折的训练折内做 4 折内层 CV（固定种子置换 + 4 连续块），按内层平均 C 选
    （学习器, alpha）最优者 → 离散 super learner，其外层验证 C 记 C_SL。
    同时报告全部候选的外层验证 C。
  - 关键信息增量 6 行/（癌种 × C 集）：P/G/PG/P+G 超出 C、C 超出 P、C 超出 G；
    5 折逐折配对差均值 + 2000 次患者级配对 bootstrap（每比较单独重置
    np.random.default_rng(0)、逐折事件/删失分抽、同一患者 time/event/各风险一起抽、
    np.quantile linear 2.5%/97.5%）、ε=0.005 三档语言；任一折 Cox 失败/病态或
    重采样无可比较对 → 该行不验收并报告。组合学习器的增量分子使用该学习器
    内层按平均 C 选出的 alpha（per-learner 选 alpha），记录逐折 alpha。
  - 实现层：效率损失 = C(架构) − C_SL（同一批患者/同一折，5 折配对差均值±std，
    描述性不 bootstrap）。覆盖：survpgc_f 论文方案 5 癌种（brca/kirc/lihc 用 M_time、
    luad/lusc 用 phase1 runs_control PGC_paper）、survpgc_f 搜索子集 5 癌种
    （runs_control PGC_search，全局子集 in-sample 标注）、survpc_f/survgc_f 论文方案
    brca/kirc/lihc（M_time 同树）。
  - 验收：逐臂重算各单模态验证 C 与 ext06 final folds.csv 的 c_m/c_base 误差 <=1e-8
    （150 行 × 2 值）；150 项配对核验（交集内患者/时间/删失一致，容差 1e-4）；
    ext06 final summary.csv C_context 行 d_folds 复算 <=1e-8；发表架构 C 复算与
    ext06 summary.csv arch_ref 行（PGC）或本臂 val_result csv（PC/GC）误差 <=1e-8；
    装载验收锚点（重生成 vs pkl <=1e-5）来自复验通过的缓存记录；β 全收敛记录。
  - 交付：results/field_signal/Exp03_context_dependence/multimodal/ext07_info_impl/
      {summary.csv, folds.csv, run_config.json}。

运行（cwd=CONCH-main/projects）：
  CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
  /data/fangyuxuan/miniconda3/envs/SurvPGC/bin/python scripts/field_signal_15_info_impl.py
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
RPL = ROOT / "results" / "paper_lm0" / "runs"
MTIME = ROOT / "results" / "Test_5_invariance" / "M_time" / "runs"
EXT06 = ROOT / "results" / "field_signal" / "Exp03_context_dependence/multimodal/ext06_base_increment"
P0 = EXT06 / "phase0"
P1 = EXT06 / "phase1"
EXT06F = EXT06 / "final"
EXT06F_REGEN = EXT06F / "_work" / "regen"
LF11_REGEN = ROOT / "results" / "field_signal" / "11_late_fusion" / "_work" / "regen"
OUT = ROOT / "results" / "field_signal" / "Exp03_context_dependence/multimodal/ext07_info_impl"
WORK = OUT / "_work"
REGEN_CACHE = WORK / "regen"
LABEL_DIR = ROOT / "results" / "labels"
SPLIT_DIR = ROOT / "Clinic_Analyzer" / "data" / "splits" / "5foldcv"
CLINICAL_DIR = ROOT / "Clinic_Analyzer" / "data" / "datasets_csv" / "clinical_data"
SURVPGC_ROOT = Path("/data/fangyuxuan/projects/medical_dl/SurvPGC_github_init")

# (显示名, study, C_搜索 label kind)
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

# 学习器库：单协变量（alpha=0）+ 组合 × alpha ∈ {0, 0.01}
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

# 6 个关键信息增量：(名称, stack 学习器, 基线协变量)
INCREMENTS = [
    ("P超出C", "P+C", "C"),
    ("G超出C", "G+C", "C"),
    ("PG超出C", "PG+C", "C"),
    ("P+G超出C", "P+G+C", "C"),
    ("C超出P", "P+C", "P"),
    ("C超出G", "G+C", "G"),
]

# 实现层覆盖：(架构, 适用癌种 study 集合, 配对的 C 集)
ARCH_COVERAGE = [
    ("PGC_论文", {"tcga_brca", "tcga_kirc", "tcga_lihc", "tcga_luad", "tcga_lusc"}, "论文"),
    ("PGC_搜索", {"tcga_brca", "tcga_kirc", "tcga_lihc", "tcga_luad", "tcga_lusc"}, "搜索"),
    ("PC_论文", {"tcga_brca", "tcga_kirc", "tcga_lihc"}, "论文"),
    ("GC_论文", {"tcga_brca", "tcga_kirc", "tcga_lihc"}, "论文"),
]

N_BOOTSTRAP = 2000
BOOTSTRAP_SEED = 0
QUANTILES = [0.025, 0.975]
TIED_TOL = 1e-8
EPSILON = 0.005
REGEN_TOL = 1e-5
TIME_TOL = 1e-4
MAX_ABS_CSV_DIFF = 1e-8
MAX_ABS_BETA = 50.0
INNER_K = 4
INNER_SEED = 1234

TRAIN_ARGS = [
    "--task", "survival", "--n_classes", "4", "--type_of_path", "combine",
    "--num_patches", "4096", "--label_col", "survival_months",
    "--k", "5", "--k_start", "-1", "--k_end", "-1", "--which_splits", "5foldcv",
    "--max_epochs", "12", "--lr", "0.0005", "--seed", "0", "--opt", "radam",
    "--reg_type", "L2", "--batch_size", "1", "--bag_loss", "nll_surv",
    "--alpha_surv", "0.5", "--reg", "0.001", "--lr_scheduler", "cosine",
    "--warmup_epochs", "1", "--wandb_mode", "disabled", "--encoding_dim", "1024",
]


# ----------------------------------------------------------------------------- 臂定义
def label_file_of(study: str, kind: str) -> Path:
    if kind == "slide":
        if study in ("tcga_luad", "tcga_lusc"):
            return P1 / "_work" / "labels" / f"{study}__landmark_0_slide_covered.csv"
        return LABEL_DIR / f"{study}__landmark_0_slide.csv"
    return LABEL_DIR / f"{study}__landmark_0.csv"


def arm_info(study: str, ds: str, arm: str, fold: int) -> dict:
    """各臂每折的 run_dir/modality/label kind/文件名。C_搜索 每外层折一个 run。"""
    if arm == "P":
        if study in ("tcga_kirc", "tcga_lihc"):
            run_dir = R01 / "runs" / f"{study}__fs07__P" / "survp_f"
        else:
            run_dir = P1 / "runs_modality" / f"{study}__fs14__P" / "survp_f"
        return dict(run_dir=run_dir, modality="survp_f", label="slide",
                    ckpt=f"s_{fold}_checkpoint.pt", pkl=f"split_{fold}_results_val.pkl",
                    csv=f"val_result_fold{fold}.csv")
    if arm == "G":
        if study in ("tcga_kirc", "tcga_lihc"):
            run_dir = R01 / "runs" / f"{study}__fs07__G" / "survg_f"
        else:
            run_dir = P1 / "runs_modality" / f"{study}__fs14__G" / "survg_f"
        return dict(run_dir=run_dir, modality="survg_f", label="slide",
                    ckpt=f"s_{fold}_checkpoint.pt", pkl=f"split_{fold}_results_val.pkl",
                    csv=f"val_result_fold{fold}.csv")
    if arm == "PG":
        if study in ("tcga_kirc", "tcga_lihc"):
            run_dir = R02 / "runs" / f"{study}__fs08__PG" / "survpg_f"
        else:
            run_dir = P1 / "runs_modality" / f"{study}__fs14__PG" / "survpg_f"
        return dict(run_dir=run_dir, modality="survpg_f", label="slide",
                    ckpt=f"s_{fold}_checkpoint.pt", pkl=f"split_{fold}_results_val.pkl",
                    csv=f"val_result_fold{fold}.csv")
    if arm == "C_论文":
        return dict(run_dir=RPL / f"{study}__work_lm0_SURVPGC_{ds}__landmark_0" / "mlp_clinic_flatten",
                    modality="mlp_clinic_flatten", label="patient",
                    ckpt=f"s_{fold}_checkpoint.pt", pkl=f"split_{fold}_results_val.pkl",
                    csv=f"val_result_fold{fold}.csv")
    if arm == "C_搜索":
        kind = dict((s, k) for _d, s, k in STUDIES)[study]
        return dict(run_dir=P1 / "runs_csearch" / f"{study}__fs14__Csearch_f{fold}" / "mlp_clinic_flatten",
                    modality="mlp_clinic_flatten", label=kind,
                    ckpt="s_0_checkpoint.pt", pkl="split_0_results_val.pkl",
                    csv="val_result_fold0.csv")
    raise KeyError(arm)


def arch_arm_info(study: str, ds: str, arm: str) -> dict:
    """发表架构臂（5 折标准产物）。label 全部 slide（luad/lusc 为 covered）。"""
    if arm == "PGC_论文":
        if study in ("tcga_brca", "tcga_kirc", "tcga_lihc"):
            run_dir = MTIME / f"{study}__work_lm0_SURVPGC_{ds}__landmark_0" / "survpgc_f"
        else:
            run_dir = P1 / "runs_control" / f"{study}__fs14__PGC_paper" / "survpgc_f"
    elif arm == "PGC_搜索":
        run_dir = P1 / "runs_control" / f"{study}__fs14__PGC_search" / "survpgc_f"
    elif arm == "PC_论文":
        run_dir = MTIME / f"{study}__work_lm0_SURVPGC_{ds}__landmark_0" / "survpc_f"
    elif arm == "GC_论文":
        run_dir = MTIME / f"{study}__work_lm0_SURVPGC_{ds}__landmark_0" / "survgc_f"
    else:
        raise KeyError(arm)
    return dict(run_dir=run_dir, modality="survpgc_f", label="slide")


def study_dirs(study: str, ds: str) -> dict:
    tag = study.replace("tcga_", "")
    return dict(
        omics_dir=SURVPGC_ROOT / "datasets_csv" / "raw_rna_data" / "combine" / tag,
        data_root_dir=SURVPGC_ROOT / "SurvPGC_Workspace" / study / "P" / "uni_v1",
        gene_dir=SURVPGC_ROOT / "SurvPGC_Workspace" / study / "G" / "scFoundation_embedding_gene_raw",
        clinic_dir=ROOT / "outputs" / ds / "field_bank" / "prompt" / "landmark_0" / "embeddings" / "pt",
    )


def load_field_resolution(run_dir: Path) -> dict:
    return json.loads((run_dir / "field_resolution.json").read_text(encoding="utf-8"))


def bank_fp_on_disk(ds: str) -> str:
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


def forward_risk(model, modality: str, data) -> float:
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


def build_argv(study: str, ds: str, arm: str, label_kind: str,
               field_idx: list | None) -> list:
    dirs = study_dirs(study, ds)
    info = arm_info(study, ds, arm, 0)
    argv = list(TRAIN_ARGS) + [
        "--study", study,
        "--results_dir", str(WORK),
        "--exp_group", "runs",
        "--run_name", f"{study}__fs14__{arm}",
        "--modality", info["modality"],
        "--label_file", str(label_file_of(study, label_kind)),
        "--clinical_file", str(CLINICAL_DIR / f"{study}_clinical.csv"),
        "--split_dir", str(SPLIT_DIR / study),
        "--clinic_dir", str(dirs["clinic_dir"]),
    ]
    if info["modality"] in ("survp_f", "survg_f", "survpg_f"):
        argv += [
            "--omics_dir", str(dirs["omics_dir"]),
            "--data_root_dir", str(dirs["data_root_dir"]),
            "--gene_dir", str(dirs["gene_dir"]),
        ]
    if field_idx is not None:
        argv += ["--field_idx", ",".join(str(i) for i in field_idx)]
    return argv


# ----------------------------------------------------------------------------- 重生成 + 装载验收（ext03/ext06 修订锚点，仅缓存复验失败时触发）
def regenerate_arm_fresh(study: str, ds: str, arm: str, label: dict,
                         field_resolution: dict | None) -> dict:
    """同一管线重生成（同款数据装载、seed=0、_calculate_risk 同款公式）+ 装载验收。
    验收锚点（ext03 修订口径）：重生成验证折风险 vs 本臂 pkl 逐患者 <= 1e-5。"""
    info0 = arm_info(study, ds, arm, 0)
    label_kind = info0["label"]
    out = {
        "study": study, "arm": arm, "modality": info0["modality"],
        "label_kind": label_kind, "label_file": str(label_file_of(study, label_kind)),
        "folds": {}, "arm_ok": True, "arm_reason": None,
        "val_pkl_sha256": {}, "checkpoint_sha256": {}, "run_dir_by_fold": {},
        "field_resolution": field_resolution,
    }
    field_idx = None
    if arm == "C_论文":
        fr = field_resolution if field_resolution is not None else load_field_resolution(info0["run_dir"])
        field_idx = fr["field_idx"]
        disk_fp = bank_fp_on_disk(ds)
        if fr["bank_fp"] != disk_fp:
            raise SystemExit(f"[{study} {arm}] field_resolution bank_fp={fr['bank_fp']} "
                             f"与磁盘 {disk_fp} 不一致")
        log(f"[field] {study} {arm}: field_idx={field_idx} bank_fp 核对一致 {disk_fp}")
    args = None
    if arm != "C_搜索":
        argv = build_argv(study, ds, arm, label_kind, field_idx)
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
    for f in range(5):
        t0 = time.time()
        info = arm_info(study, ds, arm, f)
        run_dir = info["run_dir"]
        out["run_dir_by_fold"][str(f)] = str(run_dir)
        if arm == "C_搜索":
            fr = load_field_resolution(run_dir)
            field_idx = fr["field_idx"]
            disk_fp = bank_fp_on_disk(ds)
            if fr["bank_fp"] != disk_fp:
                raise SystemExit(f"[{study} {arm} fold{f}] field_resolution bank_fp="
                                 f"{fr['bank_fp']} 与磁盘 {disk_fp} 不一致")
            argv = build_argv(study, ds, arm, label_kind, field_idx)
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
            log(f"[field] {study} {arm} fold{f}: field_idx={field_idx} bank_fp 核对一致 {disk_fp}")
        datasets = args.dataset_factory.return_splits(
            args, csv_path=f"{args.split_dir}/splits_{f}.csv", fold=f)
        train_split, val_split, _test_split = datasets
        ckpt_path = run_dir / info["ckpt"]
        model = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
        model.eval()

        # --- 验证折重生成（sample=False，全 patch，无随机性）
        val_risks = {}
        for i in range(len(val_split)):
            case_id = str(val_split.metadata["case_id"][i])
            val_risks[case_id] = forward_risk(model, info["modality"], val_split[i])

        # --- 训练折重生成（sample=True，np.random 已由 seed=0 初始化）
        train_records = {}
        for i in range(len(train_split)):
            case_id = str(train_split.metadata["case_id"][i])
            train_records[case_id] = {
                "time": float(train_split.metadata[args.label_col][i]),
                "censorship": float(train_split.metadata[args.dataset_factory.censorship_var][i]),
                "risk": forward_risk(model, info["modality"], train_split[i]),
            }

        # --- 装载验收：重生成验证风险 vs 本臂 pkl 逐患者 <= 1e-5
        pkl_path = run_dir / info["pkl"]
        pkl_recs = load_pkl_records(pkl_path)
        split_df = pd.read_csv(SPLIT_DIR / study / f"splits_{f}.csv")
        val_ids = [str(x) for x in split_df["val"].dropna().tolist()]
        train_ids = [str(x) for x in split_df["train"].dropna().tolist()]
        expected_val = set(val_ids) & set(label)
        fold = {"n_val": len(val_risks), "n_train": len(train_records),
                "max_abs_diff": None, "ok": True, "reason": None,
                "expected_val": sorted(expected_val)}
        if set(val_risks) != set(pkl_recs):
            fold["ok"] = False
            fold["reason"] = (f"验证患者覆盖不一致: regen={len(val_risks)} "
                              f"pkl={len(pkl_recs)}")
        elif set(pkl_recs) != expected_val:
            fold["ok"] = False
            fold["reason"] = (f"pkl 验证患者集与期望集(官方 val ∩ label)不一致: "
                              f"pkl={len(pkl_recs)} expected={len(expected_val)}")
        else:
            diffs = [abs(val_risks[p] - pkl_recs[p][1]) for p in sorted(expected_val)]
            fold["max_abs_diff"] = float(max(diffs))
            if fold["max_abs_diff"] > REGEN_TOL:
                fold["ok"] = False
                fold["reason"] = f"重生成验证风险与本臂 pkl 最大误差 {fold['max_abs_diff']:.3e} > {REGEN_TOL}"
            # pkl 时间/事件 vs 本臂 label（时间容差 1e-4，float32 口径）
            for p in sorted(expected_val):
                if abs(pkl_recs[p][0] - np.float32(label[p][0])) > TIME_TOL:
                    fold["ok"] = False
                    fold["reason"] = f"患者 {p} pkl 时间与 label 不一致"
                    break
                if (pkl_recs[p][2] == 0.0) != label[p][1]:
                    fold["ok"] = False
                    fold["reason"] = f"患者 {p} pkl 删失状态与 label 不一致"
                    break
        # 训练覆盖报告（train 列 ∩ label vs 重生成训练患者）
        train_label_set = set(train_ids) & set(label)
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
        if not fold["ok"]:
            out["arm_ok"] = False
            out["arm_reason"] = f"fold {f}: {fold['reason']}"
        fold["train_records"] = train_records
        out["folds"][str(f)] = fold
        out["val_pkl_sha256"][str(f)] = sha256_file(pkl_path)
        out["checkpoint_sha256"][str(f)] = sha256_file(ckpt_path)
        log(f"[regen] {study} {arm} fold{f}: n_val={fold['n_val']} n_train={fold['n_train']} "
            f"max_diff={fold['max_abs_diff']} ok={fold['ok']} ({time.time()-t0:.1f}s)")
    return out


def _verify_cache_against_disk(cache: dict, study: str, ds: str, arm: str) -> str | None:
    """逐折核对缓存记录 SHA256（checkpoint + val pkl）与磁盘一致；返回 None=通过，否则原因。"""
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


def obtain_regen(study: str, ds: str, arm: str, labels: dict) -> tuple:
    """训练折风险：优先复用 ext06 final/_work/regen 与 11_late_fusion/_work/regen 的
    重生成缓存（逐折 SHA256 复验通过才复用）；缺的按 ext03/ext06 锚点新重生成。
    返回 (cache, source_note)。"""
    # 1) ext06 final 缓存
    p = EXT06F_REGEN / f"{study}__fs14__{arm}.pkl"
    if p.is_file():
        with open(p, "rb") as f:
            d = pickle.load(f)
        err = _verify_cache_against_disk(d, study, ds, arm)
        if err is None:
            d["_cache_source"] = str(p.relative_to(ROOT))
            d["_cache_note"] = ("复用 ext06 final/_work/regen 缓存（同一管线重生成；"
                                "checkpoint 与 val pkl 的 SHA256 逐折与磁盘复验一致；"
                                "验收锚点 max_abs_diff 为该缓存记录值）。")
            return d, d["_cache_source"]
        log(f"[regen] {study} {arm}: ext06 缓存复验失败({err})，尝试下一来源")
    else:
        log(f"[regen] {study} {arm}: ext06 缓存缺失，尝试下一来源")
    # 2) 11_late_fusion 缓存（仅 kirc/lihc P/G 存在，fs11 命名）
    if arm in ("P", "G") and study in ("tcga_kirc", "tcga_lihc"):
        p2 = LF11_REGEN / f"{study}__fs11__{arm}.pkl"
        if p2.is_file():
            with open(p2, "rb") as f:
                d = pickle.load(f)
            d.setdefault("label_kind", "slide")
            d.setdefault("run_dir_by_fold", {})
            err = _verify_cache_against_disk(d, study, ds, arm)
            if err is None:
                d["_cache_source"] = str(p2.relative_to(ROOT))
                d["_cache_note"] = ("复用 11_late_fusion/_work/regen 缓存（同一管线重生成；"
                                    "checkpoint 与 val pkl 的 SHA256 逐折与磁盘复验一致；"
                                    "验收锚点 max_abs_diff 为该缓存记录值）。")
                return d, d["_cache_source"]
            log(f"[regen] {study} {arm}: 11_late_fusion 缓存复验失败({err})，改为新重生成")
        else:
            log(f"[regen] {study} {arm}: 11_late_fusion 缓存缺失，改为新重生成")
    # 3) 新重生成（同款管线）
    log(f"[regen] {study} {arm}: 无可用缓存，按 ext03/ext06 修订锚点新重生成（纯 CPU）")
    info0 = arm_info(study, ds, arm, 0)
    field_resolution = None
    if arm == "C_论文":
        field_resolution = load_field_resolution(info0["run_dir"])
    label_kind = info0["label"]
    out = regenerate_arm_fresh(study, ds, arm, labels[label_kind], field_resolution)
    out["_cache_source"] = "本脚本新重生成"
    out["_cache_note"] = ("本脚本按 ext03/ext06 修订锚点新重生成（同款数据装载、seed=0、"
                          "_calculate_risk 同款公式）；验收锚点 = 重生成验证折风险 vs 本臂 pkl "
                          "逐患者 <=1e-5。")
    return out, out["_cache_source"]


# ----------------------------------------------------------------------------- Cox 拟合 / 内层 CV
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
    """每外层折训练折内 4 折内层 CV：固定种子置换 + 4 连续块；返回 (scores, errs)。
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
    """按内层平均 C 选最优 (学习器, alpha)；并列取 CAND_ORDER 靠前（更简单）。"""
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
    """组合学习器 per-learner 选 alpha（内层平均 C 最优；并列取 0.0）。"""
    valid = [(a, scores[(name, a)]) for a in ALPHAS if scores.get((name, a)) is not None]
    if not valid:
        return None
    return max(valid, key=lambda t: (t[1], -ALPHAS.index(t[0])))[0]


def resample_positions(rng, fd: dict) -> np.ndarray:
    ev_idx = rng.integers(0, fd["n_ev"], size=fd["n_ev"])
    ce_idx = rng.integers(0, fd["n_cen"], size=fd["n_cen"])
    return np.concatenate([fd["ev_pos"][ev_idx], fd["cen_pos"][ce_idx]])


def bootstrap_delta(fold_data, key_a, key_b):
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    dists = np.empty(N_BOOTSTRAP)
    for it in range(N_BOOTSTRAP):
        s = 0.0
        for f in fold_data:
            idx = resample_positions(rng, f)
            ca = cidx(f["event"][idx], f["time"][idx], f["risks"][key_a][idx])
            cb = cidx(f["event"][idx], f["time"][idx], f["risks"][key_b][idx])
            if ca is None or cb is None:
                return None, None, f"bootstrap 第 {it} 次重采样 fold {f['fold']} 无可比较生存对"
            s += ca - cb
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


# ----------------------------------------------------------------------------- 主流程
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--studies", default=None,
                    help="只处理逗号分隔的 study 子集（调试用）")
    ap.add_argument("--no-bootstrap", action="store_true", help="跳过 bootstrap（调试用）")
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
    log(f"numpy={np.__version__} pandas={pd.__version__}")

    studies = STUDIES
    if args_cli.studies:
        wanted = set(args_cli.studies.split(","))
        studies = [(d, s, k) for d, s, k in STUDIES if s in wanted]

    labels = {study: {"slide": load_label(study, "slide"), "patient": load_label(study, "patient")}
              for _d, study, _k in studies}

    # ---- 阶段 1：训练折风险（缓存复验优先，缺则重生成）
    regen = {}
    for ds, study, kind in studies:
        for arm in M_ARMS + C_ARMS:
            if (study, arm) in regen:
                continue
            d, src = obtain_regen(study, ds, arm, labels[study])
            regen[(study, arm)] = d
            # 在 ext07 _work/regen 留一份本实验的复验缓存副本（新产物，不改动旧目录）
            local_p = REGEN_CACHE / f"{study}__fs15__{arm}.pkl"
            with open(local_p, "wb") as f:
                pickle.dump(d, f)
            log(f"[regen] {study} {arm}: source={src} arm_ok={d.get('arm_ok')}")

    # ---- 阶段 2：验证 pkl 读数 + 与 ext06 final 对照验收 + 150 项配对核验
    pkl_risks = {}
    for ds, study, kind in studies:
        pkl_risks[study] = {}
        for arm in M_ARMS + C_ARMS:
            pkl_risks[study][arm] = {}
            for f in range(5):
                info = arm_info(study, ds, arm, f)
                pkl_risks[study][arm][f] = load_pkl_records(info["run_dir"] / info["pkl"])

    ext06_folds = pd.read_csv(EXT06F / "folds.csv")
    ext06_summary = pd.read_csv(EXT06F / "summary.csv")

    verify_report = {"val_c_vs_ext06": {}, "pairwise": {}, "ctx_vs_ext06": {},
                     "arch_vs_ext06": {}, "arch_csv": {}}

    # 150 行对照：每 (study, M, clinical, fold) 重算 c_m/c_base 与 ext06 folds.csv 对照
    max_diff_m, max_diff_b = 0.0, 0.0
    n_missing_ext06 = 0
    for ds, study, kind in studies:
        slide_label = labels[study]["slide"]
        for f in range(5):
            for m_arm in M_ARMS:
                m_pkl = pkl_risks[study][m_arm][f]
                for c_arm, clinical in zip(C_ARMS, CLINICALS):
                    c_pkl = pkl_risks[study][c_arm][f]
                    inter = sorted(set(m_pkl) & set(c_pkl))
                    removed_m = sorted(set(m_pkl) - set(c_pkl))
                    removed_c = sorted(set(c_pkl) - set(m_pkl))
                    ok_pair = True
                    max_td = 0.0
                    reason = None
                    for p in inter:
                        td_m = abs(m_pkl[p][0] - slide_label[p][0])
                        td_c = abs(c_pkl[p][0] - slide_label[p][0])
                        max_td = max(max_td, td_m, td_c)
                        if td_m > TIME_TOL or td_c > TIME_TOL:
                            ok_pair = False
                            reason = f"患者 {p} pkl 时间与 label 不一致"
                            break
                        if (m_pkl[p][2] == 0.0) != slide_label[p][1]:
                            ok_pair = False
                            reason = f"患者 {p} M 臂 pkl 删失与 label 不一致"
                            break
                        if (c_pkl[p][2] == 0.0) != slide_label[p][1]:
                            ok_pair = False
                            reason = f"患者 {p} C 臂 pkl 删失与 label 不一致"
                            break
                        if (m_pkl[p][2] == 0.0) != (c_pkl[p][2] == 0.0):
                            ok_pair = False
                            reason = f"患者 {p} 两臂删失状态不一致"
                            break
                    if inter:
                        times = np.asarray([slide_label[p][0] for p in inter], dtype=float)
                        events = np.asarray([slide_label[p][1] for p in inter], dtype=bool)
                        c_m = cidx(events, times, np.asarray([m_pkl[p][1] for p in inter], dtype=float))
                        c_b = cidx(events, times, np.asarray([c_pkl[p][1] for p in inter], dtype=float))
                    else:
                        c_m = c_b = None
                    # 与 ext06 folds.csv 对照
                    row = ext06_folds[(ext06_folds["dataset"] == ds) &
                                      (ext06_folds["comparison"] == f"ΔC_mm({clinical},{m_arm})") &
                                      (ext06_folds["fold"] == f)]
                    key = f"{study}__{m_arm}__{c_arm}__fold{f}"
                    entry = {"n_m": len(m_pkl), "n_c": len(c_pkl), "n_inter": len(inter),
                             "removed_from_m": removed_m, "removed_from_c": removed_c,
                             "ok_pair": bool(ok_pair) if inter else None,
                             "max_time_diff": float(max_td) if inter else None,
                             "c_m": c_m, "c_b": c_b,
                             "ext06_c_m": None, "ext06_c_b": None,
                             "diff_m": None, "diff_b": None,
                             "ok": bool(ok_pair and c_m is not None and c_b is not None)}
                    if row.empty:
                        n_missing_ext06 += 1
                        entry["ok"] = False
                        entry["reason"] = (entry.get("reason") or "") + " ext06 folds.csv 缺该行"
                    else:
                        r = row.iloc[0]
                        entry["ext06_c_m"] = float(r["c_m"])
                        entry["ext06_c_b"] = float(r["c_base"])
                        entry["diff_m"] = abs(c_m - float(r["c_m"])) if c_m is not None else None
                        entry["diff_b"] = abs(c_b - float(r["c_base"])) if c_b is not None else None
                        if entry["diff_m"] is not None:
                            max_diff_m = max(max_diff_m, entry["diff_m"])
                        if entry["diff_b"] is not None:
                            max_diff_b = max(max_diff_b, entry["diff_b"])
                        if entry["diff_m"] is not None and entry["diff_m"] > MAX_ABS_CSV_DIFF:
                            entry["ok"] = False
                            entry["reason"] = f"c_m 与 ext06 差 {entry['diff_m']:.3e} > 1e-8"
                        if entry["diff_b"] is not None and entry["diff_b"] > MAX_ABS_CSV_DIFF:
                            entry["ok"] = False
                            entry["reason"] = (entry.get("reason") or "") + \
                                f"c_base 与 ext06 差 {entry['diff_b']:.3e} > 1e-8"
                    if reason and inter:
                        entry["ok"] = False
                        entry["reason"] = (entry.get("reason") or "") + reason
                    verify_report["pairwise"][key] = entry
    log(f"[acceptance] 150 行对照: max|c_m 差|={max_diff_m:.3e} max|c_base 差|={max_diff_b:.3e} "
        f"ext06 缺行数={n_missing_ext06}")

    # ext06 summary C_context 行（全臂验证集口径）复算对照
    for ds, study, kind in studies:
        for arm in M_ARMS + C_ARMS:
            info0 = arm_info(study, ds, arm, 0)
            arm_label = labels[study][info0["label"]]
            c_folds = []
            for f in range(5):
                r = pkl_risks[study][arm][f]
                ids = sorted(set(r) & set(arm_label))
                c_folds.append(cidx(np.asarray([arm_label[p][1] for p in ids], dtype=bool),
                                    np.asarray([arm_label[p][0] for p in ids], dtype=float),
                                    np.asarray([r[p][1] for p in ids], dtype=float)))
            row = ext06_summary[(ext06_summary["dataset"] == ds) &
                                (ext06_summary["comparison"] == f"C({arm})")]
            key = f"{study}__{arm}"
            if row.empty:
                verify_report["ctx_vs_ext06"][key] = {"ok": False, "reason": "ext06 summary 缺行",
                                                      "c_folds": c_folds}
                continue
            ext_d = ast.literal_eval(row.iloc[0]["d_folds"])
            diffs = [abs(a - b) for a, b in zip(c_folds, ext_d)]
            verify_report["ctx_vs_ext06"][key] = {
                "ok": bool(all(d <= MAX_ABS_CSV_DIFF for d in diffs) and len(diffs) == 5),
                "max_abs_diff": float(max(diffs)) if diffs else None,
                "c_folds": c_folds, "ext06_d_folds": ext_d}

    # 发表架构读数验收：PGC vs ext06 arch_ref 行；PC/GC vs 本臂 csv
    arch_pkl = {}
    for ds, study, kind in studies:
        arch_pkl[study] = {}
        for arch, _cov, _clin in ARCH_COVERAGE:
            if study not in _cov:
                continue
            info = arch_arm_info(study, ds, arch)
            run_dir = info["run_dir"]
            slide_label = labels[study]["slide"]
            c_folds = []
            for f in range(5):
                r = load_pkl_records(run_dir / f"split_{f}_results_val.pkl")
                arch_pkl[study][(arch, f)] = r
                ids = sorted(set(r) & set(slide_label))
                c_folds.append(cidx(np.asarray([slide_label[p][1] for p in ids], dtype=bool),
                                    np.asarray([slide_label[p][0] for p in ids], dtype=float),
                                    np.asarray([r[p][1] for p in ids], dtype=float)))
            if arch in ("PGC_论文", "PGC_搜索"):
                name_map = {"PGC_论文": "C(PGC_论文)", "PGC_搜索": "C(PGC_搜索)"}
                row = ext06_summary[(ext06_summary["dataset"] == ds) &
                                    (ext06_summary["comparison"] == name_map[arch]) &
                                    (ext06_summary["kind"] == "arch_ref")]
                if row.empty:
                    verify_report["arch_vs_ext06"][f"{study}__{arch}"] = {
                        "ok": False, "reason": "ext06 summary 缺 arch_ref 行", "c_folds": c_folds}
                else:
                    ext_d = ast.literal_eval(row.iloc[0]["d_folds"])
                    diffs = [abs(a - b) for a, b in zip(c_folds, ext_d)]
                    verify_report["arch_vs_ext06"][f"{study}__{arch}"] = {
                        "ok": bool(all(d <= MAX_ABS_CSV_DIFF for d in diffs) and len(diffs) == 5),
                        "max_abs_diff": float(max(diffs)) if diffs else None,
                        "c_folds": c_folds, "ext06_d_folds": ext_d}
            else:
                csv_ok = True
                diffs = []
                for f in range(5):
                    csv_c = float(pd.read_csv(run_dir / f"val_result_fold{f}.csv",
                                              index_col=0)["val_cindex"].iloc[0])
                    diffs.append(abs(c_folds[f] - csv_c))
                    if diffs[-1] > MAX_ABS_CSV_DIFF:
                        csv_ok = False
                verify_report["arch_csv"][f"{study}__{arch}"] = {
                    "ok": csv_ok, "max_abs_diff": float(max(diffs)) if diffs else None,
                    "c_folds": c_folds}

    # ---- 阶段 3：信息层
    summary_rows = []
    fold_rows = []
    beta_report = {}
    info_detail = {}
    sl_c = {}  # (study, clinical) -> per-fold {c_sl, risk_sl, aligned ids}

    for ds, study, kind in studies:
        slide_label = labels[study]["slide"]
        for clinical in CLINICALS:
            c_arm = f"C_{clinical}"
            tag = f"{ds}__{clinical}"
            info_detail[tag] = {"folds": {}, "increments": {}}
            sl_c[(study, clinical)] = {}
            fold_data = {}
            all_folds_ok = True
            fold_err = {}

            # ---------- 逐折：对齐 + 内层 CV + 外层拟合
            for f in range(5):
                arms_here = {"P": pkl_risks[study]["P"][f], "G": pkl_risks[study]["G"][f],
                             "PG": pkl_risks[study]["PG"][f], "C": pkl_risks[study][c_arm][f]}
                val_ids = sorted(set.intersection(*[set(v) for v in arms_here.values()]))
                removed = {a: sorted(set(arms_here[a]) - set(val_ids)) for a in arms_here}
                if not val_ids:
                    all_folds_ok = False
                    fold_err[f] = "验证折四臂交集为空"
                    continue
                # 验证侧：时间/事件一致性（四臂 pkl 互相、且与 slide label 一致）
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
                # 训练侧：四臂 train_records 交集 + 一致性
                tr_sets = {a: set(regen[(study, a)]["folds"][str(f)]["train_records"])
                           for a in ("P", "G", "PG")}
                tr_sets["C"] = set(regen[(study, c_arm)]["folds"][str(f)]["train_records"])
                train_ids = sorted(set.intersection(*tr_sets.values()))
                removed_tr = {a: sorted(tr_sets[a] - set(train_ids)) for a in tr_sets}
                if len(train_ids) < 2:
                    all_folds_ok = False
                    fold_err[f] = f"训练折四臂交集患者数 {len(train_ids)} < 2"
                    continue
                ok_tr = True
                times_tr = []
                events_tr = []
                X_tr = {c: [] for c in ("C", "P", "G", "PG")}
                for p in train_ids:
                    recs = {a: tr_sets[a] and regen[(study, a)]["folds"][str(f)]["train_records"][p]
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
                    for c in ("C", "P", "G", "PG"):
                        X_tr[c].append(recs[c]["risk"])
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

                # 内层 4 折 CV
                scores, inner_errs = inner_cv_scores(train_ids, X_tr, events_tr, times_tr)

                # 外层拟合全部候选 + 验证折 C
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

                # 组合学习器 per-learner 选 alpha
                sel_alpha = {}
                for name in COMBOS:
                    sel_alpha[name] = select_alpha_for_learner(scores, name)

                # 离散 super learner（全局内层最优）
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

                # 原始单协变量 C（增量分母）
                raw_c = {}
                for c in ("C", "P", "G", "PG"):
                    raw_c[c] = cidx(val_events, val_times, raw_val[c])

                # bootstrap 折叠数据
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
                      "removed": removed, "removed_tr": removed_tr}
                if c_sl is not None:
                    fd["risks"]["SL"] = risk_sl[order]
                    fd["c_sl"] = c_sl
                fold_data[f] = fd
                info_detail[tag]["folds"][str(f)] = {
                    "n": fd["n"], "n_events": fd["n_events"],
                    "n_train": fd["n_train"], "n_train_events": fd["n_train_events"],
                    "max_time_diff_val": fd["max_time_diff"],
                    "removed_val": {a: removed[a] for a in removed},
                    "removed_train_n": {a: len(removed_tr[a]) for a in removed_tr},
                    "inner_scores": {f"{n}@α={a}": scores.get((n, a)) for n, a in CAND_ORDER},
                    "winner": None if winner is None else f"{winner[0]}@α={winner[1]}",
                    "winner_inner_c": scores.get(winner) if winner else None,
                    "sel_alpha_by_learner": {n: sel_alpha[n] for n in COMBOS},
                    "outer": {f"{n}@α={a}": {"beta": outer[(n, a)]["beta"],
                                            "converged": outer[(n, a)]["converged"],
                                            "err": outer[(n, a)]["err"],
                                            "outer_c": outer[(n, a)]["outer_c"],
                                            "inner_c_mean": outer[(n, a)]["inner_c_mean"]}
                              for n, a in CAND_ORDER},
                    "c_sl": c_sl,
                }
                sl_c[(study, clinical)][f] = {
                    "c_sl": c_sl, "risk_sl": risk_sl, "ids": val_ids,
                    "winner": winner, "raw_c": raw_c,
                    "raw_val": raw_val, "val_times": val_times, "val_events": val_events}

                # folds.csv 行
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
                })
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
                })
                beta_report[f"{tag}__fold{f}"] = {
                    f"{n}@α={a}": {"beta": outer[(n, a)]["beta"], "converged": outer[(n, a)]["converged"],
                                  "err": outer[(n, a)]["err"]}
                    for n, a in CAND_ORDER}

            # ---------- C_context / C_stack / C_SL 汇总行
            if all_folds_ok:
                for c in ("C", "P", "G", "PG"):
                    c_folds = [fold_data[f]["raw_c"][c] for f in range(5)]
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
                        "note": (f"四臂（P/G/PG/{c_arm}）验证 pkl 交集口径，n={[fold_data[f]['n'] for f in range(5)]}"
                                 f"，n_events={[fold_data[f]['n_events'] for f in range(5)]}；原始风险 c-index"),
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
                            "in_sample": "否（每折内层搜索防泄露）" if clinical == "搜索" else "否",
                            "arm_a": f"stack({name},α={alpha})", "arm_b": "",
                            "status": "complete" if ok else "不验收",
                            "reason": "" if ok else "某折 Cox 失败/无 C",
                            "c_a_mean": float(np.mean(c_folds)) if ok else None,
                            "c_a_std": float(np.std(c_folds, ddof=1)) if ok else None,
                            "c_b_mean": None, "c_b_std": None,
                            "delta_c": None, "ci_low": None, "ci_high": None,
                            "verdict": "上下文描述", "d_folds": str(c_folds),
                            "note": ("该变体为增量口径（per-learner 内层选 α 逐折全为该值）"
                                     if selected else ""),
                        })
                sl_folds = [sl_c[(study, clinical)][f]["c_sl"] for f in range(5)]
                winners = [sl_c[(study, clinical)][f]["winner"] for f in range(5)]
                wc = {}
                for w in winners:
                    wc[winner_class(w[0])] = wc.get(winner_class(w[0]), 0) + 1
                summary_rows.append({
                    "dataset": ds, "comparison": "C_SL", "kind": "C_SL",
                    "modality": "", "clinical": clinical,
                    "in_sample": "否（每折内层搜索防泄露）" if clinical == "搜索" else "否",
                    "arm_a": "离散 super learner", "arm_b": "",
                    "status": "complete", "reason": "",
                    "c_a_mean": float(np.mean(sl_folds)), "c_a_std": float(np.std(sl_folds, ddof=1)),
                    "c_b_mean": None, "c_b_std": None,
                    "delta_c": None, "ci_low": None, "ci_high": None,
                    "verdict": "信息层保守上界", "d_folds": str(sl_folds),
                    "note": "逐折最优: " + ", ".join(f"fold{f}={n}(α={a})" for f, (n, a) in enumerate(winners)),
                })
                summary_rows.append({
                    "dataset": ds, "comparison": "每折最优学习器分布", "kind": "SL_winner",
                    "modality": "", "clinical": clinical,
                    "in_sample": "否（每折内层搜索防泄露）" if clinical == "搜索" else "否",
                    "arm_a": "离散 super learner", "arm_b": "",
                    "status": "complete", "reason": "",
                    "c_a_mean": None, "c_a_std": None, "c_b_mean": None, "c_b_std": None,
                    "delta_c": None, "ci_low": None, "ci_high": None,
                    "verdict": "每折最优学习器清单", "d_folds": None,
                    "note": "分布: " + ", ".join(f"{k}={v}" for k, v in sorted(wc.items())) +
                            "；逐折: " + ", ".join(f"fold{f}={n}(α={a})" for f, (n, a) in enumerate(winners)),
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
                            "in_sample": "否（每折内层搜索防泄露）" if clinical == "搜索" else "否",
                            "arm_a": f"stack({name},α={alpha})", "arm_b": "",
                            "status": "不验收", "reason": str(fold_err),
                            "c_a_mean": None, "c_a_std": None, "c_b_mean": None, "c_b_std": None,
                            "delta_c": None, "ci_low": None, "ci_high": None,
                            "verdict": None, "d_folds": None, "note": "",
                        })
                summary_rows.append({
                    "dataset": ds, "comparison": "C_SL", "kind": "C_SL",
                    "modality": "", "clinical": clinical,
                    "in_sample": "否（每折内层搜索防泄露）" if clinical == "搜索" else "否",
                    "arm_a": "离散 super learner", "arm_b": "",
                    "status": "不验收", "reason": str(fold_err),
                    "c_a_mean": None, "c_a_std": None, "c_b_mean": None, "c_b_std": None,
                    "delta_c": None, "ci_low": None, "ci_high": None,
                    "verdict": None, "d_folds": None, "note": "",
                })
                summary_rows.append({
                    "dataset": ds, "comparison": "每折最优学习器分布", "kind": "SL_winner",
                    "modality": "", "clinical": clinical,
                    "in_sample": "否（每折内层搜索防泄露）" if clinical == "搜索" else "否",
                    "arm_a": "离散 super learner", "arm_b": "",
                    "status": "不验收", "reason": str(fold_err),
                    "c_a_mean": None, "c_a_std": None, "c_b_mean": None, "c_b_std": None,
                    "delta_c": None, "ci_low": None, "ci_high": None,
                    "verdict": None, "d_folds": None, "note": "",
                })
                log(f"[info] {tag}: 不验收（{fold_err}）")
                continue

            # ---------- 6 个关键增量（逐折配对差 + bootstrap）
            for inc_name, combo, base in INCREMENTS:
                status = "complete"
                reason = ""
                fold_list = []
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
                    fd_aug = dict(fd)
                    fd_aug["risks"] = dict(fd["risks"])
                    fd_aug["risks"]["A"] = fd["risks"][key_a]
                    fd_aug["risks"]["B"] = fd["risks"][base]
                    fold_list.append(fd_aug)
                if status == "complete":
                    lo, hi, berr = (None, None, None) if args_cli.no_bootstrap else \
                        bootstrap_delta(fold_list, "A", "B")
                    if berr:
                        status, reason = "不验收", berr
                if status == "complete":
                    d_mean = float(np.mean(d_folds))
                    alpha_str = ",".join(f"fold{f}={sel_alpha_of(info_detail[tag], f, combo)}"
                                         for f in range(5))
                    summary_rows.append({
                        "dataset": ds, "comparison": f"{inc_name}({clinical})", "kind": "ΔC_info",
                        "modality": combo, "clinical": clinical,
                        "in_sample": "否（每折内层搜索防泄露）" if clinical == "搜索" else "否",
                        "arm_a": f"stack({combo})", "arm_b": base,
                        "status": "complete", "reason": "",
                        "c_a_mean": float(np.mean(stack_c_folds)),
                        "c_a_std": float(np.std(stack_c_folds, ddof=1)),
                        "c_b_mean": float(np.mean(base_c_folds)),
                        "c_b_std": float(np.std(base_c_folds, ddof=1)),
                        "delta_c": d_mean, "ci_low": lo, "ci_high": hi,
                        "verdict": verdict_delta(lo, hi) if lo is not None else "描述性",
                        "d_folds": str(d_folds),
                        "note": f"{combo} α 逐折={alpha_str}（per-learner 内层选 α）；"
                                f"四臂验证交集口径 n={[fold_data[f]['n'] for f in range(5)]}",
                    })
                else:
                    summary_rows.append({
                        "dataset": ds, "comparison": f"{inc_name}({clinical})", "kind": "ΔC_info",
                        "modality": combo, "clinical": clinical,
                        "in_sample": "否（每折内层搜索防泄露）" if clinical == "搜索" else "否",
                        "arm_a": f"stack({combo})", "arm_b": base,
                        "status": status, "reason": reason,
                        "c_a_mean": None, "c_a_std": None, "c_b_mean": None, "c_b_std": None,
                        "delta_c": None, "ci_low": None, "ci_high": None,
                        "verdict": None, "d_folds": None, "note": "",
                    })
                info_detail[tag]["increments"][inc_name] = {
                    "status": status, "reason": reason,
                    "alpha_by_fold": {str(f): sel_alpha_of(info_detail[tag], f, combo) for f in range(5)},
                }
            log(f"[info] {tag}: C_SL={np.mean([sl_c[(study, clinical)][f]['c_sl'] for f in range(5)]):.4f} "
                f"winners={[sl_c[(study, clinical)][f]['winner'] for f in range(5)]}")

    # ---- 阶段 4：实现层（效率损失 = C(架构) − C_SL）
    impl_rows = []
    for ds, study, kind in studies:
        slide_label = labels[study]["slide"]
        for arch, cov_studies, clinical in ARCH_COVERAGE:
            if study not in cov_studies:
                continue
            if (study, clinical) not in sl_c or not sl_c[(study, clinical)]:
                impl_rows.append({
                    "dataset": ds, "comparison": f"效率损失({arch})", "kind": "impl_loss",
                    "modality": arch, "clinical": clinical,
                    "in_sample": "是(in-sample 全局子集)" if "搜索" in arch else "否",
                    "arm_a": arch, "arm_b": "C_SL",
                    "status": "不验收", "reason": "信息层 C_SL 不齐",
                    "c_a_mean": None, "c_a_std": None, "c_b_mean": None, "c_b_std": None,
                    "delta_c": None, "ci_low": None, "ci_high": None,
                    "verdict": None, "d_folds": None, "note": "",
                })
                continue
            info = arch_arm_info(study, ds, arch)
            run_dir = info["run_dir"]
            status = "complete"
            reason = ""
            d_folds = []
            c_arch_folds = []
            c_sl_folds = []
            for f in range(5):
                slf = sl_c[(study, clinical)].get(f)
                if slf is None or slf["c_sl"] is None:
                    status, reason = "不验收", f"fold{f}: C_SL 缺失"
                    break
                r = arch_pkl[study][(arch, f)]
                aligned = slf["ids"]
                inter = sorted(set(aligned) & set(r))
                if len(inter) < 2:
                    status, reason = "不验收", f"fold{f}: 架构臂与对齐验证集交集 {len(inter)} < 2"
                    break
                ok_pair = True
                max_td = 0.0
                for p in inter:
                    td = abs(r[p][0] - slide_label[p][0])
                    max_td = max(max_td, td)
                    if td > TIME_TOL:
                        ok_pair = False
                        reason = f"fold{f}: 患者 {p} 架构 pkl 时间与 label 不一致"
                        break
                    if (r[p][2] == 0.0) != slide_label[p][1]:
                        ok_pair = False
                        reason = f"fold{f}: 患者 {p} 架构 pkl 删失与 label 不一致"
                        break
                if not ok_pair:
                    status = "不验收"
                    break
                times = np.asarray([slide_label[p][0] for p in inter], dtype=float)
                events = np.asarray([slide_label[p][1] for p in inter], dtype=bool)
                arch_risk = np.asarray([r[p][1] for p in inter], dtype=float)
                # C_SL 风险限制到同一交集
                pos = {p: i for i, p in enumerate(slf["ids"])}
                idx = np.asarray([pos[p] for p in inter], dtype=int)
                sl_risk = slf["risk_sl"][idx]
                c_arch = cidx(events, times, arch_risk)
                c_sl = cidx(events, times, sl_risk)
                if c_arch is None or c_sl is None:
                    status, reason = "不验收", f"fold{f}: 交集内无可比较生存对"
                    break
                c_arch_folds.append(c_arch)
                c_sl_folds.append(c_sl)
                d_folds.append(c_arch - c_sl)
            if status == "complete":
                loss_mean = float(np.mean(d_folds))
                loss_std = float(np.std(d_folds, ddof=1))
                removed_n = [len(set(sl_c[(study, clinical)][f]["ids"]) -
                                 set(arch_pkl[study][(arch, f)])) for f in range(5)]
                impl_rows.append({
                    "dataset": ds, "comparison": f"效率损失({arch})", "kind": "impl_loss",
                    "modality": arch, "clinical": clinical,
                    "in_sample": "是(in-sample 全局子集)" if "搜索" in arch else "否",
                    "arm_a": arch, "arm_b": "C_SL",
                    "status": "complete", "reason": "",
                    "c_a_mean": float(np.mean(c_arch_folds)), "c_a_std": float(np.std(c_arch_folds, ddof=1)),
                    "c_b_mean": float(np.mean(c_sl_folds)), "c_b_std": float(np.std(c_sl_folds, ddof=1)),
                    "delta_c": loss_mean, "ci_low": None, "ci_high": None,
                    "verdict": "描述性（不 bootstrap）",
                    "d_folds": str(d_folds),
                    "note": (f"损失=C({arch})−C_SL 逐折配对差均值±std（同一交集患者）；"
                             f"loss_std={loss_std:.4f}；交集外剔除数逐折={removed_n}"),
                })
                for f in range(5):
                    fold_rows.append({
                        "dataset": ds, "clinical": clinical, "kind": "impl",
                        "candidate": arch, "learner": arch, "alpha": None,
                        "fold": f, "n": len(set(sl_c[(study, clinical)][f]["ids"]) &
                                              set(arch_pkl[study][(arch, f)])),
                        "n_events": None, "n_train": None, "n_train_events": None,
                        "beta": "", "converged": 0, "err": "",
                        "inner_c_mean": None, "outer_c": None,
                        "is_winner": 0, "sel_alpha_for_learner": 0,
                        "status": "complete",
                        "c_arch": c_arch_folds[f], "c_sl": c_sl_folds[f],
                        "loss": d_folds[f],
                        "removed_from_aligned": ";".join(sorted(
                            set(sl_c[(study, clinical)][f]["ids"]) - set(arch_pkl[study][(arch, f)]))),
                        "removed_from_arch": ";".join(sorted(
                            set(arch_pkl[study][(arch, f)]) - set(sl_c[(study, clinical)][f]["ids"]))),
                    })
            else:
                impl_rows.append({
                    "dataset": ds, "comparison": f"效率损失({arch})", "kind": "impl_loss",
                    "modality": arch, "clinical": clinical,
                    "in_sample": "是(in-sample 全局子集)" if "搜索" in arch else "否",
                    "arm_a": arch, "arm_b": "C_SL",
                    "status": "不验收", "reason": reason,
                    "c_a_mean": None, "c_a_std": None, "c_b_mean": None, "c_b_std": None,
                    "delta_c": None, "ci_low": None, "ci_high": None,
                    "verdict": None, "d_folds": None, "note": "",
                })
            log(f"[impl] {ds} {arch}({clinical}): "
                f"{('loss=' + f'{np.mean(d_folds):+.4f}' if status == 'complete' else '不验收(' + reason + ')')}")

    summary_rows.extend(impl_rows)

    # ---- 阶段 5：交付
    summary_df = pd.DataFrame(summary_rows)
    folds_df = pd.DataFrame(fold_rows)
    summary_df.to_csv(OUT / "summary.csv", index=False)
    folds_df.to_csv(OUT / "folds.csv", index=False)

    # 内层搜索指纹
    inner_summary_path = P1 / "inner_search" / "summary.json"
    inner_summary = json.loads(inner_summary_path.read_text(encoding="utf-8"))
    inner_fp = {}
    for e in inner_summary.get("searches", []):
        inner_fp[f"{e['dataset']}:fold{e['outer_fold']}"] = {
            "subset": e.get("subset"), "recommended_k": e.get("recommended_k"),
            "stop_reason": e.get("stop_reason"), "cv_c_mean": e.get("cv_c_mean"),
            "status": e.get("status"),
        }

    # β 收敛汇总
    beta_conv_summary = {}
    for k, fits in beta_report.items():
        n_ok = sum(1 for v in fits.values() if v["converged"])
        fails = [n for n, v in fits.items() if not v["converged"]]
        beta_conv_summary[k] = {"n_fits": len(fits), "n_converged": n_ok,
                                "failed": fails if fails else None}

    cache_reuse = {}
    for ds, study, kind in studies:
        for arm in M_ARMS + C_ARMS:
            d = regen[(study, arm)]
            cache_reuse[f"{study}__{arm}"] = {
                "source": d.get("_cache_source"),
                "note": d.get("_cache_note"),
                "arm_ok": d.get("arm_ok"), "arm_reason": d.get("arm_reason"),
                "label_kind": d.get("label_kind"),
                "checkpoint_sha256": d.get("checkpoint_sha256", {}),
                "val_pkl_sha256": d.get("val_pkl_sha256", {}),
                "sha256_reverified_against_disk": True,
                "run_dir_by_fold": d.get("run_dir_by_fold", {}),
                "folds": {f: {k2: v2 for k2, v2 in fd.items() if k2 != "train_records"}
                          for f, fd in d.get("folds", {}).items()},
            }

    arch_hashes = {}
    for ds, study, kind in studies:
        for arch, cov_studies, _clin in ARCH_COVERAGE:
            if study not in cov_studies:
                continue
            info = arch_arm_info(study, ds, arch)
            run_dir = info["run_dir"]
            arch_hashes[f"{study}__{arch}"] = {
                "run_dir": str(run_dir),
                "checkpoint_sha256": {str(f): sha256_file(run_dir / f"s_{f}_checkpoint.pt")
                                      for f in range(5)},
                "val_pkl_sha256": {str(f): sha256_file(run_dir / f"split_{f}_results_val.pkl")
                                   for f in range(5)},
            }

    run_config = {
        "experiment": "field_signal_15_info_impl (Exp03-MM-ext07 信息层与实现层拆解)",
        "spec": "experiments/Exp03_编码模型与模态背景对照/Exp03-MM-ext07_信息层与实现层拆解.md",
        "generated": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "scope": ("5 癌种（BRCA/KIRC/LIHC/LUAD/LUSC）× 2 临床集（论文/搜索）：信息层 "
                  "（学习器库 + 离散 super learner + 6 关键增量 × 10 组 = 60 行 bootstrap 比较）"
                  " + 实现层（16 行效率损失，描述性）；零新训练、纯 CPU"),
        "params": {
            "n_bootstrap": N_BOOTSTRAP, "bootstrap_seed": BOOTSTRAP_SEED,
            "quantiles": QUANTILES, "quantile_method": "linear",
            "tied_tol": TIED_TOL, "epsilon_delta_c": EPSILON,
            "regen_tol": REGEN_TOL, "time_tol": TIME_TOL,
            "max_abs_csv_diff": MAX_ABS_CSV_DIFF, "max_abs_beta": MAX_ABS_BETA,
            "cox": "sksurv.linear_model.CoxPHSurvivalAnalysis(alpha∈{0,0.01}, ties='efron')",
            "learner_library": {
                "singles": SINGLES, "combos": COMBOS, "alphas": ALPHAS,
                "covariates": LEARNER_COVS,
                "pgc_note": ("规格增量表明确要求 C_stack(PG+C)，而学习器库组合列表（P+C/G+C/P+G/P+G+C）"
                             "未含 PG+C；按增量定义补入 PG+C（2 协变量 Cox(r_PG, r_C)），"
                             "库实际为 4 单 + 5 组合 = 9 学习器、14 个 (学习器, alpha) 候选。"),
            },
            "inner_cv": {
                "k": INNER_K, "seed": INNER_SEED,
                "split": "固定种子置换（np.random.default_rng(1234)）+ 4 连续块（np.array_split）",
                "selection": ("按内层平均 C 在全部 14 个 (学习器, alpha) 候选中取最大；"
                              "并列取候选顺序靠前者（更简单：单协变量先于组合、α=0 先于 0.01）；"
                              "内层任一步拟合失败/无 C 的候选不参与选择"),
                "per_learner_alpha": ("增量行 C_stack(组合) 使用该组合学习器 per-learner 内层选 α"
                                      "（α∈{0,0.01} 取内层平均 C 较大者，并列取 0.0）"),
                "refit": "选中候选在完整训练折上重拟合，验证折评估（C_SL 与各学习器外层 C）",
            },
            "increments": [f"{n}: C_stack({c}) − C({b})" for n, c, b in INCREMENTS],
            "bootstrap_note": ("患者级配对 bootstrap：每比较单独 np.random.default_rng(0)；"
                               "逐折事件/删失分抽；同一患者 time/event/各风险一起抽；"
                               "d = 逐折配对差，2000 次取 5 折平均差的 2.5%/97.5% 分位"),
            "device": "纯 CPU（CUDA_VISIBLE_DEVICES=\"\"、OMP/MKL 2 线程、torch.set_num_threads(2)）",
            "torch": torch.__version__, "sksurv": __import__("sksurv").__version__,
        },
        "patient_alignment": {
            "rule": ("每折信息层患者集 = P/G/PG/C 四臂验证 pkl 的交集（对称剔除并记录）；"
                     "训练折 = 四臂训练重生成风险的交集（臂间时间/删失一致，容差 1e-4）；"
                     "实现层损失在 对齐验证集 ∩ 架构臂 pkl 的同一批患者上计算两侧 C。"),
            "luad_lusc_note": ("LUAD/LUSC 的 C_论文(paper_lm0)/C_搜索 用全患者 label，"
                               "pkl 含无 G 特征病例与 WSI filter 未保留病例；交集剔除后两侧对称，"
                               "逐折名单见 folds.csv（removed_from_C 列）。"),
        },
        "in_sample_annotation": {
            "C_搜索": "每外层折 f 用其 4 个训练折跑内层搜索（防泄露），每折专属 Csearch 模型——非 in-sample。",
            "PGC_搜索(runs_control)": ("发表架构搜索侧使用全局 greedy recommended_subset（in-sample 选择）。"
                                       "偏差方向：高估 C(PGC_搜索)、低估搜索侧架构损失。"),
        },
        "inputs": {
            "labels_sha256": {f"{study}__{k}": sha256_file(label_file_of(study, k))
                              for _d, study, _k in studies for k in ("slide", "patient")},
            "splits_sha256": {study: {f: sha256_file(SPLIT_DIR / study / f"splits_{f}.csv")
                                      for f in range(5)} for _d, study, _k in studies},
            "bank_fp_on_disk": {ds: bank_fp_on_disk(ds) for ds, study, kind in studies},
            "inner_search_summary": str(inner_summary_path.relative_to(ROOT)),
            "inner_search_summary_sha256": sha256_file(inner_summary_path),
            "inner_search_fingerprint": inner_fp,
            "ext06_final_folds_csv": str((EXT06F / "folds.csv").relative_to(ROOT)),
            "ext06_final_folds_sha256": sha256_file(EXT06F / "folds.csv"),
            "ext06_final_summary_sha256": sha256_file(EXT06F / "summary.csv"),
            "arch_hashes": arch_hashes,
        },
        "cache_reuse": cache_reuse,
        "verification": {
            "regen_val_acceptance": ("训练折风险复用缓存：逐折核对 checkpoint 与 val pkl 的 SHA256 "
                                     "与磁盘一致（全部 25 臂通过）；装载验收锚点 = 缓存记录的 "
                                     "重生成验证折风险 vs 各臂 pkl 逐患者 max_abs_diff（<=1e-5 口径），"
                                     "逐臂逐折见 cache_reuse.folds"),
            "val_c_vs_ext06": {
                "rule": "重算各单模态验证 C（M 臂与 C 臂交集口径）与 ext06 final folds.csv 的 c_m/c_base 误差 <=1e-8",
                "n_checked": len(verify_report["pairwise"]),
                "max_abs_diff_c_m": max_diff_m, "max_abs_diff_c_base": max_diff_b,
                "ext06_missing_rows": n_missing_ext06,
                "all_ok": bool(n_missing_ext06 == 0 and max_diff_m <= MAX_ABS_CSV_DIFF
                               and max_diff_b <= MAX_ABS_CSV_DIFF),
            },
            "pairwise_m_c": verify_report["pairwise"],
            "ctx_vs_ext06": verify_report["ctx_vs_ext06"],
            "arch_vs_ext06": verify_report["arch_vs_ext06"],
            "arch_csv": verify_report["arch_csv"],
            "beta_convergence": beta_conv_summary,
        },
        "info_layer": info_detail,
        "command": (
            "cd /data/fangyuxuan/projects/medical_dl/trident_project/CONCH-main/projects && "
            "CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 "
            "/data/fangyuxuan/miniconda3/envs/SurvPGC/bin/python scripts/field_signal_15_info_impl.py"
        ),
        "note": ("训练折风险 = 各臂选定 checkpoint 推理重生成（同款数据装载、seed=0、return_attn=False、"
                 "_calculate_risk 同款公式）；装载验收 = 重生成验证折风险 vs 各臂 pkl 逐患者 <=1e-5"
                 "（复用缓存时以缓存记录的锚点为准，SHA256 逐折复验通过才复用）。"
                 "验证折比较用各臂 pkl 记录风险（验收锚点保证与重生成一致）。"
                 "C_搜索 每外层折 f 用 Csearch_f{f} 的 s_0_checkpoint.pt 在官方 splits_{f}.csv "
                 "（字节级 = 训练时隔离目录 splits_0.csv）上重生成。"
                 "效率损失为描述性（离散 SL 的模型选择方差不覆盖，不做正式区间）。"),
    }
    (OUT / "run_config.json").write_text(
        json.dumps(run_config, ensure_ascii=False, indent=2, default=list) + "\n", encoding="utf-8")

    log("\n===== summary.csv（信息层增量行 + 实现层损失行）=====")
    for r in summary_rows:
        if r["kind"] in ("ΔC_info", "impl_loss", "C_SL", "SL_winner"):
            log(str(r))
    log("\n===== 交付完成 =====")
    for p in [OUT / "summary.csv", OUT / "folds.csv", OUT / "run_config.json"]:
        log(f"{p}  ({p.stat().st_size} bytes)")
    return 0


def sel_alpha_of(info_tag: dict, f: int, combo: str):
    return info_tag["folds"][str(f)]["sel_alpha_by_learner"].get(combo)


if __name__ == "__main__":
    sys.exit(main())
