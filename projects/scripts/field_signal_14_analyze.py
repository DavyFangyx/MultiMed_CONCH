#!/usr/bin/env python3
"""字段实验 14 最终分析（Exp03-MM-ext06）：多模态在临床基线之上的增量——5 癌种 × 6 行正式比较。

规格：experiments/Exp03_编码模型与模态背景对照/Exp03-MM-ext06_多模态在临床基线之上的增量.md（最终分析）。
要点：
  - 输入（全部现成，先核对后使用）：
      C_搜索: phase1/runs_csearch/{study}__fs14__Csearch_f{f}/mlp_clinic_flatten/（25 臂，
              每外层折 f 内层搜索选子集 + 单折训练，防泄露；k=1 单折产物：s_0_checkpoint.pt +
              split_0_results_val.pkl + val_result_fold0.csv + field_resolution.json）。
      C_论文: results/paper_lm0/runs/{study}__work_lm0_SURVPGC_{DS}__landmark_0/mlp_clinic_flatten/。
      P/G/PG: KIRC/LIHC 用 ext01/ext02（fs07__P/G、fs08__PG）；BRCA/LUAD/LUSC 用
              phase1/runs_modality/{study}__fs14__{P,G,PG}/。
      发表架构对照（描述性，不 bootstrap）：论文侧 = M_time survpgc_f（brca/kirc/lihc）+
              phase1/runs_control/{study}__fs14__PGC_paper（luad/lusc）；
              搜索侧 = phase1/runs_control/{study}__fs14__PGC_search（5 癌种，全局子集 in-sample）。
  - 分析口径与阶段 0（field_signal_14_phase0.py）/ext03 修订口径一致：
      晚期融合：训练折风险由选定 checkpoint 前向重生成（同款数据装载、seed=0、
      _calculate_risk 同款公式）；装载验收锚点 = 同一管线重生成验证折风险与各臂 pkl
      逐患者误差 <=1e-5（不齐则该臂不验收不使用）；每折训练折上
      CoxPHSurvivalAnalysis(alpha=0, efron) 拟合 β=(β_M,β_C)，验证折 r_LF=β_M·r_M+β_C·r_C，
      c-index tied_tol=1e-8。
  - 正式比较 30 行：5 癌种 × 6 行 = ΔC_mm(论文,M) 与 ΔC_mm(搜索,M)，M∈{P,G,PG}；
      ΔC = 5 折逐折配对差 d=C(LF)−C(C) 均值；2000 次患者级配对 bootstrap
      （每比较单独重置 np.random.default_rng(0)、逐折事件/删失分抽、同一患者
      time/event/r_M/r_C/r_LF 一起抽）、np.quantile(method="linear") 2.5%/97.5%；
      ε=0.005 三档语言；任一折 CoxPH 失败/病态或重采样无可比较对 → 该比较不验收并报告。
  - 患者对齐（关键）：每折比较患者集 = M 臂与 C 臂验证 pkl 的交集
      （LUAD/LUSC 的 C_论文 paper_lm0 臂含无 G 特征/WSI 未保留病例，交集剔除后在两臂对称剔除
      ——C(C_基线) 与 C(LF) 都在同一交集上算，ΔC 自洽）；逐折报告交集人数/事件数与剔除名单；
      两臂时间/删失逐一一致（容差 1e-4）。
  - 上下文行（描述，不 bootstrap）：每癌种 C(P)/C(G)/C(PG)/C(C_论文)/C(C_搜索)。
  - 发表架构对照表（描述）：每癌种 C(PGC_论文) vs C(PGC_搜索) + 与晚期融合 ΔC_mm 同向性初判。
  - 阶段 0 并列：读 phase0/summary.csv 的 KIRC/LIHC 12 行（标注 in-sample），不重算。
  - 纯 CPU：CUDA_VISIBLE_DEVICES=""、OMP/MKL 2 线程、torch.set_num_threads(2)。

运行（cwd=CONCH-main/projects）：
  CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
  /data/fangyuxuan/miniconda3/envs/SurvPGC/bin/python scripts/field_signal_14_analyze.py

交付：results/field_signal/Exp03_context_dependence/multimodal/ext06_base_increment/final/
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
RPL = ROOT / "results" / "paper_lm0" / "runs"
MTIME = ROOT / "results" / "Test_5_invariance" / "M_time" / "runs"
EXT06 = ROOT / "results" / "field_signal" / "Exp03_context_dependence/multimodal/ext06_base_increment"
P0 = EXT06 / "phase0"
P1 = EXT06 / "phase1"
OUT = EXT06 / "final"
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

N_BOOTSTRAP = 2000
BOOTSTRAP_SEED = 0
QUANTILES = [0.025, 0.975]
TIED_TOL = 1e-8
EPSILON = 0.005
REGEN_TOL = 1e-5
TIME_TOL = 1e-4
MAX_ABS_CSV_DIFF = 1e-8
MAX_ABS_BETA = 50.0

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


def pgc_arm_info(study: str, ds: str, arm: str) -> dict:
    """发表架构对照 survpgc_f 臂（5 折标准产物）。label 全部 slide（luad/lusc 为 covered）。"""
    if arm == "PGC_论文":
        if study in ("tcga_brca", "tcga_kirc", "tcga_lihc"):
            run_dir = MTIME / f"{study}__work_lm0_SURVPGC_{ds}__landmark_0" / "survpgc_f"
        else:
            run_dir = P1 / "runs_control" / f"{study}__fs14__PGC_paper" / "survpgc_f"
    elif arm == "PGC_搜索":
        run_dir = P1 / "runs_control" / f"{study}__fs14__PGC_search" / "survpgc_f"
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


# ----------------------------------------------------------------------------- 重生成 + 装载验收
def regenerate_arm_fresh(study: str, ds: str, arm: str, label: dict,
                         field_resolution: dict | None) -> dict:
    """同一管线重生成（同款数据装载、seed=0、_calculate_risk 同款公式）+ 装载验收。
    验收锚点（ext03 修订口径）：重生成验证折风险 vs 本臂 pkl 逐患者 <= 1e-5。
    验证患者期望集 = 官方 val 列 ∩ 该臂 label 全集（LUAD/LUSC 的 C 臂全患者 label
    包含无 G 特征/WSI 未保留病例——这些患者留在 C 臂 pkl 中，比较阶段再取交集对称剔除）。"""
    info0 = arm_info(study, ds, arm, 0)
    label_kind = info0["label"]
    out = {
        "study": study, "arm": arm, "modality": info0["modality"],
        "label_kind": label_kind, "label_file": str(label_file_of(study, label_kind)),
        "folds": {}, "arm_ok": True, "arm_reason": None,
        "val_pkl_sha256": {}, "checkpoint_sha256": {}, "run_dir_by_fold": {},
        "field_resolution": field_resolution,
    }
    # C_论文：field_idx 取自本臂 field_resolution（一个 run，5 折共用）；
    # C_搜索：每外层折一个 run（Csearch_f{f}），field_idx 逐折不同，数据工厂逐折重建。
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
                              f"pkl={len(pkl_recs)} expected={len(expected_val)} "
                              f"pkl_extra={sorted(set(pkl_recs) - expected_val)[:3]}... "
                              f"pkl_missing={sorted(expected_val - set(pkl_recs))[:3]}...")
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


def reuse_phase0_cache(study: str, arm: str) -> dict | None:
    """KIRC/LIHC 的 P/G/PG/C_论文 复用阶段 0 的同一管线重生成缓存；
    SHA256（checkpoint/val pkl）逐折与磁盘复验后才接受。"""
    cache_path = P0 / "_work" / "regen" / f"{study}__fs14__{arm}.pkl"
    if not cache_path.is_file():
        return None
    with open(cache_path, "rb") as f:
        cache = pickle.load(f)
    if not cache.get("arm_ok"):
        return None
    for f in range(5):
        if str(f) not in cache["folds"] or not cache["folds"][str(f)].get("ok"):
            return None
        if "train_records" not in cache["folds"][str(f)]:
            return None
    # 逐折 SHA256 复验（checkpoint 与 val pkl 均在磁盘上核对）
    for f in range(5):
        info = arm_info(study, {"tcga_kirc": "TCGA-KIRC", "tcga_lihc": "TCGA_LIHC"}[study], arm, f)
        if cache["checkpoint_sha256"].get(str(f)) != sha256_file(info["run_dir"] / info["ckpt"]):
            return None
        if cache["val_pkl_sha256"].get(str(f)) != sha256_file(info["run_dir"] / info["pkl"]):
            return None
    cache["_reuse_note"] = ("复用阶段 0(field_signal_14_phase0) _work/regen 缓存的同一管线重生成："
                             "checkpoint 与 val pkl 的 SHA256 逐折与磁盘复验一致；"
                             "验收锚点 max_abs_diff 为该缓存记录值（同一管线原始输出）。")
    return cache


# ----------------------------------------------------------------------------- β 拟合 / bootstrap
def fit_beta(train_m: dict, train_c: dict):
    """训练折交集患者上拟合 CoxPH(alpha=0, efron)。返回 (beta_m, beta_c, n, n_ev, err)。"""
    common = sorted(set(train_m) & set(train_c))
    if len(common) < 2:
        return None, None, len(common), 0, f"训练折交集患者数 {len(common)} < 2"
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

    # ---- 阶段 1：重生成（KIRC/LIHC 的 P/G/PG/C_论文 复用阶段 0 缓存；其余新重生成）
    regen = {}
    reuse_flag = {}
    for ds, study, kind in studies:
        for arm in M_ARMS + C_ARMS:
            cache_path = REGEN_CACHE / f"{study}__fs14__{arm}.pkl"
            if cache_path.is_file():
                with open(cache_path, "rb") as f:
                    regen[(study, arm)] = pickle.load(f)
                log(f"[regen] 跳过已缓存 {study} {arm} arm_ok={regen[(study, arm)].get('arm_ok')}")
                continue
            if arm in ("P", "G", "PG", "C_论文") and study in ("tcga_kirc", "tcga_lihc"):
                cached = reuse_phase0_cache(study, arm)
                if cached is not None:
                    regen[(study, arm)] = cached
                    reuse_flag[(study, arm)] = True
                    log(f"[regen] {study} {arm}: 复用阶段 0 缓存（SHA256 逐折复验一致） "
                        f"arm_ok={cached['arm_ok']}")
                    with open(cache_path, "wb") as f:
                        pickle.dump(cached, f)
                    continue
                log(f"[regen] {study} {arm}: 阶段 0 缓存不可用，改为新重生成")
            field_resolution = None
            if arm == "C_论文":
                field_resolution = load_field_resolution(arm_info(study, ds, arm, 0)["run_dir"])
            label_kind = arm_info(study, ds, arm, 0)["label"]
            out = regenerate_arm_fresh(study, ds, arm, labels[study][label_kind],
                                       field_resolution)
            regen[(study, arm)] = out
            with open(cache_path, "wb") as f:
                pickle.dump(out, f)
            log(f"[regen] 完成 {study} {arm} arm_ok={out['arm_ok']}")

    # ---- 阶段 2：逐折重算 C 与 csv 对照（07 口径）+ 两臂配对核验
    verify_report = {"val_c_csv": {}, "pairwise": {}}
    pkl_risks = {}
    for ds, study, kind in studies:
        pkl_risks[study] = {}
        for arm in M_ARMS + C_ARMS:
            recs = regen.get((study, arm))
            arm_ok = bool(recs and recs.get("arm_ok"))
            pkl_risks[study][arm] = {}
            for f in range(5):
                info = arm_info(study, ds, arm, f)
                r = load_pkl_records(info["run_dir"] / info["pkl"])
                pkl_risks[study][arm][f] = r
                ids = sorted(set(r) & set(labels[study][info["label"]]))
                missing = sorted(set(r) - set(labels[study][info["label"]]))
                c = cidx(np.asarray([labels[study][info["label"]][p][1] for p in ids], dtype=bool),
                         np.asarray([labels[study][info["label"]][p][0] for p in ids], dtype=float),
                         np.asarray([r[p][1] for p in ids], dtype=float))
                csv_c = float(pd.read_csv(info["run_dir"] / info["csv"], index_col=0)["val_cindex"].iloc[0])
                diff = abs(c - csv_c) if c is not None else None
                key = f"{study}__{arm}__fold{f}"
                verify_report["val_c_csv"][key] = {
                    "c": c, "csv_c": csv_c, "abs_diff": diff,
                    "pkl_ids_not_in_label": missing,
                    "ok": diff is not None and diff <= MAX_ABS_CSV_DIFF and arm_ok,
                    "arm_regenerated_ok": arm_ok,
                }
        # 配对核验：M 与 C 两臂同折验证患者/时间/事件一致（交集内逐一核对）
        for f in range(5):
            for arm in M_ARMS:
                for c_arm in C_ARMS:
                    s_m = set(pkl_risks[study][arm][f])
                    s_c = set(pkl_risks[study][c_arm][f])
                    inter = s_m & s_c
                    time_diffs = [abs(pkl_risks[study][arm][f][p][0] - pkl_risks[study][c_arm][f][p][0])
                                  for p in inter]
                    cens_match = all((pkl_risks[study][arm][f][p][2] == 0.0)
                                     == (pkl_risks[study][c_arm][f][p][2] == 0.0) for p in inter)
                    verify_report["pairwise"][f"{study}__{arm}__{c_arm}__fold{f}"] = {
                        "n_m": len(s_m), "n_c": len(s_c), "n_inter": len(inter),
                        "removed_from_m": sorted(s_m - s_c), "removed_from_c": sorted(s_c - s_m),
                        "ok": bool(max(time_diffs) <= TIME_TOL) and cens_match if inter else None,
                        "max_time_diff": float(max(time_diffs)) if inter else None,
                        "cens_match": cens_match,
                    }

    # ---- 阶段 3：30 行正式比较 + 上下文行
    summary_rows = []
    fold_rows = []
    beta_report = {}
    hashes_in = {}

    # 上下文行：C(P)/C(G)/C(PG)/C(C_论文)/C(C_搜索)（描述，不 bootstrap）
    for ds, study, kind in studies:
        for arm in M_ARMS + C_ARMS:
            recs = regen.get((study, arm))
            arm_ok = bool(recs and recs.get("arm_ok"))
            label_kind = arm_info(study, ds, arm, 0)["label"]
            c_folds = []
            note_parts = []
            for f in range(5):
                r = pkl_risks[study][arm][f]
                ids = sorted(set(r) & set(labels[study][label_kind]))
                c = cidx(np.asarray([labels[study][label_kind][p][1] for p in ids], dtype=bool),
                         np.asarray([labels[study][label_kind][p][0] for p in ids], dtype=float),
                         np.asarray([r[p][1] for p in ids], dtype=float))
                c_folds.append(c)
            c_mean = float(np.mean(c_folds)) if all(x is not None for x in c_folds) else None
            c_std = float(np.std(c_folds, ddof=1)) if (c_mean is not None and len(c_folds) > 1) else None
            # 与 C/M 臂交集口径的 C（LUAD/LUSC 的 C 臂全患者集与 M 臂 covered 集不同）
            if arm in M_ARMS:
                partner = "C_论文"
            else:
                partner = "P"
            c_int_folds = []
            for f in range(5):
                s_a = set(pkl_risks[study][arm][f])
                s_b = set(pkl_risks[study][partner][f])
                inter = sorted(s_a & s_b)
                if not inter:
                    c_int_folds.append(None)
                    continue
                c_int_folds.append(cidx(
                    np.asarray([labels[study][label_kind][p][1] for p in inter], dtype=bool),
                    np.asarray([labels[study][label_kind][p][0] for p in inter], dtype=float),
                    np.asarray([pkl_risks[study][arm][f][p][1] for p in inter], dtype=float)))
            if all(x is not None for x in c_int_folds):
                c_int_mean = float(np.mean(c_int_folds))
                c_int_std = float(np.std(c_int_folds, ddof=1))
                if abs(c_int_mean - c_mean) > 1e-9:
                    note_parts.append(f"与 {partner} 臂交集口径 C={c_int_mean:.4f}±{c_int_std:.4f}")
                else:
                    note_parts.append(f"与 {partner} 臂交集口径相同")
            if arm == "C_搜索":
                note_parts.append("每折用该外层折内层搜索子集训练的专属 Csearch 模型（防泄露）")
            note = "；".join(note_parts)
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
                "note": note,
            })

    for ds, study, kind in studies:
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
                    m_label = labels[study]["slide"]  # M 臂 label 恒为 slide（luad/lusc=covered）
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
                        m_pkl = pkl_risks[study][m][f]
                        c_pkl = pkl_risks[study][c_arm][f]
                        inter = sorted(set(m_pkl) & set(c_pkl))
                        removed_from_m = sorted(set(m_pkl) - set(c_pkl))
                        removed_from_c = sorted(set(c_pkl) - set(m_pkl))
                        if len(inter) < 2:
                            status = "不验收"
                            reason = f"fold {f}: 交集患者数 {len(inter)} < 2"
                            break
                        # 交集内两臂时间/删失逐一一致（容差 1e-4）
                        ok_pair = True
                        max_td = 0.0
                        for p in inter:
                            td = abs(m_pkl[p][0] - c_pkl[p][0])
                            max_td = max(max_td, td)
                            if td > TIME_TOL:
                                ok_pair = False
                                reason = f"fold {f}: 患者 {p} 两臂时间不一致 ({td:.3e})"
                                break
                            if (m_pkl[p][2] == 0.0) != (c_pkl[p][2] == 0.0):
                                ok_pair = False
                                reason = f"fold {f}: 患者 {p} 两臂删失状态不一致"
                                break
                        if not ok_pair:
                            status = "不验收"
                            break
                        times = np.asarray([m_label[p][0] for p in inter], dtype=float)
                        events = np.asarray([m_label[p][1] for p in inter], dtype=bool)
                        order = np.lexsort((np.asarray(inter), 1 - events.astype(int)))
                        ev_pos = np.flatnonzero(events[order])
                        cen_pos = np.flatnonzero(~events[order])
                        rm = np.asarray([m_pkl[p][1] for p in inter], dtype=float)[order]
                        rc = np.asarray([c_pkl[p][1] for p in inter], dtype=float)[order]
                        rlf = bm * rm + bc * rc
                        fd = {"fold": f, "time": times[order], "event": events[order],
                              "ev_pos": ev_pos, "cen_pos": cen_pos,
                              "n_ev": int(ev_pos.size), "n_cen": int(cen_pos.size),
                              "risk_m": rm, "risk_c": rc, "risk_lf": rlf,
                              "ids": np.asarray(inter, dtype=object)[order]}
                        c_m = cidx(fd["event"], fd["time"], fd["risk_m"])
                        c_c = cidx(fd["event"], fd["time"], fd["risk_c"])
                        c_lf = cidx(fd["event"], fd["time"], fd["risk_lf"])
                        if c_m is None or c_c is None or c_lf is None:
                            status = "不验收"
                            reason = f"fold {f} 原始折无可比较生存对"
                            break
                        fd["c_m"], fd["c_c"], fd["c_lf"] = c_m, c_c, c_lf
                        fd["d"] = c_lf - c_c
                        fd["n"] = len(inter)
                        fd["removed_from_m"] = removed_from_m
                        fd["removed_from_c"] = removed_from_c
                        fd["max_time_diff"] = max_td
                        fold_data.append(fd)
                        fold_row_data.append(fd)

                if status == "complete":
                    d_folds = [fd["d"] for fd in fold_data]
                    d_mm = float(np.mean(d_folds))
                    c_lf_mean = float(np.mean([fd["c_lf"] for fd in fold_data]))
                    c_lf_std = float(np.std([fd["c_lf"] for fd in fold_data], ddof=1))
                    c_c_mean = float(np.mean([fd["c_c"] for fd in fold_data]))
                    c_c_std = float(np.std([fd["c_c"] for fd in fold_data], ddof=1))
                    if args_cli.no_bootstrap:
                        lo = hi = None
                        err = None
                    else:
                        lo, hi, err = bootstrap_delta(fold_data, "risk_lf", "risk_c")
                    if err:
                        status, reason = "不验收", err
                if status == "complete":
                    removed_note = ""
                    rm_tot = sum(len(fd["removed_from_m"]) for fd in fold_data)
                    rc_tot = sum(len(fd["removed_from_c"]) for fd in fold_data)
                    if rm_tot or rc_tot:
                        removed_note = (f"交集口径：M 臂逐折剔除 {[len(fd['removed_from_m']) for fd in fold_data]}、"
                                        f"C 臂逐折剔除 {[len(fd['removed_from_c']) for fd in fold_data]}，"
                                        "两臂对称剔除，C(C_基线) 与 C(LF) 同一交集；名单见 folds.csv。")
                    else:
                        removed_note = "交集口径：两臂验证患者集逐折完全一致，无剔除。"
                    summary_rows.append({
                        "dataset": ds, "comparison": comp, "kind": "ΔC_mm",
                        "modality": m, "clinical": clinical,
                        "in_sample": "否（每折内层搜索防泄露）" if clinical == "搜索" else "否",
                        "arm_a": f"LF({m},{c_arm})", "arm_b": c_arm,
                        "status": status, "reason": "",
                        "c_a_mean": c_lf_mean, "c_a_std": c_lf_std,
                        "c_b_mean": c_c_mean, "c_b_std": c_c_std,
                        "delta_c": d_mm, "ci_low": lo, "ci_high": hi,
                        "verdict": verdict_delta(lo, hi) if lo is not None else "描述性",
                        "d_folds": str(d_folds),
                        "note": removed_note,
                    })
                else:
                    summary_rows.append({
                        "dataset": ds, "comparison": comp, "kind": "ΔC_mm",
                        "modality": m, "clinical": clinical,
                        "in_sample": "否（每折内层搜索防泄露）" if clinical == "搜索" else "否",
                        "arm_a": f"LF({m},{c_arm})", "arm_b": c_arm,
                        "status": status, "reason": reason,
                        "c_a_mean": None, "c_a_std": None,
                        "c_b_mean": None, "c_b_std": None,
                        "delta_c": None, "ci_low": None, "ci_high": None,
                        "verdict": None, "d_folds": None,
                        "note": "",
                    })
                for fd in fold_row_data:
                    bf = beta_folds.get(fd["fold"], {})
                    fold_rows.append({
                        "dataset": ds, "comparison": comp, "kind": "ΔC_mm",
                        "clinical": clinical, "modality": m, "fold": fd["fold"],
                        "n": int(fd["n"]), "n_events": int(fd["n_ev"]),
                        "c_base": fd["c_c"], "c_m": fd["c_m"], "c_lf": fd["c_lf"], "d": fd["d"],
                        "beta_m": bf.get("beta_m"), "beta_c": bf.get("beta_c"),
                        "n_train": bf.get("n_train"), "n_train_events": bf.get("n_train_events"),
                        "max_time_diff": fd.get("max_time_diff"),
                        "removed_from_m": ";".join(fd.get("removed_from_m", [])),
                        "removed_from_c": ";".join(fd.get("removed_from_c", [])),
                        "status": status, "reason": reason or "",
                    })
                beta_report[f"{ds}__{comp}"] = {str(k): v for k, v in beta_folds.items()}
                hashes_in[f"{ds}__{comp}"] = {
                    "m_arm": m, "clinical_arm": c_arm,
                    "m_reuse_phase0_cache": bool(reuse_flag.get((study, m))),
                    "m_checkpoint_sha256": m_regen["checkpoint_sha256"] if m_regen else None,
                    "m_val_pkl_sha256": m_regen["val_pkl_sha256"] if m_regen else None,
                    "c_checkpoint_sha256": c_regen["checkpoint_sha256"] if c_regen else None,
                    "c_val_pkl_sha256": c_regen["val_pkl_sha256"] if c_regen else None,
                    "c_run_dir_by_fold": c_regen.get("run_dir_by_fold") if c_regen else None,
                }

    # ---- 阶段 4：发表架构对照（描述性，不 bootstrap）
    arch_report = {}
    for ds, study, kind in studies:
        arch_report[ds] = {"folds": {}, "paper": None, "search": None}
        per_arm = {}
        for arm in ("PGC_论文", "PGC_搜索"):
            info = pgc_arm_info(study, ds, arm)
            run_dir = info["run_dir"]
            label = labels[study]["slide"]
            c_folds = []
            for f in range(5):
                pkl_path = run_dir / f"split_{f}_results_val.pkl"
                csv_path = run_dir / f"val_result_fold{f}.csv"
                r = load_pkl_records(pkl_path)
                ids = sorted(set(r) & set(label))
                c = cidx(np.asarray([label[p][1] for p in ids], dtype=bool),
                         np.asarray([label[p][0] for p in ids], dtype=float),
                         np.asarray([r[p][1] for p in ids], dtype=float))
                csv_c = float(pd.read_csv(csv_path, index_col=0)["val_cindex"].iloc[0])
                diff = abs(c - csv_c) if c is not None else None
                per_arm[(arm, f)] = {"c": c, "csv_c": csv_c, "abs_diff": diff,
                                     "n": len(ids), "n_events": int(sum(label[p][1] for p in ids)),
                                     "ids": ids, "pkl_n": len(r),
                                     "ok": diff is not None and diff <= MAX_ABS_CSV_DIFF}
                c_folds.append(c)
            mean = float(np.mean(c_folds)) if all(x is not None for x in c_folds) else None
            std = float(np.std(c_folds, ddof=1)) if mean is not None else None
            arch_report[ds][arm] = {"c_mean": mean, "c_std": std, "c_folds": c_folds,
                                    "run_dir": str(run_dir)}
        # 逐折配对差（两臂验证集交集上重算两侧 C，保证配对自洽）
        d_folds = []
        pkl_cache = {arm: {f: load_pkl_records(
            pgc_arm_info(study, ds, arm)["run_dir"] / f"split_{f}_results_val.pkl")
            for f in range(5)} for arm in ("PGC_论文", "PGC_搜索")}
        for f in range(5):
            a = per_arm[("PGC_论文", f)]
            b = per_arm[("PGC_搜索", f)]
            inter = sorted(set(a["ids"]) & set(b["ids"]))
            rp = pkl_cache["PGC_论文"][f]
            rs = pkl_cache["PGC_搜索"][f]
            ca = cidx(np.asarray([label[p][1] for p in inter], dtype=bool),
                      np.asarray([label[p][0] for p in inter], dtype=float),
                      np.asarray([rp[p][1] for p in inter], dtype=float))
            cb = cidx(np.asarray([label[p][1] for p in inter], dtype=bool),
                      np.asarray([label[p][0] for p in inter], dtype=float),
                      np.asarray([rs[p][1] for p in inter], dtype=float))
            d_folds.append((cb - ca) if (ca is not None and cb is not None) else None)
            arch_report[ds]["folds"][str(f)] = {
                "c_paper": a["c"], "c_search": b["c"], "n_inter": len(inter),
                "csv_diff_paper": a["abs_diff"], "csv_diff_search": b["abs_diff"],
                "d": d_folds[-1],
            }
        if all(x is not None for x in d_folds):
            d_mean = float(np.mean(d_folds))
            d_std = float(np.std(d_folds, ddof=1))
        else:
            d_mean = d_std = None
        arch_report[ds]["diff"] = {"d_folds": d_folds, "d_mean": d_mean, "d_std": d_std}
        for arm in ("PGC_论文", "PGC_搜索"):
            a = arch_report[ds][arm]
            summary_rows.append({
                "dataset": ds, "comparison": f"C({arm})", "kind": "arch_ref",
                "modality": "survpgc_f", "clinical": "",
                "in_sample": "是(in-sample 全局子集)" if arm == "PGC_搜索" else "否",
                "arm_a": arm, "arm_b": "",
                "status": "complete" if a["c_mean"] is not None else "不验收",
                "reason": "",
                "c_a_mean": a["c_mean"], "c_a_std": a["c_std"],
                "c_b_mean": None, "c_b_std": None,
                "delta_c": None, "ci_low": None, "ci_high": None,
                "verdict": "发表架构描述", "d_folds": str(a["c_folds"]),
                "note": "交互融合结构(survpgc_f)，仅描述性并列，不 bootstrap",
            })
        summary_rows.append({
            "dataset": ds, "comparison": "ΔC_arch(搜索−论文)", "kind": "arch_diff",
            "modality": "survpgc_f", "clinical": "",
            "in_sample": "是(in-sample 全局子集)",
            "arm_a": "PGC_搜索", "arm_b": "PGC_论文",
            "status": "complete" if d_mean is not None else "不验收",
            "reason": "",
            "c_a_mean": arch_report[ds]["PGC_搜索"]["c_mean"],
            "c_a_std": arch_report[ds]["PGC_搜索"]["c_std"],
            "c_b_mean": arch_report[ds]["PGC_论文"]["c_mean"],
            "c_b_std": arch_report[ds]["PGC_论文"]["c_std"],
            "delta_c": d_mean, "ci_low": None, "ci_high": None,
            "verdict": "描述性（不检验）", "d_folds": str(d_folds),
            "note": "逐折配对差均值±std（两臂验证集交集），仅描述性，与晚期融合 ΔC_mm 同向性初判见 run_config.json",
        })

    # ---- 阶段 5：阶段 0 并列（KIRC/LIHC 全局子集 12 行，in-sample，不重算）
    phase0_summary = pd.read_csv(P0 / "summary.csv")
    for r in phase0_summary.itertuples():
        if r.kind == "ΔC_mm":
            summary_rows.append({
                "dataset": r.dataset, "comparison": str(r.comparison), "kind": "phase0_ref",
                "modality": str(r.modality), "clinical": str(r.clinical),
                "in_sample": "是(in-sample 全局子集)",
                "arm_a": str(r.arm_a), "arm_b": str(r.arm_b),
                "status": "参考", "reason": f"来源:{P0.relative_to(ROOT)}/summary.csv",
                "c_a_mean": float(r.c_a_mean), "c_a_std": float(r.c_a_std),
                "c_b_mean": float(r.c_b_mean), "c_b_std": float(r.c_b_std),
                "delta_c": float(r.delta_c), "ci_low": float(r.ci_low), "ci_high": float(r.ci_high),
                "verdict": str(r.verdict), "d_folds": str(r.d_folds),
                "note": "阶段 0 快速版（KIRC/LIHC，C_搜索=全局子集 in-sample，高估 C(C_搜索)/低估 ΔC_mm），仅并列不重算",
            })

    # ---- 发表架构同向性初判
    arch_direction = {}
    for ds, study, kind in studies:
        if arch_report[ds]["diff"]["d_mean"] is None:
            arch_direction[ds] = "arch 对照不完整"
            continue
        dd = {}
        for m in M_ARMS:
            row_p = next((x for x in summary_rows
                          if x["dataset"] == ds and x["comparison"] == f"ΔC_mm(论文,{m})"), None)
            row_s = next((x for x in summary_rows
                          if x["dataset"] == ds and x["comparison"] == f"ΔC_mm(搜索,{m})"), None)
            if row_p and row_s and row_p["delta_c"] is not None and row_s["delta_c"] is not None:
                dd[m] = float(row_s["delta_c"]) - float(row_p["delta_c"])
        ad = arch_report[ds]["diff"]["d_mean"]
        if dd:
            signs = [np.sign(v) for v in dd.values()]
            same = all(np.sign(ad) == s for s in signs if s != 0) or (
                abs(ad) < 1e-9 and all(abs(v) < 1e-9 for v in dd.values()))
            arch_direction[ds] = {
                "arch_d_mean": ad, "arch_d_std": arch_report[ds]["diff"]["d_std"],
                "lf_dd": dd,
                "judgment": ("同向" if same else "部分同向/异向"),
                "text": (f"发表架构 C(PGC_搜索)−C(PGC_论文)={ad:+.4f}；"
                         f"晚期融合 ΔC_mm(搜索)−ΔC_mm(论文)={dd}；"
                         f"初判：{'同向' if same else '部分同向/异向'}（不检验）"),
            }
        else:
            arch_direction[ds] = {"arch_d_mean": ad, "lf_dd": {}, "text": "晚期融合行不齐，无法初判"}
        log(f"[arch] {ds}: {arch_direction[ds].get('text')}")

    # ---- 交付
    summary_df = pd.DataFrame(summary_rows)
    folds_df = pd.DataFrame(fold_rows)
    summary_df.to_csv(OUT / "summary.csv", index=False)
    folds_df.to_csv(OUT / "folds.csv", index=False)

    # 内层搜索指纹（子集清单 + 轨迹摘要）
    inner_summary_path = P1 / "inner_search" / "summary.json"
    inner_summary = json.loads(inner_summary_path.read_text(encoding="utf-8"))
    inner_fp = {}
    for e in inner_summary.get("searches", []):
        inner_fp[f"{e['dataset']}:fold{e['outer_fold']}"] = {
            "subset": e.get("subset"), "recommended_k": e.get("recommended_k"),
            "stop_reason": e.get("stop_reason"), "cv_c_mean": e.get("cv_c_mean"),
            "status": e.get("status"),
        }

    # 逐折交集口径汇总（进入 run_config）
    per_fold_align = {}
    for fr in fold_rows:
        key = f"{fr['dataset']}__{fr['comparison']}"
        per_fold_align.setdefault(key, []).append({
            "fold": fr["fold"], "n": fr["n"], "n_events": fr["n_events"],
            "removed_from_m": (fr["removed_from_m"].split(";") if fr["removed_from_m"] else []),
            "removed_from_c": (fr["removed_from_c"].split(";") if fr["removed_from_c"] else []),
            "max_time_diff": fr["max_time_diff"],
        })

    run_config = {
        "experiment": "field_signal_14_analyze (Exp03-MM-ext06 最终分析)",
        "spec": "experiments/Exp03_编码模型与模态背景对照/Exp03-MM-ext06_多模态在临床基线之上的增量.md（最终分析）",
        "generated": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "scope": "5 癌种（BRCA/KIRC/LIHC/LUAD/LUSC）× 6 行 ΔC_mm 正式比较（30 行）+ 上下文 + 发表架构对照 + 阶段 0 并列；纯 CPU",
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
            "device": "纯 CPU（CUDA_VISIBLE_DEVICES=\"\"、OMP/MKL 2 线程、torch.set_num_threads(2)）",
            "torch": torch.__version__, "sksurv": __import__("sksurv").__version__,
        },
        "patient_alignment": {
            "rule": ("每折比较患者集 = M 臂与 C 臂验证 pkl 的交集；交集剔除后在两臂对称剔除，"
                     "C(C_基线) 与 C(LF) 都在同一交集上算，ΔC 自洽。"),
            "luad_lusc_note": ("LUAD/LUSC 的 C_论文(paper_lm0)/C_搜索(每折内层) 用全患者 label，"
                               "pkl 含无 G 特征病例（LUAD: TCGA-44-2664/TCGA-44-6144/TCGA-44-A47F/"
                               "TCGA-MP-A4T2；LUSC: TCGA-34-2604/TCGA-34-2605）及 WSI filter 未保留病例；"
                               "M 臂(P/G/PG)用 covered slide label（P/G/label 交集，差集报告不补）。"
                               "交集剔除后两侧对称，逐折名单见 folds.csv。"),
            "per_fold": per_fold_align,
        },
        "in_sample_annotation": {
            "C_搜索(阶段1)": ("每外层折 f 用其 4 个训练折跑 A2_greedy 内层搜索（同一算法/阈值口径，防泄露），"
                              "得每折子集并每折单独训练 mlp——非 in-sample。"),
            "PGC_搜索(runs_control)": ("发表架构对照搜索侧使用全局 greedy recommended_subset（in-sample 选择）。"
                                       "偏差方向：高估 C(PGC_搜索)、高估搜索侧表现。"),
            "phase0_ref": "阶段 0 的 KIRC/LIHC 12 行用全局子集 C_搜索（in-sample），仅并列不重算。",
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
            "comparison_inputs": hashes_in,
        },
        "verification": {
            "regen_val_acceptance": {
                f"{study}__{arm}": {
                    "source": ("阶段 0 _work/regen 缓存(SHA256 逐折复验)" if reuse_flag.get((study, arm))
                               else "本脚本新重生成"),
                    "arm_ok": regen[(study, arm)]["arm_ok"],
                    "arm_reason": regen[(study, arm)]["arm_reason"],
                    "label_kind": regen[(study, arm)].get("label_kind"),
                    "run_dir_by_fold": regen[(study, arm)].get("run_dir_by_fold"),
                    "folds": {
                        f: {k: v for k, v in fd.items() if k != "train_records"}
                        for f, fd in regen[(study, arm)]["folds"].items()
                    },
                }
                for _d, study, _k in studies for arm in M_ARMS + C_ARMS
            },
            "val_c_csv_recompute": verify_report["val_c_csv"],
            "pairwise_m_c": verify_report["pairwise"],
            "arch_csv_recompute": {f"{ds}__fold{f}": v for ds in arch_report
                                   for f, v in arch_report[ds]["folds"].items()},
            "arch_direction": arch_direction,
        },
        "betas": beta_report,
        "command": (
            "cd /data/fangyuxuan/projects/medical_dl/trident_project/CONCH-main/projects && "
            "CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 "
            "/data/fangyuxuan/miniconda3/envs/SurvPGC/bin/python scripts/field_signal_14_analyze.py"
        ),
        "note": ("训练折风险 = 各臂选定 checkpoint 推理重生成（同款数据装载、seed=0、return_attn=False、"
                 "_calculate_risk 同款公式）；装载验收 = 重生成验证折风险 vs 各臂 pkl "
                 "逐患者 <=1e-5；验证折比较用各臂 pkl 记录风险（验收锚点保证与重生成一致）。"
                 "C_搜索 每外层折 f 用 Csearch_f{f} 的 s_0_checkpoint.pt 在官方 splits_{f}.csv "
                 "（字节级 = 训练时隔离目录 splits_0.csv）上重生成。"
                 "KIRC/LIHC 的 P/G/PG/C_论文 臂重生成缓存复用阶段 0（field_signal_14_phase0，"
                 "同一管线同一 checkpoint，SHA256 逐折复验）。"),
    }
    (OUT / "run_config.json").write_text(
        json.dumps(run_config, ensure_ascii=False, indent=2, default=list) + "\n", encoding="utf-8")

    log("\n===== summary.csv =====")
    log(summary_df.to_string(index=False))
    log("\n===== 交付完成 =====")
    for p in [OUT / "summary.csv", OUT / "folds.csv", OUT / "run_config.json"]:
        log(f"{p}  ({p.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
