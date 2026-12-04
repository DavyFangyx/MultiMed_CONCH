#!/usr/bin/env python3
"""字段实验 13：注意力旁证——07 checkpoint 前向注意力提取（零新训练）。

用法（每癌种一个进程，纯 CPU）:
  CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=32 MKL_NUM_THREADS=32 \
    /data/fangyuxuan/miniconda3/envs/SurvPGC/bin/python \
    scripts/field_signal_13_attention.py --dataset TCGA-KIRC

流程（每臂）:
  1. 用 07 同款 argv 构建 args（evaluate.run_one 的 resolve_field_indices +
     _process_args + _prepare_for_experiment），field_idx 切片与 07 逐位一致；
  2. 加载 s_{f}_checkpoint.pt（torch.save(model) 全模型 pickle），核对
     model.num_clinic == len(field_idx)；
  3. return_attn=False 前向 → logits → risk（nll_surv 口径），与 07
     split_{f}_results_val.pkl 逐患者核对：max|Δrisk| ≤ 1e-5，且患者集合一致；
     不一致 = 加载/切片错误 → 该臂状态 failed，不报告注意力；
  4. 注意力前向（survgc_f 用模型自带 return_attn=True 分支；survpc_f 的 forward
     当前丢弃注意力，故按 forward 内部顺序逐行复刻 cross_attender 调用，并验证
     复刻路径 logits 与 return_attn=False 前向逐位一致）；
  5. 逐患者聚合为标量（均值/最大值 + 派生 softmax 质量，口径见 run_config）。

产物:
  results/field_signal/Exp03_context_dependence/multimodal/ext05_attention/patient_attention/{study}__{arm}.csv  患者级
  results/field_signal/Exp03_context_dependence/multimodal/ext05_attention/attention_summary_{ds}.csv            折级汇总
  results/field_signal/Exp03_context_dependence/multimodal/ext05_attention/run_config_{ds}.json                  配置/指纹/语义
  results/field_signal/Exp03_context_dependence/multimodal/ext05_attention/logs/{ds}.log                         运行日志
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
ANALYZER_DIR = ROOT / "Clinic_Analyzer"
sys.path.insert(0, str(ANALYZER_DIR))
os.chdir(ANALYZER_DIR)  # evaluate.py / models.* / datasets.* 均以 Clinic_Analyzer 为 cwd

from datasets.dataset_survival import SurvivalDatasetFactory  # noqa: E402
from utils.process_args import _process_args  # noqa: E402
from utils.general_utils import _prepare_for_experiment, _get_split_loader  # noqa: E402
from utils.core_utils import _unpack_data, _calculate_risk  # noqa: E402
from evaluate import resolve_field_indices  # noqa: E402

ANALYZER_PYTHON = "/data/fangyuxuan/miniconda3/envs/SurvPGC/bin/python"
RESULT_ROOT = ROOT / "results" / "field_signal" / 'Exp03_context_dependence/multimodal/ext05_attention'
EXP_GROUP = "field_signal/Exp03_context_dependence/multimodal/ext05_attention/runs"
RUNS07 = ROOT / "results" / "field_signal" / 'Exp03_context_dependence/multimodal/ext01_background' / "runs"
INPUT_ROOT = ROOT / "outputs" / "field_signal" / "07_modality_background"
LABEL_DIR = ROOT / "results" / "labels"
SPLIT_DIR_BASE = ANALYZER_DIR / "data" / "splits" / "5foldcv"
CLINICAL_DIR = ANALYZER_DIR / "data" / "datasets_csv" / "clinical_data"
RISK_TOL = 1e-5

# 与 scripts/field_signal_07_run.py 完全一致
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

MODALITY_OF = {
    **{f"PC_{g}": "survpc_f" for g in ("stage", "grade", "age", "mol")},
    **{f"GC_{g}": "survgc_f" for g in ("stage", "grade", "age", "mol")},
}
GROUP_OF = {arm: arm.split("_", 1)[1] for arm in MODALITY_OF}

STAT_COLS = ["a_mean", "a_max", "ca_mean", "ca_max", "ch_mean", "ch_max",
             "eff_mass_p2b", "eff_mass_cli_p2b"]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def patient_stats(attn_p: torch.Tensor, cross_p: torch.Tensor, cross_h: torch.Tensor,
                  C: int, n_path_expected: int) -> dict:
    """三矩阵 → 每患者标量。attn_p:(n_path,n_path) cross_p:(n_path,n_bg) cross_h:(n_bg,n_path)
    MMAttention 返回前做了 .squeeze():当 C=1(grade/age) 或 GC 的 n_bg=1 时矩阵会退化成
    1-D/0-D,这里按期望 pathway 数恢复形状。
    背景键列规则: tokens = [clinic(C) | background], 全序列列号 j >= C 即背景键
    (PC: WSI 列; GC: gene 列, 见 run_config 语义说明)。"""
    if attn_p.dim() == 0:
        attn_p = attn_p.reshape(1, 1)
    if cross_p.dim() == 1:
        cross_p = cross_p.reshape(n_path_expected, -1)
    if cross_h.dim() == 1:
        cross_h = cross_h.reshape(-1, n_path_expected)
    n_path = attn_p.shape[0]
    n_bg = cross_p.shape[1]
    N = n_path + n_bg
    stats = {
        "a_mean": float(attn_p.mean()), "a_max": float(attn_p.max()),
        "ca_mean": float(cross_p.mean()), "ca_max": float(cross_p.max()),
        "ch_mean": float(cross_h.mean()), "ch_max": float(cross_h.max()),
    }
    cat = torch.cat([attn_p, cross_p], dim=1).float()  # (n_path, N)
    w = cat.softmax(dim=1)
    is_bg = torch.zeros(N, dtype=torch.bool)
    is_bg[C:] = True
    mass = w[:, is_bg].sum(dim=1)  # 每 pathway 行分配到背景键的 softmax 质量
    stats["eff_mass_p2b"] = float(mass.mean())
    n_cli_rows = min(C, n_path)
    stats["eff_mass_cli_p2b"] = float(mass[:n_cli_rows].mean())
    return stats, n_path, n_bg


def run_arm(study: str, ds: str, arm: str, bank_dir: str, bank_fp: str,
            folds: list[int], log) -> dict:
    modality = MODALITY_OF[arm]
    group = GROUP_OF[arm]
    clinic_dir = str(Path(bank_dir) / "embeddings" / "pt")
    arm_status = {
        "arm": arm, "modality": modality, "group": group,
        "status": "ok", "reason": None,
        "checkpoint_dir": str(RUNS07 / f"{study}__fs07__{arm}" / modality),
        "field_idx": None, "fields": None, "bank_fp": bank_fp,
        "model": {}, "folds": {},
    }
    try:
        indices, fields, fp = resolve_field_indices(
            clinic_dir, field_template=str(INPUT_ROOT / ds / f"{group}.fields.json"),
            bank_fp=bank_fp)
        arm_status["field_idx"] = indices
        arm_status["fields"] = fields
        if fp != bank_fp:
            raise SystemExit(f"bank 指纹不一致 conf={bank_fp} disk={fp}")
        extra = list(TRAIN_ARGS) + [
            "--field_idx", ",".join(str(i) for i in indices),
            "--study", study,
            "--results_dir", str(ROOT / "results"),
            "--label_file", str(LABEL_DIR / f"{study}__landmark_0_slide.csv"),
            "--clinical_file", str(CLINICAL_DIR / f"{study}_clinical.csv"),
            "--split_dir", str(SPLIT_DIR_BASE / study),
        ]
        argv = extra + ["--study", study, "--clinic_dir", clinic_dir,
                        "--modality", modality, "--exp_group", EXP_GROUP,
                        "--run_name", f"{study}__fs13__{arm}"]
        args = _process_args(argv)
        args = _prepare_for_experiment(args)
        args.dataset_factory = SurvivalDatasetFactory(
            study=args.study,
            label_file=args.label_file,
            omics_dir=args.omics_dir,
            data_dir=args.data_root_dir,
            clinical_file=args.clinical_file,
            seed=args.seed,
            print_info=False,
            n_bins=args.n_classes,
            label_col=args.label_col,
            eps=1e-6,
            num_patches=args.num_patches,
            type_of_pathway=args.type_of_path,
            modality=args.modality,
            gene_dir=args.gene_dir,
        )
    except Exception as exc:  # 装载/切片错误:整臂失败
        arm_status["status"] = "failed"
        arm_status["reason"] = f"setup: {type(exc).__name__}: {exc}"
        log(f"[{arm}] FAIL setup: {exc}")
        return arm_status

    device = torch.device("cpu")
    rows = []
    for f in folds:
        fold_status = {"fold": f, "status": "ok", "reason": None}
        try:
            datasets = args.dataset_factory.return_splits(
                args, csv_path=os.path.join(args.split_dir, f"splits_{f}.csv"), fold=f)
            val_split = datasets[1]
            loader = _get_split_loader(args, val_split, testing=False, batch_size=1)
            ckpt_path = RUNS07 / f"{study}__fs07__{arm}" / modality / f"s_{f}_checkpoint.pt"
            pkl_path = RUNS07 / f"{study}__fs07__{arm}" / modality / f"split_{f}_results_val.pkl"
            model = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            if isinstance(model, dict):
                raise ValueError(f"checkpoint 是 dict 而非全模型: {ckpt_path}")
            model.eval()
            fold_status["checkpoint_sha256"] = sha256_file(ckpt_path)
            if not arm_status["model"]:
                arm_status["model"] = {
                    "class": type(model).__name__,
                    "num_clinic": int(getattr(model, "num_clinic", -1)),
                    "num_gene": int(getattr(model, "num_gene", -1)),
                    "num_pathways": int(model.cross_attender.attn.num_pathways),
                    "clinic_proj_in": int(model.clinic_projection_net[0].weight.shape[1]),
                }
                if modality == "survpc_f":
                    arm_status["model"]["wsi_proj_in"] = int(
                        model.wsi_projection_net[0].weight.shape[1])
                else:
                    arm_status["model"]["gene_proj_in"] = int(
                        model.gene_projection_net[0].weight.shape[1])
                if model.num_clinic != len(indices):
                    raise ValueError(
                        f"checkpoint num_clinic={model.num_clinic} != len(field_idx)={len(indices)}")
            with open(pkl_path, "rb") as fh:
                pkl = pickle.load(fh)

            fold_rows = []
            max_risk_err = 0.0
            for count, data in enumerate(loader):
                data_WSI, mask, y_disc, event_time, censor, data_omics, clinical_data_list, data_clinic, clinic_mask = _unpack_data(
                    modality, device, data)
                case_id = str(val_split.metadata["case_id"].iloc[count])
                slide_id = str(val_split.metadata["slide_id"].iloc[count])
                assert slide_id[:12] == case_id, f"case_id/slide_id 不一致: {case_id} {slide_id}"
                with torch.no_grad():
                    if modality == "survpc_f":
                        h = model(x_path=data_WSI.to(device), x_clinic=data_clinic.to(device),
                                  clinic_mask=clinic_mask, return_attn=False)
                    else:
                        h = model(x_path=data_WSI.to(device), x_clinic=data_clinic.to(device),
                                  x_omic=data_omics.to(device), clinic_mask=clinic_mask,
                                  return_attn=False)
                if len(h.shape) == 1:
                    h = h.unsqueeze(0)
                risk, _ = _calculate_risk(h, "nll_surv")
                risk_recon = float(np.asarray(risk).reshape(-1)[0])
                risk_pkl = float(pkl[case_id]["risk"])
                risk_err = abs(risk_recon - risk_pkl)
                max_risk_err = max(max_risk_err, risk_err)

                with torch.no_grad():
                    if modality == "survpc_f":
                        # SurvPC_F.forward 当前丢弃注意力,按 forward 内部顺序复刻
                        wsi_embed = model.wsi_projection_net(data_WSI.to(device))
                        clinic_embed = model.clinic_projection_net(data_clinic.to(device))
                        tokens = torch.cat([clinic_embed, wsi_embed], dim=1)
                        token_mask = None
                        if clinic_mask is not None:
                            token_mask = torch.cat([
                                clinic_mask.to(device).bool(),
                                torch.ones((tokens.shape[0], wsi_embed.shape[1]),
                                           dtype=torch.bool, device=device),
                            ], dim=1)
                        mm_embed, attn_p, cross_p, cross_h = model.cross_attender(
                            x=tokens, mask=token_mask, return_attention=True)
                        mm2 = model.feed_forward(mm_embed)
                        mm2 = model.layer_norm(mm2)
                        p = torch.mean(mm2[:, :model.num_clinic, :], dim=1)
                        w = torch.mean(mm2[:, model.num_clinic:, :], dim=1)
                        emb = torch.cat([p, w], dim=1)
                        emb = model.identity(emb)
                        logits2 = model.to_logits(emb)
                    else:
                        logits2, attn_p, cross_p, cross_h = model(
                            x_path=data_WSI.to(device), x_clinic=data_clinic.to(device),
                            x_omic=data_omics.to(device), return_attn=True)
                logits_maxdiff = float((logits2 - h).abs().max())
                stats, n_path, n_bg = patient_stats(
                    attn_p, cross_p, cross_h, model.num_clinic,
                    int(model.cross_attender.attn.num_pathways))
                fold_rows.append({
                    "fold": f, "case_id": case_id, "n_path": n_path, "n_bg": n_bg,
                    **stats,
                    "risk_pkl": risk_pkl, "risk_recon": risk_recon, "risk_err": risk_err,
                    "logits_maxdiff": logits_maxdiff,
                })
                if logits_maxdiff != 0.0:
                    raise RuntimeError(
                        f"{case_id} 注意力路径 logits 与标准前向不一致: {logits_maxdiff}")

            pkl_ids = set(pkl.keys())
            got_ids = {r["case_id"] for r in fold_rows}
            fold_status.update({
                "n_patients": len(fold_rows),
                "risk_max_err": float(max_risk_err),
                "patient_set_match": pkl_ids == got_ids,
            })
            if not fold_status["patient_set_match"]:
                fold_status["reason"] = "患者集合与 07 pkl 不一致"
                raise RuntimeError(fold_status["reason"])
            if max_risk_err > RISK_TOL:
                fold_status["reason"] = f"风险重建误差 {max_risk_err:.3e} > {RISK_TOL}"
                raise RuntimeError(fold_status["reason"])
            rows.extend(fold_rows)
            log(f"[{arm}] fold {f} ok: n={len(fold_rows)} risk_max_err={max_risk_err:.3e} "
                f"logits_maxdiff=0")
        except Exception as exc:
            import traceback
            traceback.print_exc()
            fold_status["status"] = "failed"
            fold_status["reason"] = fold_status.get("reason") or f"{type(exc).__name__}: {exc}"
            log(f"[{arm}] fold {f} FAIL: {fold_status['reason']}")
        arm_status["folds"][str(f)] = fold_status

    if any(v["status"] != "ok" for v in arm_status["folds"].values()):
        arm_status["status"] = "failed"
        arm_status["reason"] = "存在失败折,不报告注意力"
        return arm_status

    out_csv = RESULT_ROOT / "patient_attention" / f"{study}__{arm}.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    cols = ["fold", "case_id", "n_path", "n_bg"] + STAT_COLS + \
           ["risk_pkl", "risk_recon", "risk_err", "logits_maxdiff"]
    with open(out_csv, "w", encoding="utf-8") as fh:
        fh.write(",".join(cols) + "\n")
        for r in rows:
            fh.write(",".join(str(r[c]) for c in cols) + "\n")
    log(f"[{arm}] OK: {len(rows)} 患者行 → {out_csv.name}")
    return arm_status


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, choices=["TCGA-KIRC", "TCGA_LIHC"])
    parser.add_argument("--arms", default=None, help="只跑逗号分隔的子集")
    parser.add_argument("--folds", default="0,1,2,3,4")
    parser.add_argument("--skip-done", action="store_true", help="已有患者级 CSV 的臂跳过")
    parser.add_argument("--threads", type=int, default=32)
    args_cli = parser.parse_args()

    torch.set_num_threads(args_cli.threads)
    assert not torch.cuda.is_available(), "本实验须纯 CPU(CUDA_VISIBLE_DEVICES='')"
    ds = args_cli.dataset
    study = "tcga_kirc" if ds == "TCGA-KIRC" else "tcga_lihc"
    manifest = json.loads((INPUT_ROOT / ds / "arm_manifest.json").read_text(encoding="utf-8"))
    folds = [int(x) for x in args_cli.folds.split(",")]
    log_dir = RESULT_ROOT / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"{ds}.log"
    log_fh = open(log_path, "a", encoding="utf-8")

    def log(msg: str):
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        log_fh.write(line + "\n")
        log_fh.flush()

    arms = sorted(MODALITY_OF)
    if args_cli.arms:
        arms = [a for a in arms if a in args_cli.arms.split(",")]
    if args_cli.skip_done:
        arms = [a for a in arms
                if not (RESULT_ROOT / "patient_attention" / f"{study}__{a}.csv").exists()]
    log(f"[run] {ds} study={study} arms={arms} folds={folds} threads={args_cli.threads}")

    cfg = {
        "experiment": "field_signal/13_attention",
        "spec_doc": "z_notes/experiments/Exp03_编码模型与模态背景对照/多模态机制补充/Exp03-MM-ext05_注意力旁证.md",
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "device": "cpu",
        "torch": torch.__version__,
        "risk_tolerance": RISK_TOL,
        "dataset": ds, "study": study,
        "bank_dir": manifest["bank_dir"], "bank_fp": manifest["bank_fp"],
        "repro_cmd": (f"CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS={args_cli.threads} "
                      f"MKL_NUM_THREADS={args_cli.threads} {ANALYZER_PYTHON} "
                      f"scripts/field_signal_13_attention.py --dataset {ds}"),
        "arms": {},
    }
    failed = 0
    for arm in arms:
        t0 = time.time()
        status = run_arm(study, ds, arm, manifest["bank_dir"], manifest["bank_fp"], folds, log)
        cfg["arms"][arm] = status
        if status["status"] != "ok":
            failed += 1
        log(f"[run] {arm} {status['status']} elapsed={time.time()-t0:.0f}s")
        cfg_path = RESULT_ROOT / f"run_config_{ds}.json"
        cfg_path.write_text(json.dumps(cfg, ensure_ascii=False, indent=2) + "\n",
                            encoding="utf-8")

    # 汇总 attention_summary_{ds}.csv
    sum_rows = []
    for arm in arms:
        if cfg["arms"][arm]["status"] != "ok":
            continue
        csv_path = RESULT_ROOT / "patient_attention" / f"{study}__{arm}.csv"
        df = pd.read_csv(csv_path)
        bg = "PC" if arm.startswith("PC_") else "GC"
        group = GROUP_OF[arm]
        for stat in STAT_COLS:
            for f, g in df.groupby("fold"):
                sum_rows.append({"dataset": ds, "background": bg, "group": group,
                                 "statistic": stat, "fold": int(f),
                                 "mean": float(np.mean(g[stat])),
                                 "std": float(np.std(g[stat])),  # ddof=0
                                 "n": int(len(g))})
            fold_means = [float(np.mean(g[stat])) for _, g in df.groupby("fold")]
            sum_rows.append({"dataset": ds, "background": bg, "group": group,
                             "statistic": stat, "fold": "all",
                             "mean": float(np.mean(fold_means)),
                             "std": float(np.std(fold_means)),  # ddof=0
                             "n": len(fold_means)})
    pd.DataFrame(sum_rows).to_csv(RESULT_ROOT / f"attention_summary_{ds}.csv", index=False)
    log(f"[run] {ds} 完成, 失败臂 {failed}, 汇总 {len(sum_rows)} 行")
    log_fh.close()
    return 0 if failed == 0 else 2


if __name__ == "__main__":
    sys.exit(main())
