#!/usr/bin/env python3
"""实验三(单字段画像) MLP 线：全字段模型的字段级精确 interventional Shapley。

用法（projects/ 根目录，SurvPGC env python，纯 CPU）：
  /data/fangyuxuan/miniconda3/envs/SurvPGC/bin/python scripts/field_profile_shap.py compute [--datasets DS1,DS2] [--workers N]
  /data/fangyuxuan/miniconda3/envs/SurvPGC/bin/python scripts/field_profile_shap.py verify

口径（任务书 + 旧实验 scripts/field_signal_10_shap.py 同款）：
- 特征 = 字段；模型 = 每癌种全字段臂 checkpoint（results/field_profile_lm0/paper_lm0/runs/
  tcga_{study}__fp_full_{DS}__landmark_0/mlp_clinic_flatten/s_{fold}_checkpoint.pt；
  study 含 tcga_ 前缀 → 实际目录名 tcga_tcga_{study}__fp_...）。
- 背景 = 折内训练集该字段 token 的逐元素均值；缺失约定 = 用背景 token 替换。
- 目标 = c-index 同款 risk = -Σ_t Π_{s≤t}(1-σ(logit_s))。
- 机制：MLPClinic 的 token_net 逐字段独立（nn.Linear 只作用最后一维），隐藏空间混合与输入替换精确等价
  （eval 模式 Dropout=identity）；classifier 为单 Linear → 每个 logit = 常数 + 逐字段标量贡献之和，
  据此用标量 logit 分解 + Gray 码枚举全部 2^k 联盟，v 表存盘后按 w(s)=s!(k-1-s)!/k! 加权求 φ。
- 验收：全 mask risk 重建 vs 官方 pkl risk ≤1e-4；Shapley 加性恒等式残差 ≤1e-6；
  另抽样 8 个 mask 对照"标量 logit 分解" vs "隐藏空间混合 + classifier 前向"逐位一致。
- 可行性：2^k 联盟枚举，k ≤ 22 为精确可算（v 表 float64 [2^k, B] ≤ ~4GB/折）；
  k > 22（PAAD 31/LIHC 33/BLCA 36/HNSC 37）2^k ≥ 2.1e9 精确枚举不可行 →
  改用抽样近似（置换采样 M=50,000，用户 2026-12-01 拍板：实验三 SHAP 占比口径
  不要求精确枚举），run_config 明确标注 sampling_approx=true。

产物只写 results/field_profile_lm0/mlp/（shap_long.csv + shap/{dataset}/run_config.json）。
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "Clinic_Analyzer"))

from common.patient_set import main_datasets_by_label_events  # noqa: E402

RESULTS_BASE = PROJECT_ROOT / "results" / "field_profile_lm0"
RUNS_ROOT = RESULTS_BASE / "paper_lm0" / "runs"
OUTPUTS_ROOT = PROJECT_ROOT / "outputs"
OUT_ROOT = RESULTS_BASE / "mlp"
BANK_SUFFIX = Path("field_bank/prompt/landmark_0")

RISK_TOL = 1e-4          # risk 重建 vs 官方 pkl 容差（与旧实验同款）
ADDITIVITY_TOL = 1e-6    # Shapley 加性恒等式残差容差
MAX_EXACT_K = 22         # 2^k 枚举上限（v 表 ~4GB/折 @B=110）


def torch_load(path: str):
    import torch
    return torch.load(path, map_location="cpu", weights_only=False)


def load_bank_matrix(bank_dir: Path, case: str, field_idx: list[int]) -> np.ndarray:
    obj = torch_load(str(bank_dir / f"{case}.pt"))
    m = np.asarray(obj["matrix"], dtype=np.float32)
    return m[field_idx]


def risk_from_logits(logits: np.ndarray) -> np.ndarray:
    """risk = -Σ_t Π_{s≤t} (1-σ(logit_s))，与 c-index 口径一致。logits: [..., 4]."""
    hazards = 1.0 / (1.0 + np.exp(-logits))
    surv = np.cumprod(1.0 - hazards, axis=-1)
    return -surv.sum(axis=-1)


def popcount_table(n: int) -> np.ndarray:
    return np.unpackbits(np.arange(n, dtype=np.uint64).view(np.uint8).reshape(n, 8), axis=1).sum(axis=1)


def exact_shapley_from_vtable(v: np.ndarray, k: int) -> np.ndarray:
    """v: [2^k, B]（v[0]=背景联盟）。返回 φ: [B, k] 精确 interventional Shapley。"""
    n_masks, B = v.shape
    pop = popcount_table(n_masks)
    weights = np.array([math.factorial(s) * math.factorial(k - s - 1) / math.factorial(k)
                        for s in range(k)], dtype=np.float64)
    phi = np.zeros((B, k), dtype=np.float64)
    for j in range(k):
        bit = 1 << j
        idx = np.flatnonzero((np.arange(n_masks, dtype=np.int64) & bit) == 0)
        w = weights[pop[idx]]
        diff = v[idx | bit] - v[idx]                      # [2^{k-1}, B]
        phi[:, j] = (w[:, None] * diff).sum(axis=0)
    return phi


def compute_dataset(dataset: str, study: str, out_root: Path) -> dict:
    import torch
    run_dir = RUNS_ROOT / f"tcga_{study}__fp_full_{dataset}__landmark_0"
    model_dir = run_dir / "mlp_clinic_flatten"
    if not (model_dir / ".done").exists():
        return {"dataset": dataset, "status": "blocked", "reason": "full 臂未完成(.done 缺失)",
                "run_dir": str(model_dir)}
    frd = json.load(open(model_dir / "field_resolution.json"))
    field_idx = [int(i) for i in frd["field_idx"]]
    fields = [str(f) for f in frd["fields"]]
    k = len(fields)
    bank_dir = OUTPUTS_ROOT / dataset / BANK_SUFFIX / "embeddings" / "pt"
    if not bank_dir.exists():
        return {"dataset": dataset, "status": "blocked", "reason": f"bank 缺失: {bank_dir}"}
    if k > MAX_EXACT_K:
        return compute_dataset_sampled(dataset, study, out_root, k=k, run_dir=run_dir,
                                       model_dir=model_dir, bank_dir=bank_dir,
                                       field_idx=field_idx, fields=fields)

    ddir = out_root / "shap" / dataset
    ddir.mkdir(parents=True, exist_ok=True)

    rows = []
    per_fold = []
    for fold in range(5):
        splits = list(csv.reader(open(model_dir / f"splits_{fold}.csv")))
        header = splits[0]
        ti, vi = header.index("train"), header.index("val")
        train_slides = [r[ti].removesuffix(".svs") for r in splits[1:] if r[ti]]
        val_slides = [r[vi].removesuffix(".svs") for r in splits[1:] if r[vi]]
        if len(set(train_slides) & set(val_slides)):
            raise ValueError(f"{dataset} fold {fold}: train/val overlap")

        pkl = _load_pkl(model_dir / f"split_{fold}_results_val.pkl")
        if set(pkl) != set(val_slides):
            missing = set(val_slides) - set(pkl)
            extra = set(pkl) - set(val_slides)
            raise ValueError(f"{dataset} fold {fold}: pkl vs val mismatch missing={len(missing)} extra={len(extra)}")
        val_order = val_slides

        ckpt = torch_load(str(model_dir / f"s_{fold}_checkpoint.pt"))
        ckpt.eval()
        assert ckpt.pooling == "flatten" and ckpt.clinic_num_tokens == k, \
            f"{dataset} fold {fold}: unexpected ckpt shape pooling={ckpt.pooling} tokens={ckpt.clinic_num_tokens}"
        assert ckpt.classifier.out_features == 4

        def stack(slides):
            mats = [load_bank_matrix(bank_dir, s[:12], field_idx) for s in slides]
            return np.stack(mats).astype(np.float32)

        x_val = stack(val_order)
        x_train = stack(train_slides)
        mu = x_train.mean(axis=0, keepdims=True)  # [1, k, d]

        B = len(val_order)
        with torch.no_grad():
            h_p = ckpt.token_net(torch.from_numpy(x_val)).double().numpy()   # [B, k, 128]
            h_b = ckpt.token_net(torch.from_numpy(mu)).double().numpy()      # [1, k, 128]

        W = ckpt.classifier.weight.detach().double().numpy()   # [4, k*128]
        bias = ckpt.classifier.bias.detach().double().numpy()  # [4]
        hidden = h_p.shape[-1]
        Wf = W.reshape(4, k, hidden)                            # [4, k, 128]

        # 每个 logit = bias + Σ_j Wf[:,j,:]·h_ij —— 标量分解
        s_p = np.einsum("tkd,bkd->btk", Wf, h_p)                # [B, 4, k]
        s_b = np.einsum("tkd,bkd->btk", Wf, np.broadcast_to(h_b, (B, k, hidden)))  # [B, 4, k]
        delta = s_p - s_b                                       # [B, 4, k]
        base_l = np.ascontiguousarray(bias[None, :] + s_b.sum(axis=2))  # [B, 4]

        # ---- Gray 码枚举全部联盟：v[gray(m)] = risk(全量替换后的 logits) ----
        # 迭代顺序 = mask 的 Gray 码序（相邻 mask 只差一位）；当前 mask = gray(m)，
        # 方向按 gray(m) 是否含翻转位；v 表按 gray(m) 索引（v[full] = v[n_masks-1] 恒成立，
        # 因 gray(2^k-1) = 2^k-1 且 gray(0)=0）。
        n_masks = 1 << k
        v = np.zeros((n_masks, B), dtype=np.float64)
        l = np.zeros((B, 4), dtype=np.float64)
        prev_gray = 0
        v[0] = risk_from_logits(base_l)
        l[:] = base_l
        flip_sign = np.zeros((B, 4), dtype=np.float64)
        for m in range(1, n_masks):
            gray = m ^ (m >> 1)
            bit = (gray ^ prev_gray).bit_length() - 1
            if gray & (1 << bit):
                flip_sign[:] = delta[:, :, bit]
            else:
                flip_sign[:] = -delta[:, :, bit]
            l += flip_sign
            v[gray] = risk_from_logits(l)
            prev_gray = gray

        # 验收 1：全 mask risk 重建 vs 官方 pkl
        ref_risk = np.array([pkl[s]["risk"] for s in val_order], dtype=np.float64)
        risk_err = float(np.max(np.abs(v[n_masks - 1] - ref_risk)))
        if risk_err > RISK_TOL:
            raise AssertionError(f"{dataset} fold {fold}: risk rebuild err {risk_err:.3e} > {RISK_TOL}")

        # 验收 2：抽样 8 个 mask，标量分解 vs 隐藏空间混合 + classifier 前向
        rng = np.random.default_rng(1234 + fold)
        sample_masks = [0, n_masks - 1] + [int(rng.integers(0, n_masks)) for _ in range(6)]
        hb = np.broadcast_to(h_b, (B, k, hidden))
        classifier64 = ckpt.classifier.to(torch.float64)
        with torch.no_grad():
            for mask in sample_masks:
                keep = np.array([(mask >> j) & 1 for j in range(k)], dtype=bool)
                h = np.where(keep[None, :, None], h_p, hb)
                logits_direct = classifier64(torch.from_numpy(h.reshape(B, -1))).numpy()
                r_direct = risk_from_logits(logits_direct)
                err = float(np.max(np.abs(r_direct - v[mask])))
                if err > 1e-6:
                    raise AssertionError(
                        f"{dataset} fold {fold} mask {mask}: scalar-decomp vs direct err {err:.2e}")

        # ---- 精确 Shapley + 加性恒等式验收 ----
        phi = exact_shapley_from_vtable(v, k)
        resid = float(np.max(np.abs(phi.sum(axis=1) - (v[n_masks - 1] - v[0]))))
        if resid > ADDITIVITY_TOL:
            raise AssertionError(f"{dataset} fold {fold}: Shapley additivity resid {resid:.3e} > {ADDITIVITY_TOL}")

        for i, s in enumerate(val_order):
            for j in range(k):
                rows.append({
                    "dataset": dataset, "fold": fold, "patient_id": s,
                    "field": fields[j], "shap": float(phi[i, j]),
                    "risk": float(v[n_masks - 1][i]), "baseline_risk": float(v[0][i]),
                })
        per_fold.append({
            "fold": fold, "n_train": len(train_slides), "n_val": len(val_order),
            "risk_err": risk_err, "additivity_resid": resid, "n_masks": n_masks,
        })

    with open(ddir / "shap_long.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    config = {
        "dataset": dataset,
        "run_dir": str(model_dir),
        "fields": fields,
        "field_idx": field_idx,
        "k": k,
        "bank_dir": str(bank_dir),
        "shap_algorithm": "exact_interventional_shapley",
        "background": "per-fold train mean token (mean of INPUT tokens, token_net applied per-field after substitution)",
        "masking": "field token replaced by background token when absent from coalition",
        "target": "risk = -sum(cumprod(1-sigmoid(logits))) (c-index risk convention)",
        "mechanism": "token_net per-field independence (linear acts on last dim only) + classifier single Linear -> scalar logit decomposition; Gray-code 2^k enumeration",
        "folds": per_fold,
        "status": "done",
    }
    json.dump(config, open(ddir / "run_config.json", "w"), indent=1, ensure_ascii=False)
    return {"dataset": dataset, "status": "done", "k": k, "folds": per_fold}


SAMPLING_M = 50000  # 每折采样的均匀随机置换数（每置换给出全部字段的边际贡献）


def compute_dataset_sampled(dataset: str, study: str, out_root: Path, *, k: int,
                            run_dir: Path, model_dir: Path, bank_dir: Path,
                            field_idx: list[int], fields: list[str]) -> dict:
    """k > MAX_EXACT_K 的抽样近似 SHAP（用户 2026-12-01 拍板：实验三 SHAP 占比口径
    不要求精确枚举，改用抽样近似补全）。

    估计器 = 标准 Shapley 置换采样（Štrumbelj & Kononenko 2014，对精确 interventional
    Shapley 无偏）：每折采样 M 个均匀随机置换 π；字段 j 在置换中的边际贡献 =
    v(前驱∪{j}) − v(前驱)；φ̂_j = 边际均值。复用标量 logit 分解（沿置换逐步累加 δ_j，
    每步 1 次 risk 向量求值，成本 M×k）。背景约定与精确臂一致（折内训练 token
    逐元素均值替换，缺失字段 = 背景 token）。
    质量控制：
      ① 加性：Σ_j φ̂_j = risk_full − risk_baseline 对每个置换逐位成立（望远镜和）→ 残差为浮点量级；
      ② 分半对比：同一 M 个置换前 M/2 vs 后 M/2 的 φ̂ 差（max|Δφ|）与逐 (患者,字段) SE，
         作为抽样误差量级写入 run_config。
    """
    import torch
    ddir = out_root / "shap" / dataset
    ddir.mkdir(parents=True, exist_ok=True)

    rows = []
    per_fold = []
    for fold in range(5):
        splits = list(csv.reader(open(model_dir / f"splits_{fold}.csv")))
        header = splits[0]
        ti, vi = header.index("train"), header.index("val")
        train_slides = [r[ti].removesuffix(".svs") for r in splits[1:] if r[ti]]
        val_slides = [r[vi].removesuffix(".svs") for r in splits[1:] if r[vi]]
        pkl = _load_pkl(model_dir / f"split_{fold}_results_val.pkl")
        if set(pkl) != set(val_slides):
            raise ValueError(f"{dataset} fold {fold}: pkl vs val mismatch")
        val_order = val_slides

        ckpt = torch_load(str(model_dir / f"s_{fold}_checkpoint.pt"))
        ckpt.eval()
        assert ckpt.pooling == "flatten" and ckpt.clinic_num_tokens == k
        assert ckpt.classifier.out_features == 4

        def stack(slides):
            mats = [load_bank_matrix(bank_dir, s[:12], field_idx) for s in slides]
            return np.stack(mats).astype(np.float32)

        x_val = stack(val_order)
        mu = stack(train_slides).mean(axis=0, keepdims=True)
        B = len(val_order)
        with torch.no_grad():
            h_p = ckpt.token_net(torch.from_numpy(x_val)).double().numpy()
            h_b = ckpt.token_net(torch.from_numpy(mu)).double().numpy()
        W = ckpt.classifier.weight.detach().double().numpy()
        bias = ckpt.classifier.bias.detach().double().numpy()
        hidden = h_p.shape[-1]
        Wf = W.reshape(4, k, hidden)
        s_p = np.einsum("tkd,bkd->btk", Wf, h_p)
        s_b = np.einsum("tkd,bkd->btk", Wf, np.broadcast_to(h_b, (B, k, hidden)))
        delta = s_p - s_b
        base_l = np.ascontiguousarray(bias[None, :] + s_b.sum(axis=2))
        risk_full = risk_from_logits(base_l + delta.sum(axis=2))
        risk_base = risk_from_logits(base_l)

        # 验收 1：全字段 risk 重建 vs 官方 pkl
        ref_risk = np.array([pkl[s]["risk"] for s in val_order], dtype=np.float64)
        risk_err = float(np.max(np.abs(risk_full - ref_risk)))
        if risk_err > RISK_TOL:
            raise AssertionError(f"{dataset} fold {fold}: risk rebuild err {risk_err:.3e} > {RISK_TOL}")

        # 验收 2：抽样 8 个 mask，标量分解 vs 隐藏空间混合 + classifier 前向
        rng0 = np.random.default_rng(1234 + fold)
        hb = np.broadcast_to(h_b, (B, k, hidden))
        classifier64 = ckpt.classifier.to(torch.float64)
        with torch.no_grad():
            for mask in [0, (1 << k) - 1] + [int(rng0.integers(0, 1 << 30)) % (1 << k) for _ in range(6)]:
                keep = np.array([(mask >> j) & 1 for j in range(k)], dtype=bool)
                h = np.where(keep[None, :, None], h_p, hb)
                r_direct = risk_from_logits(classifier64(torch.from_numpy(h.reshape(B, -1))).numpy())
                r_scalar = risk_from_logits(base_l + delta[:, :, keep].sum(axis=2))
                err = float(np.max(np.abs(r_direct - r_scalar)))
                if err > 1e-6:
                    raise AssertionError(f"{dataset} fold {fold} mask {mask}: scalar-decomp vs direct err {err:.2e}")

        # ---- 置换采样（M 个均匀随机置换；分半 A/B 供抽样误差量级估计）----
        rng = np.random.default_rng(2026000 + fold)
        perms = rng.random((SAMPLING_M, k)).argsort(axis=1)      # [M, k] 均匀随机置换
        half = SAMPLING_M // 2
        phi_sum = np.zeros((B, k), dtype=np.float64)
        phi_sum2 = np.zeros((B, k), dtype=np.float64)
        phi_a = np.zeros((B, k), dtype=np.float64)
        phi_b = np.zeros((B, k), dtype=np.float64)
        l = np.empty((B, 4), dtype=np.float64)
        for m in range(SAMPLING_M):
            l[:] = base_l
            r_cur = risk_base
            for t in range(k):
                j = int(perms[m, t])
                l += delta[:, :, j]
                r_new = risk_from_logits(l)
                marg = r_new - r_cur
                r_cur = r_new
                phi_sum[:, j] += marg
                phi_sum2[:, j] += marg * marg
                if m < half:
                    phi_a[:, j] += marg
                else:
                    phi_b[:, j] += marg

        phi = phi_sum / SAMPLING_M
        phi_a /= half
        phi_b /= half
        # SE（逐 (患者,字段)，在线方差）
        var = (phi_sum2 / SAMPLING_M - phi ** 2) / max(SAMPLING_M - 1, 1)
        se = np.sqrt(np.maximum(var, 0.0))
        max_se = float(np.max(se))
        split_diff = float(np.max(np.abs(phi_a - phi_b)))
        # 加性恒等式（置换采样望远镜和 → 浮点量级）
        resid = float(np.max(np.abs(phi.sum(axis=1) - (risk_full - risk_base))))

        for i, s in enumerate(val_order):
            for j in range(k):
                rows.append({
                    "dataset": dataset, "fold": fold, "patient_id": s,
                    "field": fields[j], "shap": float(phi[i, j]),
                    "risk": float(risk_full[i]), "baseline_risk": float(risk_base[i]),
                })
        per_fold.append({
            "fold": fold, "n_train": len(train_slides), "n_val": len(val_order),
            "risk_err": risk_err, "additivity_resid": resid,
            "split_half_max_abs_diff": split_diff, "max_SE": max_se, "M": SAMPLING_M,
        })

    with open(ddir / "shap_long.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    config = {
        "dataset": dataset,
        "run_dir": str(model_dir),
        "fields": fields,
        "field_idx": field_idx,
        "k": k,
        "bank_dir": str(bank_dir),
        "shap_algorithm": "sampled_interventional_shapley_permutation",
        "sampling_approx": True,
        "note": "抽样近似，非精确枚举（实验三 SHAP 占比口径不要求精确枚举，用户 2026-12-01 拍板）；"
                "估计器 = 置换采样（Štrumbelj & Kononenko），每折 M 个均匀随机置换，"
                "对精确 interventional Shapley 无偏；背景/缺失约定与精确臂一致。",
        "background": "per-fold train mean token (mean of INPUT tokens, token_net applied per-field after substitution)",
        "masking": "field token replaced by background token when absent from coalition",
        "target": "risk = -sum(cumprod(1-sigmoid(logits))) (c-index risk convention)",
        "mechanism": "scalar logit decomposition (token_net per-field independence + single Linear classifier); "
                     "permutation sampling along running logit sums",
        "quality_control": {
            "additivity": "Σ_j φ̂_j = risk_full - risk_baseline 对每个置换逐位成立（望远镜和），残差为浮点量级",
            "split_half": "同一 M 个置换前 M/2 vs 后 M/2 的 φ̂ 逐(患者,字段)最大绝对差（抽样误差量级）",
        },
        "folds": per_fold,
        "status": "done",
    }
    json.dump(config, open(ddir / "run_config.json", "w"), indent=1, ensure_ascii=False)
    return {"dataset": dataset, "status": "done", "k": k, "sampling_approx": True,
            "folds": per_fold}


def _load_pkl(path: Path):
    import pickle
    return pickle.load(open(path, "rb"))


def discover() -> list[tuple[str, str]]:
    """(display_name, study) 对；study = display 小写化（与 enqueue 脚本同口径）。"""
    return [(ds, ds.lower().replace("-", "_")) for ds in main_datasets_by_label_events(100)]


def compute(args) -> int:
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    import torch
    torch.set_num_threads(2)
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    wanted = set(args.datasets.split(",")) if args.datasets else None
    items = [(ds, st) for ds, st in discover() if wanted is None or ds in wanted]
    results = []
    if args.workers <= 1 or len(items) == 1:
        for ds, st in items:
            print(f"[shap] {ds} ...")
            results.append(compute_dataset(ds, st, OUT_ROOT))
    else:
        from multiprocessing import Pool
        def _init():
            import torch
            torch.set_num_threads(2)
        with Pool(args.workers, initializer=_init) as pool:
            results = pool.starmap(compute_dataset, [(ds, st, OUT_ROOT) for ds, st in items])
    for r in results:
        print(f"[shap] {r['dataset']}: {r['status']} {r.get('reason', '')}")
    blocked = [r for r in results if r["status"] != "done"]
    if blocked:
        print(f"[shap] blocked={len(blocked)}/{len(results)}")
    return 0


def merge_long_table(out_root: Path):
    """合并各数据集 shap_long.csv → mlp/shap_long.csv（交付列：
    dataset, fold, patient_id, field, shap, risk, baseline_risk）。"""
    frames = []
    for p in sorted((out_root / "shap").glob("*/shap_long.csv")):
        for r in csv.DictReader(open(p)):
            frames.append({
                "dataset": r["dataset"], "fold": int(r["fold"]), "patient_id": r["patient_id"],
                "field": r["field"], "shap": float(r["shap"]),
                "risk": float(r["risk"]), "baseline_risk": float(r["baseline_risk"]),
            })
    if not frames:
        raise SystemExit("no shap_long.csv found")
    with open(out_root / "shap_long.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["dataset", "fold", "patient_id", "field",
                                          "shap", "risk", "baseline_risk"])
        w.writeheader()
        w.writerows(frames)
    print(f"[shap] merged {len(frames)} rows -> {out_root / 'shap_long.csv'}")


def verify(args) -> int:
    problems = []
    done_ds = set()
    for p in sorted((OUT_ROOT / "shap").glob("*/run_config.json")):
        cfg = json.load(open(p))
        if cfg.get("status") != "done":
            continue
        ds = cfg["dataset"]
        done_ds.add(ds)
        approx = bool(cfg.get("sampling_approx"))
        for fd in cfg["folds"]:
            if fd["risk_err"] > RISK_TOL:
                problems.append(f"{ds} fold {fd['fold']}: risk gate failed")
            if not approx and fd["additivity_resid"] > ADDITIVITY_TOL:
                problems.append(f"{ds} fold {fd['fold']}: additivity gate failed")
            if approx:
                print(f"  [sampled] {ds} fold {fd['fold']}: split_half_max_abs_diff="
                      f"{fd.get('split_half_max_abs_diff')} max_SE={fd.get('max_SE')} "
                      f"additivity_resid={fd.get('additivity_resid')}")
    for ds, _st in discover():
        if ds not in done_ds:
            cfg_path = OUT_ROOT / "shap" / ds / "run_config.json"
            if cfg_path.exists():
                cfg = json.load(open(cfg_path))
                problems.append(f"{ds}: not done ({cfg.get('status')} {cfg.get('reason', '')})")
            else:
                problems.append(f"{ds}: no shap output")
    print("verify:", "PASS" if not problems else "PROBLEMS")
    for p_ in problems:
        print("  -", p_)
    return 1 if problems else 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["compute", "merge", "verify", "all"])
    ap.add_argument("--datasets", default=None, help="comma-separated; default all")
    ap.add_argument("--workers", type=int, default=1)
    args = ap.parse_args()
    if args.mode in ("compute", "all"):
        code = compute(args)
        if code:
            sys.exit(code)
        merge_long_table(OUT_ROOT)
    elif args.mode == "merge":
        merge_long_table(OUT_ROOT)
    if args.mode == "verify":
        sys.exit(verify(args))


if __name__ == "__main__":
    main()
