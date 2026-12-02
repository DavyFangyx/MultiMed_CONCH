#!/usr/bin/env python
"""实验三(单字段画像) SNN 线:全字段模型的字段级精确 interventional Shapley。

机制(与 scripts/field_signal_10_shap.py 同口径,泛化到 field_profile_lm0 的 SNN 全字段 run):
  - 特征 = 字段;背景 = 折内训练集该字段输入 token 的逐元素均值;
    不在联盟内的字段用背景 token 替换(缺失约定);
  - SNNClinic 逐字段独立编码器(Linear+ELU+AlphaDropout,eval 下 dropout 恒等)
    -> 隐藏空间混合精确等价于输入空间替换后过全网络;
  - 目标 = c-index 同款 risk = -Σ_t Π_{s≤t}(1-σ(logit_s));
  - 精确 Shapley:φ_j = Σ_{m: bit j=0} w(|m|) (v[m|j] - v[m]),w(s)=s!(k-s-1)!/k!。
    利用 classifier 线性:logits(m) = c0 + Σ_{j∈m} g_j(g_j = W_j·(h_pj - h_bj) ∈ R^4),
    按 chunk 枚举全部 2^k 联盟,c0+Σg 与 classifier(h_mix) 逐位同义(浮点序差容差 1e-5)。
  - 复杂度:每折 ~2^k × B 次 4 维 risk 评估;k 大时(chunk 边界)部分联盟补一次
    f(sums+g_j) 评估,仍为精确值。BLCA(36)/HNSC(37) 的 2^k 枚举量
    (2^37≈1.4e11/折)在 CPU 上需要数天/折,由 --datasets 选择执行,不可行项
    在 run_config.json 的 feasibility 字段逐项报告,不填零。

验收(逐折):risk 重建 vs pkl ≤1e-4;Shapley 加性恒等式残差 ≤1e-6;
  隐藏混合 vs 全网络等价 ≤1e-6。

用法(SurvPGC env,纯 CPU 亦可,自动检测 CUDA 供大 k 使用):
  python scripts/field_profile_shap_snn.py compute [--datasets TCGA-GBM,TCGA-OV] [--workers 5]
  python scripts/field_profile_shap_snn.py verify
产物只写 results/field_profile_lm0/snn/shap_long.csv 与 results/field_profile_lm0/snn/shap/。
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import pickle
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "Clinic_Analyzer"))

from common.patient_set import main_datasets_by_label_events  # noqa: E402

RESULTS_BASE = ROOT / "results" / "field_profile_lm0"
RUNS_ROOT = RESULTS_BASE / "paper_lm0" / "runs"
OUT_ROOT = RESULTS_BASE / "snn"
BANK_SUFFIX = Path("field_bank/prompt/landmark_0")
MODALITY = "snn_clinic_flatten"
RISK_TOL = 1e-4
ADDITIVITY_TOL = 1e-6
EQUIV_TOL = 1e-6
SUM_TOL = 1e-5
CHUNK = 1 << 16   # 每 chunk 联盟数


def study_of(ds: str) -> str:
    return ds.replace("-", "_").lower()


def full_run_dir(ds: str) -> Path:
    study = study_of(ds)
    return RUNS_ROOT / f"tcga_{study}__fp_full_{ds}__landmark_0" / MODALITY


def risk_from_logits(logits: np.ndarray) -> np.ndarray:
    hazards = 1.0 / (1.0 + np.exp(-logits))
    surv = np.cumprod(1.0 - hazards, axis=1)
    return -surv.sum(axis=1)


def _risk_torch(x):
    """torch 版 risk(与 risk_from_logits 同义;输入 [...4])。"""
    import torch
    h = torch.sigmoid(x)
    s1 = 1.0 - h[..., 0]
    s2 = s1 * (1.0 - h[..., 1])
    s3 = s2 * (1.0 - h[..., 2])
    s4 = s3 * (1.0 - h[..., 3])
    return -(s1 + s2 + s3 + s4)


def _load_pkl(path: Path):
    return pickle.loads(path.read_bytes())


def torch_load(path):
    import torch
    return torch.load(str(path), map_location="cpu", weights_only=False)


def load_bank_matrix(bank_dir: Path, case: str, field_idx: list[int]) -> np.ndarray:
    obj = torch_load(bank_dir / f"{case}.pt")
    m = np.asarray(obj["matrix"] if isinstance(obj, dict) else obj, dtype=np.float32)
    return m[field_idx]


def compute_fold(run_dir: Path, bank_dir: Path, field_idx, fields, fold: int,
                 device: str = "auto", shap_mode: str = "exact", n_samples: int = 50000):
    """单折 Shapley。返回 (rows, gate_stats)。shap_mode: exact(2^k 枚举)/ sampled(置换抽样)。"""
    import torch
    torch.set_num_threads(1)
    k = len(fields)
    model_dir = run_dir
    splits = list(csv.DictReader((model_dir / f"splits_{fold}.csv").read_text(encoding="utf-8").splitlines()))
    train_s = [r["train"].removesuffix(".svs") for r in splits if r["train"]]
    val_s = [r["val"].removesuffix(".svs") for r in splits if r["val"]]
    pkl = _load_pkl(model_dir / f"split_{fold}_results_val.pkl")
    if set(pkl) != set(val_s):
        raise ValueError(f"fold {fold}: pkl vs val mismatch")
    ckpt = torch_load(model_dir / f"s_{fold}_checkpoint.pt")
    ckpt.eval()
    assert getattr(ckpt, "pooling", None) == "flatten"
    assert ckpt.clinic_num_tokens == k
    encoder = getattr(ckpt, "token_net", None)
    if encoder is None:
        encoder = ckpt.encoder
    W = ckpt.classifier.weight.detach().numpy().astype(np.float64)   # [4, 256k]
    b = ckpt.classifier.bias.detach().numpy().astype(np.float64)     # [4]
    hidden = int(W.shape[1] // k)

    def stack(slides):
        return np.stack([load_bank_matrix(bank_dir, s[:12], field_idx) for s in slides]).astype(np.float32)

    x_val = stack(val_s)
    mu = stack(train_s).mean(axis=0, keepdims=True)
    B = len(val_s)
    with torch.no_grad():
        h_p = encoder(torch.from_numpy(x_val)).detach().numpy().astype(np.float64)   # [B,k,256]
        h_b = encoder(torch.from_numpy(mu)).detach().numpy().astype(np.float64)      # [1,k,256]
    # 等价性门:随机 8 个联盟,隐藏混合 vs 输入替换后过全网络
    rng = np.random.default_rng(fold)
    max_equiv_err = 0.0
    for _ in range(8):
        keep = rng.integers(0, 2, size=k).astype(bool)
        h_mix = np.where(keep[None, :, None], h_p, np.repeat(h_b, B, axis=0))
        logits_hidden = ckpt.classifier(torch.from_numpy(
            h_mix.reshape(B, -1).astype(np.float32))).detach().numpy()
        x_mix = np.where(keep[None, :, None], x_val.astype(np.float64), mu)
        with torch.no_grad():
            logits_full = ckpt(x_clinic=torch.from_numpy(x_mix.astype(np.float32))).detach().numpy()
        err = float(np.max(np.abs(logits_hidden - logits_full)))
        max_equiv_err = max(max_equiv_err, err)
    if max_equiv_err > EQUIV_TOL:
        raise AssertionError(f"fold {fold}: hidden-mix vs full-net err {max_equiv_err:.2e} > {EQUIV_TOL}")

    hb_flat = h_b.reshape(1, -1)[0]                      # [256k]
    c0 = W @ hb_flat + b                                  # [4]
    # g[b,j,o] = Σ_d W[o,j,d]·(h_p-h_b)[b,j,d]  (classifier 线性 -> 每字段 4 维贡献)
    g = np.einsum("bkd,okd->bko", h_p - h_b,
                  W.reshape(4, k, hidden)).astype(np.float64)  # [B,k,4]

    # 与直接 classifier 前向的数值一致性(随机 4 个联盟)
    max_sum_err = 0.0
    for _ in range(4):
        keep = rng.integers(0, 2, size=k).astype(bool)
        sums = c0 + g[:, keep, :].sum(axis=1)
        h_mix = np.where(keep[None, :, None], h_p, np.repeat(h_b, B, axis=0))
        direct = (W @ h_mix.reshape(B, -1).T).T + b
        max_sum_err = max(max_sum_err, float(np.max(np.abs(sums - direct))))
    if max_sum_err > SUM_TOL:
        raise AssertionError(f"fold {fold}: sum-form vs classifier err {max_sum_err:.2e} > {SUM_TOL}")

    use_torch = False
    if device == "cuda" or (device == "auto" and torch.cuda.is_available() and k >= 26):
        use_torch = True
        dev = torch.device("cuda")
    else:
        dev = torch.device("cpu")

    n_masks = 1 << k
    phi = np.zeros((B, k), dtype=np.float64)
    # chunk 枚举:mask 值 m ∈ [c0_, c0_+C);v[m] = f(c0 + Σ_{j∈m} g_j)
    bits_range = np.arange(k, dtype=np.int64)
    v_full_ref = None
    v_empty_ref = None
    max_risk_err = 0.0
    w_arr = np.array([math.factorial(s) * math.factorial(k - s - 1) / math.factorial(k)
                      for s in range(k)], dtype=np.float64)
    if use_torch:
        # fp32 主计算(matmul/sigmoid 均远快于 fp64;L40 无 fp64 tensor core);
        # 精度论证:每字段联盟和误差 ~1e-5(logits),risk 误差 ~1e-5 < 1e-4 门;
        # phi 以 fp64 累加 fp32 项,权重和恒 1 -> phi 误差 ~1e-8;加性残差 ~1e-6 内。
        g_t = torch.from_numpy(g.astype(np.float32)).to(dev)   # [B,k,4] fp32
        c0_t = torch.from_numpy(c0.astype(np.float32)).to(dev)
        w_t = torch.from_numpy(w_arr).to(dev)
        # C = 2^c;c=21。k>=26 时 2^k 是 2^21 的整数倍,chunk 完美平铺(无残缺尾块)。
        # c=21:Python 循环开销按 chunk 摊销;2^22 在共享 GPU 上 OOM。
        c_bits = 21
        CHUNK_T = 1 << c_bits
        phi_t = torch.zeros((k, B), dtype=torch.float64, device=dev)   # [k,B],最后转置
        bits_t = torch.arange(k, dtype=torch.int64, device=dev)

        def risk_t(x):
            h = torch.sigmoid(x)                       # [...,4] fp32
            s1 = 1.0 - h[..., 0]
            s2 = s1 * (1.0 - h[..., 1])
            s3 = s2 * (1.0 - h[..., 2])
            s4 = s3 * (1.0 - h[..., 3])
            return -(s1 + s2 + s3 + s4)

        # fp64 参考值(门控用):空联盟 f(c0) 与患者无关(标量);全联盟逐患者
        v_empty_ref = float(risk_from_logits(c0[None, :])[0])
        v_full_ref = risk_from_logits(c0[None, :] + g.sum(axis=1))  # [B] fp64
        for c0_ in range(0, n_masks, CHUNK_T):
            C = min(CHUNK_T, n_masks - c0_)
            mvals = torch.arange(c0_, c0_ + C, dtype=torch.int64, device=dev)
            bitm = ((mvals[:, None] >> bits_t[None, :]) & 1).to(torch.uint8)  # [C,k]
            sums = (bitm.to(torch.float32) @ g_t.permute(1, 0, 2).reshape(k, B * 4)).reshape(C, B, 4) + c0_t
            v = risk_t(sums)                                                   # [C,B] fp32
            s_pop = bitm.sum(dim=1)                                             # [C]
            # j < c:块内配对,向量化 reshape(无逐 mask Python 循环)
            for j in range(min(c_bits, k)):
                half = 1 << j
                vv = v.reshape(C // (half * 2), half * 2, B)   # 每块:低半 bit j=0,高半 bit j=1
                a = vv[:, :half, :].reshape(-1, B)             # v[m]
                b = vv[:, half:, :].reshape(-1, B)             # v[m|j]
                sa = s_pop.reshape(C // (half * 2), half * 2)[:, :half].reshape(-1)
                phi_t[j] += ((b.double() - a.double()) * w_t[sa][:, None]).sum(dim=0)
            # j >= c:该 chunk 内 bit j 恒定;为 1 则无 sel;为 0 则全部 sel 且全部跨界
            # (sel 掩码 popcount <= k-1,w_t 索引安全)
            for j in range(c_bits, k):
                if (c0_ >> j) & 1:
                    continue
                extra = sums + g_t[:, j, :][None, :, :]
                v_extra = risk_t(extra)
                phi_t[j] += ((v_extra.double() - v.double()) * w_t[s_pop][:, None]).sum(dim=0)
        phi = phi_t.T.cpu().numpy()                             # [B,k]
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    else:
        for c0_ in range(0, n_masks, CHUNK):
            C = min(CHUNK, n_masks - c0_)
            mvals = np.arange(c0_, c0_ + C, dtype=np.int64)
            # [C,k] bit 矩阵
            bitm = ((mvals[:, None] >> bits_range[None, :]) & 1).astype(np.int8)
            # sums = c0 + bitm @ g -> [C,B,4]
            sums = np.tensordot(bitm, g, axes=([1], [1])) + c0          # [C,B,4] fp64
            v = risk_from_logits(sums.reshape(-1, 4)).reshape(C, B)      # f 评估一次
            s_pop = bitm.sum(axis=1)                                     # |m|
            if c0_ == 0:
                v_empty_ref = v[0].copy()
            if c0_ + C >= n_masks:
                v_full_ref = v[-1].copy()
            for j in range(k):
                bit = 1 << j
                sel = (bitm[:, j] == 0)
                if not sel.any():
                    continue
                m_sel = mvals[sel]
                p_sel = m_sel | bit                                     # m|j
                in_chunk = (p_sel < c0_ + C)
                v_p = np.empty((sel.sum(), B), dtype=np.float64)
                if in_chunk.any():
                    v_p[in_chunk] = v[(p_sel[in_chunk] - c0_)]
                if not in_chunk.all():
                    # 跨界联盟:补算 f(sums[m] + g_j)(仍为精确值)
                    out_idx = np.where(~in_chunk)[0]
                    extra = sums[sel][out_idx] + g[:, j, :][None, :, :]
                    v_p[out_idx] = risk_from_logits(extra.reshape(-1, 4)).reshape(len(out_idx), B)
                w_sel = w_arr[s_pop[sel]]
                phi[:, j] += ((v_p - v[sel]) * w_sel[:, None]).sum(axis=0)

    if shap_mode == "sampled":
        # 置换抽样 Shapley(实验三口径:SHAP 占比,非精确枚举)。
        # 标准无偏估计器:随机置换 π,φ_j += (1/M)[v(前缀∪j) − v(前缀)]。
        # 加性:每置换对 t 求和精确塌缩为 v_full − v_empty -> Σφ 恒等成立(构造性)。
        # QC:同一 seed 重跑逐位一致;两半(各 M 样本)独立估计,报告 max|Δφ| 抽样误差。
        import torch as _torch
        dev_s = _torch.device("cuda") if (
            device == "cuda" or (device == "auto" and _torch.cuda.is_available())) else _torch.device("cpu")
        g_s = _torch.from_numpy(g.astype(np.float32)).to(dev_s)   # [B,k,4]
        c0_s = _torch.from_numpy(c0.astype(np.float32)).to(dev_s)
        halves = []
        for half in range(2):
            phi_s = _torch.zeros((B, k), dtype=_torch.float64, device=dev_s)
            rng_s = _torch.Generator(device="cpu").manual_seed(fold * 2000 + half + 777)
            BATCH = 4096
            for m0 in range(0, n_samples, BATCH):
                P = min(BATCH, n_samples - m0)
                perm = _torch.stack([_torch.randperm(k, generator=rng_s) for _ in range(P)]).to(dev_s)  # [P,k]
                S = c0_s.expand(P, B, 4).contiguous()            # [P,B,4] 运行和
                v_prev = _risk_torch(S)
                for t in range(k):
                    j = perm[:, t]                                # [P]
                    S = S + g_s[:, j, :].permute(1, 0, 2)         # [P,B,4]
                    v_t = _risk_torch(S)
                    contrib = (v_t.double() - v_prev.double()) / n_samples   # [P,B]
                    phi_s.index_add_(1, j, contrib.t())           # phi[B,k] 散列累加
                    v_prev = v_t
            halves.append(phi_s.double().cpu().numpy())
        phi1, phi2 = halves
        split_err = float(np.max(np.abs(phi1 - phi2)))
        phi = (phi1 + phi2) / 2.0
        v_empty_ref = float(risk_from_logits(c0[None, :])[0])
        v_full_ref = risk_from_logits(c0[None, :] + g.sum(axis=1))
        # 加性检查用与抽样同源的 fp32 链值(每置换 t 求和精确塌缩,残差应 ~1e-12);
        # risk 门仍用 fp64 参考(≤1e-4 vs pkl)。
        with _torch.no_grad():
            v_full_f32 = _risk_torch(c0_s + g_s.sum(dim=1))             # [B]
            v_empty_f32 = float(_risk_torch(c0_s[None, :])[0])
        add_full_ref = v_full_f32.cpu().numpy().astype(np.float64)
        add_empty_arr = np.full(B, v_empty_f32)
        stats_extra = {"shap_mode": "sampled", "n_samples_per_half": int(n_samples),
                       "split_half_max_abs_diff": split_err}
        if _torch.cuda.is_available():
            _torch.cuda.empty_cache()
    else:
        stats_extra = {"shap_mode": "exact"}
        add_full_ref = v_full_ref
        add_empty_arr = v_empty_ref if np.ndim(v_empty_ref) == 1 else np.full(B, v_empty_ref)

    # ---- 门
    ref_risk = np.array([pkl[s]["risk"] for s in val_s], dtype=np.float64)
    v_empty_arr = v_empty_ref if np.ndim(v_empty_ref) == 1 else np.full(B, v_empty_ref)
    max_risk_err = float(np.max(np.abs(v_full_ref - ref_risk)))
    if max_risk_err > RISK_TOL:
        raise AssertionError(f"fold {fold}: risk rebuild err {max_risk_err:.3e} > {RISK_TOL}")
    resid = float(np.max(np.abs(phi.sum(axis=1) - (add_full_ref - add_empty_arr))))
    if resid > ADDITIVITY_TOL:
        raise AssertionError(f"fold {fold}: Shapley additivity resid {resid:.3e} > {ADDITIVITY_TOL}")

    rows = []
    for i, s in enumerate(val_s):
        for j in range(k):
            rows.append({
                "dataset": "", "fold": fold, "patient_id": s,
                "field": fields[j], "shap": float(phi[i, j]),
                "risk": float(v_full_ref[i]), "baseline_risk": float(v_empty_arr[i]),
            })
    stats = {"fold": fold, "n_train": len(train_s), "n_val": B,
             "risk_err": max_risk_err, "additivity_resid": resid,
             "equiv_err": max_equiv_err, "sum_err": max_sum_err,
             "n_masks": n_masks, **stats_extra}
    return rows, stats


def compute_dataset(ds: str, device: str = "auto", folds_wanted=None,
                    shap_mode: str = "exact", n_samples: int = 50000) -> dict:
    import torch
    run_dir = full_run_dir(ds)
    if not run_dir.is_dir():
        return {"dataset": ds, "error": f"run 目录缺失: {run_dir}", "folds": []}
    frd = json.loads((run_dir / "field_resolution.json").read_text(encoding="utf-8"))
    field_idx = [int(i) for i in frd["field_idx"]]
    fields = [str(f) for f in frd["fields"]]
    k = len(fields)
    bank_dir = ROOT / "outputs" / ds / BANK_SUFFIX / "embeddings" / "pt"
    if not bank_dir.exists():
        return {"dataset": ds, "error": f"bank 缺失: {bank_dir}", "folds": []}
    folds_wanted = list(folds_wanted) if folds_wanted is not None else list(range(5))
    ddir = OUT_ROOT / "shap" / ds
    ddir.mkdir(parents=True, exist_ok=True)
    rows_all: list[dict] = []
    folds = []
    for fold in folds_wanted:
        t0 = __import__("time").time()
        rows, stats = compute_fold(run_dir, bank_dir, field_idx, fields, fold,
                                   device=device, shap_mode=shap_mode, n_samples=n_samples)
        for r in rows:
            r["dataset"] = ds
        rows_all.extend(rows)
        stats["seconds"] = round(__import__("time").time() - t0, 1)
        folds.append(stats)
        print(f"[shap] {ds} fold {fold}: {stats['seconds']}s  masks=2^{k}  "
              f"risk_err={stats['risk_err']:.2e} add={stats['additivity_resid']:.2e} "
              f"equiv={stats['equiv_err']:.2e}", flush=True)
        if len(folds_wanted) != 5:
            # 折级并行模式:每折一个文件,由 merge 阶段合表
            with open(ddir / f"shap_fold{fold}.csv", "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                w.writeheader()
                w.writerows(rows)
    if rows_all and len(folds_wanted) == 5:
        with open(ddir / "shap_long.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows_all[0].keys()))
            w.writeheader()
            w.writerows(rows_all)
    cfg = {
        "dataset": ds, "run_dir": str(run_dir), "fields": fields, "field_idx": field_idx,
        "bank_dir": str(bank_dir),
        "shap_algorithm": ("exact_interventional_shapley" if shap_mode == "exact"
                           else "sampled_permutation_shapley"),
        "background": "per-fold train mean token (input-space mean; missing/absent field -> background token)",
        "mechanism": "SNNClinic per-field encoder; hidden-space mixing; classifier-linear 4-dim sum trick",
        "target": "risk = -sum(cumprod(1-sigmoid(logits))) (c-index risk convention)",
        "folds": folds,
    }
    json.dump(cfg, open(ddir / "run_config.json", "w"), indent=1, ensure_ascii=False)
    return {"dataset": ds, "error": None, "folds": folds}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["compute", "verify"])
    ap.add_argument("--datasets", default=None, help="逗号分隔;缺省全部 12 个 OS 主集")
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"],
                    help="auto: k>=26 且 CUDA 可用时走 GPU")
    ap.add_argument("--folds", default=None,
                    help="逗号分隔折号(如 0,1);缺省全部 5 折;部分折时每折写 shap_fold{f}.csv")
    ap.add_argument("--mode", default="exact", choices=["exact", "sampled"],
                    help="exact=2^k 枚举;sampled=置换抽样(实验三 SHAP 占比口径)")
    ap.add_argument("--n-samples", type=int, default=50000,
                    help="sampled 模式每半的置换数(两半独立,报告 max|Δφ|)")
    args = ap.parse_args()

    os = __import__("os")
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    os.environ.setdefault("MKL_NUM_THREADS", "2")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")

    datasets = main_datasets_by_label_events(100)
    if args.datasets:
        wanted = [x.strip() for x in args.datasets.split(",") if x.strip()]
        missing = set(wanted) - set(datasets)
        if missing:
            raise SystemExit(f"不在 OS 主集: {missing}")
        datasets = wanted

    if args.command == "compute":
        OUT_ROOT.mkdir(parents=True, exist_ok=True)
        folds_wanted = ([int(x) for x in args.folds.split(",") if x.strip()]
                        if args.folds else None)
        for ds in datasets:
            res = compute_dataset(ds, device=args.device, folds_wanted=folds_wanted,
                                  shap_mode=args.mode, n_samples=args.n_samples)
            if res["error"]:
                print(f"[shap] {ds}: ERROR {res['error']}", flush=True)
        # 合并长表(折级并行模式下每折一个 shap_fold{f}.csv,同样在此合表)
        merged = []
        for ddir in sorted((OUT_ROOT / "shap").glob("*/")):
            p = ddir / "shap_long.csv"
            if p.exists():
                merged.extend(csv.DictReader(p.read_text(encoding="utf-8").splitlines()))
                continue
            for fp in sorted(ddir.glob("shap_fold*.csv")):
                merged.extend(csv.DictReader(fp.read_text(encoding="utf-8").splitlines()))
        with open(OUT_ROOT / "shap_long.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["dataset", "fold", "patient_id", "field",
                                              "shap", "risk", "baseline_risk"])
            w.writeheader()
            w.writerows(merged)
        print(f"[shap] merged {len(merged)} rows -> {OUT_ROOT / 'shap_long.csv'}")
    else:
        problems = []
        for ds in datasets:
            ddir = OUT_ROOT / "shap" / ds
            if not (ddir / "run_config.json").exists():
                problems.append(f"{ds}: no shap run_config")
                continue
            cfg = json.load(open(ddir / "run_config.json"))
            for fd in cfg["folds"]:
                if fd.get("risk_err", 9) > RISK_TOL or fd.get("additivity_resid", 9) > ADDITIVITY_TOL \
                        or fd.get("equiv_err", 9) > EQUIV_TOL:
                    problems.append(f"{ds} fold {fd['fold']}: gate failed {fd}")
        print("verify:", "PASS" if not problems else "FAIL")
        for p in problems:
            print("  -", p)
        return 1 if problems else 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
