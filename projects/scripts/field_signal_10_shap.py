#!/usr/bin/env python
"""字段实验 10 (Part A + B1)：贪婪子集字段级精确 Shapley 归因。

用 SurvPGC env python 运行，纯 CPU：
  /data/fangyuxuan/miniconda3/envs/SurvPGC/bin/python scripts/field_signal_10_shap.py compute [--datasets DS1,DS2] [--workers N]
  /data/fangyuxuan/miniconda3/envs/SurvPGC/bin/python scripts/field_signal_10_shap.py summarize
  /data/fangyuxuan/miniconda3/envs/SurvPGC/bin/python scripts/field_signal_10_shap.py plots
  /data/fangyuxuan/miniconda3/envs/SurvPGC/bin/python scripts/field_signal_10_shap.py verify

设计口径见 experiments/Exp01_临床字段效应与癌种差异/Exp01-ext07_SHAP字段贡献归因.md。产物只写 results/field_signal/Exp02_field_selection/ext01_shap/。
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "Clinic_Analyzer"))

RESULTS_ROOT = PROJECT_ROOT / "results"
OUTPUTS_ROOT = PROJECT_ROOT / "outputs"
EXP_DIR = RESULTS_ROOT / "field_signal" / 'Exp02_field_selection/ext01_shap'
SEARCH_BASE = RESULTS_ROOT / "greedy_lm0" / "search"
PAPER_LM0_RUNS = RESULTS_ROOT / "paper_lm0" / "runs"
LABELS_DIR = RESULTS_ROOT / "labels"
BANK_SUFFIX = Path("field_bank/prompt/landmark_0")

RISK_TOL = 1e-4          # risk 重建 vs 官方 pkl 容差（实测 2.4e-7）
ADDITIVITY_TOL = 1e-6    # Shapley 加性恒等式残差容差
N_BOOT = 2000


# ---------------------------------------------------------------- discovery

def discover_datasets(require_run: bool = True) -> list[dict]:
    out = []
    for agg in sorted(SEARCH_BASE.glob("*/mlp_clinic_flatten/aggregate.json")):
        d = json.load(open(agg))
        sr = d["seed_results"][0]
        dataset = d["dataset"]
        study = dataset.replace("-", "_").lower()
        run_dirs = sorted(PAPER_LM0_RUNS.glob(f"{study}__greedy_lm0*landmark_0*"))
        if not run_dirs:
            if require_run:
                raise FileNotFoundError(f"no paper_lm0 run dir for {dataset}")
            out.append({
                "dataset": dataset,
                "run_dir": None,
                "fields": sr["fields"],
                "recommended_subset": sr["recommended_subset"],
                "cv_c_mean": sr["cv_c_mean"],
                "seed_dir": Path(sr["seed_dir"]),
            })
            continue
        out.append({
            "dataset": dataset,
            "run_dir": run_dirs[0],
            "fields": sr["fields"],
            "recommended_subset": sr["recommended_subset"],
            "cv_c_mean": sr["cv_c_mean"],
            "seed_dir": Path(sr["seed_dir"]),
        })
    return out


def load_bank_matrix(bank_dir: Path, case: str, field_idx: list[int]) -> np.ndarray:
    obj = torch_load(str(bank_dir / f"{case}.pt"))
    m = np.asarray(obj["matrix"], dtype=np.float32)
    return m[field_idx]


def torch_load(path: str):
    import torch
    return torch.load(path, map_location="cpu", weights_only=False)


# ---------------------------------------------------------------- shap core

def risk_from_logits(logits: np.ndarray) -> np.ndarray:
    """risk = -Σ_t Π_{s≤t} (1-σ(logit_s))，与 c-index 口径一致。logits: [B, 4]."""
    hazards = 1.0 / (1.0 + np.exp(-logits))
    surv = np.cumprod(1.0 - hazards, axis=1)
    return -surv.sum(axis=1)


def exact_shapley(v: np.ndarray, k: int) -> np.ndarray:
    """v: [2^k, B] 全部联盟风险。返回 φ: [B, k] 精确 interventional Shapley。

    背景 = 折内训练均值 token（v[0] = f(背景)）；φ_j = Σ_{S⊆N\\{j}} w(|S|)(v[S∪{j}]−v[S])。
    """
    import math
    n_masks = 1 << k
    assert v.shape[0] == n_masks
    B = v.shape[1]
    weights = [math.factorial(s) * math.factorial(k - s - 1) / math.factorial(k) for s in range(k)]
    phi = np.zeros((B, k), dtype=np.float64)
    for j in range(k):
        bit = 1 << j
        acc = np.zeros(B, dtype=np.float64)
        for mask in range(n_masks):
            if mask & bit:
                continue
            s = bin(mask).count("1")
            acc += weights[s] * (v[mask | bit] - v[mask])
        phi[:, j] = acc
    return phi


def compute_dataset(ds: dict, out_root: Path):
    import torch
    dataset = ds["dataset"]
    run_dir = Path(ds["run_dir"])
    model_dir = run_dir / "mlp_clinic_flatten"
    frd = json.load(open(model_dir / "field_resolution.json"))
    field_idx = [int(i) for i in frd["field_idx"]]
    fields = [str(f) for f in frd["fields"]]
    k = len(fields)
    bank_dir = OUTPUTS_ROOT / dataset / BANK_SUFFIX / "embeddings" / "pt"
    if not bank_dir.exists():
        raise FileNotFoundError(f"bank dir missing: {bank_dir}")
    ddir = out_root / dataset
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
            raise ValueError(f"{dataset} fold {fold}: train/val slide overlap")
        if len(train_slides) != len(set(train_slides)) or len(val_slides) != len(set(val_slides)):
            raise ValueError(f"{dataset} fold {fold}: duplicate slides in splits")

        pkl = _load_pkl(model_dir / f"split_{fold}_results_val.pkl")
        if set(pkl) != set(val_slides):
            missing = set(val_slides) - set(pkl)
            extra = set(pkl) - set(val_slides)
            raise ValueError(f"{dataset} fold {fold}: pkl vs val mismatch missing={len(missing)} extra={len(extra)}")
        val_order = val_slides

        ckpt = torch_load(str(model_dir / f"s_{fold}_checkpoint.pt"))
        ckpt.eval()
        assert ckpt.pooling == "flatten" and ckpt.clinic_num_tokens == k
        assert ckpt.classifier.out_features == 4

        def stack(slides):
            mats = [load_bank_matrix(bank_dir, s[:12], field_idx) for s in slides]
            return np.stack(mats).astype(np.float32)

        x_val = stack(val_order)
        x_train = stack(train_slides)
        mu = x_train.mean(axis=0, keepdims=True)  # [1, k, 512]

        with torch.no_grad():
            h_p = ckpt.token_net(torch.from_numpy(x_val))         # [B, k, 128]
            h_b = ckpt.token_net(torch.from_numpy(mu))            # [1, k, 128]
            n_masks = 1 << k
            B = len(val_order)
            v = np.zeros((n_masks, B), dtype=np.float64)
            hb = h_b.expand(B, -1, -1).numpy()
            hp = h_p.numpy()
            for mask in range(n_masks):
                keep = np.array([(mask >> j) & 1 for j in range(k)], dtype=bool)
                h = np.where(keep[None, :, None], hp, hb)
                logits = ckpt.classifier(torch.from_numpy(h.reshape(B, -1))).numpy()
                v[mask] = risk_from_logits(logits)

        ref_risk = np.array([pkl[s]["risk"] for s in val_order], dtype=np.float64)
        risk_err = float(np.max(np.abs(v[n_masks - 1] - ref_risk)))
        if risk_err > RISK_TOL:
            raise AssertionError(f"{dataset} fold {fold}: risk rebuild err {risk_err:.3e} > {RISK_TOL}")

        phi = exact_shapley(v, k)
        resid = float(np.max(np.abs(phi.sum(axis=1) - (v[n_masks - 1] - v[0]))))
        if resid > ADDITIVITY_TOL:
            raise AssertionError(f"{dataset} fold {fold}: Shapley additivity resid {resid:.3e} > {ADDITIVITY_TOL}")

        for i, s in enumerate(val_order):
            rec = pkl[s]
            for j in range(k):
                rows.append({
                    "dataset": dataset, "fold": fold, "patient_id": s,
                    "censorship": int(rec["censorship"]), "time": float(rec["time"]),
                    "risk": float(v[n_masks - 1][i]), "baseline_risk": float(v[0][i]),
                    "field": fields[j], "shap": float(phi[i, j]), "abs_shap": float(abs(phi[i, j])),
                })
        n_events = sum(1 for s in val_order if pkl[s]["censorship"] == 0.0)
        per_fold.append({
            "fold": fold, "n_train": len(train_slides), "n_val": len(val_order),
            "n_events": n_events, "risk_err": risk_err, "additivity_resid": resid,
        })

    # ---- write artifacts
    with open(ddir / "shap_long.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    config = {
        "dataset": dataset,
        "run_dir": str(run_dir),
        "fields": fields,
        "field_idx": field_idx,
        "bank_dir": str(bank_dir),
        "cv_c_mean": ds["cv_c_mean"],
        "shap_algorithm": "exact_interventional_shapley",
        "background": "per-fold train mean token (mean of INPUT tokens, network applied after substitution)",
        "masking": "field token replaced by background token when absent from coalition",
        "target": "risk = -sum(cumprod(1-sigmoid(logits))) (c-index risk convention)",
        "n_boot": N_BOOT,
        "folds": per_fold,
        "bank_sha256": _sha256_first(bank_dir),
        "field_resolution_sha256": _sha256_file(model_dir / "field_resolution.json"),
    }
    json.dump(config, open(ddir / "run_config.json", "w"), indent=1, ensure_ascii=False)
    return ddir


def _load_pkl(path: Path):
    import pickle
    return pickle.load(open(path, "rb"))


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _sha256_first(dir_: Path) -> str:
    p = sorted(Path(dir_).glob("*.pt"))[0]
    return _sha256_file(p)


# ---------------------------------------------------------------- summarize

def load_all_shap(out_root: Path, datasets=None):
    frames = []
    for ddir in sorted(out_root.glob("*/")):
        if not (ddir / "shap_long.csv").exists():
            continue
        ds = ddir.name
        if datasets and ds not in datasets:
            continue
        for r in csv.DictReader(open(ddir / "shap_long.csv")):
            r["fold"] = int(r["fold"])
            r["censorship"] = int(r["censorship"])
            for c in ("time", "risk", "baseline_risk", "shap", "abs_shap"):
                r[c] = float(r[c])
            frames.append(r)
    return frames


def _bootstrap_ci(stat_fn, strat_rows, rng_seed=0):
    """患者级分层 bootstrap：按 (fold, censorship) 分层，组内放回抽样至原人数。

    stat_fn(strata: dict[(fold,cens)] -> np.ndarray of rows) -> scalar。
    返回 (lo, hi)，numpy.quantile(method='linear')，2.5%/97.5%。
    """
    strata = {}
    for r in strat_rows:
        strata.setdefault((int(r["fold"]), int(r["censorship"])), []).append(r)
    keys = sorted(strata)
    sizes = {k: len(strata[k]) for k in keys}
    rng = np.random.default_rng(rng_seed)
    samples = np.empty(N_BOOT)
    for b in range(N_BOOT):
        resampled = []
        for k in keys:
            idx = rng.integers(0, sizes[k], size=sizes[k])
            g = strata[k]
            resampled.extend(g[i] for i in idx)
        samples[b] = stat_fn(resampled)
    return float(np.quantile(samples, 0.025, method="linear")), float(np.quantile(samples, 0.975, method="linear"))


def _rows_by_field(rows):
    by = {}
    for r in rows:
        by.setdefault(r["field"], []).append(r)
    return by


def summarize(out_root: Path):
    rows = load_all_shap(out_root)
    if not rows:
        raise SystemExit("no shap_long.csv found; run compute first")
    by_ds = {}
    for r in rows:
        by_ds.setdefault(r["dataset"], []).append(r)

    summary_rows, pair_rows = [], []
    for dataset in sorted(by_ds):
        ds_rows = by_ds[dataset]
        n_pat = len({(r["fold"], r["patient_id"]) for r in ds_rows})
        n_events = len({(r["fold"], r["patient_id"]) for r in ds_rows if r["censorship"] == 0})
        by_field = _rows_by_field(ds_rows)
        fields = sorted(by_field, key=lambda f: -np.mean([r["abs_shap"] for r in by_field[f]]))

        stats = {}
        for f in fields:
            frows = by_field[f]
            mean_abs = float(np.mean([r["abs_shap"] for r in frows]))
            mean_shap = float(np.mean([r["shap"] for r in frows]))
            def mabs(rs): return float(np.mean([r["abs_shap"] for r in rs]))
            def mshp(rs): return float(np.mean([r["shap"] for r in rs]))
            lo_a, hi_a = _bootstrap_ci(mabs, frows)
            lo_s, hi_s = _bootstrap_ci(mshp, frows)
            stats[f] = {
                "mean_abs": mean_abs, "mean_shap": mean_shap,
                "mean_abs_lo": lo_a, "mean_abs_hi": hi_a,
                "mean_shap_lo": lo_s, "mean_shap_hi": hi_s,
            }
        total_abs = sum(stats[f]["mean_abs"] for f in fields)
        for f in fields:
            s = stats[f]
            def share(rs):
                byf = _rows_by_field(rs)
                tot = sum(np.mean([x["abs_shap"] for x in byf[ff]]) for ff in fields)
                return float(np.mean([x["abs_shap"] for x in byf[f]]) / tot)
            lo, hi = _bootstrap_ci(share, ds_rows)
            summary_rows.append({
                "dataset": dataset, "field": f,
                "mean_abs_shap": s["mean_abs"], "share": s["mean_abs"] / total_abs,
                "mean_shap": s["mean_shap"],
                "mean_abs_ci_lo": s["mean_abs_lo"], "mean_abs_ci_hi": s["mean_abs_hi"],
                "mean_shap_ci_lo": s["mean_shap_lo"], "mean_shap_ci_hi": s["mean_shap_hi"],
                "share_ci_lo": lo, "share_ci_hi": hi,
                "n_patients": n_pat, "n_events": n_events,
            })
        for a_i in range(len(fields)):
            for b_i in range(a_i + 1, len(fields)):
                fa, fb = fields[a_i], fields[b_i]
                pair_rows_all = [r for r in ds_rows if r["field"] in (fa, fb)]
                def pair_diff(rs):
                    a = {r["patient_id"]: r["abs_shap"] for r in rs if r["field"] == fa}
                    b = {r["patient_id"]: r["abs_shap"] for r in rs if r["field"] == fb}
                    common = sorted(set(a) & set(b))
                    return float(np.mean([a[p] - b[p] for p in common]))
                lo, hi = _bootstrap_ci(pair_diff, pair_rows_all)
                point = pair_diff(pair_rows_all)
                pair_rows.append({
                    "dataset": dataset, "field_a": fa, "field_b": fb,
                    "diff_mean_abs": point, "ci_lo": lo, "ci_hi": hi,
                })

    with open(out_root / "field_summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        w.writeheader(); w.writerows(summary_rows)
    with open(out_root / "pairwise_diff.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(pair_rows[0].keys()))
        w.writeheader(); w.writerows(pair_rows)

    _appendix_gain_vs_shap(out_root, summary_rows)
    return summary_rows


# ---------------------------------------------------------------- appendix

def _reconstruct_greedy_path(dataset: str, recommended: list[str], cv_c_mean: float) -> list[tuple[str, float, float]] | None:
    """从 evaluations.jsonl 按轮次重建贪婪选择路径。

    返回 [(field, prefix_cv_c, gain), ...]（选择顺序）；jsonl 覆盖不全或终值与
    cv_c_mean 对不上时返回 None。jsonl 中同一子集多次提议时取最大 cv_c_mean。
    """
    evals = SEARCH_BASE / dataset / "mlp_clinic_flatten" / "seed_0" / "evaluations.jsonl"
    if not evals.exists():
        return None
    recs = [json.loads(l) for l in open(evals) if l.strip()]
    best = {}
    for r in recs:
        c = r.get("cv_c_mean")
        if c is None or not r.get("subset"):
            continue
        key = frozenset(r["subset"])
        if key not in best or c > best[key]:
            best[key] = c
    path: list[tuple[str, float, float]] = []
    cur: frozenset = frozenset()
    prev_c = 0.5
    for round_ in range(1, len(recommended) + 1):
        cands = [(s, c) for s, c in best.items() if len(s) == round_ and cur <= s]
        if not cands:
            return None
        sel, c = max(cands, key=lambda sc: sc[1])
        new = sel - cur
        if len(new) != 1:
            return None
        fld = next(iter(new))
        path.append((fld, c, c - prev_c))
        cur = sel
        prev_c = c
    if cur != frozenset(recommended) or abs(prev_c - cv_c_mean) > 1e-6:
        return None
    return path


def _appendix_gain_vs_shap(out_root: Path, summary_rows):
    """附录：贪婪逐步增益 ΔC vs SHAP share。增益按轮次从 evaluations.jsonl 重建。"""
    share_by = {(r["dataset"], r["field"]): r for r in summary_rows}
    rows = []
    for ds in discover_datasets():
        dataset = ds["dataset"]
        path = _reconstruct_greedy_path(dataset, ds["recommended_subset"], ds["cv_c_mean"])
        if path is None:
            for fld in ds["recommended_subset"]:
                rows.append({"dataset": dataset, "field": fld, "step": None,
                             "prefix_cv_c": None, "gain_delta_c": None,
                             "shap_share": share_by.get((dataset, fld), {}).get("share")})
            continue
        for step, (fld, c, gain) in enumerate(path, 1):
            rows.append({"dataset": dataset, "field": fld, "step": step,
                         "prefix_cv_c": c, "gain_delta_c": gain,
                         "shap_share": share_by.get((dataset, fld), {}).get("share")})
    with open(out_root / "appendix_gain_vs_shap.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)


# ---------------------------------------------------------------- L1: frozen LOO deletion (Exp01-ext07 附录 B)

def _cindex(ev, times, risk):
    from sksurv.metrics import concordance_index_censored
    if len(np.unique(np.round(risk.astype(np.float64), 12))) < 2:
        return 0.5
    return float(concordance_index_censored(ev.astype(bool), times, risk, tied_tol=1e-8)[0])


def _loo_fold_risks(run_dir: Path, bank_dir: Path, field_idx, k):
    """逐折计算全部 2^k 联盟的 val risk（与 SHAP 同一隐藏空间混合机制）。"""
    import torch
    model_dir = run_dir / "mlp_clinic_flatten"
    out = []
    for fold in range(5):
        splits = list(csv.reader(open(model_dir / f"splits_{fold}.csv")))
        hdr = splits[0]
        ti, vi = hdr.index("train"), hdr.index("val")
        train_s = [r[ti].removesuffix(".svs") for r in splits[1:] if r[ti]]
        val_s = [r[vi].removesuffix(".svs") for r in splits[1:] if r[vi]]
        pkl = _load_pkl(model_dir / f"split_{fold}_results_val.pkl")
        ckpt = torch_load(str(model_dir / f"s_{fold}_checkpoint.pt"))
        ckpt.eval()

        def stack(ss):
            return np.stack([np.asarray(torch_load(str(bank_dir / f"{s[:12]}.pt"))["matrix"],
                                        dtype=np.float32)[field_idx] for s in ss])
        xv = stack(val_s)
        mu = stack(train_s).mean(axis=0, keepdims=True)
        with torch.no_grad():
            hp = ckpt.token_net(torch.from_numpy(xv)).detach().numpy()
            hb = ckpt.token_net(torch.from_numpy(mu)).detach().numpy()
        B = len(val_s)
        v = np.zeros((1 << k, B), dtype=np.float64)
        hb_rep = np.repeat(hb, B, axis=0)
        for mask in range(1 << k):
            keep = np.array([(mask >> j) & 1 for j in range(k)], dtype=bool)
            h = np.where(keep[None, :, None], hp, hb_rep)
            with torch.no_grad():
                logits = ckpt.classifier(torch.from_numpy(h.reshape(B, -1))).detach().numpy()
            v[mask] = risk_from_logits(logits)
        times = np.array([pkl[s]["time"] for s in val_s])
        ev = np.array([1 - pkl[s]["censorship"] for s in val_s], dtype=bool)
        out.append((v, times, ev))
    return out


def _loo_bootstrap(fold_data, full_mask, del_mask, n_boot=N_BOOT, seed=0):
    """患者级分层 bootstrap（05 口径）：折内按事件状态分组放回抽样，逐折重算 C 差再平均。"""
    rng = np.random.default_rng(seed)
    groups = []
    for (v, times, ev) in fold_data:
        groups.append((np.where(ev)[0], np.where(~ev)[0]))
    samples = np.empty(n_boot)
    for b in range(n_boot):
        deltas = []
        for f, (v, times, ev) in enumerate(fold_data):
            ev_i, cen_i = groups[f]
            sel = np.concatenate([
                ev_i[rng.integers(0, len(ev_i), len(ev_i))],
                cen_i[rng.integers(0, len(cen_i), len(cen_i))],
            ])
            cf = _cindex(ev[sel], times[sel], v[full_mask][sel])
            cd = _cindex(ev[sel], times[sel], v[del_mask][sel])
            deltas.append(cf - cd)
        samples[b] = float(np.mean(deltas))
    return (float(np.quantile(samples, 0.025, method="linear")),
            float(np.quantile(samples, 0.975, method="linear")))


def loo_frozen(out_root: Path, datasets=None):
    """L1 冻结删除：把字段 j 的 token 换成折内均值背景，重算 val c-index。

    产出 loo_frozen.csv（dataset/field/C_full/C_del/dC_del/95% CI）
    与 loo_corr.csv（逐癌种 Spearman：dC_del vs SHAP share / vs 前进增益）。
    """
    rows = []
    for ds in discover_datasets(require_run=False):
        dataset = ds["dataset"]
        if datasets and dataset not in datasets:
            continue
        run_dir = ds.get("run_dir")
        if run_dir is None or not (Path(run_dir) / "mlp_clinic_flatten").exists():
            print(f"[loo] skip {dataset}: no paper_lm0 run dir (待重训)")
            continue
        model_dir = Path(run_dir) / "mlp_clinic_flatten"
        frd = json.load(open(model_dir / "field_resolution.json"))
        field_idx = [int(i) for i in frd["field_idx"]]
        fields = [str(f) for f in frd["fields"]]
        k = len(fields)
        bank_dir = OUTPUTS_ROOT / dataset / BANK_SUFFIX / "embeddings" / "pt"
        fold_data = _loo_fold_risks(Path(run_dir), bank_dir, field_idx, k)
        full_mask = (1 << k) - 1
        c_full_folds = [_cindex(ev, t, v[full_mask]) for (v, t, ev) in fold_data]
        c_full = float(np.mean(c_full_folds))
        for j in range(k):
            del_mask = full_mask ^ (1 << j)
            c_del_folds = [_cindex(ev, t, v[del_mask]) for (v, t, ev) in fold_data]
            c_del = float(np.mean(c_del_folds))
            lo, hi = _loo_bootstrap(fold_data, full_mask, del_mask)
            rows.append({
                "dataset": dataset, "field": fields[j],
                "c_full": c_full, "c_del": c_del, "dC_del": c_full - c_del,
                "ci_lo": lo, "ci_hi": hi, "k": k,
            })
        print(f"[loo] {dataset}: C_full={c_full:.4f}")
    with open(out_root / "loo_frozen.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)

    _loo_corr(out_root, rows)


def _loo_corr(out_root: Path, loo_rows):
    from scipy.stats import spearmanr
    share = {(r["dataset"], r["field"]): float(r["share"])
             for r in csv.DictReader(open(out_root / "field_summary.csv"))}
    gain = {}
    for r in csv.DictReader(open(out_root / "appendix_gain_vs_shap.csv")):
        if r["gain_delta_c"] not in ("", None):
            gain[(r["dataset"], r["field"])] = float(r["gain_delta_c"])
    by_ds = {}
    for r in loo_rows:
        by_ds.setdefault(r["dataset"], []).append(r)
    corr_rows = []
    for ds in sorted(by_ds):
        rr = sorted(by_ds[ds], key=lambda r: -r["dC_del"])
        dC = [r["dC_del"] for r in rr]
        sh = [share[(ds, r["field"])] for r in rr]
        gn = [gain.get((ds, r["field"]), np.nan) for r in rr]
        rho_sh = float(spearmanr(dC, sh).statistic) if len(dC) > 2 else np.nan
        rho_gn = float(spearmanr(dC, [g for g in gn if not np.isnan(g)]).statistic) if sum(~np.isnan(gn)) > 2 else np.nan
        corr_rows.append({"dataset": ds, "k": len(rr), "rho_dCdel_vs_share": rho_sh,
                          "rho_dCdel_vs_gain": rho_gn})
    with open(out_root / "loo_corr.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(corr_rows[0].keys()))
        w.writeheader(); w.writerows(corr_rows)
    _loo_scatter(out_root, by_ds, share, gain)


def _loo_scatter(out_root: Path, by_ds, share, gain):
    import matplotlib.pyplot as plt
    _setup_mpl()
    ds_list = sorted(by_ds)
    n = len(ds_list)
    ncols = 4
    nrows = (n + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.1 * ncols, 2.5 * nrows), dpi=150)
    axes = np.atleast_1d(axes).ravel()
    for ax, ds in zip(axes, ds_list):
        rr = by_ds[ds]
        xs = [share[(ds, r["field"])] * 100 for r in rr]
        ys = [r["dC_del"] for r in rr]
        ax.scatter(xs, ys, s=16, color="#2a78d6", alpha=0.75, linewidths=0)
        for r, x, y in zip(rr, xs, ys):
            ax.text(x, y, SHORT.get(r["field"], r["field"].split("[].")[-1]),
                    fontsize=5.5, ha="left", va="bottom", color="#52514e")
        ax.axhline(0, color="#c3c2b7", linewidth=0.8)
        ax.set_xlabel("SHAP share (%)", fontsize=7)
        ax.set_ylabel("ΔC_del", fontsize=7)
        ax.set_title(ds.replace("TCGA_", "TCGA-"), fontsize=8)
        ax.tick_params(labelsize=6)
        ax.grid(True, color="#e1e0d9", linewidth=0.5)
    for ax in axes[n:]:
        ax.axis("off")
    fig.suptitle("L1 冻结删除 dC_del vs SHAP share (逐癌种; 标签=字段短名)", fontsize=10)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(out_root / "loo_scatter.png")
    plt.close(fig)


# ---------------------------------------------------------------- plots

SHORT = {
    "demographic.age_at_index": "age",
    "demographic.days_to_birth": "days_to_birth",
    "demographic.race": "race",
    "demographic.sex_at_birth": "sex",
    "demographic.country_of_residence_at_enrollment": "country",
    "demographic.cause_of_death_source": "cause_of_death_source",
    "diagnoses[].ajcc_pathologic_stage": "stage",
    "diagnoses[].ajcc_pathologic_t": "T",
    "diagnoses[].ajcc_pathologic_n": "N",
    "diagnoses[].ajcc_pathologic_m": "M",
    "diagnoses[].ajcc_staging_system_edition": "stage_edition",
    "diagnoses[].figo_stage": "figo_stage",
    "diagnoses[].laterality": "laterality",
    "diagnoses[].metastasis_at_diagnosis": "metastasis_at_dx",
    "diagnoses[].morphology": "morphology",
    "diagnoses[].primary_diagnosis": "primary_diagnosis",
    "diagnoses[].residual_disease": "residual_disease",
    "diagnoses[].tissue_or_organ_of_origin": "tissue_of_origin",
    "diagnoses[].tumor_grade": "grade",
    "diagnoses[].icd_10_code": "icd_10",
    "diagnoses[].pathology_details[].extranodal_extension": "extranodal_ext",
    "diagnoses[].pathology_details[].lymph_node_dissection_method": "ln_dissection_method",
    "diagnoses[].pathology_details[].lymph_node_dissection_site": "ln_dissection_site",
    "diagnoses[].pathology_details[].lymph_nodes_positive": "ln_positive",
    "diagnoses[].pathology_details[].micrometastasis_present": "micrometastasis",
    "follow_ups[].other_clinical_attributes[].menopause_status": "menopause",
    "follow_ups[].other_clinical_attributes[].viral_hepatitis_serology_tests": "hep_serology",
}

PALETTE = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]  # validated categorical slots 1-5 (light)
INK = "#0b0b0b"
MUTED = "#898781"
GRID = "#e1e0d9"
SURFACE = "#fcfcfb"
POS = "#e34948"
NEG = "#2a78d6"
MID = "#b7b7b2"


def _parse_value(field: str, sentence: str):
    """从 bank 提示句提取字段原始值：数值字段返回 float，其余返回字符串。"""
    s = sentence.strip()
    if field == "demographic.age_at_index":
        return float(s.split()[4])
    if field == "demographic.days_to_birth":
        return float(s.split()[4])
    if field in ("diagnoses[].pathology_details[].lymph_nodes_positive",
                 "diagnoses[].pathology_details[].lymph_nodes_tested"):
        m = re.search(r"is (\d+)\.$", s)
        return float(m.group(1)) if m else s
    if " is " in s:
        return s.split(" is ", 1)[1].rstrip(".")
    return s


def _prompt_column(field: str) -> str:
    return field.replace("[]", "").replace(".", "_").replace("[]", "_") + "_template"


def _load_values(dataset: str, fields, patients=None):
    p = OUTPUTS_ROOT / dataset / BANK_SUFFIX / "prompts.csv"
    if not p.exists():
        return None
    import pandas as pd
    df = pd.read_csv(p)
    out = {}
    for fld in fields:
        col = _prompt_column(fld)
        if col not in df.columns:
            out[fld] = None
            continue
        m = df.set_index("patient_id")[col]
        if patients is not None:
            m = m.reindex([pt[:12] for pt in patients])
        out[fld] = list(m)
    return out


def _setup_mpl():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.font_manager as fm
    for fp in ("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
               "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"):
        if Path(fp).exists():
            fm.fontManager.addfont(fp)
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Noto Sans CJK SC"]


def plots(out_root: Path):
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    _setup_mpl()

    plt.rcParams.update({
        "font.size": 9,
        "axes.edgecolor": GRID, "axes.labelcolor": INK, "text.color": INK,
        "xtick.color": MUTED, "ytick.color": MUTED, "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE, "axes.grid": True, "grid.color": GRID,
        "grid.linewidth": 0.6, "axes.axisbelow": True,
    })

    summaries_by_ds = {}
    for r in csv.DictReader(open(out_root / "field_summary.csv")):
        for c in ("mean_abs_shap", "share", "mean_shap", "mean_abs_ci_lo", "mean_abs_ci_hi",
                  "mean_shap_ci_lo", "mean_shap_ci_hi", "share_ci_lo", "share_ci_hi"):
            r[c] = float(r[c])
        summaries_by_ds.setdefault(r["dataset"], []).append(r)

    for ds, ds_rows in sorted(summaries_by_ds.items()):
        ddir = out_root / ds
        figdir = ddir / "figures"
        figdir.mkdir(parents=True, exist_ok=True)
        # bar: share with CI
        ds_rows = sorted(ds_rows, key=lambda r: -r["share"])
        names = [SHORT.get(r["field"], r["field"].split("[].")[-1]) for r in ds_rows]
        shares = [r["share"] * 100 for r in ds_rows]
        lo = [(r["share"] - r["share_ci_lo"]) * 100 for r in ds_rows]
        hi = [(r["share_ci_hi"] - r["share"]) * 100 for r in ds_rows]
        fig, ax = plt.subplots(figsize=(max(3.2, 1.2 * len(ds_rows)), 2.8), dpi=150)
        bars = ax.bar(range(len(ds_rows)), shares, yerr=[lo, hi], capsize=3,
                      color=[PALETTE[i % len(PALETTE)] for i in range(len(ds_rows))],
                      error_kw=dict(ecolor=MUTED, linewidth=1))
        for i, (r, b) in enumerate(zip(ds_rows, bars)):
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + hi[i] + 0.8,
                    f"{r['share']*100:.1f}%", ha="center", va="bottom", fontsize=8)
        ax.set_xticks(range(len(ds_rows)))
        ax.set_xticklabels(names, rotation=20, ha="right")
        ax.set_ylabel("share of mean |SHAP| (%)")
        ax.set_ylim(0, max(shares) * 1.35 + 3)
        ax.set_title(f"{ds} greedy subset — field share of |SHAP| (bootstrap 95% CI)")
        fig.tight_layout()
        fig.savefig(figdir / "bar_share.png")
        plt.close(fig)

        # beeswarm: per-field SHAP distribution, color by sign
        long_rows = [r for r in csv.DictReader(open(ddir / "shap_long.csv"))]
        by_field = {}
        for r in long_rows:
            by_field.setdefault(r["field"], []).append(float(r["shap"]))
        fig, axes = plt.subplots(len(ds_rows), 1, figsize=(4.6, 1.15 * len(ds_rows) + 0.6),
                                 sharex=True, dpi=150)
        if len(ds_rows) == 1:
            axes = [axes]
        xlim = max(max(abs(v) for v in vals) for vals in by_field.values()) * 1.1
        for ax, r in zip(axes, ds_rows):
            vals = np.asarray(sorted(by_field[r["field"]]))
            colors = [POS if v > 0 else (NEG if v < 0 else MID) for v in vals]
            ax.scatter(vals, np.zeros_like(vals) + np.random.default_rng(0).uniform(-0.3, 0.3, len(vals)),
                       s=4, c=colors, alpha=0.55, linewidths=0)
            ax.axvline(0, color=MUTED, linewidth=0.8)
            ax.set_yticks([])
            ax.set_xlim(-xlim, xlim)
            ax.set_ylabel(SHORT.get(r["field"], r["field"].split("[].")[-1]), rotation=0,
                          ha="right", va="center", fontsize=8)
            ax.grid(False, axis="y")
        axes[-1].set_xlabel("SHAP value (risk units)")
        legend = [Patch(color=POS, label="risk ↑"), Patch(color=NEG, label="risk ↓")]
        fig.legend(handles=legend, loc="lower center", ncol=2, frameon=False, fontsize=8)
        fig.suptitle(f"{ds} — per-field SHAP distribution", fontsize=10)
        fig.tight_layout(rect=[0.14, 0.04, 1, 0.97])
        fig.savefig(figdir / "beeswarm.png")
        plt.close(fig)

    # B1: cross-cancer repeated-field families
    _b1_plot(out_root, summaries_by_ds)


def _b1_plot(out_root, summaries_by_ds):
    import matplotlib.pyplot as plt
    _setup_mpl()

    families = [
        ("age", ["demographic.age_at_index", "demographic.days_to_birth"]),
        ("stage", ["diagnoses[].ajcc_pathologic_stage"]),
        ("stage_edition", ["diagnoses[].ajcc_staging_system_edition"]),
        ("T", ["diagnoses[].ajcc_pathologic_t"]),
        ("race", ["demographic.race"]),
        ("N", ["diagnoses[].ajcc_pathologic_n"]),
    ]
    b1_rows = []
    for fam, fields in families:
        for ds, ds_rows in summaries_by_ds.items():
            for r in ds_rows:
                if r["field"] in fields:
                    b1_rows.append({"family": fam, **r})
    if not b1_rows:
        return
    b1_dir = out_root / "B1_cross_cancer"
    b1_dir.mkdir(parents=True, exist_ok=True)
    with open(b1_dir / "cross_cancer.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(b1_rows[0].keys()))
        w.writeheader(); w.writerows(b1_rows)

    fig, axes = plt.subplots(3, 2, figsize=(8.4, 7.6), dpi=150)
    for ax, (fam, _) in zip(axes.flat, families):
        rows = sorted([r for r in b1_rows if r["family"] == fam], key=lambda r: -r["share"])
        if not rows:
            ax.axis("off"); continue
        xs = range(len(rows))
        ys = [r["share"] * 100 for r in rows]
        lo = [(r["share"] - r["share_ci_lo"]) * 100 for r in rows]
        hi = [(r["share_ci_hi"] - r["share"]) * 100 for r in rows]
        for x, r in zip(xs, rows):
            marker = "^" if r["mean_shap"] > 0 else "v"
            ax.errorbar(x, r["share"] * 100, yerr=[[(r["share"] - r["share_ci_lo"]) * 100],
                                                   [(r["share_ci_hi"] - r["share"]) * 100]],
                        fmt=marker, color="#2a78d6", markersize=6, capsize=3,
                        ecolor="#898781", linewidth=1)
            ax.text(x, r["share"] * 100 + hi[x - min(xs)] + 1.2, r["dataset"].replace("TCGA_", "TCGA-"),
                    ha="center", va="bottom", fontsize=6.5, color="#52514e", rotation=0)
        ax.set_xticks(list(xs))
        ax.set_xticklabels([])
        ax.set_ylabel("share of mean |SHAP| (%)")
        ax.set_title(fam + "  (▲ mean φ>0, ▼ mean φ<0)", fontsize=9)
        ax.set_ylim(0, max([r["share_ci_hi"] * 100 for r in rows]) * 1.25)
    fig.suptitle("B1 — 跨癌种重复字段的 SHAP 占比（各癌种贪婪子集模型；组合背景不同，仅描述性）", fontsize=10)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(b1_dir / "cross_cancer.png")
    plt.close(fig)


# ---------------------------------------------------------------- verify

def verify(out_root: Path):
    import torch
    problems = []
    for ds in discover_datasets():
        ddir = out_root / ds["dataset"]
        if not (ddir / "shap_long.csv").exists():
            problems.append(f"{ds['dataset']}: no shap_long.csv"); continue
        cfg = json.load(open(ddir / "run_config.json"))
        model_dir = Path(ds["run_dir"]) / "mlp_clinic_flatten"
        field_idx = cfg["field_idx"]
        k = len(cfg["fields"])
        bank_dir = OUTPUTS_ROOT / ds["dataset"] / BANK_SUFFIX / "embeddings" / "pt"
        # fold-level gates from config
        for fd in cfg["folds"]:
            if fd["risk_err"] > RISK_TOL or fd["additivity_resid"] > ADDITIVITY_TOL:
                problems.append(f"{ds['dataset']} fold {fd['fold']}: gate failed in config")
        # spot check: hidden-mixing vs full-network equivalence on fold 0
        fold = 0
        splits = list(csv.reader(open(model_dir / f"splits_{fold}.csv")))
        hdr = splits[0]
        vi = hdr.index("val")
        val_slides = [r[vi].removesuffix(".svs") for r in splits[1:] if r[vi]][:16]
        ckpt = torch_load(str(model_dir / f"s_{fold}_checkpoint.pt"))
        ckpt.eval()
        mats = np.stack([load_bank_matrix(bank_dir, s[:12], field_idx) for s in val_slides]).astype(np.float32)
        train_slides = [r[hdr.index("train")].removesuffix(".svs") for r in splits[1:] if r[hdr.index("train")]]
        mu = np.stack([load_bank_matrix(bank_dir, s[:12], field_idx) for s in train_slides]).astype(np.float32).mean(axis=0, keepdims=True)
        n_masks = 1 << k
        with torch.no_grad():
            h_p = ckpt.token_net(torch.from_numpy(mats)).numpy()
            h_b = ckpt.token_net(torch.from_numpy(mu)).numpy()
            for mask in range(n_masks):
                keep = np.array([(mask >> j) & 1 for j in range(k)], dtype=bool)
                h_mix = np.where(keep[None, :, None], h_p, np.repeat(h_b, len(val_slides), axis=0))
                r_hidden = risk_from_logits(
                    ckpt.classifier(torch.from_numpy(h_mix.reshape(len(val_slides), -1))).numpy())
                x_mix = np.where(keep[None, :, None], mats, np.repeat(mu, len(val_slides), axis=0))
                r_full = risk_from_logits(
                    ckpt(x_clinic=torch.from_numpy(x_mix)).detach().numpy())
                err = float(np.max(np.abs(r_hidden - r_full)))
                if err > 1e-6:
                    problems.append(f"{ds['dataset']} fold 0 mask {mask}: hidden-mix vs full-net err {err:.2e}")
    print("verify:", "PASS" if not problems else "FAIL")
    for p in problems:
        print("  -", p)
    return 1 if problems else 0


# ---------------------------------------------------------------- cli

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["compute", "summarize", "plots", "verify", "loo", "all"])
    ap.add_argument("--datasets", default=None, help="comma-separated; default all")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    os.environ.setdefault("OMP_NUM_THREADS", "2")
    os.environ.setdefault("MKL_NUM_THREADS", "2")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")

    all_ds = discover_datasets()
    if args.datasets:
        wanted = set(args.datasets.split(","))
        all_ds = [d for d in all_ds if d["dataset"] in wanted]
        if len(all_ds) != len(wanted):
            raise SystemExit(f"datasets not found: {wanted - {d['dataset'] for d in all_ds}}")

    if args.mode in ("compute", "all"):
        import torch
        torch.set_num_threads(2)
        out_root = EXP_DIR / "A_greedy"
        out_root.mkdir(parents=True, exist_ok=True)
        if len(all_ds) == 1 or args.workers <= 1:
            results = [compute_dataset(d, out_root) for d in all_ds]
        else:
            from multiprocessing import Pool
            def _init():
                import torch
                torch.set_num_threads(2)
            with Pool(args.workers, initializer=_init) as pool:
                results = pool.starmap(compute_dataset, [(d, out_root) for d in all_ds])
        print(f"[compute] done: {len(results)} datasets -> {out_root}")

    if args.mode in ("summarize", "all"):
        summarize(EXP_DIR / "A_greedy")
        print(f"[summarize] done -> {EXP_DIR / 'A_greedy'}")

    if args.mode in ("plots", "all"):
        plots(EXP_DIR / "A_greedy")
        print(f"[plots] done -> {EXP_DIR / 'A_greedy'}")

    if args.mode == "verify":
        sys.exit(verify(EXP_DIR / "A_greedy"))

    if args.mode == "loo":
        wanted = set(args.datasets.split(",")) if args.datasets else None
        loo_frozen(EXP_DIR / "A_greedy", datasets=wanted)
        print(f"[loo] done -> {EXP_DIR / 'A_greedy'}")


if __name__ == "__main__":
    main()
