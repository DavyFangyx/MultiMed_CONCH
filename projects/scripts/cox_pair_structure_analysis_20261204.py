#!/usr/bin/env python3
"""Post-hoc structure vs joint-Cox-gain analysis for the 581 converged pairs.

Reads only existing pair/single run artifacts and the RSTATE pairwise structure
tables.  No training, no new field pool, no changes to the converged results.
"""
from __future__ import annotations

import argparse
import json
import math
import pickle
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("/data/fangyuxuan/projects/medical_dl/trident_project/CONCH-main/projects")
PAIR_ROOT = ROOT / "results/cox_significant_pairs_converged_20261204"
PAIRS_CSV = PAIR_ROOT / "pairs/cox_pairs_all.csv"
SINGLES_CSV = PAIR_ROOT / "cox_full_summary/cox_full_all_ready.csv"
STRUCT_ROOT = ROOT / "results/field_structure_pairwise_20261203_rstate_research"
DEFAULT_OUT = ROOT / "results/cox_pair_structure_analysis_20261204"
N_BOOT = 2000
TOL = 1e-8
S_HIGH = 0.95
TYPE_DISPLAY = {
    "strict_equivalence": "strict_equivalence",
    "near_high_bidirectional": "near_high_bidirectional",
    "strict_derivation": "strict_derivation",
    "one_sided_high": "one_sided_high_support_sufficient",
    "one_sided_high_candidate": "one_sided_high_candidate_support_insufficient",
    # The legacy label "partial_overlap" is a residual bucket: support is
    # sufficient in both directions, but the relation can be weak, ~0, or
    # negative.  It is not evidence of a definite partial-overlap class.
    "partial_overlap": "other_supported_weak_or_partial",
    "insufficient_support": "insufficient_support",
    "not_estimable": "not_estimable",
}

sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "Clinic_Analyzer"))
sys.path.insert(0, str(ROOT / "src"))

from r3r4_cox_full_table import cindex  # noqa: E402


# --------------------------------------------------------------------------- #
# small helpers
# --------------------------------------------------------------------------- #
def num(value):
    if value is None:
        return np.nan
    try:
        if isinstance(value, float) and math.isnan(value):
            return np.nan
        text = str(value).strip()
        if not text:
            return np.nan
        return float(text)
    except (TypeError, ValueError):
        return np.nan


def truthy(value):
    return str(value).strip() == "True"


def truthful_false(value):
    return str(value).strip() == "False"


def slug(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", text).strip("_")[:80]


def short(field: str) -> str:
    return str(field).split(".")[-1].replace("[]", "")[:34]


def _edge(edges, source, target):
    return edges.get((source, target))


def _edge_s(edge):
    return num(edge.get("s")) if edge is not None else np.nan


def _edge_f(edge):
    return num(edge.get("F")) if edge is not None else np.nan


def _edge_ok(edge):
    return edge is not None and str(edge.get("status", "")) == "ok"


def _edge_support(edge):
    if edge is None:
        return False
    return truthy(edge.get("support_sufficient"))


def _edge_same(edge):
    if edge is None:
        return False
    return truthy(edge.get("same_defined_support"))


def _classify_channel(ab, ba, derivation_keys, channel):
    """Existing 0.95 threshold and structure flags; no extra tuned cutoffs."""
    if ab is None and ba is None:
        return "not_estimable"
    sab, sba = _edge_s(ab), _edge_s(ba)
    ok_ab, ok_ba = _edge_ok(ab), _edge_ok(ba)
    sup_ab, sup_ba = _edge_support(ab), _edge_support(ba)
    same_ab, same_ba = _edge_same(ab), _edge_same(ba)
    fab, fba = _edge_f(ab), _edge_f(ba)
    if (ok_ab and ok_ba and sup_ab and sup_ba and same_ab and same_ba
            and np.isfinite(fab) and np.isfinite(fba)
            and abs(fab - 1.0) < 1e-12 and abs(fba - 1.0) < 1e-12
            and np.isfinite(sab) and np.isfinite(sba)
            and sab >= S_HIGH and sba >= S_HIGH):
        return "strict_equivalence"
    if (ok_ab and ok_ba and sup_ab and sup_ba
            and np.isfinite(sab) and np.isfinite(sba)
            and sab >= S_HIGH and sba >= S_HIGH):
        return "near_high_bidirectional"
    def _matches_derivation(edge):
        return (edge is not None
                and (str(edge.get("source", "")), str(edge.get("target", ""))) in derivation_keys)

    if derivation_keys and (_matches_derivation(ab) or _matches_derivation(ba)):
        return "strict_derivation"
    high_ab = ok_ab and np.isfinite(sab) and sab >= S_HIGH and sup_ab
    high_ba = ok_ba and np.isfinite(sba) and sba >= S_HIGH and sup_ba
    if high_ab or high_ba:
        return "one_sided_high"
    if ((ok_ab and np.isfinite(sab) and sab >= S_HIGH)
            or (ok_ba and np.isfinite(sba) and sba >= S_HIGH)):
        return "one_sided_high_candidate"
    if sup_ab and sup_ba:
        return "partial_overlap"
    return "insufficient_support"


def _support_block(ab, ba, n_patients, prefix, out):
    s_ab, s_ba = _edge_s(ab), _edge_s(ba)
    out[f"{prefix}_s_ab"] = s_ab
    out[f"{prefix}_s_ba"] = s_ba
    out[f"{prefix}_s_min"] = min(s_ab, s_ba) if np.isfinite(s_ab) and np.isfinite(s_ba) else np.nan
    out[f"{prefix}_s_absdiff"] = abs(s_ab - s_ba) if np.isfinite(s_ab) and np.isfinite(s_ba) else np.nan
    out[f"{prefix}_F_ab"] = _edge_f(ab)
    out[f"{prefix}_F_ba"] = _edge_f(ba)
    for key, edge in (("ab", ab), ("ba", ba)):
        out[f"{prefix}_status_{key}"] = "" if edge is None else str(edge.get("status", ""))
        out[f"{prefix}_support_n_{key}"] = num(edge.get("support_n")) if edge is not None else np.nan
        out[f"{prefix}_coverage_{key}"] = num(edge.get("coverage")) if edge is not None else np.nan
        out[f"{prefix}_support_sufficient_{key}"] = _edge_support(edge)
        out[f"{prefix}_same_defined_support_{key}"] = _edge_same(edge)
    support_ns = [num(edge.get("support_n")) for edge in (ab, ba) if edge is not None]
    support_ns = [value for value in support_ns if np.isfinite(value)]
    out[f"{prefix}_support_n_min"] = min(support_ns) if support_ns else np.nan
    out[f"{prefix}_support_ratio"] = (min(support_ns) / float(n_patients)
                                      if support_ns and n_patients else np.nan)
    coverages = [num(edge.get("coverage")) for edge in (ab, ba) if edge is not None]
    coverages = [value for value in coverages if np.isfinite(value)]
    out[f"{prefix}_coverage_min"] = min(coverages) if coverages else np.nan
    out[f"{prefix}_support_sufficient_both"] = _edge_support(ab) and _edge_support(ba)
    out[f"{prefix}_same_defined_support_both"] = _edge_same(ab) and _edge_same(ba)


def structure_for_pair(dataset, field_a, field_b, n_patients, ctx):
    edges = ctx["edges"]
    derivation = ctx["derivation"]
    ar, br = f"{field_a}:R", f"{field_b}:R"
    av, bv = f"{field_a}:V", f"{field_b}:V"

    out = {"dataset": dataset, "field_a": field_a, "field_b": field_b}
    nodes = ctx.get("nodes", {})
    for label, field in (("A", field_a), ("B", field_b)):
        for channel, node_field in (("V", f"{field}:V"), ("R", f"{field}:R")):
            node = nodes.get(node_field)
            out[f"node_{label}_{channel}_representation"] = (
                "" if node is None else str(node.get("representation", "")))
            out[f"node_{label}_{channel}_boundaries"] = (
                "" if node is None else str(node.get("boundaries", "")))
            out[f"node_{label}_{channel}_n_states"] = (
                np.nan if node is None else num(node.get("n_states")))
            out[f"node_{label}_{channel}_support_flag"] = (
                "" if node is None else str(node.get("support_flag", "")))
    _support_block(edges.get((av, bv)), edges.get((bv, av)), n_patients, "vv", out)
    out["vv_type"] = _classify_channel(
        edges.get((av, bv)), edges.get((bv, av)), derivation, "vv")
    out["vv_type_label"] = TYPE_DISPLAY.get(out["vv_type"], out["vv_type"])
    _support_block(edges.get((ar, br)), edges.get((br, ar)), n_patients, "rr", out)
    out["rr_type"] = _classify_channel(
        edges.get((ar, br)), edges.get((br, ar)), derivation, "rr")
    out["rr_type_label"] = TYPE_DISPLAY.get(out["rr_type"], out["rr_type"])

    # Four directed cross-channel edges, each looked up in its own direction.
    cross = {
        "ra_vb_ab": edges.get((ar, bv)),
        "ra_vb_ba": edges.get((bv, ar)),
        "va_rb_ab": edges.get((av, br)),
        "va_rb_ba": edges.get((br, av)),
    }
    for key, edge in cross.items():
        out[f"cross_s_{key}"] = _edge_s(edge)
        out[f"cross_status_{key}"] = "" if edge is None else str(edge.get("status", ""))
        out[f"cross_support_sufficient_{key}"] = _edge_support(edge)
        out[f"cross_support_n_{key}"] = num(edge.get("support_n")) if edge is not None else np.nan
        out[f"cross_coverage_{key}"] = num(edge.get("coverage")) if edge is not None else np.nan
    s_ra_vb = [out["cross_s_ra_vb_ab"], out["cross_s_ra_vb_ba"]]
    s_va_rb = [out["cross_s_va_rb_ab"], out["cross_s_va_rb_ba"]]
    out["cross_s_ra_vb_min"] = (min(s_ra_vb) if all(np.isfinite(v) for v in s_ra_vb) else np.nan)
    out["cross_s_va_rb_min"] = (min(s_va_rb) if all(np.isfinite(v) for v in s_va_rb) else np.nan)
    # collect only the four raw cross s values, not derived summaries
    raw_cross = [out[f"cross_s_{key}"] for key in cross]
    raw_cross = [v for v in raw_cross if np.isfinite(v)]
    out["cross_s_min"] = min(raw_cross) if raw_cross else np.nan
    out["cross_s_absdiff"] = max(raw_cross) - min(raw_cross) if raw_cross else np.nan
    cells_high = [np.isfinite(out["cross_s_ra_vb_min"]) and out["cross_s_ra_vb_min"] >= S_HIGH,
                  np.isfinite(out["cross_s_va_rb_min"]) and out["cross_s_va_rb_min"] >= S_HIGH]
    sups = [out["cross_support_sufficient_ra_vb_ab"],
            out["cross_support_sufficient_ra_vb_ba"],
            out["cross_support_sufficient_va_rb_ab"],
            out["cross_support_sufficient_va_rb_ba"]]
    if not raw_cross:
        cross_type = "not_estimable"
    elif all(cells_high):
        cross_type = "both_cells_high"
    elif any(cells_high):
        cross_type = "one_cell_high"
    elif all(sups):
        cross_type = "partial_overlap"
    else:
        cross_type = "insufficient_support"
    out["cross_type"] = cross_type
    return out


def load_structure_context(dataset):
    base = STRUCT_ROOT / dataset
    edges_frame = pd.read_csv(base / "edges.csv", dtype=str, encoding="utf-8-sig").fillna("")
    edges = {
        (str(row["source"]), str(row["target"])): row
        for _, row in edges_frame.iterrows()
    }
    derivation = set()
    derivation_path = base / "derivation_edges.csv"
    if derivation_path.is_file():
        deriv_frame = pd.read_csv(derivation_path, dtype=str, encoding="utf-8-sig").fillna("")
        for _, row in deriv_frame.iterrows():
            derivation.add((str(row["source"]), str(row["target"])))
    nodes_frame = pd.read_csv(base / "nodes.csv", dtype=str, encoding="utf-8-sig").fillna("")
    nodes = {
        str(row["node"]): row
        for _, row in nodes_frame.iterrows()
    }
    return {"edges": edges, "derivation": derivation, "nodes": nodes}


# --------------------------------------------------------------------------- #
# worker-side caches
# --------------------------------------------------------------------------- #
_SNAPSHOT_CACHE = {}
_PKL_CACHE = {}
_SINGLE_FOLD_CACHE = {}


def _load_pkl_map(directory: Path, fold: int):
    key = (str(directory), fold)
    if key in _PKL_CACHE:
        return _PKL_CACHE[key]
    path = directory / f"split_{fold}_results.pkl"
    if not path.is_file():
        _PKL_CACHE[key] = None
        return None
    with path.open("rb") as handle:
        payload = pickle.load(handle)
    result = {}
    for pid, values in payload.items():
        result[str(pid)] = (
            float(values["time"]),
            bool(1.0 - float(values["censorship"]) > 0.5),
            float(values["risk"]),
        )
    _PKL_CACHE[key] = result
    return result


def _load_snapshot(path: str):
    if path not in _SNAPSHOT_CACHE:
        from field_graph.data import load_snapshot
        _SNAPSHOT_CACHE[path] = load_snapshot(path)
    return _SNAPSHOT_CACHE[path]


def _stratified_indices(events, rng):
    event_idx = np.flatnonzero(events)
    censor_idx = np.flatnonzero(~events)
    return np.concatenate([
        rng.choice(event_idx, size=len(event_idx), replace=True),
        rng.choice(censor_idx, size=len(censor_idx), replace=True),
    ])


def _bootstrap_delta_max(frames, n_boot, seed=0):
    """Patient-paired bootstrap: recompute CA/CB/CAB before taking max."""
    fold_ids = sorted(frames)
    strata = {}
    for fold in fold_ids:
        times_a, events_a, risk_a = frames[fold]["A"]
        times_b, events_b, risk_b = frames[fold]["B"]
        times_p, events_p, risk_p = frames[fold]["AB"]
        strata[fold] = (times_a, events_a, risk_a, risk_b, risk_p,
                        np.flatnonzero(events_a), np.flatnonzero(~events_a))
    rng = np.random.default_rng(seed)
    deltas, gnorm = [], []
    invalid = 0
    for _ in range(n_boot):
        cas, cbs, cabs = [], [], []
        ok = True
        for fold in fold_ids:
            times, events, ra, rb, rp, event_idx, censor_idx = strata[fold]
            take = np.concatenate([
                rng.choice(event_idx, size=len(event_idx), replace=True),
                rng.choice(censor_idx, size=len(censor_idx), replace=True),
            ])
            try:
                cas.append(float(cindex(events[take], times[take], ra[take])))
                cbs.append(float(cindex(events[take], times[take], rb[take])))
                cabs.append(float(cindex(events[take], times[take], rp[take])))
            except Exception:
                ok = False
                break
        if not ok:
            invalid += 1
            continue
        ca, cb, cab = float(np.mean(cas)), float(np.mean(cbs)), float(np.mean(cabs))
        c_max = max(ca, cb)
        delta = cab - c_max
        deltas.append(delta)
        if 1.0 - c_max != 0.0:
            gnorm.append(delta / (1.0 - c_max))
    if not deltas:
        return None, None, None, None, invalid
    d_low, d_high = np.percentile(deltas, [2.5, 97.5])
    if gnorm:
        g_low, g_high = np.percentile(gnorm, [2.5, 97.5])
    else:
        g_low = g_high = None
    return float(d_low), float(d_high), float(g_low), float(g_high), invalid


def _q_vectors(times, events, risks):
    """Harrell comparable pairs; q=1 correct, .5 risk tie, 0 wrong."""
    qs = [[] for _ in risks]
    event_idx = np.flatnonzero(events)
    n_comparable = 0
    for i in event_idx:
        # sksurv risk-set convention: strictly later times, plus censored
        # subjects at the same time (the event is treated as earlier).
        later = np.flatnonzero(
            (times > times[i] + TOL)
            | ((np.abs(times - times[i]) <= TOL) & (~events))
        )
        later = later[later != i]
        if not later.size:
            continue
        n_comparable += int(later.size)
        for q_index, risk in enumerate(risks):
            diff = risk[i] - risk[later]
            qs[q_index].append(np.where(diff > TOL, 1.0,
                                        np.where(diff < -TOL, 0.0, 0.5)))
    if n_comparable == 0:
        return None, 0
    return [np.concatenate(parts) if parts else np.empty(0) for parts in qs], n_comparable


def _rank_fold(times, events, risk_a, risk_b, risk_ab, fold, dataset, field_a, field_b,
               ref_best):
    qs, n_comparable = _q_vectors(times, events, [risk_a, risk_b, risk_ab])
    if qs is None:
        return None
    qa, qb, qab = qs
    rows = []
    c_ab = float(np.mean(qab))
    refs = {"A": qa, "B": qb}
    for label in ["A", "B"]:
        qref = refs[label]
        gain = float(np.mean(np.maximum(qab - qref, 0.0)))
        loss = float(np.mean(np.maximum(qref - qab, 0.0)))
        delta = float(np.mean(qab) - np.mean(qref))
        rows.append({
            "dataset": dataset, "field_a": field_a, "field_b": field_b,
            "fold": fold, "reference": label, "n_comparable": n_comparable,
            "gain": gain, "loss": loss, "delta_from_q": delta,
            "identity_diff": gain - loss - delta,
            "c_reference": float(np.mean(qref)), "c_ab": c_ab,
        })
    return rows


def _geometry_fold(dataset, field_a, field_b, fold, pair_dir, pkl_map):
    import torch
    from field_graph.data import load_snapshot
    from field_graph.prediction import fit_onehot_encoder
    from discovery.inventory_bank import (
        onehot_r_layout, onehot_r_rows_from_encoder, onehot_rv_layout,
        onehot_rows_from_encoder,
    )

    fit_path = pair_dir / f"onehot_fit_fold{fold}.json"
    ckpt_path = pair_dir / f"s_{fold}_checkpoint.pt"
    if not fit_path.is_file() or not ckpt_path.is_file():
        return {
            "dataset": dataset, "field_a": field_a, "field_b": field_b, "fold": fold,
            "status": "blocked_missing_artifact",
            "skip_reason": "onehot_fit or checkpoint missing",
        }
    fit = json.loads(fit_path.read_text(encoding="utf-8"))
    snapshot = _load_snapshot(fit["onehot_snapshot"])
    fields = [str(field) for field in fit["fields"]]
    if field_a not in fields or field_b not in fields:
        return {
            "dataset": dataset, "field_a": field_a, "field_b": field_b, "fold": fold,
            "status": "blocked_field_order", "skip_reason": "pair field absent from fit order",
        }
    r_only = str(fit.get("encoding_family")) == "onehot_r3"
    try:
        encoder = fit_onehot_encoder(
            snapshot, fit["train_case_ids"], fields=fields,
            rare_threshold=int(fit.get("rare_threshold", 5)),
            r_only=r_only, r_projection="three_state" if r_only else None,
        )
        layout = onehot_r_layout(encoder) if r_only else onehot_rv_layout(encoder)
        rows, gates = (
            onehot_r_rows_from_encoder(encoder, layout, snapshot, list(pkl_map))
            if r_only else onehot_rows_from_encoder(encoder, layout, snapshot, list(pkl_map))
        )
    except Exception as exc:
        return {
            "dataset": dataset, "field_a": field_a, "field_b": field_b, "fold": fold,
            "status": "blocked_alignment", "skip_reason": f"encoder/transform failed: {exc}",
        }
    try:
        model = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        weight = model.risk_head.weight.detach().cpu().numpy().astype(np.float64)
    except Exception as exc:
        return {
            "dataset": dataset, "field_a": field_a, "field_b": field_b, "fold": fold,
            "status": "blocked_checkpoint", "skip_reason": f"checkpoint load failed: {exc}",
        }
    n_tokens, width = rows.shape[1], rows.shape[2]
    if weight.size != n_tokens * width:
        return {
            "dataset": dataset, "field_a": field_a, "field_b": field_b, "fold": fold,
            "status": "blocked_shape",
            "skip_reason": f"weight size {weight.size} != {n_tokens}*{width}",
        }
    beta = weight.reshape(n_tokens, width)
    ia, ib = fields.index(field_a), fields.index(field_b)
    ua = rows[:, ia, :].astype(np.float64) @ beta[ia]
    ub = rows[:, ib, :].astype(np.float64) @ beta[ib]
    eta = ua + ub
    ids = list(pkl_map)
    saved = np.array([pkl_map[pid][2] for pid in ids], dtype=np.float64)
    times = np.array([pkl_map[pid][0] for pid in ids], dtype=np.float64)
    events = np.array([pkl_map[pid][1] for pid in ids], dtype=bool)
    max_risk_diff = float(np.max(np.abs(eta - saved))) if len(ids) else np.nan
    risk_corr = (float(np.corrcoef(eta, saved)[0, 1])
                 if len(ids) > 1 and np.std(eta) > 0 and np.std(saved) > 0 else np.nan)
    var_a, var_b, var_eta = float(np.var(ua)), float(np.var(ub)), float(np.var(eta))
    cov = float(np.mean((ua - ua.mean()) * (ub - ub.mean()))) if len(ids) else np.nan
    var_identity_diff = float(var_eta - (var_a + var_b + 2.0 * cov))
    status, reason = "ok", ""
    if max_risk_diff > 1e-4:
        status, reason = "alignment_mismatch", f"max|eta-risk|={max_risk_diff:.3e}"
    elif abs(var_identity_diff) > 1e-6:
        status, reason = "variance_identity_mismatch", f"var diff={var_identity_diff:.3e}"
    rho = np.nan
    theta = np.nan
    if np.std(ua) == 0.0 or np.std(ub) == 0.0:
        if status == "ok":
            status, reason = "zero_contribution_variance", "std(uA)==0 or std(uB)==0"
    elif len(ids) > 1:
        rho = float(np.corrcoef(ua, ub)[0, 1])
        if not np.isfinite(rho):
            if status == "ok":
                status, reason = "rho_not_finite", "correlation not finite"
        elif rho < -1.0 - 1e-9 or rho > 1.0 + 1e-9:
            if status == "ok":
                status, reason = "rho_out_of_range", f"rho={rho:.12f}"
        else:
            rho = float(np.clip(rho, -1.0, 1.0))
            theta = float(np.degrees(np.arccos(rho)))
    return {
        "dataset": dataset, "field_a": field_a, "field_b": field_b, "fold": fold,
        "n_test": len(ids), "n_events": int(events.sum()),
        "std_uA": float(np.std(ua)), "std_uB": float(np.std(ub)),
        "std_eta": float(np.std(eta)),
        "var_uA": var_a, "var_uB": var_b, "var_eta": var_eta, "cov_uAuB": cov,
        "var_identity_diff": var_identity_diff,
        "rho_risk": rho, "theta_deg": theta, "risk_corr": risk_corr,
        "max_abs_risk_diff": max_risk_diff,
        "status": status, "skip_reason": reason,
    }


def analyze_pair(task):
    dataset = task["dataset"]
    field_a, field_b = task["field_a"], task["field_b"]
    pair_dir = Path(task["pair_dir"])
    dir_a, dir_b = Path(task["single_a_dir"]), Path(task["single_b_dir"])
    ref_best = task["ref_best"]
    n_boot = task["n_boot"]

    folds = {}
    missing = []
    for fold in range(5):
        pa = _load_pkl_map(pair_dir, fold)
        aa = _load_pkl_map(dir_a, fold)
        bb = _load_pkl_map(dir_b, fold)
        if pa is None or aa is None or bb is None:
            missing.append(fold)
            continue
        ids = sorted(pa)
        if set(ids) != set(aa) or set(ids) != set(bb):
            missing.append(fold)
            continue
        ta = np.array([pa[pid][0] for pid in ids])
        ea = np.array([pa[pid][1] for pid in ids], dtype=bool)
        rp = np.array([pa[pid][2] for pid in ids])
        ra = np.array([aa[pid][2] for pid in ids])
        rb = np.array([bb[pid][2] for pid in ids])
        folds[fold] = {
            "ids": ids, "times": ta, "events": ea,
            "AB": (ta, ea, rp), "A": (ta, ea, ra), "B": (ta, ea, rb),
            "risk_p": rp, "risk_a": ra, "risk_b": rb,
        }
    if missing:
        return {
            "metrics": {**task["base"], "analysis_status": "blocked_missing_folds",
                        "analysis_reason": f"folds {missing}"},
            "rank_rows": [], "geom_rows": [], "checks": {},
        }

    fold_c = {}
    c_diffs = []
    rank_rows = []
    geom_rows = []
    for fold, data in folds.items():
        c_ab = float(cindex(data["events"], data["times"], data["risk_p"]))
        c_a = float(cindex(data["events"], data["times"], data["risk_a"]))
        c_b = float(cindex(data["events"], data["times"], data["risk_b"]))
        fold_c[fold] = (c_ab, c_a, c_b)
        expected = task["fold_c_pair"][fold]
        if np.isfinite(expected):
            c_diffs.append(abs(c_ab - expected))
        rr = _rank_fold(data["times"], data["events"], data["risk_a"],
                        data["risk_b"], data["risk_p"], fold, dataset,
                        field_a, field_b, ref_best)
        if rr:
            rank_rows.extend(rr)
        geom_rows.append(_geometry_fold(dataset, field_a, field_b, fold,
                                        pair_dir, {pid: (data["times"][i], data["events"][i],
                                                         data["risk_p"][i])
                                                   for i, pid in enumerate(data["ids"])}))

    mean_ab = float(np.mean([v[0] for v in fold_c.values()]))
    mean_a = float(np.mean([v[1] for v in fold_c.values()]))
    mean_b = float(np.mean([v[2] for v in fold_c.values()]))
    c_max, c_min = max(mean_a, mean_b), min(mean_a, mean_b)
    delta_max = mean_ab - c_max
    g_norm = delta_max / (1.0 - c_max) if (1.0 - c_max) != 0.0 else np.nan
    d_low, d_high, g_low, g_high, boot_invalid = _bootstrap_delta_max(
        folds, n_boot=n_boot, seed=0)

    # fold-equal-weight rank aggregates (no pooling of patient pairs)
    rank_summary = {}
    for reference in ["A", "B"]:
        rows_ref = [row for row in rank_rows if row["reference"] == reference]
        if rows_ref:
            rank_summary[f"rank_gain_{reference}"] = float(np.mean([r["gain"] for r in rows_ref]))
            rank_summary[f"rank_loss_{reference}"] = float(np.mean([r["loss"] for r in rows_ref]))
            rank_summary[f"rank_delta_{reference}"] = float(np.mean([r["delta_from_q"] for r in rows_ref]))
            rank_summary[f"rank_n_comparable_mean_{reference}"] = float(
                np.mean([r["n_comparable"] for r in rows_ref]))
            rank_summary[f"rank_identity_maxdiff_{reference}"] = float(
                np.max(np.abs([r["identity_diff"] for r in rows_ref])))
            rank_summary[f"rank_c_ref_mean_{reference}"] = float(
                np.mean([r["c_reference"] for r in rows_ref]))
    best_prefix = f"rank_{ref_best}"
    for suffix in ["gain", "loss", "delta", "n_comparable_mean", "identity_maxdiff",
                   "c_ref_mean"]:
        source_key = f"rank_{suffix}_{ref_best}"
        if source_key in rank_summary:
            rank_summary[f"rank_{suffix}_best"] = rank_summary[source_key]
    geom_ok = [row for row in geom_rows if row.get("status") == "ok"]
    geom_max_risk_diff = max([row["max_abs_risk_diff"] for row in geom_ok], default=np.nan)
    geom_max_var_diff = max([abs(row["var_identity_diff"]) for row in geom_ok], default=np.nan)
    geom_statuses = {}
    for row in geom_rows:
        geom_statuses[row["status"]] = geom_statuses.get(row["status"], 0) + 1
    metrics = {
        **task["base"],
        "C_A": mean_a, "C_B": mean_b, "C_AB": mean_ab,
        "C_max": c_max, "C_min": c_min,
        "Delta_max": delta_max,
        "Delta_max_ci_low": d_low, "Delta_max_ci_high": d_high,
        "Delta_max_bootstrap_invalid": boot_invalid,
        "G_norm": g_norm, "G_norm_ci_low": g_low, "G_norm_ci_high": g_high,
        "fold_c_max_absdiff_vs_table": float(max(c_diffs)) if c_diffs else np.nan,
        **rank_summary,
        "geom_n_ok_folds": len(geom_ok),
        "geom_max_abs_risk_diff": geom_max_risk_diff,
        "geom_max_abs_var_identity_diff": geom_max_var_diff,
        "geom_statuses": json.dumps(geom_statuses, ensure_ascii=False),
        "analysis_status": "ok",
        "analysis_reason": "",
        "ref_best": ref_best,
    }
    return {
        "metrics": metrics,
        "rank_rows": rank_rows,
        "geom_rows": geom_rows,
        "checks": {"fold_c_max_absdiff": max(c_diffs) if c_diffs else np.nan,
                   "geom_max_abs_risk_diff": geom_max_risk_diff},
    }


# --------------------------------------------------------------------------- #
# parent: structure + orchestration
# --------------------------------------------------------------------------- #
def build_tasks(pairs, singles):
    structure_ctx = {}
    tasks = []
    for _, row in pairs.iterrows():
        dataset = str(row["dataset"])
        if dataset not in structure_ctx:
            structure_ctx[dataset] = load_structure_context(dataset)
        field_a, field_b = str(row["field_a"]), str(row["field_b"])
        struct = structure_for_pair(dataset, field_a, field_b,
                                    int(row["n_patients"]), structure_ctx[dataset])
        single_a = singles.loc[(dataset, field_a)]
        single_b = singles.loc[(dataset, field_b)]
        ref_best = "A" if float(single_a["mean_c"]) >= float(single_b["mean_c"]) else "B"
        task = {
            "dataset": dataset, "field_a": field_a, "field_b": field_b,
            "pair_dir": str(row["run_dir"]),
            "single_a_dir": str(single_a["run_dir"]),
            "single_b_dir": str(single_b["run_dir"]),
            "ref_best": ref_best,
            "fold_c_pair": [float(row[f"fold_{fold}_c"]) for fold in range(5)],
            "base": {
                "dataset": dataset, "field_a": field_a, "field_b": field_b,
                "status_pair": row.get("status"),
                "n_patients": int(row["n_patients"]),
                "events": float(row["events"]),
                "single_a_mean_c": float(single_a["mean_c"]),
                "single_b_mean_c": float(single_b["mean_c"]),
                "delta_b_given_a": float(row["delta_b_given_a"]),
                "delta_a_given_b": float(row["delta_a_given_b"]),
                "delta_vs_best_single": float(row["delta_vs_best_single"]),
                "delta_b_ci_low": float(row["delta_b_ci_low"]),
                "delta_b_ci_high": float(row["delta_b_ci_high"]),
                "delta_a_ci_low": float(row["delta_a_ci_low"]),
                "delta_a_ci_high": float(row["delta_a_ci_high"]),
                "run_dir": str(row["run_dir"]),
                "ref_best": ref_best,
                **{key: value for key, value in struct.items()
                   if key not in ("dataset", "field_a", "field_b")},
            },
            "n_boot": N_BOOT,
        }
        tasks.append(task)
    return tasks


def summarize_types(frame):
    rows = []
    for dataset, group in frame.groupby("dataset"):
        for vv_type, subgroup in group.groupby("vv_type"):
            rows.append(_type_row(dataset, vv_type, subgroup))
    for vv_type, subgroup in frame.groupby("vv_type"):
        rows.append(_type_row("ALL", vv_type, subgroup))
    return pd.DataFrame(rows)


def _type_row(dataset, vv_type, subgroup):
    valid = subgroup[subgroup["analysis_status"] == "ok"]
    deltas = valid["Delta_max"].dropna()
    return {
        "dataset": dataset, "vv_type": vv_type,
        "vv_type_label": TYPE_DISPLAY.get(vv_type, vv_type),
        "n_pairs": int(len(subgroup)),
        "n_analyzed": int(len(valid)),
        "n_support_sufficient_both": int(subgroup["vv_support_sufficient_both"].sum()),
        "median_Delta_max": float(deltas.median()) if len(deltas) else np.nan,
        "mean_Delta_max": float(deltas.mean()) if len(deltas) else np.nan,
        "q25_Delta_max": float(deltas.quantile(0.25)) if len(deltas) else np.nan,
        "q75_Delta_max": float(deltas.quantile(0.75)) if len(deltas) else np.nan,
        "pct_Delta_gt_0": float((deltas > 0).mean() * 100) if len(deltas) else np.nan,
        "pct_Delta_ci_low_gt_0": float((valid["Delta_max_ci_low"] > 0).mean() * 100)
        if len(valid) else np.nan,
        "median_G_norm": float(valid["G_norm"].median()) if len(valid) else np.nan,
        "median_C_max": float(valid["C_max"].median()) if len(valid) else np.nan,
        "median_vv_s_min": float(valid["vv_s_min"].median()) if len(valid) else np.nan,
        "median_vv_support_ratio": float(valid["vv_support_ratio"].median())
        if len(valid) else np.nan,
    }


def summarize_rr(frame):
    rows = []
    for dataset, group in frame.groupby("dataset"):
        for rr_type, subgroup in group.groupby("rr_type"):
            valid = subgroup[subgroup["analysis_status"] == "ok"]
            rows.append({
                "dataset": dataset, "rr_type": rr_type,
                "rr_type_label": TYPE_DISPLAY.get(rr_type, rr_type),
                "n_pairs": int(len(subgroup)),
                "n_analyzed": int(len(valid)),
                "median_Delta_max": float(valid["Delta_max"].median()) if len(valid) else np.nan,
                "pct_Delta_gt_0": float((valid["Delta_max"] > 0).mean() * 100) if len(valid) else np.nan,
                "pct_Delta_ci_low_gt_0": float((valid["Delta_max_ci_low"] > 0).mean() * 100)
                if len(valid) else np.nan,
                "median_delta_B_given_A": float(valid["delta_b_given_a"].median()) if len(valid) else np.nan,
                "median_delta_A_given_B": float(valid["delta_a_given_b"].median()) if len(valid) else np.nan,
            })
    for rr_type, subgroup in frame.groupby("rr_type"):
        valid = subgroup[subgroup["analysis_status"] == "ok"]
        rows.append({
            "dataset": "ALL", "rr_type": rr_type,
            "rr_type_label": TYPE_DISPLAY.get(rr_type, rr_type),
            "n_pairs": int(len(subgroup)),
            "n_analyzed": int(len(valid)),
            "median_Delta_max": float(valid["Delta_max"].median()) if len(valid) else np.nan,
            "pct_Delta_gt_0": float((valid["Delta_max"] > 0).mean() * 100) if len(valid) else np.nan,
            "pct_Delta_ci_low_gt_0": float((valid["Delta_max_ci_low"] > 0).mean() * 100)
            if len(valid) else np.nan,
            "median_delta_B_given_A": float(valid["delta_b_given_a"].median()) if len(valid) else np.nan,
            "median_delta_A_given_B": float(valid["delta_a_given_b"].median()) if len(valid) else np.nan,
        })
    return pd.DataFrame(rows)


def hypothesis_summary(frame):
    from scipy.stats import spearmanr
    out = {}
    ok = frame[frame["analysis_status"] == "ok"].copy()
    strict = ok[ok["vv_type"] == "strict_equivalence"]
    near = ok[ok["vv_type"] == "near_high_bidirectional"]
    out["strict_vv_equivalence"] = {
        "n": int(len(strict)),
        "pairs": strict[["dataset", "field_a", "field_b", "C_AB", "Delta_max",
                         "Delta_max_ci_low", "Delta_max_ci_high"]].to_dict("records"),
    }
    out["near_vv_high"] = {
        "n": int(len(near)),
        "median_Delta_max": float(near["Delta_max"].median()) if len(near) else None,
        "max_abs_Delta_max": float(near["Delta_max"].abs().max()) if len(near) else None,
        "pairs": near[["dataset", "field_a", "field_b", "C_AB", "Delta_max"]].to_dict("records"),
    }
    supported = ok[ok["vv_support_sufficient_both"] & ok["vv_s_min"].notna()]
    if len(supported) >= 3:
        rho, p = spearmanr(supported["vv_s_min"], supported["Delta_max"])
        out["vv_s_min_vs_Delta_max_spearman"] = {
            "n": int(len(supported)), "rho": float(rho), "p_descriptive": float(p),
            "note": "shared patients/fields; descriptive only",
        }
    else:
        out["vv_s_min_vs_Delta_max_spearman"] = {"n": int(len(supported))}
    rr_supported = ok[ok["rr_support_sufficient_both"] & ok["rr_s_min"].notna()]
    if len(rr_supported) >= 3:
        rho, p = spearmanr(rr_supported["rr_s_min"], rr_supported["Delta_max"])
        out["rr_s_min_vs_Delta_max_spearman"] = {
            "n": int(len(rr_supported)), "rho": float(rho), "p_descriptive": float(p),
            "note": "R equivalence is sample-partition equality, not content equality",
        }
    deriv = ok[ok["rr_type"] == "strict_derivation"]
    out["rr_strict_derivation"] = {
        "n": int(len(deriv)),
        "median_delta_B_given_A": float(deriv["delta_b_given_a"].median()) if len(deriv) else None,
        "median_delta_A_given_B": float(deriv["delta_a_given_b"].median()) if len(deriv) else None,
        "pairs": deriv[["dataset", "field_a", "field_b", "C_AB", "Delta_max",
                        "delta_b_given_a", "delta_a_given_b"]].to_dict("records"),
    }
    out["type_counts"] = ok["vv_type"].value_counts().to_dict()
    out["type_counts_display"] = ok["vv_type_label"].value_counts().to_dict()
    out["rr_type_counts"] = ok["rr_type"].value_counts().to_dict()
    out["rr_type_counts_display"] = ok["rr_type_label"].value_counts().to_dict()
    out["all_pairs"] = int(len(ok))
    out["C_max_vs_Delta_max_spearman"] = None
    if len(ok) >= 3:
        rho, p = spearmanr(ok["C_max"], ok["Delta_max"])
        out["C_max_vs_Delta_max_spearman"] = {
            "n": int(len(ok)), "rho": float(rho), "p_descriptive": float(p),
            "note": "descriptive; pairs share patients and fields",
        }
    return out


# --------------------------------------------------------------------------- #
# figures
# --------------------------------------------------------------------------- #
CANCER_COLORS = {
    "TCGA-BLCA": "#1f77b4", "TCGA-GBM": "#ff7f0e", "TCGA-HNSC": "#2ca02c",
    "TCGA-KIRC": "#d62728", "TCGA-LAML": "#9467bd", "TCGA-LUAD": "#8c564b",
    "TCGA-LUSC": "#e377c2", "TCGA-OV": "#7f7f7f", "TCGA-PAAD": "#bcbd22",
    "TCGA-SKCM": "#17becf", "TCGA-STAD": "#393b79", "TCGA_LIHC": "#8c6d31",
}


def _mpl():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def _safe_limits(values):
    finite = [float(v) for v in values if np.isfinite(v)]
    if not finite:
        return (-1.05, 1.05)
    low, high = min(finite), max(finite)
    pad = 0.08 * max(0.1, high - low)
    return (low - pad, high + pad)


def figure_vv_s_vs_delta(frame, out_dir):
    plt = _mpl()
    data = frame[(frame["analysis_status"] == "ok") & frame["vv_s_min"].notna()]
    fig, ax = plt.subplots(figsize=(9.2, 6.2))
    for dataset, group in data.groupby("dataset"):
        color = CANCER_COLORS.get(dataset, "#333333")
        supported = group["vv_support_sufficient_both"].astype(bool)
        ax.scatter(group.loc[supported, "vv_s_min"], group.loc[supported, "Delta_max"],
                   s=28, color=color, alpha=0.85, label=dataset, linewidths=0)
        ax.scatter(group.loc[~supported, "vv_s_min"], group.loc[~supported, "Delta_max"],
                   s=34, facecolors="none", edgecolors=color, linewidths=0.9, alpha=0.9)
    ax.axhline(0, color="#666666", linewidth=0.8)
    ax.set_xlabel("min(s_AB, s_BA) on V–V edges")
    ax.set_ylabel("Delta_max = C_AB − max(C_A, C_B)")
    ax.set_title("VV structure overlap vs joint-Cox gain (filled: support sufficient; hollow: not)")
    supports = data["vv_support_n_min"].dropna()
    if len(supports):
        cov = data["vv_coverage_min"].dropna()
        note = f"VV support n per pair: {int(supports.min())}–{int(supports.max())}"
        if len(cov):
            note += f"; min coverage: {cov.min():.3f}–{cov.max():.3f}"
        ax.text(0.02, 0.98, note, transform=ax.transAxes, fontsize=7,
                va="top", color="#444444")
    ax.legend(fontsize=6.5, ncol=2, frameon=False, loc="lower right")
    ax.grid(alpha=0.15)
    fig.tight_layout()
    path = out_dir / "Main_vv_s_min_vs_delta_max.png"
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return path.name


def figure_rr_s_vs_delta(frame, out_dir):
    plt = _mpl()
    data = frame[(frame["analysis_status"] == "ok") & frame["rr_s_min"].notna()]
    fig, ax = plt.subplots(figsize=(9.2, 6.2))
    for dataset, group in data.groupby("dataset"):
        color = CANCER_COLORS.get(dataset, "#333333")
        supported = group["rr_support_sufficient_both"].astype(bool)
        ax.scatter(group.loc[supported, "rr_s_min"], group.loc[supported, "Delta_max"],
                   s=26, color=color, alpha=0.85, label=dataset, linewidths=0)
        ax.scatter(group.loc[~supported, "rr_s_min"], group.loc[~supported, "Delta_max"],
                   s=32, facecolors="none", edgecolors=color, linewidths=0.9, alpha=0.9)
    ax.axhline(0, color="#666666", linewidth=0.8)
    ax.set_xlabel("min(s_AB, s_BA) on R–R edges")
    ax.set_ylabel("Delta_max = C_AB − max(C_A, C_B)")
    ax.set_title("RR structure overlap vs joint-Cox gain (R equality is partition equality, not content)")
    ax.legend(fontsize=6, ncol=3, frameon=False, loc="upper right", handletextpad=0.3,
              columnspacing=0.7)
    ax.grid(alpha=0.15)
    fig.tight_layout()
    path = out_dir / "Appx_rr_s_min_vs_delta_max.png"
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return path.name


def figure_bidirectional_panels(frame, out_dir):
    plt = _mpl()
    data = frame[(frame["analysis_status"] == "ok")].copy()
    datasets = sorted(data["dataset"].unique())
    fig, axes = plt.subplots(3, len(datasets), figsize=(2.7 * len(datasets), 8.0),
                             sharex=True, sharey=True, squeeze=False)
    axes = np.asarray(axes).reshape(3, len(datasets))
    specs = [
        ("VV", "vv_s_ab", "vv_s_ba"),
        ("RR", "rr_s_ab", "rr_s_ba"),
        ("R→V / V→R", "cross_s_ra_vb_min", "cross_s_va_rb_min"),
    ]
    finite_all = []
    for _, xs, ys in specs:
        finite_all.extend(data[xs].tolist())
        finite_all.extend(data[ys].tolist())
    lim = list(_safe_limits(finite_all))
    for row_index, (label, xs, ys) in enumerate(specs):
        for col_index, dataset in enumerate(datasets):
            ax = axes[row_index, col_index]
            group = data[data["dataset"] == dataset]
            mask = group[xs].notna() & group[ys].notna()
            sc = ax.scatter(group.loc[mask, xs], group.loc[mask, ys],
                            c=group.loc[mask, "Delta_max"], cmap="coolwarm",
                            vmin=-max(0.005, abs(data["Delta_max"].max())),
                            vmax=max(0.005, abs(data["Delta_max"].max())),
                            s=16, linewidths=0)
            ax.plot(lim, lim, color="#999999", linewidth=0.6)
            ax.axhline(0, color="#cccccc", linewidth=0.4)
            ax.axvline(0, color="#cccccc", linewidth=0.4)
            ax.set_xlim(lim)
            ax.set_ylim(lim)
            ax.grid(alpha=0.10)
            ax.tick_params(labelsize=6)
            ax.text(0.04, 0.96, f"n={int(mask.sum())}", transform=ax.transAxes,
                    fontsize=6.5, va="top", color="#444444")
            if row_index == 0:
                ax.set_title(dataset.replace("TCGA", "").strip("-_"), fontsize=8)
            if col_index == 0:
                ax.set_ylabel(f"{label}\ns_BA", fontsize=8)
            if row_index == 2:
                ax.set_xlabel("s_AB", fontsize=8)
    cbar = fig.colorbar(sc, ax=axes.ravel().tolist(), fraction=0.015, pad=0.01)
    cbar.set_label("Delta_max", fontsize=8)
    fig.suptitle("Bidirectional structure s (negative values kept); colour = Delta_max",
                 fontsize=11)
    path = out_dir / "Main_bidirectional_s_panels.png"
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return path.name


def figure_type_delta(frame, out_dir):
    plt = _mpl()
    data = frame[(frame["analysis_status"] == "ok") & frame["vv_type"].notna()]
    order = ["strict_equivalence", "near_high_bidirectional", "strict_derivation",
             "one_sided_high", "one_sided_high_candidate", "partial_overlap",
             "insufficient_support", "not_estimable"]
    order = [label for label in order if (data["vv_type"] == label).any()]
    fig, ax = plt.subplots(figsize=(12.5, 5.8))
    positions = np.arange(len(order))
    for position, label in zip(positions, order):
        values = data.loc[data["vv_type"] == label, "Delta_max"].dropna().values
        if len(values):
            ax.boxplot([values], positions=[position], widths=0.55,
                       showfliers=False, patch_artist=True,
                       boxprops={"facecolor": "#d9e4f0", "edgecolor": "#42566b"},
                       medianprops={"color": "#b23b3b"})
            jitter = np.linspace(-0.16, 0.16, len(values)) if len(values) > 1 else [0]
            ax.scatter(np.full(len(values), position) + jitter, values,
                       s=12, color="#2f4b6e", alpha=0.55, linewidths=0)
        ax.text(position, ax.get_ylim()[1], f"n={len(values)}", ha="center",
                va="bottom", fontsize=8)
    ax.axhline(0, color="#666666", linewidth=0.8)
    ax.set_xticks(positions)
    ax.set_xticklabels([TYPE_DISPLAY.get(label, label) for label in order],
                       rotation=25, ha="right", fontsize=7.5)
    ax.set_ylabel("Delta_max")
    ax.set_title("VV structure type vs joint-Cox gain (partial_overlap = residual supported bucket)")
    ax.grid(axis="y", alpha=0.15)
    fig.tight_layout()
    path = out_dir / "Main_structure_type_delta.png"
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return path.name


def figure_gain_loss_geometry(frame, rank_fold, geom_fold, out_dir):
    plt = _mpl()
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 5.2))
    ok = frame[frame["analysis_status"] == "ok"]
    ax = axes[0]
    sc = ax.scatter(ok["rank_loss_A"], ok["rank_gain_A"], c=ok["Delta_max"],
                    cmap="coolwarm", s=18, linewidths=0)
    ax.set_xlabel("rank loss_A (reference A)")
    ax.set_ylabel("rank gain_A (reference A)")
    ax.set_title("Rank gain vs loss (fold-equal-weight); colour = Delta_max")
    fig.colorbar(sc, ax=ax, fraction=0.046, pad=0.03)
    ax.grid(alpha=0.12)
    ax = axes[1]
    good = geom_fold[geom_fold["status"] == "ok"]
    if len(good):
        merged = good.merge(
            frame[["dataset", "field_a", "field_b", "Delta_max"]],
            on=["dataset", "field_a", "field_b"], how="left")
        for dataset, group in merged.groupby("dataset"):
            ax.scatter(group["Delta_max"], group["rho_risk"], s=8,
                       color=CANCER_COLORS.get(dataset, "#333333"),
                       alpha=0.55, linewidths=0, label=dataset)
        ax.legend(fontsize=5.5, ncol=2, frameon=False, loc="lower right",
                  handletextpad=0.2, columnspacing=0.5)
    ax.axhline(0, color="#666666", linewidth=0.7)
    ax.set_xlabel("Delta_max (pair-level)")
    ax.set_ylabel("rho_risk (fold-level)")
    ax.set_title("Joint-model contribution correlation vs pair gain")
    ax.grid(alpha=0.12)
    fig.tight_layout()
    path = out_dir / "Main_gain_loss_geometry.png"
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return path.name


def figure_theta(frame, rank_fold, geom_fold, out_dir):
    """Fold-matched theta vs fold Delta_max; one fold is one point, no averaging."""
    plt = _mpl()
    good = geom_fold[geom_fold["status"] == "ok"]
    if not len(good) or not len(rank_fold):
        return None
    key = ["dataset", "field_a", "field_b", "fold"]
    rows = []
    for group_key, group in rank_fold.groupby(key):
        refs = {row["reference"]: row for _, row in group.iterrows()}
        if "A" not in refs or "B" not in refs:
            continue
        c_ab = float(refs["A"]["c_ab"])
        c_max = max(float(refs["A"]["c_reference"]), float(refs["B"]["c_reference"]))
        rows.append({
            "dataset": group_key[0], "field_a": group_key[1],
            "field_b": group_key[2], "fold": group_key[3],
            "fold_Delta_max": c_ab - c_max,
        })
    if not rows:
        return None
    fold_delta = pd.DataFrame(rows)
    merged = good.merge(fold_delta, on=key, how="inner")
    fig, ax = plt.subplots(figsize=(9.4, 5.4))
    for dataset, group in merged.groupby("dataset"):
        ax.scatter(group["fold_Delta_max"], group["theta_deg"], s=14,
                   color=CANCER_COLORS.get(dataset, "#333333"),
                   alpha=0.6, linewidths=0, label=dataset)
    ax.legend(fontsize=6, ncol=2, frameon=False, loc="lower right",
              handletextpad=0.2, columnspacing=0.5)
    ax.axvline(0, color="#666666", linewidth=0.7)
    ax.set_xlabel("within-fold Delta_max = C_AB(fold) − max(C_A(fold), C_B(fold))")
    ax.set_ylabel("theta = arccos(rho_risk), degrees (same fold)")
    ax.set_title("Within-fold exploratory: theta vs fold Delta_max (not independent points)")
    ax.grid(alpha=0.12)
    fig.tight_layout()
    path = out_dir / "Main_theta_vs_delta_max.png"
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return path.name


# --------------------------------------------------------------------------- #
# postprocess only: recompute structure labels/tables/figures from saved CSVs
# --------------------------------------------------------------------------- #
def postprocess_outputs(out_dir: Path) -> dict:
    metrics = pd.read_csv(out_dir / "pair_structure_metrics.csv", encoding="utf-8-sig")
    rank_fold = pd.read_csv(out_dir / "rank_decomposition_by_fold.csv", encoding="utf-8-sig")
    geom_fold = pd.read_csv(out_dir / "geometry_by_fold.csv", encoding="utf-8-sig")
    contexts = {}
    for index, row in metrics.iterrows():
        dataset = str(row["dataset"])
        if dataset not in contexts:
            contexts[dataset] = load_structure_context(dataset)
        struct = structure_for_pair(dataset, str(row["field_a"]), str(row["field_b"]),
                                    int(row["n_patients"]), contexts[dataset])
        for key, value in struct.items():
            if key not in ("dataset", "field_a", "field_b"):
                metrics.at[index, key] = value
    metrics.to_csv(out_dir / "pair_structure_metrics.csv", index=False, encoding="utf-8-sig")
    type_summary = summarize_types(metrics)
    type_summary.to_csv(out_dir / "structure_type_summary.csv", index=False, encoding="utf-8-sig")
    rr_summary = summarize_rr(metrics)
    rr_summary.to_csv(out_dir / "rr_type_summary.csv", index=False, encoding="utf-8-sig")
    hyp = hypothesis_summary(metrics)
    figures = []
    try:
        figures.append(figure_vv_s_vs_delta(metrics, out_dir))
        figures.append(figure_rr_s_vs_delta(metrics, out_dir))
        figures.append(figure_bidirectional_panels(metrics, out_dir))
        figures.append(figure_type_delta(metrics, out_dir))
        figures.append(figure_gain_loss_geometry(metrics, rank_fold, geom_fold, out_dir))
        theta_fig = figure_theta(metrics, rank_fold, geom_fold, out_dir)
        if theta_fig:
            figures.append(theta_fig)
    except Exception as exc:
        print(f"[figures] failed: {exc}", flush=True)
    summary_path = out_dir / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    summary["vv_type_counts"] = metrics["vv_type"].value_counts().to_dict()
    summary["rr_type_counts"] = metrics["rr_type"].value_counts().to_dict()
    summary["cross_type_counts"] = metrics["cross_type"].value_counts().to_dict()
    summary["vv_type_label_counts"] = metrics["vv_type_label"].value_counts().to_dict()
    summary["rr_type_label_counts"] = metrics["rr_type_label"].value_counts().to_dict()
    summary["hypotheses"] = hyp
    summary["figures"] = [name for name in figures if name]
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, default=str) + "\n",
        encoding="utf-8")
    print(json.dumps({
        "status": summary.get("status"),
        "pairs": len(metrics),
        "vv_type_counts": summary["vv_type_counts"],
        "rr_type_counts": summary["rr_type_counts"],
    }, ensure_ascii=False))
    return summary


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def main() -> int:
    global N_BOOT
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--n-boot", type=int, default=N_BOOT)
    parser.add_argument("--datasets", type=str, default=None)
    parser.add_argument("--limit-pairs", type=int, default=None)
    parser.add_argument("--postprocess-only", action="store_true",
                        help="recompute structure labels/tables/figures from saved CSVs")
    args = parser.parse_args()
    N_BOOT = int(args.n_boot)
    out_dir = args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.postprocess_only:
        postprocess_outputs(out_dir)
        return 0

    pairs = pd.read_csv(PAIRS_CSV, encoding="utf-8-sig")
    singles = pd.read_csv(SINGLES_CSV, encoding="utf-8-sig")
    if args.datasets:
        wanted = {item.strip() for item in args.datasets.split(",") if item.strip()}
        pairs = pairs[pairs["dataset"].isin(wanted)].copy()
    if args.limit_pairs:
        pairs = pairs.head(int(args.limit_pairs)).copy()
    singles = singles.set_index(["dataset", "field"])
    tasks = build_tasks(pairs, singles)
    print(f"[tasks] {len(tasks)} pairs, workers={args.workers}, n_boot={N_BOOT}", flush=True)

    if args.workers > 1:
        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            results = list(executor.map(analyze_pair, tasks, chunksize=1))
    else:
        results = [analyze_pair(task) for task in tasks]

    metrics_rows, rank_rows, geom_rows = [], [], []
    for result in results:
        metrics_rows.append(result["metrics"])
        rank_rows.extend(result["rank_rows"])
        geom_rows.extend(result["geom_rows"])
    metrics = pd.DataFrame(metrics_rows)
    rank_fold = pd.DataFrame(rank_rows)
    geom_fold = pd.DataFrame(geom_rows)

    metrics.to_csv(out_dir / "pair_structure_metrics.csv", index=False, encoding="utf-8-sig")
    rank_fold.to_csv(out_dir / "rank_decomposition_by_fold.csv", index=False, encoding="utf-8-sig")
    geom_fold.to_csv(out_dir / "geometry_by_fold.csv", index=False, encoding="utf-8-sig")
    type_summary = summarize_types(metrics)
    type_summary.to_csv(out_dir / "structure_type_summary.csv", index=False, encoding="utf-8-sig")
    rr_summary = summarize_rr(metrics)
    rr_summary.to_csv(out_dir / "rr_type_summary.csv", index=False, encoding="utf-8-sig")

    hyp = hypothesis_summary(metrics)
    figures = []
    try:
        figures.append(figure_vv_s_vs_delta(metrics, out_dir))
        figures.append(figure_rr_s_vs_delta(metrics, out_dir))
        figures.append(figure_bidirectional_panels(metrics, out_dir))
        figures.append(figure_type_delta(metrics, out_dir))
        figures.append(figure_gain_loss_geometry(metrics, rank_fold, geom_fold, out_dir))
        theta_fig = figure_theta(metrics, rank_fold, geom_fold, out_dir)
        if theta_fig:
            figures.append(theta_fig)
    except Exception as exc:
        print(f"[figures] failed: {exc}", flush=True)

    ok = metrics[metrics["analysis_status"] == "ok"]
    geometry_ok = geom_fold[geom_fold["status"] == "ok"] if len(geom_fold) else geom_fold
    summary = {
        "status": "complete" if len(ok) == len(metrics) else "partial",
        "pairs_total": int(len(metrics)),
        "pairs_analyzed": int(len(ok)),
        "pair_failures": int(len(metrics) - len(ok)),
        "datasets": sorted(metrics["dataset"].unique().tolist()),
        "n_boot": N_BOOT,
        "delta_max_ci_available": int(ok["Delta_max_ci_low"].notna().sum()),
        "g_norm_ci_available": int(ok["G_norm_ci_low"].notna().sum()),
        "geometry_folds_total": int(len(geom_fold)),
        "geometry_folds_ok": int(len(geometry_ok)),
        "geometry_skip_by_status": geom_fold["status"].value_counts().to_dict()
        if len(geom_fold) else {},
        "geometry_max_abs_risk_diff": float(geometry_ok["max_abs_risk_diff"].max())
        if len(geometry_ok) else None,
        "geometry_max_abs_var_identity_diff": float(
            geometry_ok["var_identity_diff"].abs().max()) if len(geometry_ok) else None,
        "fold_c_max_absdiff_vs_table": float(ok["fold_c_max_absdiff_vs_table"].max())
        if len(ok) else None,
        "rank_identity_max_absdiff": float(
            ok[[column for column in ok.columns
                if column.startswith("rank_identity_maxdiff_")]].abs().max().max())
        if len(ok) else None,
        "vv_type_counts": ok["vv_type"].value_counts().to_dict(),
        "rr_type_counts": ok["rr_type"].value_counts().to_dict(),
        "cross_type_counts": ok["cross_type"].value_counts().to_dict(),
        "hypotheses": hyp,
        "figures": figures,
        "outputs": {
            "pair_metrics": str(out_dir / "pair_structure_metrics.csv"),
            "type_summary": str(out_dir / "structure_type_summary.csv"),
            "rr_summary": str(out_dir / "rr_type_summary.csv"),
            "rank_by_fold": str(out_dir / "rank_decomposition_by_fold.csv"),
            "geometry_by_fold": str(out_dir / "geometry_by_fold.csv"),
        },
    }
    (out_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, default=str) + "\n",
        encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
