"""Shared-patient bootstrap and hierarchical summary for field-graph results.

The public functions in this module deliberately operate on plain Python
``dict``/JSON-shaped objects.  A result row represents one estimand (for
example ``cancer, field, node_kind, condition_set, metric``) and contains
patient-level predictions.  Rows from the same cancer are resampled with the
same patient indices, so the returned covariance is a covariance of paired
estimands rather than a covariance of independently bootstrapped summaries.

This module does not train models and does not silently repair malformed
patient supports.  Missing fields, unequal supports, and undefined scores are
reported in the returned diagnostics.
"""

from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np


DEFAULT_N_BOOTSTRAP = 2000
DEFAULT_BOOTSTRAP_SEED = 0


def _as_float(value: Any) -> float:
    try:
        value = float(value)
    except (TypeError, ValueError):
        return float("nan")
    return value if math.isfinite(value) else float("nan")


def _row_id(row: Mapping[str, Any], index: int) -> str:
    """Return a stable, human-readable row identifier.

    An explicitly supplied ``row_id`` wins.  Otherwise all identifying labels
    are included, including the score口径/condition labels, so R and V rows can
    never accidentally collapse into one covariance row.
    """

    if row.get("row_id") is not None:
        return str(row["row_id"])
    labels = (
        row.get("cancer", row.get("dataset", "")),
        row.get("field", ""),
        row.get("node_kind", row.get("node", "")),
        row.get("condition_set", row.get("condition", "")),
        row.get("metric", row.get("estimand", "")),
        row.get("score", ""),
    )
    text = "|".join(str(x) for x in labels)
    return text if text.strip("|") else f"row-{index}"


def _patients(row: Mapping[str, Any]) -> list[dict[str, Any]]:
    values = row.get("patients", row.get("fold_predictions"))
    if values is None:
        return []
    if isinstance(values, Mapping):
        raise ValueError("patients must be a list; keyed predictions are not accepted without explicit patient_id")
    out = []
    for value in values:
        item = dict(value)
        # prediction.fit_three_arm keeps arm predictions nested to make the
        # JSON readable; flatten only at this analysis boundary and retain all
        # original keys.  This is not a data imputation step.
        risk = item.get("risk")
        if isinstance(risk, Mapping):
            if "baseline" in risk:
                item.setdefault("risk_baseline", risk["baseline"])
            if "true" in risk:
                item.setdefault("risk_true", risk["true"])
            if "surrogates" in risk:
                item.setdefault("risk_surrogates", risk["surrogates"])
        if "nll0" in item:
            item.setdefault("nll_null", item["nll0"])
        out.append(item)
    return out


def _patient_id(patient: Mapping[str, Any], position: int) -> str:
    value = patient.get("patient_id", patient.get("id", patient.get("case_id")))
    if value is None:
        raise ValueError(f"patient row {position} lacks explicit patient_id")
    return str(value)


def _event(patient: Mapping[str, Any]) -> int | None:
    value = patient.get("event")
    if value is None:
        return None
    try:
        return int(bool(value))
    except (TypeError, ValueError):
        return None


def _time(patient: Mapping[str, Any]) -> float | None:
    if "time" not in patient:
        return None
    try:
        value = float(patient["time"])
    except (TypeError, ValueError):
        return None
    return value if np.isfinite(value) and value >= 0 else None


def _fold(patient: Mapping[str, Any]) -> str:
    if "fold" not in patient:
        raise ValueError("patient row lacks explicit fold")
    return str(patient["fold"])


def _sampling_fold(row: Mapping[str, Any], patient: Mapping[str, Any]) -> str:
    if "fold" in patient:
        return str(patient["fold"])
    estimand = str(row.get("estimand", row.get("effect", row.get("score", "")))).lower()
    if estimand in {"migration", "migration_decline"} or str(row.get("score", "")).lower() in {"migration", "migration_decline"}:
        if "fold_regular" not in patient or "fold_grouped" not in patient:
            raise ValueError("migration patient row requires fold_regular and fold_grouped")
        # Sampling strata use the regular mapping; scoring still evaluates the
        # regular and grouped maps separately in _value_for_row.
        return str(patient["fold_regular"])
    raise ValueError("patient row lacks explicit fold")


def _risk(patient: Mapping[str, Any], arm: str) -> float:
    names = {
        "true": ("risk_true", "risk_real", "risk"),
        "baseline": ("risk_baseline", "risk_base"),
        "regular": ("risk_regular", "risk_conventional", "risk_true"),
        "grouped": ("risk_grouped", "risk_migration", "risk_group"),
    }
    if arm.startswith("surrogate"):
        suffix = arm[len("surrogate") :].lstrip("_ ")
        values = patient.get("risk_surrogates")
        if isinstance(values, Sequence) and not isinstance(values, (str, bytes)):
            try:
                return _as_float(values[int(suffix)])
            except (ValueError, IndexError):
                return float("nan")
        candidates = (f"risk_surrogate_{suffix}", f"risk_surrogates_{suffix}")
    else:
        candidates = names.get(arm, (f"risk_{arm}",))
    for name in candidates:
        if name in patient:
            value = patient[name]
            if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
                return _as_float(value[0]) if value else float("nan")
            return _as_float(value)
    return float("nan")


def _nll(patient: Mapping[str, Any], arm: str) -> float:
    names = {
        "true": ("nll_true", "nll_real"),
        "baseline": ("nll_baseline", "nll_base"),
        "null": ("nll_null", "nll_empty", "nll_intercept"),
        "null_regular": ("nll_null_regular", "nll_null"),
        "null_grouped": ("nll_null_grouped", "nll_null"),
    }
    if arm.startswith("surrogate"):
        suffix = arm[len("surrogate") :].lstrip("_ ")
        values = patient.get("nll_surrogates")
        if isinstance(values, Sequence) and not isinstance(values, (str, bytes)):
            try:
                return _as_float(values[int(suffix)])
            except (ValueError, IndexError):
                return float("nan")
        candidates = (f"nll_surrogate_{suffix}", f"nll_surrogates_{suffix}")
    else:
        candidates = names.get(arm, (f"nll_{arm}",))
    for name in candidates:
        if name in patient:
            return _as_float(patient[name])
    return float("nan")


def _surrogate_count(patients: Sequence[Mapping[str, Any]], kind: str) -> int:
    key = "risk_surrogates" if kind == "risk" else "nll_surrogates"
    count = 0
    for p in patients:
        values = p.get(key)
        if isinstance(values, Sequence) and not isinstance(values, (str, bytes)):
            count = max(count, len(values))
        # Also accept numbered fields emitted by JSON writers.
        for k in p:
            if k.startswith(key[:-1] + "_"):
                suffix = k.rsplit("_", 1)[-1]
                if suffix.isdigit():
                    count = max(count, int(suffix) + 1)
    return count


def _surrogate_value(patient: Mapping[str, Any], kind: str, index: int) -> float:
    key = "risk_surrogates" if kind == "risk" else "nll_surrogates"
    values = patient.get(key)
    if isinstance(values, Sequence) and not isinstance(values, (str, bytes)):
        return _as_float(values[index]) if index < len(values) else float("nan")
    candidates = (f"{key[:-1]}_{index}", f"{key}_{index}")
    for name in candidates:
        if name in patient:
            return _as_float(patient[name])
    return float("nan")


def _concordance(times: Sequence[Any], events: Sequence[Any], risks: Sequence[Any], *, tied_tol: float = 1e-8) -> float:
    """Harrell-style C with ties contributing half credit.

    The implementation is intentionally local and dependency-free; this keeps
    the bootstrap usable in the base Python environment.  A pair is usable if
    the earlier observed time is an event.
    """

    t = np.asarray([_as_float(x) for x in times], dtype=float)
    e = np.asarray([int(bool(x)) if x is not None else -1 for x in events])
    r = np.asarray([_as_float(x) for x in risks], dtype=float)
    # Invalid predictions are not silently excluded: the estimand is
    # non-estimable for this resample and is reported as NaN by the caller.
    if not (len(t) == len(e) == len(r)) or not np.all(np.isfinite(t)) or not np.all(np.isfinite(r)) or not np.all((e == 0) | (e == 1)):
        return float("nan")
    if len(t) < 2:
        return float("nan")
    # Vectorized upper-triangle calculation.  It is algebraically identical to
    # the pair loop but avoids Python work in the 2,000 x K bootstrap path.
    ii, jj = np.triu_indices(len(t), k=1)
    left = (e[ii] == 1) & ((t[ii] < t[jj]) | ((t[ii] == t[jj]) & (e[jj] == 0)))
    right = (e[jj] == 1) & ((t[jj] < t[ii]) | ((t[jj] == t[ii]) & (e[ii] == 0)))
    comparable_mask = left | right
    if not np.any(comparable_mask):
        return float("nan")
    earlier_risk = np.where(left, r[ii], r[jj])
    later_risk = np.where(left, r[jj], r[ii])
    diff = earlier_risk - later_risk
    concordance = np.where(diff > tied_tol, 1.0,
                           np.where(np.abs(diff) <= tied_tol, 0.5, 0.0))
    concordant = float(np.sum(concordance[comparable_mask]))
    comparable = float(np.sum(comparable_mask))
    return concordant / comparable if comparable else float("nan")


def _mean(values: Iterable[float]) -> float:
    arr = np.asarray(list(values), dtype=float)
    return float(np.mean(arr)) if arr.size and np.all(np.isfinite(arr)) else float("nan")


def _score(patients: Sequence[Mapping[str, Any]], indices: Sequence[int], arm: str,
           score: str, *, fold_key: str = "fold") -> float:
    selected = [patients[i] for i in indices]
    if not selected:
        return float("nan")
    if any(fold_key not in p for p in selected):
        return float("nan")
    folds = list(dict.fromkeys(str(p[fold_key]) for p in selected))
    if len(folds) > 1:
        # Fold estimates are averaged with equal weight, as required by the
        # external 5-fold protocol.  A degenerate fold is not discarded.
        fold_scores = []
        for fold in folds:
            sub = [i for i in indices if str(patients[i][fold_key]) == fold]
            fold_scores.append(_score(patients, sub, arm, score, fold_key=fold_key))
        return _mean(fold_scores) if all(np.isfinite(x) for x in fold_scores) else float("nan")
    score_l = score.lower().replace("-", "_")
    if score_l in {"c", "cindex", "c_index", "concordance"}:
        times = [p.get("time", p.get("duration", p.get("y"))) for p in selected]
        events = [_event(p) for p in selected]
        return _concordance(times, events, [_risk(p, arm) for p in selected])
    if score_l in {"nll", "loss"}:
        return _mean(_nll(p, arm) for p in selected)
    if score_l in {"v", "availability", "available"}:
        loss = _mean(_nll(p, arm) for p in selected)
        null_arm = f"null_{arm}" if arm in {"regular", "grouped"} else "null"
        null = _mean(_nll(p, null_arm) for p in selected)
        if not np.isfinite(loss) or not np.isfinite(null) or null == 0:
            return float("nan")
        return 1.0 - loss / null
    raise ValueError(f"unsupported score口径: {score!r}")


def _score_from_row(row: Mapping[str, Any], patients: Sequence[Mapping[str, Any]],
                    indices: Sequence[int], arm: str | None = None) -> float:
    """Score a row, accepting either patient-level predictions or fixed values."""

    score = str(row.get("score", row.get("metric", "cindex")))
    if arm is None:
        arm = str(row.get("arm", "true"))
    if patients:
        return _score(patients, indices, arm, score)
    value = row.get("value", row.get("estimate"))
    return _as_float(value)


def _arm_scores(row: Mapping[str, Any], patients: Sequence[Mapping[str, Any]],
                indices: Sequence[int]) -> dict[str, float]:
    score = str(row.get("score", row.get("metric", "cindex")))
    if not patients:
        # For a precomputed three-arm row, retain explicit scores.  Such rows
        # cannot produce a patient bootstrap and are marked below.
        base = _as_float(row.get("baseline"))
        true = _as_float(row.get("true"))
        surrogates = [_as_float(x) for x in row.get("surrogates", [])]
    else:
        base = _score(patients, indices, "baseline", score)
        true = _score(patients, indices, "true", score)
        k = _surrogate_count(patients, "risk" if score.lower().startswith("c") else "nll")
        surrogates = [_score(patients, indices, f"surrogate_{j}", score) for j in range(k)]
        if score.lower() in {"v", "availability", "available"}:
            # _score's surrogate arm uses the corresponding surrogate NLL and
            # the same sampled null denominator for every K model.
            pass
    surrogate_mean = _mean(surrogates)
    return {
        "baseline": base,
        "true": true,
        "surrogates": surrogate_mean,
        "delta_v": true - base if np.isfinite(true) and np.isfinite(base) else float("nan"),
        "g": surrogate_mean - base if np.isfinite(surrogate_mean) and np.isfinite(base) else float("nan"),
        "u": true - surrogate_mean if np.isfinite(true) and np.isfinite(surrogate_mean) else float("nan"),
        "n_surrogates": float(len(surrogates)),
    }


def _row_patient_map(row: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    patients = _patients(row)
    return {_patient_id(p, i): p for i, p in enumerate(patients)}


def _value_for_row(row: Mapping[str, Any], patients: Sequence[Mapping[str, Any]],
                   indices: Sequence[int]) -> tuple[float, dict[str, float] | None]:
    """Return one estimand and (for three-arm rows) its decomposition."""

    score_name = str(row.get("score", row.get("metric", "cindex"))).lower()
    estimand = str(row.get("estimand", row.get("effect", "delta_v"))).lower()
    if estimand in {"migration", "migration_decline"} or score_name in {"migration", "migration_decline"}:
        migration_score = str(row.get("migration_score", row.get("metric", "cindex")))
        if migration_score.lower() in {"migration", "migration_decline"}:
            migration_score = "cindex"
        regular = _score(patients, indices, "regular", migration_score, fold_key="fold_regular")
        grouped = _score(patients, indices, "grouped", migration_score, fold_key="fold_grouped")
        return (regular - grouped if np.isfinite(regular) and np.isfinite(grouped) else float("nan"), None)
    if row.get("arm") in {"baseline", "true"} and not row.get("three_arm", False):
        return _score_from_row(row, patients, indices, str(row.get("arm"))), None
    dec = _arm_scores(row, patients, indices)
    return dec.get(estimand, dec["delta_v"]), dec


def _common_support(rows: Sequence[Mapping[str, Any]]) -> tuple[dict[str, list[str]], list[dict[str, Any]], set[str]]:
    """Build cancer/fold/event strata from the first row's explicit support.

    The support is shared across rows in a cancer.  Other rows are checked
    against it and their differences are reported; no patient is fabricated,
    truncated, or silently re-folded.
    """

    groups: dict[str, list[str]] = {}
    diagnostics: list[dict[str, Any]] = []
    invalid_cancers: set[str] = set()
    first_by_cancer: dict[str, dict[str, dict[str, Any]]] = {}
    for row_index, row in enumerate(rows):
        cancer = str(row.get("cancer", row.get("dataset", "")))
        try:
            mapping = _row_patient_map(row)
        except (TypeError, ValueError) as exc:
            diagnostics.append({"row": row_index, "cancer": cancer, "issue": "invalid_patient_schema", "detail": str(exc)})
            invalid_cancers.add(cancer)
            continue
        if len(mapping) != len(_patients(row)):
            diagnostics.append({"row": row_index, "cancer": cancer, "issue": "duplicate_patient_id"})
            invalid_cancers.add(cancer)
        if cancer not in first_by_cancer:
            first_by_cancer[cancer] = mapping
            for pid, p in mapping.items():
                if _event(p) is None:
                    diagnostics.append({"row": row_index, "patient_id": pid, "issue": "missing_event"})
                    invalid_cancers.add(cancer)
                if _time(p) is None:
                    diagnostics.append({"row": row_index, "patient_id": pid, "issue": "invalid_time"})
                    invalid_cancers.add(cancer)
                try:
                    _sampling_fold(row, p)
                except ValueError as exc:
                    diagnostics.append({"row": row_index, "patient_id": pid, "issue": "missing_fold", "detail": str(exc)})
                    invalid_cancers.add(cancer)
                groups.setdefault(cancer, []).append(pid)
            continue
        first_ids = set(first_by_cancer[cancer])
        ids = set(mapping)
        if ids != first_ids:
            invalid_cancers.add(cancer)
            diagnostics.append({
                "row": row_index,
                "cancer": cancer,
                "issue": "patient_support_mismatch",
                "missing_from_row": sorted(first_ids - ids),
                "extra_in_row": sorted(ids - first_ids),
            })
        for pid in sorted(ids & first_ids):
            ref, got = first_by_cancer[cancer][pid], mapping[pid]
            try:
                fold_ref, fold_got = _sampling_fold(row, ref), _sampling_fold(row, got)
            except ValueError as exc:
                invalid_cancers.add(cancer)
                diagnostics.append({"row": row_index, "cancer": cancer, "patient_id": pid,
                                    "issue": "missing_fold", "detail": str(exc)})
                continue
            if fold_ref != fold_got or _event(ref) != _event(got) or _time(ref) != _time(got):
                invalid_cancers.add(cancer)
                diagnostics.append({"row": row_index, "cancer": cancer, "patient_id": pid,
                                    "issue": "fold_or_event_mismatch",
                                    "reference_fold": fold_ref, "row_fold": fold_got,
                                    "reference_event": _event(ref), "row_event": _event(got),
                                    "reference_time": _time(ref), "row_time": _time(got)})
    return groups, diagnostics, invalid_cancers


def _bootstrap_indices(rows: Sequence[Mapping[str, Any]], n_bootstrap: int, seed: int) -> tuple[list[np.ndarray], dict[str, Any]]:
    groups, diagnostics, invalid_cancers = _common_support(rows)
    first_by_cancer: dict[str, dict[str, dict[str, Any]]] = {}
    first_row_by_cancer: dict[str, Mapping[str, Any]] = {}
    for row in rows:
        cancer = str(row.get("cancer", row.get("dataset", "")))
        if cancer not in first_by_cancer:
            first_row_by_cancer[cancer] = row
            try:
                first_by_cancer[cancer] = _row_patient_map(row)
            except (TypeError, ValueError):
                first_by_cancer[cancer] = {}
    rng = np.random.default_rng(seed)
    # A sample is a dictionary cancer -> sampled patient IDs.  This avoids any
    # accidental dependence on row order while making cross-row pairing exact.
    samples: list[dict[str, list[str]]] = []
    strata_by_cancer: dict[str, list[list[str]]] = {}
    for cancer, ids in groups.items():
        ref = first_by_cancer[cancer]
        strata: dict[tuple[str, int | None], list[str]] = defaultdict(list)
        for pid in ids:
            strata[(_sampling_fold(first_row_by_cancer[cancer], ref[pid]), _event(ref[pid]))].append(pid)
        strata_by_cancer[cancer] = [sorted(x) for x in strata.values()]
    for _ in range(int(n_bootstrap)):
        sample: dict[str, list[str]] = {}
        for cancer, strata in strata_by_cancer.items():
            picked: list[str] = []
            for stratum in strata:
                if not stratum:
                    continue
                picked.extend(stratum[int(i)] for i in rng.integers(0, len(stratum), size=len(stratum)))
            sample[cancer] = picked
        samples.append(sample)
    return samples, {"support_diagnostics": diagnostics, "invalid_cancers": sorted(invalid_cancers), "strata": {k: [len(x) for x in v] for k, v in strata_by_cancer.items()}}


def _indices_for_sample(row: Mapping[str, Any], sample_ids: Sequence[str]) -> list[int]:
    patients = _patients(row)
    by_id = {_patient_id(p, i): i for i, p in enumerate(patients)}
    return [by_id[pid] for pid in sample_ids if pid in by_id]


def summarize_shared_bootstrap(rows: Sequence[Mapping[str, Any]], *, n_bootstrap: int = DEFAULT_N_BOOTSTRAP,
                              seed: int = DEFAULT_BOOTSTRAP_SEED, alpha: float = 0.05) -> dict[str, Any]:
    """Compute paired G/U/ΔV, migration, and a shared-bootstrap covariance.

    Parameters
    ----------
    rows:
        JSON-shaped estimand rows.  Each row must carry ``cancer`` and
        patient-level predictions in ``patients`` (or ``patient_rows``).  A
        patient has ``patient_id``, ``fold``, ``event``, ``time`` and the
        appropriate ``risk_*`` or ``nll_*`` values.  Surrogates are a list in
        ``risk_surrogates``/``nll_surrogates``.
    n_bootstrap, seed:
        Patient-level, fold/event-stratified resampling controls.
    alpha:
        Two-sided percentile interval tail probability.

    Returns a dict suitable for JSON serialization.  ``bootstrap_values`` is
    retained (including NaN entries) to make all degenerate resamples auditable;
    JSON writers may encode NaN according to their normal policy.
    """

    rows = list(rows)
    samples, support_info = _bootstrap_indices(rows, n_bootstrap, seed)
    row_ids = [_row_id(r, i) for i, r in enumerate(rows)]
    if len(set(row_ids)) != len(row_ids):
        raise ValueError("row_id must be unique; duplicate estimands cannot be aligned in covariance")

    values = np.full((len(rows), len(samples)), np.nan, dtype=float)
    decomposition = np.full((len(rows), len(samples), 4), np.nan, dtype=float)
    failures: list[dict[str, Any]] = []
    # The first row of each cancer defines the canonical patient support.  All
    # rows still use their own prediction arrays, indexed by canonical IDs.
    for j, sample in enumerate(samples):
        for i, row in enumerate(rows):
            cancer = str(row.get("cancer", row.get("dataset", "")))
            patients = _patients(row)
            ids = sample.get(cancer, [])
            indices = _indices_for_sample(row, ids)
            if cancer in set(support_info.get("invalid_cancers", [])):
                failures.append({"bootstrap": j, "row": i, "row_id": row_ids[i], "reason": "invalid_shared_support"})
                continue
            if not patients:
                failures.append({"bootstrap": j, "row": i, "row_id": row_ids[i], "reason": "missing_patient_predictions"})
                continue
            if not indices:
                failures.append({"bootstrap": j, "row": i, "row_id": row_ids[i], "reason": "empty_resampled_support"})
                continue
            value, dec = _value_for_row(row, patients, indices)
            if dec is not None:
                decomposition[i, j] = [dec["g"], dec["u"], dec["delta_v"], dec["n_surrogates"]]
            values[i, j] = value
            if not np.isfinite(value):
                failures.append({"bootstrap": j, "row": i, "row_id": row_ids[i], "reason": "undefined_score_or_degenerate_resample"})

    summary_rows: list[dict[str, Any]] = []
    for i, row in enumerate(rows):
        arr = values[i]
        # The point estimate is computed from the original patient predictions,
        # never from the bootstrap mean.  A single undefined resample invalidates
        # the interval rather than being dropped to manufacture an interval.
        patients = _patients(row)
        original = list(range(len(patients)))
        try:
            point, _ = _value_for_row(row, patients, original)
        except (TypeError, ValueError, KeyError):
            point = float("nan")
        valid = arr[np.isfinite(arr)]
        has_degenerate = valid.size != arr.size
        if not has_degenerate and valid.size:
            q = np.quantile(arr, [alpha / 2, 1 - alpha / 2])
            ci = [float(q[0]), float(q[1])]
        else:
            ci = [float("nan"), float("nan")]
        estimate = point
        out = dict(row)
        out.update({"row_id": row_ids[i], "estimate": estimate, "ci": ci,
                    "n_bootstrap": int(len(arr)), "n_valid_bootstrap": int(valid.size),
                    "n_degenerate_bootstrap": int(len(arr) - valid.size)})
        if decomposition[i, :, 0].size and not has_degenerate:
            for k, name in enumerate(("g", "u", "delta_v")):
                d = decomposition[i, :, k]
                if np.all(np.isfinite(d)):
                    out[f"{name}_bootstrap_mean"] = float(np.mean(d))
                    out[f"{name}_bootstrap_ci"] = [float(np.quantile(d, alpha / 2)), float(np.quantile(d, 1 - alpha / 2))]
        summary_rows.append(out)

    covariance, covariance_counts = _pairwise_covariance(values, rows)
    identity_errors = []
    for d in decomposition.reshape(-1, 4):
        if np.all(np.isfinite(d[:3])):
            identity_errors.append(abs(float(d[2] - d[0] - d[1])))
    verification = {
        "delta_v_equals_g_plus_u": bool(not identity_errors or max(identity_errors) <= 1e-10),
        "max_abs_decomposition_error": float(max(identity_errors)) if identity_errors else 0.0,
        "n_identity_checks": len(identity_errors),
        "degenerate_resamples_retained": True,
        "covariance_row_order_exact": True,
    }
    zero_variance = [row_ids[i] for i in range(len(rows))
                     if np.isfinite(values[i]).sum() >= 2 and np.nanvar(values[i]) == 0]
    return {
        "status": "complete" if not failures else "partial",
        "n_bootstrap": int(n_bootstrap),
        "bootstrap_seed": int(seed),
        "alpha": float(alpha),
        "rows": summary_rows,
        "row_order": [{"index": i, "row_id": rid, **{k: rows[i].get(k) for k in ("cancer", "field", "node_kind", "condition_set", "metric", "score") if k in rows[i]}} for i, rid in enumerate(row_ids)],
        "bootstrap_values": values.tolist(),
        "covariance": covariance.tolist(),
        "covariance_pair_counts": covariance_counts.tolist(),
        "covariance_zero_variance": [bool(np.isfinite(values[i]).sum() >= 2 and np.nanvar(values[i]) == 0) for i in range(len(rows))],
        "zero_variance_rows": zero_variance,
        "failures": failures,
        "verification": verification,
        **support_info,
    }


def _pairwise_covariance(values: np.ndarray, rows: Sequence[Mapping[str, Any]]) -> tuple[np.ndarray, np.ndarray]:
    n = values.shape[0]
    cov = np.zeros((n, n), dtype=float)
    counts = np.zeros((n, n), dtype=int)
    cancers = [str(r.get("cancer", r.get("dataset", ""))) for r in rows]
    for i in range(n):
        for j in range(i, n):
            # Independent cancer blocks are explicitly zero, not inferred by
            # padding missing samples.  Within a cancer use paired replicates.
            if i != j and cancers[i] != cancers[j]:
                continue
            mask = np.isfinite(values[i]) & np.isfinite(values[j])
            counts[i, j] = counts[j, i] = int(mask.sum())
            # Do not pairwise-delete degenerate draws and then present a
            # seemingly valid covariance.  The failed block remains NaN and
            # is handled as an explicit non-estimable row by the caller.
            if mask.sum() != values.shape[1]:
                cov[i, j] = cov[j, i] = float("nan")
            elif mask.sum() >= 2:
                c = float(np.cov(values[i], values[j], ddof=1)[0, 1])
                cov[i, j] = cov[j, i] = c
            else:
                cov[i, j] = cov[j, i] = float("nan")
    return cov, counts


def _prediction_rows(payload: Any) -> list[dict[str, Any]]:
    """Adapt the prediction stage's explicit rows to this summary boundary."""
    if isinstance(payload, Sequence) and not isinstance(payload, (str, bytes, Mapping)):
        return [dict(x) for x in payload]
    if not isinstance(payload, Mapping):
        raise TypeError("prediction payload must be a mapping or sequence of rows")
    for key in ("rows", "predictions", "experiments"):
        value = payload.get(key)
        if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
            return [dict(x) for x in value]
    # fit_three_arm output is wrapped once with metadata.  Do not infer missing
    # labels: metadata must carry dataset/field/condition_set explicitly.
    if "patients" in payload or "fold_predictions" in payload:
        metadata = payload.get("metadata", {})
        if not isinstance(metadata, Mapping):
            raise ValueError("single prediction result requires metadata labels")
        row = {
            "cancer": payload.get("cancer", metadata.get("dataset")),
            "field": payload.get("field", metadata.get("target")),
            "node_kind": payload.get("node_kind", metadata.get("target_kind")),
            "condition_set": payload.get("condition_set", metadata.get("condition_set")),
            "patients": payload.get("patients", payload.get("fold_predictions")),
        }
        missing = [k for k in ("cancer", "field", "node_kind", "condition_set") if row[k] in (None, "")]
        if missing:
            raise ValueError(f"single prediction result lacks labels: {missing}")
        row.update({k: payload[k] for k in ("row_id", "score", "estimand", "metric", "arm", "three_arm") if k in payload})
        return [row]
    raise ValueError("prediction payload has no explicit rows")


def summarize_predictions(payload: Any, *, n_bootstrap: int = DEFAULT_N_BOOTSTRAP,
                          seed: int = DEFAULT_BOOTSTRAP_SEED, alpha: float = 0.05) -> dict[str, Any]:
    """Top-level summary-stage interface for prediction rows."""
    rows = _prediction_rows(payload)
    output = summarize_shared_bootstrap(rows, n_bootstrap=n_bootstrap, seed=seed, alpha=alpha)
    output["input_row_count"] = len(rows)
    return output


def rma_mv(effect_rows: Sequence[Mapping[str, Any]], covariance: Sequence[Sequence[float]], *,
           rscript: str | None = None, timeout: int = 120) -> dict[str, Any]:
    """Run the required ``metafor::rma.mv`` model, or return explicit blocked.

    No Python mixed-model substitute is used.  Inputs are written to a
    persistent isolated run directory and returned for auditability.
    """

    rows = [dict(r) for r in effect_rows]
    for row in rows:
        if "cancer" not in row and "dataset" in row:
            row["cancer"] = row["dataset"]
    V = np.asarray(covariance, dtype=float)
    if V.shape != (len(rows), len(rows)):
        return {"status": "blocked", "reason": "covariance shape does not match effect row order",
                "shape": list(V.shape), "n_rows": len(rows)}
    if not np.all(np.isfinite(V)):
        return {"status": "blocked", "reason": "covariance contains non-finite entries; no rows were dropped"}
    if not np.allclose(V, V.T, rtol=0.0, atol=1e-12):
        return {"status": "blocked", "reason": "covariance is not symmetric; no symmetrization was applied"}
    eig_min = float(np.min(np.linalg.eigvalsh(V))) if V.size else 0.0
    if eig_min < -1e-10:
        return {"status": "blocked", "reason": "covariance is not positive semidefinite; no jitter was applied", "min_eigenvalue": eig_min}
    required = ("estimate", "cancer", "field")
    missing = [key for key in required if any(key not in r for r in rows)]
    if missing:
        return {"status": "blocked", "reason": f"missing rma.mv columns: {missing}"}
    nonfinite_effects = [i for i, r in enumerate(rows) if not np.isfinite(_as_float(r.get("estimate")))]
    if nonfinite_effects:
        return {"status": "blocked", "reason": "effect rows contain non-finite estimates; no rows were dropped",
                "non_estimable_rows": nonfinite_effects}
    score_keys = {str(r.get("score", r.get("metric", ""))) for r in rows}
    estimand_keys = {str(r.get("estimand", r.get("effect", ""))) for r in rows}
    if len(score_keys) > 1 or len(estimand_keys) > 1:
        return {"status": "blocked", "reason": "rma.mv requires one score and estimand per model",
                "scores": sorted(score_keys), "estimands": sorted(estimand_keys)}
    zero_variance = [i for i in range(len(rows)) if V[i, i] == 0.0]
    estimable = [i for i in range(len(rows)) if i not in zero_variance]
    if not estimable:
        return {"status": "partial", "reason": "all rows are deterministic zero-variance effects; reported separately",
                "zero_variance_rows": zero_variance, "zero_variance_effects": [rows[i] for i in zero_variance]}
    if zero_variance:
        rows = [rows[i] for i in estimable]
        V = V[np.ix_(estimable, estimable)]
    executable = rscript or shutil.which("Rscript")
    if not executable:
        return {"status": "blocked", "reason": "Rscript not found on PATH", "required": "metafor::rma.mv",
                "zero_variance_rows": zero_variance}
    executable = str(executable)
    try:
        probe = subprocess.run([executable, "-e", "if (!requireNamespace('metafor', quietly=TRUE)) quit(status=42)"],
                               text=True, capture_output=True, timeout=timeout, check=False)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"status": "blocked", "reason": f"unable to execute Rscript: {exc}", "required": "metafor::rma.mv"}
    if probe.returncode != 0:
        return {"status": "blocked", "reason": "Rscript found but R package metafor is unavailable", "required": "metafor::rma.mv",
                "stdout": probe.stdout, "stderr": probe.stderr, "returncode": probe.returncode}

    # R's read.csv handles categorical labels safely when written with csv
    # quoting.  The formula includes the requested fixed labels and exactly
    # three random intercepts (cancer, field, cancer×field).
    # Keep the isolated input/output bundle for auditability.  In particular,
    # do not use TemporaryDirectory: automatic deletion would hide the exact R
    # inputs and conflict with the repository's explicit deletion policy.
    root = Path(os.environ.get("FIELD_GRAPH_RMA_DIR", "/tmp/field_graph_rma"))
    root.mkdir(parents=True, exist_ok=True)
    tmp = tempfile.mkdtemp(prefix="run_", dir=str(root))
    data_path = Path(tmp) / "effects.csv"
    cov_path = Path(tmp) / "V.csv"
    import csv
    keys = sorted({k for r in rows for k in r if isinstance(r.get(k), (str, int, float, bool)) or r.get(k) is None})
    if "estimate" not in keys:
        keys.insert(0, "estimate")
    with data_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=keys, extrasaction="ignore")
        writer.writeheader()
        writer.writerows({k: r.get(k, "") for k in keys} for r in rows)
    np.savetxt(cov_path, V, delimiter=",")
    r_code = (
            "suppressPackageStartupMessages(library(metafor));"
            f"d<-read.csv({json.dumps(str(data_path))},check.names=FALSE);"
            f"V<-as.matrix(read.csv({json.dumps(str(cov_path))},header=FALSE,check.names=FALSE));"
            "d$cancer<-factor(d$cancer); d$field<-factor(d$field);"
            "d$cancer_field<-interaction(d$cancer,d$field,drop=TRUE);"
            "fix<-intersect(c('class','category','structure_label','node_kind','condition_set','score'),names(d));"
            "form<-if(length(fix)) as.formula(paste('~',paste(fix,collapse='+'))) else ~1;"
            "fit<-rma.mv(yi=d$estimate,V=V,mods=form,random=list(~1|d$cancer,~1|d$field,~1|d$cancer_field),data=d,method='REML');"
            "cat('FIELD_GRAPH_FIXED_EFFECTS_BEGIN\\n'); print(coef(summary(fit))); cat('FIELD_GRAPH_FIXED_EFFECTS_END\\n');"
            "cat('FIELD_GRAPH_VARIANCE_COMPONENTS_BEGIN\\n'); print(fit$sigma2); print(fit$tau2); cat('FIELD_GRAPH_VARIANCE_COMPONENTS_END\\n')"
        )
    try:
        result = subprocess.run([executable, "-e", r_code], text=True, capture_output=True,
                                timeout=timeout, check=False)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"status": "blocked", "reason": f"rma.mv execution failed: {exc}", "required": "metafor::rma.mv", "input_dir": str(tmp)}
    if result.returncode != 0:
        return {"status": "partial", "reason": "metafor::rma.mv returned non-zero", "returncode": result.returncode,
                "stdout": result.stdout, "stderr": result.stderr, "required": "metafor::rma.mv", "input_dir": str(tmp)}
    return {"status": "complete", "method": "metafor::rma.mv", "stdout": result.stdout, "stderr": result.stderr,
            "returncode": result.returncode, "input_dir": str(tmp), "zero_variance_rows": zero_variance,
            "fixed_effects_in_stdout": True, "variance_components_in_stdout": True}


def run_meta_analysis(summary: Mapping[str, Any], out_dir: str | Path | None = None,
                      *, rscript: str | None = None, timeout: int = 120) -> dict[str, Any]:
    """Run one mandated metafor model per score/estimand block.

    G, U, ΔV, C and v are never mixed in one model.  Zero-variance rows are
    returned by each block as deterministic effects and are not jittered.
    """
    rows = [dict(r) for r in summary.get("rows", [])]
    covariance = np.asarray(summary.get("covariance", []), dtype=float)
    if covariance.shape != (len(rows), len(rows)):
        result = {"status": "blocked", "reason": "summary covariance shape does not match rows",
                  "shape": list(covariance.shape), "n_rows": len(rows)}
    else:
        groups: dict[tuple[str, str], list[int]] = defaultdict(list)
        for i, row in enumerate(rows):
            key = (str(row.get("score", row.get("metric", ""))),
                   str(row.get("estimand", row.get("effect", ""))))
            groups[key].append(i)
        group_results = []
        for key, indices in groups.items():
            subrows = [rows[i] for i in indices]
            subcov = covariance[np.ix_(indices, indices)]
            item = rma_mv(subrows, subcov, rscript=rscript, timeout=timeout)
            item["score"] = key[0]
            item["estimand"] = key[1]
            item["summary_row_indices"] = indices
            group_results.append(item)
        statuses = {x.get("status") for x in group_results}
        status = "complete" if statuses == {"complete"} else "partial" if "partial" in statuses or "complete" in statuses else "blocked"
        result = {"status": status, "method": "metafor::rma.mv", "groups": group_results,
                  "group_count": len(group_results)}
    if out_dir is not None:
        path = Path(out_dir)
        path.mkdir(parents=True, exist_ok=True)
        (path / "rma_mv_result.json").write_text(
            json.dumps(result, ensure_ascii=False, allow_nan=False, default=lambda x: None, indent=2),
            encoding="utf-8",
        )
    return result


# Concise aliases for callers using the terminology from the experiment plan.
shared_bootstrap = summarize_shared_bootstrap
build_shared_covariance = _pairwise_covariance
rma_mv_summary = rma_mv


__all__ = [
    "DEFAULT_N_BOOTSTRAP", "DEFAULT_BOOTSTRAP_SEED", "summarize_shared_bootstrap",
    "shared_bootstrap", "build_shared_covariance", "summarize_predictions",
    "rma_mv", "rma_mv_summary", "run_meta_analysis",
]
