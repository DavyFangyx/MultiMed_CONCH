"""IPCW binarization at tau and censoring survival estimation.

Labels: y=1 iff delta and T <= tau; y=0 iff T > tau (any delta); censored
patients with T <= tau are unknown — they are never given a fabricated label,
but their data stay in the censoring KM estimate.  Weights are 1/G(T-) for
events and 1/G(tau) for non-events.  There is no trimming and no capping:
G(T-)==0 or G(tau)==0 raises an explicit insufficient-support error instead
of converting an infinite weight into a finite one.
"""

from __future__ import annotations

import numpy as np
from sksurv.nonparametric import kaplan_meier_estimator

KIND_EVENT = "event"
KIND_NON_EVENT = "non_event"
KIND_UNKNOWN = "unknown"


def censoring_km(times, delta) -> tuple[np.ndarray, np.ndarray]:
    """KM survival of the censoring process (event of interest = censoring).

    ``reverse=True`` is the sksurv reverse KM: at a tied time the death is
    treated as occurring first, which is the project's event-first time
    convention; G(T-) and G(tau) are then read off this step function with
    the left-limit/at rules below.
    """
    times = np.asarray(times, dtype=float)
    event = np.asarray(delta, dtype=bool)
    return kaplan_meier_estimator(event, times, reverse=True)


def g_left_limit(step_times: np.ndarray, surv: np.ndarray, t: float) -> float:
    """G(t-): value just before t; 1.0 before the first censoring step."""
    idx = np.searchsorted(step_times, t, side="left") - 1
    return 1.0 if idx < 0 else float(surv[idx])


def g_at(step_times: np.ndarray, surv: np.ndarray, t: float) -> float:
    """G(t): value at the largest censoring step <= t; 1.0 before any step."""
    idx = np.searchsorted(step_times, t, side="right") - 1
    return 1.0 if idx < 0 else float(surv[idx])


def build_ipcw(times, delta, tau: float) -> dict:
    """Binarize at tau with IPCW weights; see module docstring for rules.

    Inputs are validated up front: mismatched lengths, NaN/infinite times,
    non-binary deltas and invalid tau raise instead of being silently treated
    as unknown observations.
    """
    times = np.asarray(times, dtype=float)
    if times.ndim != 1:
        raise ValueError("times must be a 1-D array")
    raw_delta = np.asarray(delta, dtype=float)
    if raw_delta.ndim != 1 or len(times) != len(raw_delta):
        raise ValueError(
            f"times (len {len(times)}) and delta (len {len(raw_delta)}) must be "
            "1-D arrays of equal length"
        )
    if not np.isfinite(times).all():
        raise ValueError("times contain NaN or infinite values")
    if not np.isfinite(tau) or tau <= 0:
        raise ValueError(f"tau must be finite and > 0, got {tau!r}")
    if not np.all(np.isin(raw_delta, [0.0, 1.0])):
        raise ValueError("delta contains values outside {0, 1}")
    delta = raw_delta.astype(bool)
    step_times, surv = censoring_km(times, delta)
    kinds: list[str] = []
    labels: list[float] = []
    weights: list[float] = []
    g_tau = g_at(step_times, surv, tau)
    if g_tau <= 0.0:
        raise ValueError(
            f"G(tau)={g_tau:.6g} at tau={tau}: censoring support is exhausted "
            "before tau; every non-event weight would be infinite"
        )
    for i, (t, d) in enumerate(zip(times, delta)):
        if d and t <= tau:
            g = g_left_limit(step_times, surv, t)
            if g <= 0.0:
                raise ValueError(
                    f"patient {i}: T={t} with G(T-)={g:.6g}; censoring support "
                    "is exhausted before T, the event weight would be infinite"
                )
            kinds.append(KIND_EVENT)
            labels.append(1.0)
            weights.append(1.0 / g)
        elif t > tau:
            kinds.append(KIND_NON_EVENT)
            labels.append(0.0)
            weights.append(1.0 / g_tau)
        else:
            kinds.append(KIND_UNKNOWN)
            labels.append(np.nan)
            weights.append(np.nan)
    known_weights = np.asarray(
        [w for w, k in zip(weights, kinds) if k != KIND_UNKNOWN], dtype=float
    )
    if not (np.isfinite(known_weights).all() and (known_weights > 0).all()):
        raise ValueError("known-label weights must all be finite and > 0")
    return {
        "kinds": kinds,
        "labels": np.asarray(labels, dtype=float),
        "weights": np.asarray(weights, dtype=float),
        "step_times": step_times,
        "surv": surv,
        "g_tau": g_tau,
        "tau": tau,
    }
