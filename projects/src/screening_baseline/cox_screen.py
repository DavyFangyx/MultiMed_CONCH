"""Classic unregularized Cox stepwise screening (partial AIC + C-index).

The null model contributes its analytic partial log-likelihood at beta=0 with
Efron tie handling (matching lifelines' default); its C-index baseline is 0.5.
Each candidate field enters with all of its design columns at once; the design
is reduced to independent columns before fitting so that the partial AIC
counts actual identifiable coefficients, never raw or padded column counts.
Fit failures are recorded with their reasons and never masked by
regularization or relaxed checks.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from .data import design_for_fields
from .stepwise import accepts as _accepts
from .stepwise import run_stepwise_core


def null_partial_loglik(times, delta, tie: str = "efron") -> float:
    """Partial log-likelihood at beta=0.

    Efron: -sum_t sum_{m=0}^{d_t-1} log(R_t - m); Breslow: -sum_t d_t log(R_t).
    """
    times = np.asarray(times, dtype=float)
    delta = np.asarray(delta, dtype=bool)
    if not delta.any():
        raise ValueError("no events in the screening cohort; Cox is undefined")
    event_times = times[delta]
    unique_times, counts = np.unique(event_times, return_counts=True)
    ll = 0.0
    for t, d in zip(unique_times, counts):
        r = int((times >= t).sum())
        if tie == "efron":
            ll -= float(np.sum(np.log(r - np.arange(d))))
        elif tie == "breslow":
            ll -= float(d * np.log(r))
        else:
            raise ValueError(f"unsupported tie method {tie!r}")
    return ll


def fit_lifelines_cox(X, names, times, delta, tie: str = "efron") -> dict:
    """Fit an unregularized Cox model with lifelines (Efron ties).

    A lifelines ConvergenceError, a ConvergenceWarning, or non-finite
    statistics all mean the unregularized fit is not trustworthy and the step
    fails — never silently accepted into the screening.  Unrelated warnings
    (e.g. DeprecationWarning) are recorded without failing the fit.  A
    zero-event value group is recorded as an observation only; it is a risk
    hint, not an unconditional proof of separation, so it is never injected
    into the failure reason.
    """
    from lifelines import CoxPHFitter
    from lifelines.exceptions import ConvergenceError, ConvergenceWarning

    frame = pd.DataFrame(np.asarray(X, dtype=float), columns=[str(n) for n in names])
    frame["_t"] = np.asarray(times, dtype=float)
    frame["_e"] = np.asarray(delta, dtype=bool)
    model = CoxPHFitter()
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            model.fit(frame, duration_col="_t", event_col="_e")
    except ConvergenceError as err:
        return {"status": "failed", "error": f"ConvergenceError: {err}",
                "note": _zero_event_observation(X, delta)}
    except Exception as err:  # noqa: BLE001 — failure must be recorded, not masked
        return {"status": "failed", "error": f"{type(err).__name__}: {err}",
                "note": _zero_event_observation(X, delta)}
    convergence_warnings = [
        w for w in caught if isinstance(w.message, ConvergenceWarning)
    ]
    if convergence_warnings:
        texts = "; ".join(str(w.message) for w in convergence_warnings)
        return {
            "status": "failed",
            "error": f"ConvergenceWarning: {texts}",
            "note": _zero_event_observation(X, delta),
        }
    ll = float(model.log_likelihood_)
    aic = float(model.AIC_partial_)
    ci = float(model.concordance_index_)
    if not all(np.isfinite(v) for v in (ll, aic, ci)):
        return {
            "status": "failed",
            "error": f"non-finite statistics: ll={ll} aic={aic} ci={ci}",
            "note": _zero_event_observation(X, delta),
        }
    other_warnings = [w for w in caught if not isinstance(w.message, ConvergenceWarning)]
    return {
        "status": "ok",
        "warning": "; ".join(str(w.message) for w in other_warnings) or None,
        "note": _zero_event_observation(X, delta),
        "ll": ll,
        "aic": aic,
        "ci": ci,
        "k": len(names),
        "n_events": int(np.asarray(delta, dtype=bool).sum()),
    }


def _zero_event_observation(X, delta) -> str | None:
    """Count 0/1 design columns with a value group that has zero events.

    This is an observation only (a risk hint for separation), not a proof of
    it; the failure reason text always keeps the fitter's original message.
    """
    X = np.asarray(X, dtype=float)
    delta = np.asarray(delta, dtype=bool)
    if X.shape[1] == 0:
        return None
    flags: list[str] = []
    for j in range(X.shape[1]):
        col = X[:, j]
        if not np.all(np.isin(col, [0.0, 1.0])):
            continue
        ones = col > 0.5
        if not ones.any() or not (~ones).any():
            continue
        if not delta[ones].any():
            flags.append(f"column {j} (value=1 group has 0 events)")
        elif not delta[~ones].any():
            flags.append(f"column {j} (value=0 group has 0 events)")
    if not flags:
        return None
    return (f"observation: {len(flags)} design column(s) have a value group "
            f"with 0 events; first: {flags[0]}")


def accepts(ci_cur: float, aic_cur: float, ci_new: float, aic_new: float) -> bool:
    """CI must not drop, AIC must not rise, and at least one must strictly improve."""
    return _accepts(ci_cur, aic_cur, ci_new, aic_new)


def run_stepwise(
    design: dict,
    times,
    delta,
    heuristic: list[str],
    *,
    fit_fn=None,
    tie: str = "efron",
) -> dict:
    """Forward screening over ``heuristic``; group-level (per-field) adding.

    ``design`` comes from :func:`screening_baseline.data.encode_screening_matrix`;
    ``fit_fn`` is injectable for tests and defaults to the lifelines fitter.
    """
    fit_fn = fit_fn or fit_lifelines_cox
    ll0 = null_partial_loglik(times, delta, tie=tie)
    aic_null = -2.0 * ll0

    def evaluate(candidate: list[str]) -> dict:
        sliced = design_for_fields(design, candidate)
        result: dict = {
            "n_columns_raw": sliced["n_columns_raw"],
            "n_columns_independent": sliced["n_columns_independent"],
            "dropped_columns": sliced["dropped"],
        }
        if not sliced["names"]:
            result.update({"status": "skip", "reason": "no independent columns"})
            return result
        fit = fit_fn(sliced["matrix"], sliced["names"], times, delta)
        result.update(
            {k: fit[k] for k in ("status", "ll", "aic", "ci", "k", "n_events")
             if k in fit}
        )
        if fit.get("warning"):
            result["warning"] = fit["warning"]
        if fit.get("error"):
            result["error"] = fit["error"]
        if fit.get("note"):
            result["note"] = fit["note"]
        if fit["status"] == "ok":
            result["ll_ge_null"] = bool(fit["ll"] >= ll0 - 1e-6)
            result["score"] = fit["aic"]
        return result

    outcome = run_stepwise_core(heuristic, evaluate, ci_null=0.5,
                                score_null=aic_null)
    steps = outcome["steps"]
    for step in steps:
        if step.get("decision") == "skip":
            continue
        step.pop("score", None)
    return {
        "selected": outcome["selected"],
        "ci": outcome["ci"],
        "aic": outcome["score"],
        "null_ll": ll0,
        "null_aic": aic_null,
        "null_ci": 0.5,
        "steps": steps,
        "n_steps": outcome["n_steps"],
        "n_accepted": outcome["n_accepted"],
        "n_failed": outcome["n_failed"],
        "n_warning": sum(1 for s in steps if s.get("status") == "ok" and s.get("warning")),
    }
