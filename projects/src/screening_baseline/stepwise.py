"""Shared forward-screening decision loop.

The loop itself is scorer-agnostic: an ``evaluate(candidate)`` callback returns
``{"status": "ok"|"failed", "ci": ..., "score": ..., ...}`` where ``score`` is
the scorer's penalized criterion (classic Cox partial AIC for the Cox runner,
field-penalized NLL for the neural runners).  The acceptance rule is fixed:
CI must not drop, the score must not rise, and at least one must strictly
improve.  Fit failures are recorded and never selected.
"""

from __future__ import annotations

import math


def _finite(value) -> bool:
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def accepts(ci_cur: float, score_cur: float, ci_new: float, score_new: float) -> bool:
    """CI must not drop, score must not rise, and at least one must strictly improve."""
    return (ci_new >= ci_cur) and (score_new <= score_cur) and (
        ci_new > ci_cur or score_new < score_cur
    )


def run_stepwise_core(heuristic: list[str], evaluate, ci_null: float,
                      score_null: float) -> dict:
    """Generic forward screening over ``heuristic`` (group-level adding).

    ``evaluate(candidate)`` receives the candidate field list and must return a
    dict with at least ``status``; ``ci``/``score`` are required for
    ``status == "ok"``.  Extra keys are copied into the step record.
    """
    selected: list[str] = []
    ci_cur, score_cur = ci_null, score_null
    steps: list[dict] = []
    for field in heuristic:
        candidate = selected + [field]
        result = evaluate(candidate)
        step: dict = {"field": field, "candidate": list(candidate)}
        step.update(result)
        status = result.get("status")
        if status == "failed":
            step["decision"] = "failed"
        elif status == "skip":
            step["decision"] = "skip"
        elif status == "ok":
            ci = result.get("ci")
            score = result.get("score")
            if not _finite(ci) or not _finite(score):
                step["decision"] = "failed"
                step["error"] = (
                    f"ok result carries non-finite ci={ci!r} score={score!r}"
                )
            elif accepts(ci_cur, score_cur, ci, score):
                selected = candidate
                ci_cur = ci
                score_cur = score
                step["decision"] = "accepted"
            else:
                step["decision"] = "rejected"
        else:  # pragma: no cover — defensive
            step["decision"] = "failed"
            step["error"] = f"unknown fit status {status!r}"
        steps.append(step)
    return {
        "selected": selected,
        "ci": ci_cur,
        "score": score_cur,
        "ci_null": ci_null,
        "score_null": score_null,
        "steps": steps,
        "n_steps": len(steps),
        "n_accepted": sum(1 for s in steps if s.get("decision") == "accepted"),
        "n_failed": sum(1 for s in steps if s.get("decision") == "failed"),
    }
