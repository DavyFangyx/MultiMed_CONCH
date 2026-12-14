"""Global impurity-importance forest on the IPCW-binarized target.

A plain RandomForestClassifier (not a survival forest, no category forest) is
fit once on the full cohort with the same field representation as the Cox
screening (pure padding columns are the only removal — the global encoder
matrix has none).  Feature importances are summed per original field and
sorted stably; top-k lists are emitted for every legal k in the fixed grid,
and a candidate count below the smallest grid value is reported explicitly
instead of silently changing the grid.
"""

from __future__ import annotations

import numpy as np

from .ipcw import KIND_UNKNOWN, build_ipcw

RF_PARAMS = {
    "n_estimators": 500,
    "criterion": "gini",
    "max_features": "sqrt",
    "max_depth": None,
    "min_samples_split": 10,
    "min_samples_leaf": 5,
    "bootstrap": True,
    "class_weight": None,
    "random_state": 0,
}
TOP_K_GRID = (10, 20, 30, 40, 50)


def rf_field_importance(
    design: dict,
    times,
    delta,
    tau: float,
    *,
    n_estimators: int | None = None,
    n_jobs: int = 1,
) -> dict:
    """Fit the importance forest and aggregate per-field importances."""
    from sklearn.ensemble import RandomForestClassifier

    ipcw = build_ipcw(times, delta, tau)
    known = [
        i for i, kind in enumerate(ipcw["kinds"]) if kind != KIND_UNKNOWN
    ]
    if not known:
        raise ValueError(
            "no patient has a known binarized label at tau; the forest is undefined"
        )
    X = design["matrix"][known]
    y = ipcw["labels"][known].astype(int)
    w = ipcw["weights"][known]
    if np.unique(y).size < 2:
        raise ValueError(
            "the binarized target has only one class among known-label "
            "patients; the importance forest is undefined"
        )
    if not (np.isfinite(w).all() and (w > 0).all()):
        raise ValueError("IPCW weights must be finite and > 0 for all known patients")
    params = dict(RF_PARAMS)
    params["n_jobs"] = int(n_jobs)
    if n_estimators is not None:
        params["n_estimators"] = int(n_estimators)
    clf = RandomForestClassifier(**params)
    clf.fit(X, y, sample_weight=w)
    importances = np.asarray(clf.feature_importances_, dtype=float)
    per_field: list[dict] = []
    for field in design["field_order"]:
        cols = design["field_columns"][field]
        per_field.append(
            {
                "field": field,
                "n_columns": len(cols),
                "importance": float(importances[cols].sum()),
            }
        )
    per_field.sort(key=lambda row: (-row["importance"], row["field"]))
    n_fields = len(design["field_order"])
    top_k: dict[str, list[str]] = {}
    for k in TOP_K_GRID:
        if k <= n_fields:
            top_k[str(k)] = [row["field"] for row in per_field[:k]]
    return {
        "tau": tau,
        "n_estimators": params["n_estimators"],
        "n_fields": n_fields,
        "n_known": len(known),
        "n_unknown": int(sum(1 for kind in ipcw["kinds"] if kind == KIND_UNKNOWN)),
        "g_tau": ipcw["g_tau"],
        "top_k_grid": list(TOP_K_GRID),
        "legal_top_k": sorted(top_k, key=int),
        "no_legal_k": n_fields < min(TOP_K_GRID),
        "top_k": top_k,
        "per_field": per_field,
    }
