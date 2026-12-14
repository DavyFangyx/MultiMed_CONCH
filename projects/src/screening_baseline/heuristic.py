"""Single-field Cox heuristic order for the stepwise screening."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


def load_heuristic(cox_table: Path, dataset: str, candidate: set[str]) -> dict | None:
    """Existing single-field Cox c_full descending; stable tie-break by name.

    Returns {"order": [...], "excluded": [...], "reasons": {...}} or None when
    the table file does not exist.  A field is excluded when its c_full is
    missing, non-finite, or was computed on fewer than 5 folds
    (c_full_missing_folds non-empty); a partial c_status caused only by the
    R-only arm does NOT exclude a field as long as the full-field score is a
    complete 5-fold mean.  Duplicate field rows are an error.
    """
    if not cox_table.is_file():
        return None
    table = pd.read_csv(cox_table)
    rows = table[
        (table["dataset"] == dataset)
        & (table["category"].isin(["D", "P"]))
        & (table["field"].isin(candidate))
    ].copy()
    if rows.empty:
        raise ValueError(f"no heuristic rows for {dataset} in {cox_table}")
    missing = sorted(candidate - set(rows["field"]))
    if missing:
        raise ValueError(
            f"candidate fields lack heuristic rows for {dataset}: {missing}"
        )
    if rows["field"].duplicated().any():
        dup = sorted(rows.loc[rows["field"].duplicated(), "field"])
        raise ValueError(
            f"heuristic table has duplicate rows for {dataset}: {dup[:10]}"
        )
    excluded: list[str] = []
    reasons: dict[str, str] = {}
    for _, row in rows.iterrows():
        c_full = row["c_full"]
        if pd.isna(c_full) or not np.isfinite(float(c_full)):
            reasons[row["field"]] = "c_full missing or non-finite"
            excluded.append(row["field"])
            continue
        missing_folds = row.get("c_full_missing_folds")
        if isinstance(missing_folds, str):
            try:
                missing_folds = json.loads(missing_folds)
            except ValueError:
                missing_folds = None
        if missing_folds is None:
            pass
        elif isinstance(missing_folds, float) and np.isnan(missing_folds):
            pass
        elif missing_folds in ("", []):
            pass
        else:
            reasons[row["field"]] = (
                f"c_full computed on fewer than 5 folds "
                f"(c_full_missing_folds={missing_folds})"
            )
            excluded.append(row["field"])
    keep = rows[~rows["field"].isin(excluded)]
    keep = keep.sort_values(["c_full", "field"], ascending=[False, True])
    return {
        "order": [str(f) for f in keep["field"].tolist()],
        "excluded": excluded,
        "reasons": reasons,
    }
