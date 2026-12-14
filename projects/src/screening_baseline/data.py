"""Screening cohort assembly and one-hot design matrix construction.

The screening cohort is the union of train+val over the existing folds (the
same set for every fold; a differing union is an error, not a silent
intersection).  Labels come from the endpoint label file and are joined on the
exact split patient set only — extra label patients are never used to expand
the cohort.

The design matrix reuses the active ``fit_onehot_encoder`` /
``transform_onehot`` pair: R keeps its raw states (observed / placeholder /
missing + __OTHER__), continuous V is min-max scaled on the screening cohort,
nominal V is one-hot with rare_threshold=5, and a missing V is a zero slot
distinguished by R.  No median imputation, no dropping patients for missing
fields.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import qr

SPLIT_COLUMNS = ("train", "val")


def read_split_file(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    for col in SPLIT_COLUMNS:
        if col not in df.columns:
            raise ValueError(f"split file {path} lacks column {col!r}")
    return df


def cohort_from_splits(split_dir, n_folds: int = 5) -> dict:
    """train+val union across folds; every fold must yield the same patient set.

    Duplicate patient ids inside a column and train/val overlaps are illegal
    splits and raise; patients are never silently deduplicated or dropped.
    """
    split_dir = Path(split_dir)
    unions: list[list[str]] = []
    per_fold: dict[int, dict[str, list[str]]] = {}
    for fold in range(n_folds):
        path = split_dir / f"splits_{fold}.csv"
        if not path.is_file():
            raise FileNotFoundError(f"split file missing: {path}")
        df = read_split_file(path)
        train: list[str] = []
        val: list[str] = []
        for col in SPLIT_COLUMNS:
            tokens: list[str] = []
            for value in df[col].dropna():
                tokens.extend(str(value).split(";"))
            (train if col == "train" else val).extend(tokens)
        for col_name, ids in (("train", train), ("val", val)):
            if len(ids) != len(set(ids)):
                raise ValueError(
                    f"split file {path} has duplicate patient ids in column "
                    f"{col_name!r}"
                )
        if set(train) & set(val):
            overlap = sorted(set(train) & set(val))
            raise ValueError(
                f"split file {path} has train/val overlap: {overlap[:10]}"
            )
        train = sorted(train)
        val = sorted(val)
        per_fold[fold] = {"train": train, "val": val}
        unions.append(sorted(set(train) | set(val)))
    if any(u != unions[0] for u in unions[1:]):
        raise ValueError(
            "fold train+val unions differ across folds; "
            "the screening cohort is undefined"
        )
    return {"patients": unions[0], "folds": per_fold, "n_folds": n_folds}


def load_labels(label_path) -> pd.DataFrame:
    df = pd.read_csv(label_path)
    for col in ("case_id", "survival_months", "censorship"):
        if col not in df.columns:
            raise ValueError(f"label file {label_path} lacks column {col!r}")
    return df


def align_cohort_labels(patients: list[str], labels: pd.DataFrame) -> dict:
    """Exact join of split patients with labels; missing labels are errors."""
    index = labels.set_index("case_id")
    if index.index.has_duplicates:
        raise ValueError("label file has duplicate case_id entries")
    missing = sorted(set(patients) - set(index.index))
    if missing:
        raise ValueError(
            f"{len(missing)} split patients lack labels (first: {missing[:10]})"
        )
    sub = index.loc[patients]
    times = sub["survival_months"].to_numpy(dtype=float)
    if not np.isfinite(times).all():
        raise ValueError("label survival_months contains NaN or infinite values")
    if (times <= 0).any():
        n_bad = int((times <= 0).sum())
        raise ValueError(
            f"{n_bad} patients have survival_months <= 0; such times are not "
            "valid survival times"
        )
    censorship = sub["censorship"].to_numpy(dtype=float)
    if not np.isin(censorship, [0.0, 1.0]).all():
        raise ValueError("label censorship contains values outside {0, 1}")
    delta = 1.0 - censorship
    return {
        "patients": list(patients),
        "times": times,
        "censorship": censorship,
        "delta": delta,
        "extra_label_patients": sorted(set(index.index) - set(patients)),
    }


def validate_snapshot(snapshot: dict, dataset: str, pool: str,
                      patients: list[str], fields: list[str]) -> None:
    """Cheap consistency checks between a snapshot and the requested cohort."""
    snap_dataset = str(snapshot.get("dataset") or "")
    if snap_dataset and snap_dataset != dataset:
        raise ValueError(
            f"snapshot dataset {snap_dataset!r} != requested {dataset!r}"
        )
    snap_pool = str(snapshot.get("pool") or "")
    if snap_pool and snap_pool != pool:
        raise ValueError(
            f"snapshot pool {snap_pool!r} != requested pool {pool!r}"
        )
    snap_patients = {str(p) for p in snapshot.get("patients", [])}
    missing_patients = sorted(set(patients) - snap_patients)
    if missing_patients:
        raise ValueError(
            f"{len(missing_patients)} cohort patients absent from snapshot "
            f"(first: {missing_patients[:10]})"
        )
    nodes = snapshot.get("nodes") or {}
    missing_fields = sorted(set(fields) - set(nodes))
    if missing_fields:
        raise ValueError(
            f"{len(missing_fields)} candidate fields absent from snapshot "
            f"nodes (first: {missing_fields[:10]})"
        )
    for field in fields:
        r_map = nodes[field].get("R") or {}
        missing_r = sorted(set(patients) - {str(p) for p in r_map})
        if missing_r:
            raise ValueError(
                f"field {field!r} lacks R states for {len(missing_r)} cohort "
                f"patients (first: {missing_r[:5]})"
            )


def encode_screening_matrix(
    snapshot: dict,
    patients: list[str],
    fields: list[str],
    rare_threshold: int = 5,
    encoding: str = "onehot",
) -> dict:
    """Fit the R/V encoder on the whole cohort, then transform it.

    Column order inside each field follows the encoder: V columns first, then
    R columns.  ``snapshot`` is never mutated.  With ``encoding="ordinary"``
    the shared ordinary encoder is used (z-score numeric / one-hot unordered /
    thermometer cumulative / single binary column, binary R).  Full is
    ``[R|V]`` with no independent gate column.
    """
    if encoding == "ordinary":
        from field_graph.ordinary_encoding import (
            R_WIDTH, V_OFFSET, fit_ordinary_encoder, ordinary_layout, ordinary_rows_from_encoder,
        )
        snapshot = copy.deepcopy(snapshot)
        encoder = fit_ordinary_encoder(
            snapshot, patients, fields=list(fields), rare_threshold=rare_threshold
        )
        layout = ordinary_layout(encoder)
        rows = ordinary_rows_from_encoder(encoder, layout, snapshot, patients)
        width = int(layout["width"])
        col_names: list[str] = []
        field_columns: dict[str, list[int]] = {}
        field_order: list[str] = []
        blocks_matrix = []
        for block in encoder["fields"]:
            field = str(block["field"])
            field_order.append(field)
            v_width = int(block.get("v_width") or 0)
            v_type = block.get("v_type")
            if v_type == "numeric":
                v_names = [f"{field}:V"]
            elif v_type == "unordered":
                v_names = [f"{field}:V={cat}" for cat in block["v_categories"]]
            elif v_type in ("thermometer", "ordinal"):
                # Legacy v_type="ordinal" artifacts are read through the same
                # thermometer path; new encoders write "thermometer".
                v_names = [f"{field}:V=thermometer{index + 1}" for index in range(v_width)]
            elif v_type == "binary":
                v_names = [f"{field}:V"]
            else:
                v_names = []
            r_names = [f"{field}:R=observed"]
            names = [*v_names, *r_names]
            cols = list(range(len(col_names), len(col_names) + len(names)))
            col_names.extend(names)
            field_columns[field] = cols
            v_block = rows[:, field_order.index(field), V_OFFSET:V_OFFSET + v_width]
            r_block = rows[:, field_order.index(field), :R_WIDTH]
            blocks_matrix.append(np.concatenate([v_block, r_block], axis=1))
        matrix = np.concatenate(blocks_matrix, axis=1)
        return {
            "matrix": np.asarray(matrix, dtype=float),
            "columns": col_names,
            "field_columns": field_columns,
            "field_order": field_order,
            "encoder": encoder,
            "layout_kind": "ordinary",
            "n_patients": len(patients),
        }

    from field_graph.prediction import (
        assert_field_identity,
        fit_onehot_encoder,
        transform_onehot,
    )

    snapshot = copy.deepcopy(snapshot)
    encoder = fit_onehot_encoder(
        snapshot, patients, fields=list(fields), rare_threshold=rare_threshold
    )
    assert_field_identity(snapshot, encoder, fields=fields)
    matrix = transform_onehot(encoder, snapshot, patients)
    col_names = [str(column["name"]) for column in encoder["columns"]]
    field_columns: dict[str, list[int]] = {}
    field_order: list[str] = []
    for block in encoder["fields"]:
        field = str(block["field"])
        field_order.append(field)
        cols: list[int] = []
        if block["v_type"] == "continuous":
            cols.append(int(block["v_column"]))
        elif block["v_type"] == "nominal":
            v_offset = int(block["v_offset"])
            cols.extend(range(v_offset, v_offset + len(block["v_categories"])))
        r_offset = int(block["r_offset"])
        cols.extend(range(r_offset, r_offset + len(block["r_categories"])))
        field_columns[field] = cols
    return {
        "matrix": np.asarray(matrix, dtype=float),
        "columns": col_names,
        "field_columns": field_columns,
        "field_order": field_order,
        "encoder": encoder,
        "layout_kind": "onehot",
        "n_patients": len(patients),
    }


def independent_columns(X, names) -> tuple[list[int], list[dict]]:
    """Identifiability reduction for an unregularized Cox design.

    The Cox partial likelihood is invariant to shifting any column by a
    constant (the shift cancels between numerator and denominator), so
    identifiability is decided on the centered matrix: constant columns are
    dropped, then a pivoted QR on the centered matrix keeps a maximal set of
    columns with full centered rank.  The retained ORIGINAL (uncentered)
    columns are returned for fitting; their centered column space equals the
    original centered column space, so the fitted partial likelihood is
    invariant and the AIC denominator is the number of kept columns.

    Pivoted QR is a stable rank revealer: no repeated renormalization of
    residuals, so numerical noise cannot be amplified into spurious
    directions.
    """
    X = np.asarray(X, dtype=float)
    n, n_cols = X.shape
    if n_cols == 0:
        return [], []
    dropped: list[dict] = []
    constant = np.nanstd(X, axis=0) == 0.0
    nonconstant = [j for j in range(n_cols) if not constant[j]]
    for j in range(n_cols):
        if constant[j]:
            dropped.append(
                {"column_index": j, "column": str(names[j]), "reason": "constant"}
            )
    if not nonconstant:
        return [], dropped
    Xc = X[:, nonconstant] - X[:, nonconstant].mean(axis=0, keepdims=True)
    _, r, piv = qr(Xc, mode="economic", pivoting=True)
    diag = np.abs(np.diag(r))
    if diag[0] > 0.0:
        tol = np.finfo(float).eps * max(n, len(nonconstant)) * diag[0]
    else:  # pragma: no cover — all-zero centered matrix cannot reach here
        tol = 0.0
    rank = int((diag > tol).sum())
    kept_local = sorted(int(piv[i]) for i in range(rank))
    dropped_local = sorted(int(piv[i]) for i in range(rank, len(nonconstant)))
    kept = [nonconstant[i] for i in kept_local]
    for i in dropped_local:
        j = nonconstant[i]
        dropped.append(
            {"column_index": j, "column": str(names[j]),
             "reason": "linearly_dependent"}
        )
    return kept, dropped


def design_for_fields(design: dict, fields: list[str]) -> dict:
    """Slice the encoded matrix to the given fields and make it identifiable."""
    cols: list[int] = []
    for field in fields:
        cols.extend(design["field_columns"][field])
    X = design["matrix"][:, cols]
    names = [design["columns"][c] for c in cols]
    kept, dropped = independent_columns(X, names)
    return {
        "fields": list(fields),
        "matrix": X[:, kept],
        "names": [names[i] for i in kept],
        "dropped": dropped,
        "n_columns_raw": len(cols),
        "n_columns_independent": len(kept),
    }
