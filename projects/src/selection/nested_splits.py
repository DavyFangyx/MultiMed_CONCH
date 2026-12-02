"""Nested-CV split construction from the unified 5-fold partition.

Outer fold f: test patients = val_f; training patients = all patients minus val_f.
  - inner search dir (outer fold f): 4 files, file j = one of the other outer
    val sets as validation fold; train = (all minus val_f) minus val_j.  This
    reuses the study partition itself as the inner CV folds (deterministic, no
    new randomness), so the inner greedy search only ever sees training patients.
  - outer test dir (outer fold f): 1 file, train = all minus val_f,
    val/test = val_f.  evaluate.py with k=1 runs exactly one train/validate
    job -> the outer fold's test c-index.

Files are written deterministically (sorted patients, fixed column order,
stable file names splits_0..n-1) because the E2 SQLite cache hashes split
file bytes; identical content across processes keeps cache keys stable.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

OUTER_FOLD_COUNT = 5
COLUMNS = ("train", "val", "test")


class SplitPartitionError(ValueError):
    pass


def read_fold_sets(split_dir: Path) -> list[dict[str, set[str]]]:
    """Read the 5 fold files; verify train_i = all minus val_i and val sets partition.

    Returns one dict per fold: {"train": set, "val": set, "test": set}.
    """
    split_dir = Path(split_dir)
    files = sorted(split_dir.glob("splits_*.csv"))
    if len(files) != OUTER_FOLD_COUNT:
        raise SplitPartitionError(f"expected 5 splits_*.csv under {split_dir}, found {len(files)}")
    folds = []
    for path in files:
        frame = pd.read_csv(path)
        missing = [col for col in COLUMNS if col not in frame.columns]
        if missing:
            raise SplitPartitionError(f"{path.name} missing columns {missing}")
        row = {col: {str(x) for x in frame[col].dropna()} for col in COLUMNS}
        if row["val"] != row["test"]:
            raise SplitPartitionError(f"{path.name}: val != test (nested CV assumes val_equals_test)")
        folds.append(row)
    vals = [f["val"] for f in folds]
    for i in range(OUTER_FOLD_COUNT):
        for j in range(i + 1, OUTER_FOLD_COUNT):
            if vals[i] & vals[j]:
                raise SplitPartitionError(f"val sets of folds {i} and {j} overlap")
    all_patients = set().union(*vals) if vals else set()
    for i, fold in enumerate(folds):
        expected_train = all_patients - vals[i]
        if fold["train"] != expected_train:
            raise SplitPartitionError(
                f"splits_{i}.csv: train != all \\ val_i "
                f"(|train|={len(fold['train'])}, expected {len(expected_train)})"
            )
    return folds


def _write_split(path: Path, train: set[str], val: set[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # train/val 列长不等时 NaN 填充,禁止 zip 截断(GBM: 472 train vs 120 val)。
    t, v = sorted(train), sorted(val)
    rows = [(t[i] if i < len(t) else None, v[i] if i < len(v) else None) for i in range(max(len(t), len(v)))]
    frame = pd.DataFrame(rows, columns=["train", "val"])
    frame["test"] = frame["val"]
    frame.to_csv(path, index=True)


def build_nested_dirs(split_dir: Path, out_root: Path, *, overwrite: bool = False) -> dict[int, dict[str, Path]]:
    """Build inner-search and outer-test split dirs for every outer fold.

    Returns {outer_fold: {"inner": Path, "test": Path}}.
    """
    folds = read_fold_sets(split_dir)
    out_root = Path(out_root)
    result = {}
    for f in range(OUTER_FOLD_COUNT):
        inner = out_root / f"outer_{f}" / "inner"
        test = out_root / f"outer_{f}" / "test"
        inner_files = [inner / f"splits_{k}.csv" for k in range(OUTER_FOLD_COUNT - 1)]
        test_file = test / "splits_0.csv"
        if overwrite or not all(path.exists() for path in (*inner_files, test_file)):
            train_f = folds[f]["train"]
            val_f = folds[f]["val"]
            for k, j in enumerate(sorted(set(range(OUTER_FOLD_COUNT)) - {f})):
                _write_split(inner_files[k], train_f - folds[j]["val"], folds[j]["val"])
            _write_split(test_file, train_f, val_f)
        result[f] = {"inner": inner, "test": test}
    return result


def split_hashes_for(split_dir: Path) -> tuple[str, ...]:
    import hashlib

    return tuple(
        hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(Path(split_dir).glob("splits_*.csv"))
    )
