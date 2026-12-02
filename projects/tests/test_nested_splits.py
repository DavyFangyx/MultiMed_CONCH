"""nested_splits: partition verification + deterministic inner/test split dirs."""

import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from selection.nested_splits import (  # noqa: E402
    SplitPartitionError,
    build_nested_dirs,
    read_fold_sets,
)


def _write_fold(tmp: Path, i: int, train, val) -> None:
    n = max(len(train), len(val))
    t, v = sorted(train), sorted(val)
    rows = [(t[k] if k < len(t) else None, v[k] if k < len(v) else None) for k in range(n)]
    frame = pd.DataFrame(rows, columns=["train", "val"])
    frame["test"] = frame["val"]
    frame.to_csv(tmp / f"splits_{i}.csv", index=True)


@pytest.fixture
def valid_splits(tmp_path: Path) -> Path:
    patients = {f"P{n:03d}" for n in range(50)}
    vals = [
        {f"P{n:03d}" for n in range(0, 10)},
        {f"P{n:03d}" for n in range(10, 20)},
        {f"P{n:03d}" for n in range(20, 30)},
        {f"P{n:03d}" for n in range(30, 40)},
        {f"P{n:03d}" for n in range(40, 50)},
    ]
    for i in range(5):
        _write_fold(tmp_path, i, patients - vals[i], vals[i])
    return tmp_path


def test_read_fold_sets_roundtrip(valid_splits):
    folds = read_fold_sets(valid_splits)
    assert len(folds) == 5
    all_patients = set().union(*(f["val"] for f in folds))
    assert len(all_patients) == 50
    for i, fold in enumerate(folds):
        assert fold["val"] == fold["test"]
        assert fold["train"] == all_patients - fold["val"]


def test_build_nested_dirs_roundtrip(valid_splits, tmp_path):
    folds = read_fold_sets(valid_splits)
    all_patients = set().union(*(f["val"] for f in folds))
    dirs = build_nested_dirs(valid_splits, tmp_path / "nested")
    for f in range(5):
        test_df = pd.read_csv(dirs[f]["test"] / "splits_0.csv")
        assert set(test_df["train"].dropna()) == all_patients - folds[f]["val"]
        assert set(test_df["val"].dropna()) == folds[f]["val"]
        inner = sorted(dirs[f]["inner"].glob("splits_*.csv"))
        assert len(inner) == 4
        other_vals = [folds[j]["val"] for j in sorted(set(range(5)) - {f})]
        train_f = all_patients - folds[f]["val"]
        for k, path in enumerate(inner):
            df = pd.read_csv(path)
            assert set(df["val"].dropna()) == other_vals[k]
            assert set(df["train"].dropna()) == train_f - other_vals[k]
        # every patient appears in exactly one inner val set across the 4 files
        inner_vals = [set(pd.read_csv(p)["val"].dropna()) for p in inner]
        assert set().union(*inner_vals) == train_f
        for a in range(4):
            for b in range(a + 1, 4):
                assert not (inner_vals[a] & inner_vals[b])


def test_deterministic_output(valid_splits, tmp_path):
    a = build_nested_dirs(valid_splits, tmp_path / "a")
    b = build_nested_dirs(valid_splits, tmp_path / "b")
    for f in range(5):
        for kind in ("inner", "test"):
            fa = sorted(a[f][kind].glob("*.csv"))
            fb = sorted(b[f][kind].glob("*.csv"))
            assert [p.read_bytes() for p in fa] == [p.read_bytes() for p in fb]


def test_train_not_complement_raises(tmp_path):
    patients = {f"P{n:03d}" for n in range(50)}
    vals = [{f"P{n:03d}" for n in range(0, 10)}] * 5  # overlapping val sets
    for i in range(5):
        _write_fold(tmp_path, i, patients - vals[i], vals[i])
    with pytest.raises(SplitPartitionError):
        read_fold_sets(tmp_path)


def test_wrong_fold_count_raises(tmp_path):
    with pytest.raises(SplitPartitionError):
        read_fold_sets(tmp_path)
