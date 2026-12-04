"""Fixed-representation kernel statistics for experiment five (5.1).

This module deliberately has no labels, folds, survival training or model
checkpoints in its API.  It implements RBF kernels (positive-distance median
bandwidth), joint product kernels, biased HSIC, CKA and patient-level
permutation tests.

The estimator definitions are explicit:
- HSIC_biased = sum(Kc * Lc) / (N - 1)^2
- CKA = sum(Kc * Lc) / (||Kc||_F * ||Lc||_F)

Constant features, empty support and zero positive distance are reported as
not estimable; no epsilon or fake score is substituted.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np


class NotEstimable(ValueError):
    """Raised when a kernel or statistic is not defined for the support."""


def _canonical_support(values: Sequence[str], name: str) -> list[str]:
    raw = [str(value) for value in values]
    if any(not value for value in raw):
        raise ValueError(f"{name}: support contains an empty patient ID")
    if len(set(raw)) != len(raw):
        duplicates = sorted({value for value in raw if raw.count(value) > 1})
        raise ValueError(f"{name}: support contains duplicate patient IDs: {duplicates[:20]}")
    return sorted(raw)


def _as_ids(values: Sequence[str], name: str) -> list[str]:
    ids = [str(value) for value in values]
    if not ids:
        raise ValueError(f"{name}: patient list is empty")
    if len(set(ids)) != len(ids):
        duplicates = sorted({pid for pid in ids if ids.count(pid) > 1})
        raise ValueError(f"{name}: duplicate patient IDs: {duplicates[:20]}")
    return ids


@dataclass(frozen=True)
class Source:
    """One fixed patient-level feature view.

    ``vectors`` maps patient ID -> finite 1-D vector.  ``support`` is the set
    of patients where the view is defined (for V channels this is the observed
    subset; R channels normally use every patient).
    """

    name: str
    patients: tuple[str, ...]
    vectors: dict[str, tuple[float, ...]]
    support: frozenset[str]

    @classmethod
    def from_mapping(
        cls,
        name: str,
        patients: Sequence[str],
        vectors: Mapping[str, Sequence[float]],
        support: Sequence[str] | None = None,
    ) -> "Source":
        ids = _as_ids(patients, name)
        id_set = set(ids)
        clean: dict[str, tuple[float, ...]] = {}
        dim = None
        for pid, vector in vectors.items():
            pid = str(pid)
            if pid not in id_set:
                raise ValueError(f"{name}: vector for unknown patient {pid}")
            try:
                arr = np.asarray(vector, dtype=float).reshape(-1)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{name}: vector for patient {pid} is not a numeric vector") from exc
            if not np.all(np.isfinite(arr)):
                raise ValueError(f"{name}: non-finite vector for patient {pid}")
            if dim is None:
                dim = len(arr)
            elif len(arr) != dim:
                raise ValueError(f"{name}: vector dimension mismatch for patient {pid}: {len(arr)} vs {dim}")
            clean[pid] = tuple(float(x) for x in arr)
        if support is None:
            # The natural support must be declared explicitly; defaulting to a
            # subset of vectors would silently shrink the comparison cohort.
            missing = sorted(pid for pid in ids if pid not in clean)
            if missing:
                raise ValueError(
                    f"{name}: support is not declared and vectors are missing for "
                    f"{missing[:20]}; declare support explicitly"
                )
            support_ids = sorted(ids)
        else:
            support_ids = _canonical_support(support, name)
        support_set = frozenset(support_ids)
        unknown = sorted(support_set - id_set)
        if unknown:
            raise ValueError(f"{name}: support contains unknown patients: {unknown[:20]}")
        missing = sorted(pid for pid in support_set if pid not in clean)
        if missing:
            raise ValueError(f"{name}: support patients lack vectors: {missing[:20]}")
        outside = sorted(set(clean) - support_set)
        if outside:
            raise ValueError(f"{name}: vectors exist outside declared support: {outside[:20]}")
        return cls(name=name, patients=tuple(sorted(ids)), vectors=clean, support=support_set)

    def matrix(self, ids: Sequence[str]) -> np.ndarray:
        missing = [str(pid) for pid in ids if str(pid) not in self.vectors]
        if missing:
            raise ValueError(f"{self.name}: patients lack vectors: {missing[:20]}")
        return np.asarray([self.vectors[str(pid)] for pid in ids], dtype=float)

    @property
    def dim(self) -> int:
        if not self.vectors:
            return 0
        return len(next(iter(self.vectors.values())))


@dataclass(frozen=True)
class Kernel:
    name: str
    patient_ids: tuple[str, ...]
    matrix: np.ndarray
    support: frozenset[str]
    bandwidth: tuple[float, ...] = ()
    members: tuple[str, ...] = ()
    dim: int | None = None
    dims: tuple[int, ...] = ()
    bandwidth_fit_support_sha256: str = ""
    bandwidth_rule: str = "median_positive_distance_on_source_support"

    def align(self, ids: Sequence[str]) -> np.ndarray:
        index = {pid: i for i, pid in enumerate(self.patient_ids)}
        try:
            rows = [index[str(pid)] for pid in ids]
        except KeyError as exc:
            raise ValueError(f"{self.name}: kernel lacks patients") from exc
        return self.matrix[np.ix_(rows, rows)]


def _squared_distances(x: np.ndarray) -> np.ndarray:
    """N x N squared distances without an N x N x d temporary array."""
    x = np.asarray(x, dtype=float)
    n = len(x)
    if n == 0:
        return np.zeros((0, 0), dtype=float)
    try:
        from scipy.spatial.distance import cdist

        return cdist(x, x, metric="sqeuclidean")
    except ImportError:
        # Row-block fallback: only one block of rows is broadcast at a time.
        out = np.empty((n, n), dtype=float)
        block = max(1, int(2 ** 22 // max(1, x.shape[1] * 8)))
        for start in range(0, n, block):
            stop = min(n, start + block)
            diff = x[start:stop, None, :] - x[None, :, :]
            out[start:stop] = np.sum(diff * diff, axis=-1)
        return out


def rbf_kernel(source: Source, ids: Sequence[str] | None = None) -> Kernel:
    """RBF kernel with median-of-positive-distance bandwidth (no outcomes)."""
    use = sorted(source.support) if ids is None else _canonical_support(ids, f"{source.name} kernel")
    outside = sorted(set(use) - set(source.support))
    if outside:
        raise ValueError(f"{source.name}: kernel support outside source support: {outside[:20]}")
    if len(use) < 2:
        raise NotEstimable(f"{source.name}: fewer than 2 support patients")
    x = source.matrix(use)
    sq = _squared_distances(x)
    positive = sq[np.triu_indices(len(use), k=1)]
    positive = positive[positive > 0]
    if positive.size == 0:
        raise NotEstimable(f"{source.name}: no positive pairwise distance (constant view)")
    sigma = float(np.sqrt(np.median(positive)))
    if not np.isfinite(sigma) or sigma <= 0:
        raise NotEstimable(f"{source.name}: invalid median bandwidth")
    kernel = np.exp(-sq / (2.0 * sigma * sigma))
    support_hash = hashlib.sha256("\n".join(use).encode("utf-8")).hexdigest()
    return Kernel(source.name, tuple(use), kernel, frozenset(use), (sigma,), (source.name,),
                  dim=source.dim, dims=(source.dim,),
                  bandwidth_fit_support_sha256=support_hash)


def joint_kernel(sources: Sequence[Kernel], name: str,
                 support: Sequence[str] | None = None) -> Kernel:
    """Product joint kernel on an explicitly frozen support."""
    if not sources:
        raise ValueError("joint kernel needs at least one source")
    if support is None:
        supports = [set(source.support) for source in sources]
        if any(current != supports[0] for current in supports[1:]):
            raise ValueError(
                f"{name}: joint sources have different supports; pass an explicit frozen support"
            )
        ids = sorted(supports[0])
    else:
        ids = _canonical_support(support, f"{name} support")
        for source in sources:
            missing = sorted(set(ids) - set(source.support))
            if missing:
                raise ValueError(f"{name}: frozen support not covered by {source.name}: {missing[:20]}")
    if len(ids) < 2:
        raise NotEstimable(f"{name}: frozen support has fewer than 2 patients")
    matrix = np.ones((len(ids), len(ids)), dtype=float)
    bandwidths: list[float] = []
    dims: list[int] = []
    for source in sources:
        matrix *= source.align(ids)
        bandwidths.extend(source.bandwidth)
        dims.extend(source.dims or ((source.dim,) if source.dim is not None else ()))
    fit_hashes = ",".join(source.bandwidth_fit_support_sha256 for source in sources)
    return Kernel(name, tuple(ids), matrix, frozenset(ids), tuple(bandwidths),
                  tuple(member for source in sources for member in source.members),
                  dim=sum(dims) if dims else None, dims=tuple(dims),
                  bandwidth_fit_support_sha256=hashlib.sha256(fit_hashes.encode()).hexdigest(),
                  bandwidth_rule="member_bandwidths_fitted_on_natural_supports_then_product")


def _has_variation(kernel: np.ndarray) -> bool:
    k = np.asarray(kernel, dtype=float)
    if k.shape[0] < 2:
        return False
    return not np.allclose(k, k[0, 0], rtol=0.0, atol=1e-12)


def center_gram(kernel: np.ndarray) -> np.ndarray:
    k = np.asarray(kernel, dtype=float)
    row = k.mean(axis=1, keepdims=True)
    return k - row - row.T + k.mean()


def hsic_centered(centered_x: np.ndarray, centered_y: np.ndarray) -> float:
    n = len(centered_x)
    if n != len(centered_y) or n < 2:
        raise ValueError("HSIC requires equal support with at least 2 patients")
    return float(np.sum(centered_x * centered_y) / ((n - 1) ** 2))


def cka_centered(centered_x: np.ndarray, centered_y: np.ndarray) -> float | None:
    denominator = float(np.linalg.norm(centered_x, "fro") * np.linalg.norm(centered_y, "fro"))
    if denominator == 0.0 or not np.isfinite(denominator):
        return None
    return float(np.sum(centered_x * centered_y) / denominator)


def hsic_biased(kernel_x: np.ndarray, kernel_y: np.ndarray) -> float:
    return hsic_centered(center_gram(kernel_x), center_gram(kernel_y))


def cka(kernel_x: np.ndarray, kernel_y: np.ndarray) -> float | None:
    return cka_centered(center_gram(kernel_x), center_gram(kernel_y))


def permutation_test(
    kernel_target:Kernel,
    kernel_source: Kernel,
    *,
    permutations: int,
    seed: int,
    statistic: str = "hsic",
    family_id: str = "",
    support: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Patient-level permutation of one whole source side on a frozen support."""
    if permutations < 1:
        raise ValueError("permutations must be positive")
    if support is None:
        if set(kernel_target.support) != set(kernel_source.support):
            raise ValueError(
                "permutation requires an explicit frozen support when source supports differ"
            )
        ids = sorted(kernel_target.support)
    else:
        ids = _canonical_support(support, "permutation support")
        for kernel in (kernel_target, kernel_source):
            missing = sorted(set(ids) - set(kernel.support))
            if missing:
                raise ValueError(f"frozen support not covered by {kernel.name}: {missing[:20]}")
    if len(ids) < 2:
        raise NotEstimable("permutation support has fewer than 2 patients")
    raw_target = kernel_target.align(ids)
    raw_source = kernel_source.align(ids)
    if not _has_variation(raw_target):
        raise NotEstimable(f"{kernel_target.name}: constant kernel on frozen comparison support")
    if not _has_variation(raw_source):
        raise NotEstimable(f"{kernel_source.name}: constant kernel on frozen comparison support")
    kt = center_gram(raw_target)
    ks = center_gram(raw_source)
    if statistic == "hsic":
        observed = hsic_centered(kt, ks)
        fn = hsic_centered
    elif statistic == "cka":
        value = cka_centered(kt, ks)
        if value is None:
            raise NotEstimable("CKA denominator is zero")
        observed = value
        fn = cka_centered
    else:
        raise ValueError(f"unknown statistic: {statistic}")
    rng = np.random.default_rng(int(seed))
    null: list[float] = []
    permutation_indices: list[np.ndarray] = []
    for _ in range(int(permutations)):
        order = rng.permutation(len(ids))
        permuted = ks[np.ix_(order, order)]
        permutation_indices.append(order)
        value = fn(kt, permuted)
        if value is None:
            null.append(float("nan"))
        else:
            null.append(float(value))
    finite = np.asarray([value for value in null if np.isfinite(value)], dtype=float)
    exceed = int(np.sum(finite >= observed - 1e-15))
    p_value = (1 + exceed) / (1 + len(finite)) if len(finite) == len(null) else None
    return {
        "statistic": statistic,
        "observed": observed,
        "permutations": int(permutations),
        "seed": int(seed),
        "null_mean": float(finite.mean()) if finite.size else None,
        "p_value": p_value,
        "p_value_rule": "(1 + #null >= observed) / (B + 1)",
        "family_id": family_id,
        "n": len(ids),
        "permutation_indices_sha256": hashlib.sha256(
            np.asarray(permutation_indices, dtype=np.int64).tobytes()
        ).hexdigest(),
    }


def relation_row(
    target: Kernel,
    source: Kernel,
    *,
    permutations: int,
    seed: int,
    family_id: str = "",
    target_members: Sequence[str] | None = None,
    source_members: Sequence[str] | None = None,
    target_channel: str = "",
    source_channel: str = "",
    target_dim: int | None = None,
    source_dim: int | None = None,
    support: Sequence[str] | None = None,
) -> dict[str, Any]:
    if support is None:
        if set(target.support) != set(source.support):
            raise ValueError("relation requires an explicit frozen support when supports differ")
        ids = sorted(target.support)
    else:
        ids = _canonical_support(support, "relation support")
        for kernel in (target, source):
            missing = sorted(set(ids) - set(kernel.support))
            if missing:
                raise ValueError(f"frozen support not covered by {kernel.name}: {missing[:20]}")
    row: dict[str, Any] = {
        "target": target.name,
        "source": source.name,
        "target_members": list(target_members or target.members),
        "source_members": list(source_members or source.members),
        "target_channel": target_channel,
        "source_channel": source_channel,
        "target_dim": target_dim if target_dim is not None else target.dim,
        "source_dim": source_dim if source_dim is not None else source.dim,
        "n": len(ids),
        "support_ids": ids,
        "support_sha256": hashlib.sha256("\n".join(ids).encode("utf-8")).hexdigest(),
        "target_only": sorted(set(target.support) - set(ids)),
        "source_only": sorted(set(source.support) - set(ids)),
        "family_id": family_id,
        "target_bandwidth": list(target.bandwidth),
        "source_bandwidth": list(source.bandwidth),
        "target_bandwidth_fit_support_sha256": target.bandwidth_fit_support_sha256,
        "source_bandwidth_fit_support_sha256": source.bandwidth_fit_support_sha256,
        "target_bandwidth_rule": target.bandwidth_rule,
        "source_bandwidth_rule": source.bandwidth_rule,
    }
    if len(ids) < 2:
        row.update(status="not_estimable", reason="frozen support has fewer than 2 patients",
                   hsic=None, cka=None, p_value=None)
        return row
    kt = target.align(ids)
    ks = source.align(ids)
    if not _has_variation(kt):
        row.update(status="not_estimable", reason="target kernel is constant on frozen comparison support",
                   hsic=None, cka=None, p_value=None)
        return row
    if not _has_variation(ks):
        row.update(status="not_estimable", reason="source kernel is constant on frozen comparison support",
                   hsic=None, cka=None, p_value=None)
        return row
    try:
        row["hsic"] = hsic_biased(kt, ks)
    except NotEstimable as exc:
        row["hsic"] = None
        row["reason"] = str(exc)
    value = cka(kt, ks)
    row["cka"] = value
    if value is None:
        row["cka_reason"] = "zero Frobenius denominator"
        row.setdefault("reason", "CKA denominator is zero on frozen comparison support")
    try:
        permutation = permutation_test(target, source, permutations=permutations,
                                       seed=seed, statistic="hsic", family_id=family_id,
                                       support=ids)
        row.update({
            "permutations": permutation["permutations"],
            "null_mean": permutation["null_mean"],
            "p_value": permutation["p_value"],
            "p_value_rule": permutation["p_value_rule"],
            "permutation_indices_sha256": permutation["permutation_indices_sha256"],
        })
    except (NotEstimable, ValueError) as exc:
        row.update({"permutations": int(permutations), "null_mean": None,
                    "p_value": None, "reason": str(exc)})
    row["status"] = ("ok" if row.get("hsic") is not None and row.get("cka") is not None
                     and row.get("p_value") is not None else "not_estimable")
    if row["status"] != "ok" and "reason" not in row:
        row["reason"] = "one or more statistics are not estimable"
    return row


__all__ = [
    "Kernel",
    "NotEstimable",
    "Source",
    "cka",
    "cka_centered",
    "center_gram",
    "hsic_biased",
    "hsic_centered",
    "joint_kernel",
    "permutation_test",
    "rbf_kernel",
    "relation_row",
]
