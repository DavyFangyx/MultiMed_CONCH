"""Three-arm outcome prediction for the stable-field information graph.

The module deliberately has no import-time dependency on torch.  A snapshot is
an immutable, patient-level mapping containing pre-encoded CONCH tokens (or
numeric features), labels, and an explicit outer-fold assignment.  All fitted
objects (the time grid, conditional sampler, and MLP) are made inside each
outer fold, so a test patient is never used to choose a representation.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np


@dataclass
class ThreeArmConfig:
    """Small, reproducible configuration for :func:`fit_three_arm`."""

    target: str | None = None
    condition_set: str = "M"
    surrogate_repeats: int = 20
    seed: int = 0
    max_epochs: int = 12
    learning_rate: float = 5e-4
    weight_decay: float = 1e-3
    hidden_dim: int = 64
    projection_dim: int = 512
    alpha_surv_training: float = 0.5
    dropout: float = 0.1
    n_bins: int = 4
    min_group_support: int = 2
    batch_size: int = 1  # 0 explicitly selects a full-batch smoke run
    oc: bool = False
    strict_support: bool = False
    diagnostic_management: bool = False
    pool_mode: str = "auto"
    knn_neighbors: int = 20
    conditional_diagnostics: bool = True
    diagnostic_admission_policy: dict[str, Any] | None = None

    @classmethod
    def from_any(cls, value: Any) -> "ThreeArmConfig":
        if value is None:
            return cls()
        if isinstance(value, cls):
            return value
        if isinstance(value, Mapping):
            unknown = set(value) - set(cls.__dataclass_fields__)
            if unknown:
                raise ValueError(f"unknown prediction configuration keys: {sorted(unknown)}")
            known = dict(value)
            return cls(**known)
        raise TypeError("config must be None, ThreeArmConfig, or a mapping")


def _torch():
    try:
        import torch
        import torch.nn as nn
    except ImportError as exc:  # pragma: no cover - exercised in base env
        raise RuntimeError("fit_three_arm requires torch; use the SurvPGC environment") from exc
    return torch, nn


def _as_mapping(value: Any, name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise TypeError(f"{name} must be a mapping")
    return value


def _pick(mapping: Mapping[str, Any], *names: str, default: Any = None) -> Any:
    for name in names:
        if name in mapping:
            return mapping[name]
    return default


def _normalise_snapshot(snapshot: Mapping[str, Any]) -> tuple[list[str], dict[str, np.ndarray], np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Read the fixed patient-keyed field-graph snapshot schema."""
    snapshot = _as_mapping(snapshot, "snapshot")
    patients = snapshot.get("patients")
    labels = snapshot.get("labels")
    folds_spec = snapshot.get("folds")
    features_raw = snapshot.get("features")
    if not isinstance(patients, list) or not patients:
        raise ValueError("snapshot.patients must be a non-empty list")
    ids = [str(x) for x in patients]
    if len(set(ids)) != len(ids) or not isinstance(labels, Mapping):
        raise ValueError("patients must be unique and labels must be patient-keyed")
    if set(map(str, labels)) != set(ids):
        raise ValueError("labels must contain exactly all patients")
    times = np.asarray([float(labels[pid]["time"]) for pid in ids], dtype=float)
    if any(labels[pid]["event"] not in (0, 1) for pid in ids):
        raise ValueError("event must be exactly 0 or 1")
    events = np.asarray([bool(labels[pid]["event"]) for pid in ids], dtype=bool)
    if not np.all(np.isfinite(times)) or np.any(times <= 0):
        raise ValueError("survival times must be finite and > 0; no truncation is performed")
    if not isinstance(folds_spec, list) or not folds_spec:
        raise ValueError("snapshot.folds must be a non-empty list")
    index = {pid: i for i, pid in enumerate(ids)}
    folds = np.full(len(ids), -1, dtype=int)
    for fold_no, spec in enumerate(folds_spec):
        if not isinstance(spec, Mapping):
            raise ValueError("each fold must be a mapping")
        train, test = {str(x) for x in spec.get("train", [])}, {str(x) for x in spec.get("test", [])}
        if train & test or train | test != set(ids):
            raise ValueError(f"fold {fold_no} train/test support is not an exact partition")
        for pid in test:
            if folds[index[pid]] >= 0:
                raise ValueError(f"patient appears in multiple outer test folds: {pid}")
            folds[index[pid]] = fold_no
    if np.any(folds < 0) and len(folds_spec) > 1:
        raise ValueError("fold test lists do not cover every patient")
    if not isinstance(features_raw, Mapping):
        raise ValueError("snapshot.features must be node-keyed patient mappings")
    features: dict[str, np.ndarray] = {}
    for node_id, patient_values in features_raw.items():
        if not isinstance(patient_values, Mapping):
            raise ValueError(f"features[{node_id!r}] must be a patient mapping")
        is_v = str(node_id).endswith(":V")
        if not is_v and set(map(str, patient_values)) != set(ids):
            raise ValueError(f"features[{node_id!r}] must include every patient")
        # Sparse V is represented by an explicit (missing, gate=0) pair.  This
        # is a gate, never a value inferred from another patient.
        values = ([patient_values[pid] for pid in ids] if is_v and set(map(str, patient_values)) == set(ids)
                  else ([(patient_values[pid], 1.0) if pid in patient_values else (None, 0.0) for pid in ids] if is_v else [patient_values[pid] for pid in ids]))
        # Preserve dense numeric token tensors as numeric arrays; only sparse
        # gate pairs and scalar strings need object storage.
        object_values = bool(values and (isinstance(values[0], tuple) or isinstance(values[0], str)))
        if object_values:
            stored = np.empty(len(values), dtype=object)
            stored[:] = values
            features[str(node_id)] = stored
        else:
            features[str(node_id)] = np.asarray(values)
    return ids, features, times, events, folds, np.full(len(ids), "", dtype=object)


def _fold_indices(folds: np.ndarray, splits: np.ndarray) -> list[tuple[str, np.ndarray, np.ndarray]]:
    explicit = [x for x in np.unique(folds) if str(x) not in {"-1", "None"} and int(x) >= 0]
    if explicit:
        result = []
        for fold in sorted(int(x) for x in explicit):
            test = folds.astype(int) == fold
            train = ~test
            if not np.any(train) or not np.any(test):
                raise ValueError(f"fold {fold} has empty train or test set")
            result.append((str(fold), np.flatnonzero(train), np.flatnonzero(test)))
        return result
    train = np.isin(np.char.lower(splits.astype(str)), ["train", "tr"])
    test = np.isin(np.char.lower(splits.astype(str)), ["test", "te", "validation", "val"])
    if not np.any(train) or not np.any(test):
        raise ValueError("snapshot requires explicit outer folds or train/test split; resubstitution is forbidden")
    return [("0", np.flatnonzero(train), np.flatnonzero(test))]


def _resolve_conditions(structures: Any, config: ThreeArmConfig, fold: str | None = None) -> tuple[list[str], str]:
    s = structures if isinstance(structures, Mapping) else {}
    target = config.target or _pick(s, "target", "target_node", default=None)
    if target is None:
        raise ValueError("target must be supplied in config or structures")
    name = config.condition_set
    deciding = s.get("deciding_sets", {})
    if isinstance(deciding, Mapping) and target in deciding:
        by_fold = deciding[target]
        if isinstance(by_fold, Mapping):
            if fold is not None and str(fold) not in by_fold:
                raise ValueError(f"missing training-only deciding set for fold {fold}")
            chosen = by_fold[str(fold)] if fold is not None else by_fold.get("all", [])
            if chosen is not None and name.lower().replace("_", "") in {"sstar", "s*", "s"}:
                return [str(x) for x in chosen], str(target)
    condition_sets = _pick(s, "condition_sets", "conditions", default={})
    sources = None
    if isinstance(condition_sets, Mapping):
        sources = condition_sets.get(name)
    if sources is None:
        if name in {"S", "s_star", "Sstar", "S*"}:
            sources = _pick(s, "S", "s_star", default=[])
        elif name in {"S*+M", "s_star_plus_M", "S_star_plus_M", "combined"}:
            star = deciding.get(target, {}).get(str(fold), []) if fold is not None else []
            management = _pick(s, "M", "management", default=[])
            sources = list(star or []) + list(management or [])
        else:
            sources = _pick(s, name, "management_sources" if name == "M" else name, "management" if name == "M" else name, default=[])
    if isinstance(sources, str):
        sources = [sources]
    if sources is None:
        sources = []
    sources = [str(x) for x in sources]
    if any(source.rsplit(":", 1)[0] == str(target).rsplit(":", 1)[0] for source in sources):
        raise ValueError("target must be excluded from its own condition set")
    return sources, str(target)


def _numeric_encoder(values: np.ndarray, train: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
    """Encode numeric or categorical arrays using training patients only."""
    arr = np.asarray(values)
    if arr.ndim == 1:
        if arr.dtype == object and any(isinstance(x, (tuple, list)) and len(x) == 2 for x in arr):
            raw = np.asarray([x[0] if isinstance(x, (tuple, list)) else None for x in arr], dtype=object)
            gate = np.asarray([float(x[1]) if isinstance(x, (tuple, list)) else 0.0 for x in arr], dtype=np.float32)[:, None]
            observed = [np.asarray(value, dtype=float).reshape(-1) for value, present in zip(raw, gate[:, 0]) if present and isinstance(value, (list, np.ndarray))]
            if observed:
                width = len(observed[0])
                if any(len(value) != width or not np.isfinite(value).all() for value in observed):
                    raise ValueError("observed V token dimensions or values are inconsistent")
                matrix = np.zeros((len(raw), width), dtype=np.float32)
                for i, value in enumerate(raw):
                    if gate[i, 0]:
                        vector = np.asarray(value, dtype=float).reshape(-1)
                        if len(vector) != width or not np.isfinite(vector).all():
                            raise ValueError("invalid observed V token")
                        matrix[i] = vector
                return np.concatenate([matrix, gate], axis=1), {
                    "kind": "preencoded_gated", "observation_gate": True,
                    "gate_column": matrix.shape[1],
                }
            # Numeric sparse values retain their numeric scale; categorical
            # sparse values use training-only one-hot categories.
            numeric: list[float] = []
            numeric_ok = True
            for value in raw:
                try:
                    numeric.append(float(value))
                except (TypeError, ValueError):
                    numeric_ok = False
                    break
            if numeric_ok:
                raw_matrix = np.asarray(numeric, dtype=np.float32)[:, None]
                if not np.all(np.isfinite(raw_matrix[gate[:, 0] > 0])):
                    raise ValueError("non-finite observed V value")
                raw_matrix[gate[:, 0] == 0] = 0.0
                return np.concatenate([raw_matrix, gate], axis=1), {"kind": "numeric_gated", "observation_gate": True}
            encoded, info = _numeric_encoder(raw, train)
            return np.concatenate([encoded, gate], axis=1), {
                **info, "observation_gate": True, "gate_column": encoded.shape[1],
            }
        if np.issubdtype(arr.dtype, np.number):
            out = arr.astype(np.float32)[:, None]
            if not np.all(np.isfinite(out)):
                raise ValueError("non-finite feature value; represent sparse V with an explicit observation gate")
            return out, {"kind": "numeric"}
        raw = arr.astype(object)
        categories = sorted({str(x) for x in raw[train] if x is not None and str(x).lower() not in {"nan", "none", ""}})
        index = {cat: i for i, cat in enumerate(categories)}
        out = np.zeros((len(raw), len(categories)), dtype=np.float32)
        for i, value in enumerate(raw):
            j = index.get(str(value))
            if j is not None:
                out[i, j] = 1.0
        return out, {"kind": "categorical_one_hot", "categories": categories, "unknown_zero": True}
    if arr.ndim < 2:
        raise ValueError("feature arrays must have one or more dimensions")
    out = arr.astype(np.float32, copy=False).reshape(arr.shape[0], -1)
    if not np.all(np.isfinite(out)):
        raise ValueError("non-finite feature value; represent sparse V with an explicit observation gate")
    return out, {"kind": "numeric_token", "original_shape": list(arr.shape[1:]), "encoder": "CONCH_preencoded"}


def _matrix(features: Mapping[str, np.ndarray], names: Sequence[str], train: np.ndarray) -> tuple[np.ndarray, list[dict[str, Any]]]:
    matrices: list[np.ndarray] = []
    encodings: list[dict[str, Any]] = []
    for name in names:
        if name not in features:
            raise KeyError(f"source node {name!r} absent from snapshot features")
        matrix, encoding = _numeric_encoder(features[name], train)
        matrices.append(matrix)
        encodings.append({"node": name, **encoding})
    if not matrices:
        encodings.append({"token_width": 1, "token_count": 1})
        return np.zeros((len(next(iter(features.values()))), 1), dtype=np.float32), encodings
    width = max(matrix.shape[1] for matrix in matrices)
    padded = [np.pad(matrix, ((0, 0), (0, width - matrix.shape[1]))) for matrix in matrices]
    offset = 0
    for encoding in encodings:
        encoding.update({"token_width": width, "token_count": len(matrices), "offset": offset})
        offset += width
    return np.concatenate(padded, axis=1).astype(np.float32), encodings


def _categorical_block_categories(matrix: np.ndarray,
                                  encodings: Sequence[Mapping[str, Any]]) -> dict[str, list[str]]:
    """Category strings for one-hot source blocks; continuous blocks stay KNN."""
    output: dict[str, list[str]] = {}
    for encoding in encodings:
        if encoding.get("kind") != "categorical_one_hot" or "offset" not in encoding:
            continue
        offset = int(encoding["offset"])
        width = int(encoding["token_width"])
        block = np.asarray(matrix)[:, offset:offset + width]
        gate_column = encoding.get("gate_column")
        categories: list[str] = []
        for row in block:
            active = [int(index) for index in np.flatnonzero(row > 0) if gate_column is None or int(index) != int(gate_column)]
            categories.append(str(active[0]) if len(active) == 1 else "|".join(str(index) for index in active) if active else "all_zero")
        output[f"{encoding.get('node', 'node')}::categorical"] = categories
    return output


class _ConditionalSampler:
    def __init__(self, condition: np.ndarray, target: np.ndarray, min_support: int, seed: int,
                 knn_neighbors: int = 20, observed_mask: np.ndarray | None = None,
                 hard_categories: Mapping[str, Sequence[Any]] | None = None):
        self.condition = np.asarray(condition, dtype=np.float32)
        self.target = np.asarray(target, dtype=np.float32)
        self.min_support = int(min_support)
        self.seed = int(seed)
        self.knn_neighbors = max(1, int(knn_neighbors))
        if observed_mask is None:
            self.observed = np.ones(len(self.condition), dtype=bool)
        else:
            self.observed = np.asarray(observed_mask, dtype=bool)
            if len(self.observed) != len(self.condition):
                raise ValueError("observed_mask must match the training condition rows")
        self.hard_categories: dict[str, np.ndarray] = {}
        self.hard_sets: dict[str, set[str]] = {}
        for name, values in (hard_categories or {}).items():
            array = np.asarray([str(value) for value in values], dtype=object)
            if len(array) != len(self.condition):
                raise ValueError(f"hard category {name!r} must match training rows")
            self.hard_categories[str(name)] = array
            self.hard_sets[str(name)] = set(array.tolist())
        self.groups: dict[tuple[float, ...], list[int]] = {}
        for i, row in enumerate(self.condition):
            key = tuple(row.tolist())
            self.groups.setdefault(key, []).append(i)
        self.valid_groups = {k: v for k, v in self.groups.items() if len(v) >= self.min_support}
        self.mean = self.condition.mean(axis=0) if len(self.condition) else np.zeros(self.condition.shape[1], dtype=np.float32)
        scale = self.condition.std(axis=0) if len(self.condition) else np.ones(self.condition.shape[1], dtype=np.float32)
        self.scale = np.where(scale > 1e-8, scale, 1.0).astype(np.float32)
        self.condition_norm = (self.condition - self.mean) / self.scale

    def _pool_indices(self, condition_row: np.ndarray, query_observed: bool = True,
                      query_categories: Mapping[str, Any] | None = None) -> tuple[list[int], str, float]:
        if not query_observed:
            return [], "missing_deterministic", 0.0
        allowed = self.observed.copy()
        query_categories = dict(query_categories or {})
        for name, train_values in self.hard_categories.items():
            query_value = query_categories.get(name)
            if query_value is None or str(query_value) not in self.hard_sets[name]:
                return [], "unsupported_categorical", float("nan")
            allowed &= (train_values == str(query_value))
        if not np.any(allowed):
            return [], "unsupported", float("nan")
        key = tuple(np.asarray(condition_row, dtype=np.float32).tolist())
        candidates = [index for index in self.valid_groups.get(key, []) if allowed[index]]
        if len(candidates) >= self.min_support:
            return candidates, "exact", 0.0
        observed_indices = np.flatnonzero(allowed)
        if not len(observed_indices):
            return [], "unsupported", float("nan")
        row = (np.asarray(condition_row, dtype=np.float32) - self.mean) / self.scale
        distances = np.linalg.norm(self.condition_norm[observed_indices] - row, axis=1)
        k = min(self.knn_neighbors, len(distances))
        nearest = np.argpartition(distances, k - 1)[:k]
        nearest = nearest[np.argsort(distances[nearest])]
        return [int(observed_indices[index]) for index in nearest], "knn", float(np.mean(distances[nearest]))

    def draw(self, condition: np.ndarray, repeats: int,
             query_observed: np.ndarray | None = None,
             query_hard_categories: Mapping[str, Sequence[Any]] | None = None
             ) -> tuple[list[np.ndarray], dict[str, Any]]:
        rng = np.random.default_rng(self.seed)
        condition = np.asarray(condition)
        if query_observed is None:
            query_observed = np.ones(len(condition), dtype=bool)
        else:
            query_observed = np.asarray(query_observed, dtype=bool)
            if len(query_observed) != len(condition):
                raise ValueError("query_observed must match condition rows")
        hard_queries = {str(name): list(values) for name, values in (query_hard_categories or {}).items()}
        for name, values in hard_queries.items():
            if len(values) != len(condition):
                raise ValueError(f"query hard category {name!r} must match condition rows")
        out = [np.zeros((len(condition), self.target.shape[1]), dtype=np.float32) for _ in range(repeats)]
        supported = np.zeros(len(condition), dtype=bool)
        exact_supported = np.zeros(len(condition), dtype=bool)
        changed = np.zeros((repeats, len(condition)), dtype=bool)
        methods: dict[str, int] = {"exact": 0, "knn": 0, "missing_deterministic": 0,
                                   "unsupported": 0, "unsupported_categorical": 0}
        knn_distances: list[float] = []
        for i, row in enumerate(condition):
            query_categories = {name: values[i] for name, values in hard_queries.items()}
            candidates, method, distance = self._pool_indices(
                row, bool(query_observed[i]), query_categories
            )
            methods[method] = methods.get(method, 0) + 1
            if method == "missing_deterministic":
                supported[i] = True
                continue
            if not candidates:
                continue
            supported[i] = True
            exact_supported[i] = method == "exact"
            if method == "knn":
                knn_distances.append(distance)
            for k in range(repeats):
                j = candidates[int(rng.integers(0, len(candidates)))]
                out[k][i] = self.target[j]
                changed[k, i] = any(not np.array_equal(self.target[j], self.target[other]) for other in candidates)
        metadata = {
            "method": "exact_groups_then_knn",
            "min_group_support": self.min_support,
            "knn_neighbors": self.knn_neighbors,
            "training_groups": len(self.groups),
            "supported_groups": len(self.valid_groups),
            "supported_patients": int(supported.sum()),
            "support_fraction": float(supported.mean()) if len(supported) else 0.0,
            "exact_supported_patients": int(exact_supported.sum()),
            "exact_support_fraction": float(exact_supported.mean()) if len(exact_supported) else 0.0,
            "knn_fallback_patients": methods.get("knn", 0),
            "missing_deterministic_patients": methods.get("missing_deterministic", 0),
            "missing_violations": 0,
            "unsupported_patients": methods.get("unsupported", 0) + methods.get("unsupported_categorical", 0),
            "unsupported_categorical_patients": methods.get("unsupported_categorical", 0),
            "hard_categories": sorted(self.hard_categories),
            "mean_knn_distance": float(np.mean(knn_distances)) if knn_distances else None,
            "max_knn_distance": float(np.max(knn_distances)) if knn_distances else None,
            "nondegenerate_support_patients_per_repeat": [int(x) for x in changed.sum(axis=1)],
            "calibration": "see conditional_model diagnostics",
            "high_cardinality": bool(methods.get("knn", 0)),
        }
        return out, metadata

    def draw_pools(self, condition: np.ndarray,
                   query_observed: np.ndarray | None = None,
                   query_hard_categories: Mapping[str, Sequence[Any]] | None = None
                   ) -> list[tuple[list[int], str, float]]:
        condition = np.asarray(condition)
        if query_observed is None:
            query_observed = np.ones(len(condition), dtype=bool)
        hard_queries = {str(name): list(values) for name, values in (query_hard_categories or {}).items()}
        for name, values in hard_queries.items():
            if len(values) != len(condition):
                raise ValueError(f"query hard category {name!r} must match condition rows")
        return [
            self._pool_indices(row, bool(query_observed[i]),
                               {name: values[i] for name, values in hard_queries.items()})
            for i, row in enumerate(condition)
        ]


def _target_kind(target: np.ndarray) -> tuple[str, np.ndarray | None]:
    target = np.asarray(target, dtype=np.float32)
    if target.ndim != 2 or target.shape[1] == 0:
        return "unsupported", None
    if target.shape[1] == 1:
        return "continuous", target[:, 0].astype(np.float64)
    if np.all((target == 0) | (target == 1)):
        sums = target.sum(axis=1)
        if np.all(sums <= 1):
            categories = np.full(len(target), -1, dtype=np.int64)
            rows = np.where(sums > 0)[0]
            categories[rows] = np.argmax(target[rows], axis=1)
            return "categorical", categories
    if np.all(np.isfinite(target)):
        return "continuous_vector", target.astype(np.float64)
    return "unsupported", None


def conditional_model_diagnostics(condition: np.ndarray, target: np.ndarray, *,
                                  min_support: int, knn_neighbors: int, seed: int,
                                  n_splits: int = 3,
                                  observed_mask: np.ndarray | None = None,
                                  hard_categories: Mapping[str, Sequence[Any]] | None = None) -> dict[str, Any]:
    """Inner-CV diagnostics aligned with the exact/KNN empirical sampler."""
    condition = np.asarray(condition, dtype=np.float32)
    target = np.asarray(target, dtype=np.float32)
    hard_categories = {str(name): list(values) for name, values in (hard_categories or {}).items()}
    missing_deterministic = 0
    if observed_mask is not None:
        mask = np.asarray(observed_mask, dtype=bool)
        if len(mask) != len(condition):
            raise ValueError("observed_mask must match condition rows")
        missing_deterministic = int((~mask).sum())
        condition = condition[mask]
        target = target[mask]
        hard_categories = {name: [value for value, keep in zip(values, mask) if keep]
                           for name, values in hard_categories.items()}
    kind, y = _target_kind(target)
    if kind == "unsupported":
        return {"status": "unsupported_target", "reason": "target is neither categorical nor numeric continuous",
                "missing_deterministic_patients": missing_deterministic}
    for name, values in hard_categories.items():
        if len(values) != len(condition):
            raise ValueError(f"hard category {name!r} must match condition rows")
    if len(condition) < n_splits or n_splits < 2:
        return {"status": "not_estimable", "reason": "too few observed training patients for inner CV",
                "target_kind": kind, "missing_deterministic_patients": missing_deterministic}
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(condition))
    folds = [part for part in np.array_split(order, n_splits) if len(part)]
    nlls: list[float] = []
    coverages: list[float] = []
    zero_probability = 0
    calibration: dict[str, dict[str, float]] = {
        str(i): {"correct": 0, "count": 0, "confidence_sum": 0.0} for i in range(10)
    }
    method_counts = {"exact": 0, "knn": 0, "missing_deterministic": 0, "unsupported": 0}
    for holdout in folds:
        train = np.setdiff1d(order, holdout, assume_unique=False)
        if not len(train):
            continue
        hard_train = {name: [values[i] for i in train] for name, values in hard_categories.items()}
        hard_holdout = {name: [values[i] for i in holdout] for name, values in hard_categories.items()}
        sampler = _ConditionalSampler(condition[train], target[train], min_support, seed + 17,
                                      knn_neighbors=knn_neighbors, hard_categories=hard_train)
        pools = sampler.draw_pools(condition[holdout], query_hard_categories=hard_holdout)
        for position, (indices, method, _) in enumerate(pools):
            method_counts[method] = method_counts.get(method, 0) + 1
            if not indices:
                continue
            held_y = y[holdout[position]]
            pool_y = y[train[np.asarray(indices)]]
            if kind == "categorical":
                counts: dict[int, int] = {}
                for value in pool_y:
                    counts[int(value)] = counts.get(int(value), 0) + 1
                total = len(pool_y)
                probability = counts.get(int(held_y), 0) / total if total else 0.0
                if probability <= 0:
                    zero_probability += 1
                    nlls.append(float("inf"))
                else:
                    nlls.append(-np.log(probability))
                predicted = max(counts, key=counts.get)
                confidence = counts[predicted] / total if total else 0.0
                bin_index = min(9, int(confidence * 10))
                calibration[str(bin_index)]["correct"] += int(predicted == int(held_y))
                calibration[str(bin_index)]["count"] += 1
                calibration[str(bin_index)]["confidence_sum"] += confidence
            else:
                if kind == "continuous":
                    pool_matrix = pool_y.reshape(-1, 1)
                    held_vector = np.asarray([held_y], dtype=np.float64)
                else:
                    pool_matrix = pool_y
                    held_vector = np.asarray(held_y, dtype=np.float64)
                lower = np.quantile(pool_matrix, 0.025, axis=0)
                upper = np.quantile(pool_matrix, 0.975, axis=0)
                coverages.append(float(np.mean((held_vector >= lower) & (held_vector <= upper))))
    ece = None
    if kind == "categorical":
        total = sum(item["count"] for item in calibration.values())
        if total:
            ece = sum(
                item["count"] * abs(item["confidence_sum"] / item["count"] - item["correct"] / item["count"])
                for item in calibration.values() if item["count"]
            ) / total
    rare = None
    if kind == "categorical":
        counts: dict[int, int] = {}
        for value in y:
            counts[int(value)] = counts.get(int(value), 0) + 1
        rare = {
            "n_categories": len(counts),
            "n_below_5": sum(1 for count in counts.values() if count < 5),
            "counts": {str(key): value for key, value in sorted(counts.items())},
        }
    finite_nlls = [value for value in nlls if np.isfinite(value)]
    unsupported_categorical = method_counts.get("unsupported_categorical", 0)
    executed = bool(nlls or coverages)
    status = "complete" if executed else "not_estimable"
    reason = ""
    if zero_probability:
        reason = "held-out category absent from the sampled pool"
    elif unsupported_categorical:
        reason = "held-out categorical condition unseen in training"
    elif not executed:
        reason = "no diagnostic observations"
    return {
        "status": status,
        "reason": reason,
        "target_kind": kind,
        "inner_folds": n_splits,
        "nll": float(np.mean(finite_nlls)) if finite_nlls else None,
        "nll_kind": "empirical_categorical" if kind == "categorical" else "not_defined_for_neighbor_resampling",
        "ece": ece,
        "coverage_95": float(np.mean(coverages)) if coverages else None,
        "zero_probability_events": zero_probability,
        "missing_deterministic_patients": missing_deterministic,
        "pool_method_counts": method_counts,
        "rare_categories": rare,
    }


def evaluate_diagnostic_reliability(diagnostics: Mapping[str, Any],
                                      policy: Mapping[str, Any] | None) -> dict[str, Any]:
    """Apply a pre-frozen admission rule; execution alone is not reliability."""
    if diagnostics.get("status") != "complete":
        return {"status": "not_admitted", "reason": "diagnostic execution did not complete"}
    if not policy:
        return {"status": "pending_policy", "reason": "no pre-frozen diagnostic admission policy"}
    kind = str(diagnostics.get("target_kind", ""))
    failures: list[str] = []
    if diagnostics.get("zero_probability_events", 0):
        failures.append("held-out category absent from sampled pool")
    if kind == "categorical":
        max_ece = policy.get("max_ece")
        if max_ece is None:
            return {"status": "pending_policy", "reason": "policy lacks max_ece for categorical target"}
        ece = diagnostics.get("ece")
        if ece is None or float(ece) > float(max_ece):
            failures.append(f"ece={ece} > {max_ece}")
        max_nll = policy.get("max_nll")
        if max_nll is not None:
            nll = diagnostics.get("nll")
            if nll is None or float(nll) > float(max_nll):
                failures.append(f"nll={nll} > {max_nll}")
    else:
        min_coverage = policy.get("min_coverage_95")
        if min_coverage is None:
            return {"status": "pending_policy", "reason": "policy lacks min_coverage_95 for continuous target"}
        coverage = diagnostics.get("coverage_95")
        if coverage is None or float(coverage) < float(min_coverage):
            failures.append(f"coverage_95={coverage} < {min_coverage}")
    if failures:
        return {"status": "failed", "reason": "; ".join(failures)}
    return {"status": "passed", "reason": ""}


def _time_grid(train_times: np.ndarray, n_bins: int) -> np.ndarray:
    if n_bins < 1:
        raise ValueError("n_bins must be positive")
    q = np.linspace(0.0, 1.0, n_bins + 1)[1:-1]
    finite = np.quantile(np.asarray(train_times, dtype=float), q) if len(q) else np.asarray([], dtype=float)
    finite = np.maximum.accumulate(finite)
    # The final bin is an explicit terminal open interval; test outcomes never
    # extend the grid and are never silently clipped to a test maximum.
    return np.concatenate([finite.astype(float), [np.inf]])


def _bins(times: np.ndarray, edges: np.ndarray) -> np.ndarray:
    return np.minimum(np.searchsorted(edges, times, side="right"), len(edges) - 1).astype(int)


def discrete_survival_nll(logits: np.ndarray, times: np.ndarray, events: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """Patient-level standard discrete survival NLL (alpha=0)."""
    logits = np.asarray(logits, dtype=float)
    hazards = 1.0 / (1.0 + np.exp(-np.clip(logits, -60, 60)))
    bins = _bins(np.asarray(times), np.asarray(edges))
    log_h = np.log(np.clip(hazards, 1e-7, 1 - 1e-7))
    log_1mh = np.log(np.clip(1.0 - hazards, 1e-7, 1.0))
    cum = np.cumsum(log_1mh, axis=1)
    prev = np.where(bins > 0, cum[np.arange(len(bins)), bins - 1], 0.0)
    this_surv = cum[np.arange(len(bins)), bins]
    out = np.where(np.asarray(events, dtype=bool), -(prev + log_h[np.arange(len(bins)), bins]), -this_surv)
    return out.astype(float)


def _baseline_logits(train_times: np.ndarray, train_events: np.ndarray, edges: np.ndarray) -> np.ndarray:
    b = _bins(train_times, edges)
    hazards = []
    for j in range(len(edges)):
        at_risk = np.sum(b >= j)
        events = np.sum((b == j) & np.asarray(train_events, dtype=bool))
        hazards.append((events + 1e-3) / (at_risk + 2e-3))
    hazards_a = np.clip(np.asarray(hazards), 1e-6, 1 - 1e-6)
    return np.log(hazards_a / (1.0 - hazards_a)).astype(np.float32)


def _cindex(times: np.ndarray, events: np.ndarray, risk: np.ndarray) -> float:
    from .summary import _concordance
    return _concordance(times, events, risk)


def _fit_mlp(x_train: np.ndarray, y_train: np.ndarray, e_train: np.ndarray, x_eval: np.ndarray, edges: np.ndarray, config: ThreeArmConfig, seed: int, token_count: int = 1) -> tuple[np.ndarray, np.ndarray]:
    torch, nn = _torch()
    try:
        from models.model_single_clinic import MLPClinic
    except ImportError:
        import sys
        from pathlib import Path
        clinic_root = Path(__file__).resolve().parents[2] / "Clinic_Analyzer"
        if str(clinic_root) not in sys.path:
            sys.path.insert(0, str(clinic_root))
        from models.model_single_clinic import MLPClinic
    torch.manual_seed(int(seed))
    torch.set_num_threads(1)
    n_bins = len(edges)
    if x_train.shape[1] % token_count:
        raise ValueError("token matrix width is not divisible by token count")
    token_width = x_train.shape[1] // token_count
    model = MLPClinic(input_dim=token_width, n_classes=n_bins, projection_dim=max(8, int(config.projection_dim)), dropout=float(config.dropout), clinic_num_tokens=token_count, pooling="flatten")
    optimizer_cls = getattr(torch.optim, "RAdam", torch.optim.Adam)
    optimizer = optimizer_cls(model.parameters(), lr=float(config.learning_rate), weight_decay=float(config.weight_decay))
    x = torch.as_tensor(x_train.reshape(len(x_train), token_count, token_width), dtype=torch.float32)
    y = torch.as_tensor(_bins(y_train, edges), dtype=torch.long)
    c = torch.as_tensor(~np.asarray(e_train, dtype=bool), dtype=torch.long)
    batch_size = len(y) if not config.batch_size else max(1, int(config.batch_size))
    for _ in range(int(config.max_epochs)):
        model.train()
        for start in range(0, len(y), batch_size):
            xb, yb, cb = x[start:start + batch_size], y[start:start + batch_size], c[start:start + batch_size]
            logits = model(x_clinic=xb)
            hazards = torch.sigmoid(logits).clamp(1e-7, 1 - 1e-7)
            log_surv = torch.log1p(-hazards).cumsum(dim=1)
            prev = torch.cat([torch.zeros((len(yb), 1)), log_surv], dim=1).gather(1, yb[:, None]).squeeze(1)
            at = hazards.log().gather(1, yb[:, None]).squeeze(1)
            this = log_surv.gather(1, yb[:, None]).squeeze(1)
            uncensored = torch.where(cb.bool(), torch.zeros_like(prev), -(prev + at))
            neg_l = torch.where(cb.bool(), -this, uncensored)
            loss = ((1.0 - float(config.alpha_surv_training)) * neg_l + float(config.alpha_surv_training) * uncensored).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    model.eval()
    with torch.no_grad():
        logits_eval = model(x_clinic=torch.as_tensor(x_eval.reshape(len(x_eval), token_count, token_width), dtype=torch.float32)).cpu().numpy()
    survival = np.cumprod(1.0 - 1.0 / (1.0 + np.exp(-np.clip(logits_eval, -60, 60))), axis=1)
    return logits_eval, -survival.sum(axis=1)


def _config_metadata(config: ThreeArmConfig) -> dict[str, Any]:
    return {
        "seed": int(config.seed),
        "max_epochs": int(config.max_epochs),
        "alpha_surv_training": float(config.alpha_surv_training),
        "score_alpha": 0.0,
        "model_family": "MLP",
        "optimizer": "RAdam",
        "batch_size": int(config.batch_size) if config.batch_size else "full_batch",
        "encoder": "CONCH_preencoded_token_or_numeric_snapshot",
        "no_covariate_baseline": "training_fold_discrete_hazard_MLE",
        "test_time_policy": "terminal_open_interval; test times are not used to extend grid",
    }


def _field_of_node(node: str) -> str:
    return str(node).rsplit(":", 1)[0]


def _tss_categories(snapshot: Mapping[str, Any], ids: Sequence[str]) -> list[str]:
    node = snapshot.get("nodes", {}).get("field_signal_03_tss_code", {})
    values = node.get("V", {}) if isinstance(node, Mapping) else {}
    output = []
    for pid in ids:
        value = values.get(str(pid))
        if value is None:
            parts = str(pid).split("-")
            if len(parts) < 2 or parts[0] != "TCGA" or len(parts[1]) != 2:
                raise ValueError(f"cannot derive TSS for hard category constraint: {pid}")
            value = parts[1]
        output.append(str(value))
    return output


def validate_field_use(snapshot: Mapping[str, Any], fields: Sequence[str], *,
                       mode: str, allow_management: bool = False,
                       classification: Mapping[str, Mapping[str, str]] | None = None) -> None:
    """Inspect the fields actually entering a model against the authority table.

    The snapshot's declared categories are evidence, not authority: every
    actual field path is re-resolved from the GDC classification table and a
    disagreement fails.  Roles (alignment/audit/time-anchor) are checked too,
    so a mis-declared outcome or identifier cannot pass a formal guard.
    """
    from common.field_policy import load_classification, resolve_field_usage, validate_field_usage

    records = classification if classification is not None else load_classification()[0]
    field_info = snapshot.get("fields", {}) if isinstance(snapshot.get("fields"), Mapping) else {}
    node_paths = [str(_field_of_node(field)) for field in fields]
    usage: dict[str, dict[str, Any]] = {}
    for field in fields:
        key = _field_of_node(field)
        info = field_info.get(key, {}) if isinstance(field_info, Mapping) else {}
        declared = str(info.get("category", "")).upper()
        resolved = resolve_field_usage(key, records, all_paths=node_paths)
        authoritative = str(resolved.get("category", "")).upper()
        if not authoritative:
            raise ValueError(f"field is absent from authoritative classification: {key}")
        if declared and declared != authoritative:
            raise ValueError(
                f"declared category for {key} disagrees with authoritative table: "
                f"{declared} vs {authoritative}"
            )
        usage[key] = resolved
    validate_field_usage(usage, mode=mode, allow_management=allow_management)


def fit_three_arm(snapshot: Mapping[str, Any], structures: Any, config: ThreeArmConfig | Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Fit baseline, conditional surrogate, and true target arms.

    ``structures`` identifies ``target`` and its condition set.  The function
    returns JSON-compatible Python objects; arrays are converted to lists at
    the patient boundary, making the result safe to persist without a custom
    serializer.
    """
    config = ThreeArmConfig.from_any(config)
    ids, features, times, events, folds, splits = _normalise_snapshot(snapshot)
    if isinstance(structures, Mapping):
        structures = dict(structures)
        target_field = str(config.target or structures.get("target", "")).rsplit(":", 1)[0]
        structures.setdefault("M", [f"{field}:{kind}" for field, info in snapshot.get("fields", {}).items()
                                     if info.get("category") == "M" and field != target_field
                                     for kind in ("R", "V")])
    sources, target = _resolve_conditions(structures, config)
    target_kind = "V" if target.startswith("V_") or target.endswith(":V") else "R" if target.startswith("R_") or target.endswith(":R") else "value"
    target_source = target
    if target not in features:
        # A field node can be supplied as X while its state/value nodes are
        # stored separately.  Keep this explicit; do not fabricate V values.
        candidates = [f"{target}:V", f"V_{target}", f"{target}:R", f"R_{target}"]
        target_source = next((x for x in candidates if x in features), None)
    if target_source is None:
        raise KeyError(f"target node {target!r} absent from snapshot features")
    if target_kind == "V":
        base = target.rsplit(":", 1)[0] if ":" in target else target[2:]
        r_candidates = [f"{base}:R", f"R_{base}"]
        r_node = next((x for x in r_candidates if x in features), None)
        if r_node and r_node not in sources:
            sources = list(sources) + [r_node]

    fold_results: list[dict[str, Any]] = []
    all_patient_rows: list[dict[str, Any]] = []
    sampler_meta: list[dict[str, Any]] = []
    unsupported_folds: list[str] = []
    diagnostic_failures: list[dict[str, Any]] = []
    model_events = ~events if config.oc else events
    tss_categories = _tss_categories(snapshot, ids) if "field_signal_03_tss_code:V" in features else None
    inventory_provenance = snapshot.get("provenance", {}) if isinstance(snapshot, Mapping) else {}
    use_mode = (
        "formal" if inventory_provenance.get("inventory_pool") == "formal"
        else "research_diagnostic" if inventory_provenance.get("inventory_pool") == "research"
        else ""
    )
    if config.pool_mode != "auto":
        if config.pool_mode not in {"formal", "research_diagnostic"}:
            raise ValueError(f"invalid pool_mode: {config.pool_mode!r}")
        inventory_pool = inventory_provenance.get("inventory_pool")
        expected_inventory = "formal" if config.pool_mode == "formal" else "research"
        if inventory_pool and inventory_pool != expected_inventory:
            raise ValueError(
                f"pool_mode={config.pool_mode} cannot use an inventory_{inventory_pool} snapshot"
            )
        use_mode = config.pool_mode
    for fold_name, train_idx, test_idx in _fold_indices(folds, splits):
        sources, _ = _resolve_conditions(structures, config, fold_name)
        if target_kind == "V":
            base = target.rsplit(":", 1)[0] if ":" in target else target[2:]
            r_candidates = [f"{base}:R", f"{base}::R", f"R_{base}"]
            r_node = next((x for x in r_candidates if x in features), None)
            if r_node and r_node not in sources:
                sources = list(sources) + [r_node]
        if use_mode:
            validate_field_use(
                snapshot, [target, *sources], mode=use_mode,
                allow_management=bool(config.diagnostic_management),
            )
        edges = _time_grid(times[train_idx], int(config.n_bins))
        x_base, enc_base = _matrix(features, sources, train_idx)
        target_arr, enc_target = _numeric_encoder(features[target_source], train_idx)
        target_gate = None
        target_for_diagnostics = target_arr
        if enc_target.get("observation_gate"):
            target_gate = target_arr[:, -1] > 0
            target_for_diagnostics = target_arr[:, :-1]
        token_width = int(enc_base[0].get("token_width", 1)) if enc_base else 1
        if target_arr.shape[1] > token_width:
            old_width = token_width
            token_width = target_arr.shape[1]
            count = x_base.shape[1] // old_width
            x_base = np.pad(x_base.reshape(len(ids), count, old_width), ((0,0),(0,0),(0,token_width-old_width))).reshape(len(ids), -1)
        target_arr = np.pad(target_arr, ((0, 0), (0, token_width - target_arr.shape[1])))
        base_tokens = int(enc_base[0].get("token_count", max(1, len(sources)))) if enc_base else 1
        true_tokens = base_tokens + 1
        # Missing V is a zero token and is never imputed from test values.
        x_true = np.concatenate([x_base, target_arr], axis=1)
        hard_train = {}
        hard_test = {}
        if tss_categories is not None and "field_signal_03_tss_code:V" in sources:
            hard_train = {"tss_code": [tss_categories[i] for i in train_idx]}
            hard_test = {"tss_code": [tss_categories[i] for i in test_idx]}
        for category_name, category_values in _categorical_block_categories(x_base, enc_base).items():
            hard_train[category_name] = [category_values[i] for i in train_idx]
            hard_test[category_name] = [category_values[i] for i in test_idx]
        sampler = _ConditionalSampler(
            x_base[train_idx], target_arr[train_idx], config.min_group_support,
            config.seed + int(fold_name) if fold_name.isdigit() else config.seed,
            knn_neighbors=config.knn_neighbors,
            observed_mask=target_gate[train_idx] if target_gate is not None else None,
            hard_categories=hard_train,
        )
        train_observed = target_gate[train_idx] if target_gate is not None else None
        test_observed = target_gate[test_idx] if target_gate is not None else None
        train_surrogates, train_smeta = sampler.draw(
            x_base[train_idx], int(config.surrogate_repeats),
            query_observed=train_observed, query_hard_categories=hard_train,
        )
        surrogates, smeta = sampler.draw(
            x_base[test_idx], int(config.surrogate_repeats),
            query_observed=test_observed, query_hard_categories=hard_test,
        )
        smeta["train_support_fraction"] = train_smeta["support_fraction"]
        smeta.update({"fold": fold_name, "target": target, "sources": list(sources)})
        if config.conditional_diagnostics:
            smeta["diagnostics"] = conditional_model_diagnostics(
                x_base[train_idx], target_for_diagnostics[train_idx],
                min_support=int(config.min_group_support),
                knn_neighbors=int(config.knn_neighbors),
                seed=int(config.seed) + int(fold_name) if str(fold_name).isdigit() else int(config.seed),
                n_splits=3,
                observed_mask=train_observed,
                hard_categories=hard_train,
            )
            smeta["reliability"] = evaluate_diagnostic_reliability(
                smeta["diagnostics"], config.diagnostic_admission_policy
            )
            if smeta["reliability"].get("status") != "passed":
                diagnostic_failures.append({
                    "fold": fold_name,
                    "execution_status": smeta["diagnostics"].get("status"),
                    "reliability_status": smeta["reliability"].get("status"),
                    "reason": smeta["reliability"].get("reason") or smeta["diagnostics"].get("reason"),
                })
        else:
            diagnostic_failures.append({
                "fold": fold_name,
                "execution_status": "disabled",
                "reliability_status": "not_admitted",
                "reason": "conditional diagnostics disabled; inference is not admitted",
            })
        sampler_meta.append(smeta)
        if smeta["support_fraction"] < 1.0 or train_smeta["support_fraction"] < 1.0:
            unsupported_folds.append(fold_name)
        if config.strict_support and not (
            smeta["exact_support_fraction"] == 1.0 and train_smeta["exact_support_fraction"] == 1.0
        ):
            raise ValueError(f"conditional exact-group support insufficient in fold {fold_name}")

        base_logits, base_risk = _fit_mlp(x_base[train_idx], times[train_idx], model_events[train_idx], x_base[test_idx], edges, config, config.seed, base_tokens)
        true_logits, true_risk = _fit_mlp(x_true[train_idx], times[train_idx], model_events[train_idx], x_true[test_idx], edges, config, config.seed, true_tokens)
        baseline_logit = _baseline_logits(times[train_idx], model_events[train_idx], edges)
        baseline_logits = np.tile(baseline_logit, (len(test_idx), 1))
        nll0 = discrete_survival_nll(baseline_logits, times[test_idx], model_events[test_idx], edges)
        nll_base = discrete_survival_nll(base_logits, times[test_idx], model_events[test_idx], edges)
        nll_true = discrete_survival_nll(true_logits, times[test_idx], model_events[test_idx], edges)
        baseline_surv = np.cumprod(1.0 - 1.0 / (1.0 + np.exp(-baseline_logits)), axis=1)
        baseline_risk = -baseline_surv.sum(axis=1)
        nll_surrogates: list[np.ndarray] = []
        risk_surrogates: list[np.ndarray] = []
        valid_sur = bool(smeta["support_fraction"] == 1.0 and train_smeta["support_fraction"] == 1.0)
        if valid_sur:
            for train_values, test_values in zip(train_surrogates, surrogates):
                x_sur_train = np.concatenate([x_base[train_idx], train_values], axis=1)
                x_sur_test = np.concatenate([x_base[test_idx], test_values], axis=1)
                logits, risk = _fit_mlp(x_sur_train, times[train_idx], model_events[train_idx], x_sur_test, edges, config, config.seed, true_tokens)
                nll_surrogates.append(discrete_survival_nll(logits, times[test_idx], model_events[test_idx], edges))
                risk_surrogates.append(risk)
        mean_sur_risk = np.mean(np.asarray(risk_surrogates), axis=0) if risk_surrogates else np.full(len(test_idx), np.nan)
        mean_sur_nll = np.mean(np.asarray(nll_surrogates), axis=0) if nll_surrogates else np.full(len(test_idx), np.nan)
        metrics = {
            "c_baseline": _cindex(times[test_idx], model_events[test_idx], base_risk),
            "c_true": _cindex(times[test_idx], model_events[test_idx], true_risk),
            "c_surrogate_mean": float(np.mean([_cindex(times[test_idx], model_events[test_idx], risk) for risk in risk_surrogates])) if valid_sur else float("nan"),
            "v_baseline": float(1.0 - np.mean(nll_base) / np.mean(nll0)) if np.mean(nll0) else float("nan"),
            "v_true": float(1.0 - np.mean(nll_true) / np.mean(nll0)) if np.mean(nll0) else float("nan"),
            "v_surrogate_mean": float(np.mean([1.0 - np.mean(nll) / np.mean(nll0) for nll in nll_surrogates])) if np.mean(nll0) and valid_sur else float("nan"),
        }
        metrics["delta_v"] = metrics["v_true"] - metrics["v_baseline"]
        metrics["G_v"] = metrics["v_surrogate_mean"] - metrics["v_baseline"]
        metrics["U_v"] = metrics["v_true"] - metrics["v_surrogate_mean"]
        if valid_sur:
            if not np.isclose(metrics["delta_v"], metrics["G_v"] + metrics["U_v"], atol=1e-9, equal_nan=False):
                raise AssertionError("three-arm v decomposition failed")
        row = {
            "fold": fold_name,
            "patient_ids": [ids[i] for i in test_idx],
            "risk": {"null": baseline_risk.tolist(), "baseline": base_risk.tolist(), "true": true_risk.tolist(), "surrogates": [x.tolist() for x in risk_surrogates]},
            "nll0": nll0.tolist(), "nll_baseline": nll_base.tolist(), "nll_true": nll_true.tolist(),
            "nll_surrogates": [x.tolist() for x in nll_surrogates],
            "metrics": metrics,
            "time_grid": [float(x) if np.isfinite(x) else None for x in edges],
            "terminal_open_interval": True,
            "test_time_outside_training_range": bool(np.any(times[test_idx] > edges[-1])),
            "support_sufficient": valid_sur,
        }
        fold_results.append(row)
        for pos, patient_index in enumerate(test_idx):
            all_patient_rows.append({
                "fold": fold_name, "patient_id": ids[patient_index], "time": float(times[patient_index]),
                "event": bool(model_events[patient_index]), "original_event": bool(events[patient_index]),
                "risk_null": float(baseline_risk[pos]), "risk_baseline": float(base_risk[pos]), "risk_true": float(true_risk[pos]),
                "risk_surrogates": [float(x[pos]) for x in risk_surrogates],
                "nll_null": float(nll0[pos]), "nll0": float(nll0[pos]), "nll_baseline": float(nll_base[pos]), "nll_true": float(nll_true[pos]),
                "nll_surrogates": [float(x[pos]) for x in nll_surrogates],
            })
    metadata = _config_metadata(config)
    provenance = snapshot.get("feature_provenance", {}) if isinstance(snapshot, Mapping) else {}
    if isinstance(provenance, Mapping):
        metadata["encoder"] = provenance.get("encoder", "preencoded_snapshot")
        metadata["feature_provenance"] = dict(provenance)
    metadata.update({
        "target": target, "target_kind": target_kind, "condition_set": config.condition_set,
        "S": list(sources), "oc": bool(config.oc),
        "event_definition": "1-delta (censoring)" if config.oc else "delta (observed event)",
        "sampler": sampler_meta,
        "conditional_model": "exact_groups_then_knn",
        "support": {"unsupported_folds": unsupported_folds, "all_folds_supported": not unsupported_folds,
                    "diagnostic_failures": diagnostic_failures,
                    "diagnostics_executed": bool(config.conditional_diagnostics) and all(
                        item.get("diagnostics", {}).get("status") == "complete" for item in sampler_meta
                    ),
                    "diagnostics_reliability_passed": not diagnostic_failures},
        "diagnostic_admission_policy": config.diagnostic_admission_policy,
        "calibration": "exact-group coverage, KNN fallback, inner-CV diagnostics reported; reliability requires a pre-frozen policy",
        "patient_count": len(ids), "fold_count": len(fold_results),
        "target_encoding": enc_target, "condition_encoding": enc_base if fold_results else [],
    })
    if unsupported_folds:
        metadata["blocked_reason"] = "conditional support insufficient; surrogate arms were not trained"
    if diagnostic_failures:
        metadata["blocked_reason"] = "conditional model reliability not admitted; inference is not admitted"
    if config.oc:
        # Keep the original labels untouched in the returned patient rows.
        metadata["auxiliary_target"] = "same time, event=1-delta; model retrained"
    row = {
        "dataset": snapshot.get("dataset"),
        "field": target.rsplit(":", 1)[0] if ":" in target else target,
        "node_kind": target_kind,
        "condition_set": config.condition_set,
        "patients": all_patient_rows,
        "folds": fold_results,
    }
    return {
        "status": "complete" if not unsupported_folds and not diagnostic_failures else "partial",
        "metadata": metadata, "rows": [row], "folds": fold_results, "patients": all_patient_rows,
    }


def _resolve_field_template(field: str, cfg: Mapping[str, Any]) -> tuple[str, str, str, dict[str, str] | None]:
    from discovery.field_bank_spec import spec_row, validate_spec_row

    template = cfg.get("templates", {}).get(field)
    convert = cfg.get("converts", {}).get(field, "")
    if template is not None:
        return template, convert, "bank", None
    if field == "field_signal_03_tss_code":
        return "The tissue source site code is {}.", "", "special", None
    if field == "diagnoses[].year_of_diagnosis":
        return "The year of diagnosis is {}.", "", "special", None
    spec = spec_row(field)
    validate_spec_row(spec)
    return spec["template"], spec["convert"], "generated_spec", spec


def encoding_manifest(snapshot: Mapping[str, Any], *, fields: Sequence[str] | None = None) -> list[dict[str, Any]]:
    """Describe the exact templates/conversions used for each encoded field."""
    from discovery.field_bank import load_field_bank_template

    cfg = load_field_bank_template(snapshot["dataset"], landmark_tag="landmark_0")
    selected = set(str(field) for field in fields) if fields is not None else set(snapshot.get("nodes", {}))
    rows = []
    for field, node in snapshot.get("nodes", {}).items():
        if field not in selected:
            continue
        template, convert, source, spec = _resolve_field_template(field, cfg)
        info = snapshot.get("fields", {}).get(field, {})
        rows.append({
            "dataset": snapshot.get("dataset"),
            "pool": snapshot.get("pool"),
            "field": field,
            "category": info.get("category", ""),
            "alias_of": info.get("alias_of", ""),
            "template": template,
            "convert": convert,
            "unit": (spec or {}).get("unit", ""),
            "template_source": source,
            "n_R_patients": len(node.get("R", {})),
            "n_V_patients": len(node.get("V", {})),
            "r_only": len(node.get("V", {})) == 0,
        })
    return rows


def encode_snapshot_features(snapshot: Mapping[str, Any], checkpoint: str | None = None,
                             batch_size: int = 64, fields: Sequence[str] | None = None,
                             *, r_only: bool = False,
                             r_projection: str | None = None) -> dict[str, Any]:
    """Encode R and observed V with the existing CONCH checkpoint on CPU.

    With ``r_only=True`` this returns only the R prompt view.  The optional
    ``r_projection='three_state'`` projects raw R tokens to
    observed/placeholder/missing; V is never encoded, so a V slot cannot leak
    into the R-only comparison.
    """
    import copy
    import hashlib
    import json
    from pathlib import Path
    from .data import require_preflight
    from common.fields import unique_join
    from common.field_policy import r_three_state_token
    from discovery.field_bank import _lazy_import_conch, load_field_bank_template
    from discovery.converters import convert_value
    from common.paths import DEFAULT_CKPT

    if r_projection not in (None, "three_state"):
        raise ValueError(f"unsupported R projection: {r_projection!r}")
    require_preflight(dict(snapshot))
    if snapshot.get("synthetic"):
        raise ValueError("real CONCH preparation requires a real project snapshot")
    cfg = load_field_bank_template(snapshot["dataset"], landmark_tag="landmark_0")
    prompts = {}
    template_sources: dict[str, str] = {}
    generated_templates: list[dict[str, str]] = []
    selected = set(str(field) for field in fields) if fields is not None else set(snapshot["nodes"])
    missing_fields = sorted(selected - set(snapshot["nodes"]))
    if missing_fields:
        raise ValueError(f"requested encoding fields absent from snapshot: {missing_fields}")
    for field, node in snapshot["nodes"].items():
        if field not in selected:
            continue
        if r_only:
            state_map = (
                {pid: r_three_state_token(state) for pid, state in node["R"].items()}
                if r_projection == "three_state" else dict(node["R"])
            )
            prompts[field + ":R"] = {pid: f"The record status of {field} is {state}."
                                      for pid, state in state_map.items()}
            template_sources[field] = "r_only_projection"
            continue
        prompts[field + ":R"] = {pid: f"The record status of {field} is {state}."
                                  for pid, state in node["R"].items()}
        template, convert, source, spec = _resolve_field_template(field, cfg)
        if source == "generated_spec" and spec is not None:
            generated_templates.append({"field": field, **spec})
        template_sources[field] = source
        prompts[field + ":V"] = {}
        for pid, value in node["V"].items():
            text = unique_join(value if isinstance(value, list) else [value])
            text = convert_value(text, convert)
            prompts[field + ":V"][pid] = template.format(text)
    sentences = sorted({sentence for values in prompts.values() for sentence in values.values()})
    torch, create_model, tokenizer_factory = _lazy_import_conch()
    torch.set_num_threads(2)
    ckpt = Path(checkpoint or DEFAULT_CKPT)
    if not ckpt.is_file():
        raise FileNotFoundError(str(ckpt))
    model, _ = create_model(model_cfg="conch_ViT-B-16", checkpoint_path=str(ckpt))
    model = model.to("cpu").eval()
    tokenizer = tokenizer_factory()
    tokens = tokenizer(sentences, padding=True, truncation=True, return_tensors="pt")["input_ids"]
    vectors = []
    with torch.inference_mode():
        for start in range(0, len(sentences), batch_size):
            encoded = model.encode_text(tokens[start:start + batch_size], embed_cls=False)
            encoded = encoded / encoded.norm(dim=-1, keepdim=True)
            if not torch.isfinite(encoded).all():
                raise ValueError("CONCH produced invalid embeddings")
            vectors.extend(encoded.cpu().float().tolist())
    by_sentence = dict(zip(sentences, vectors))
    result = copy.deepcopy(snapshot)
    result["features"] = {node: {pid: by_sentence[sentence] for pid, sentence in values.items()}
                          for node, values in prompts.items()}
    inventory_provenance = snapshot.get("provenance", {}) if isinstance(snapshot, Mapping) else {}
    result["feature_provenance"] = {
        "encoder": "CONCH",
        "real_conch": True,
        "checkpoint": str(ckpt),
        "device": "cpu",
        "prompt_sha256": hashlib.sha256(
            json.dumps(prompts, ensure_ascii=False, sort_keys=True).encode("utf-8")
        ).hexdigest(),
        "field_pool_source": inventory_provenance.get("field_pool_source"),
        "inventory_dir": inventory_provenance.get("inventory_dir"),
        "inventory_pool": inventory_provenance.get("inventory_pool"),
        "inventory_pool_order_sha256": inventory_provenance.get("inventory_pool_order_sha256"),
        "n_fields": len(selected),
        "n_sentences": len(sentences),
        "template_sources": template_sources,
        "generated_templates": generated_templates,
        "r_only": bool(r_only),
        "r_projection": r_projection or "",
    }
    return result


def encode_prompt_sentences(sentences: Sequence[str], *, checkpoint: str | None = None,
                            batch_size: int = 64, device: str = "cpu"
                            ) -> tuple[dict[str, list[float]], dict[str, int], str, str]:
    """Encode unique CONCH prompt sentences with an explicit length guard.

    The local CONCH tokenizer has no usable ``model_max_length`` (it is about
    1e30) and the text encoder has a 128-position context with an internal CLS
    slot, so a prompt may carry at most 127 tokens including special tokens.
    Longer sentences raise instead of being silently truncated.

    Encoding uses the official CONCH layout: every sentence is padded to 127
    tokens and one final placeholder is appended; ``encode_text`` is called
    with ``embed_cls=True`` so it drops that placeholder and appends the CLS
    embedding at the fixed position 127.  The CLS positional embedding is
    therefore independent of the batch's maximum sentence length.  Dynamic
    padding with ``embed_cls=False`` would move the CLS token and make the same
    sentence drift across batches.
    """
    import torch
    from pathlib import Path
    from discovery.field_bank import _lazy_import_conch
    from common.paths import DEFAULT_CKPT

    unique = sorted({str(sentence) for sentence in sentences})
    if not unique:
        return {}, {}, str(checkpoint or ""), str(device)
    torch_mod, create_model, tokenizer_factory = _lazy_import_conch()
    ckpt = Path(checkpoint or DEFAULT_CKPT)
    if not ckpt.is_file():
        raise FileNotFoundError(str(ckpt))
    tokenizer = tokenizer_factory()
    lengths: dict[str, int] = {}
    for sentence in unique:
        ids = tokenizer(sentence, add_special_tokens=True, truncation=False)["input_ids"]
        if ids and isinstance(ids[0], (list, tuple)):
            ids = ids[0]
        lengths[sentence] = int(len(ids))
        if lengths[sentence] > 127:
            raise ValueError(
                f"CONCH prompt exceeds the 127-token limit ({lengths[sentence]}): {sentence!r}")
    encoded = tokenizer(unique, padding="max_length", max_length=127,
                        truncation=False, add_special_tokens=True,
                        return_tensors="pt")
    tokens = encoded["input_ids"]
    # One final placeholder; embed_cls=True drops it and appends CLS at the
    # fixed position 127, matching conch.open_clip_custom.custom_tokenizer.
    tokens = torch_mod.nn.functional.pad(
        tokens, (0, 1), value=int(tokenizer.pad_token_id))
    dev = torch_mod.device(device)
    if dev.type == "cuda" and not torch_mod.cuda.is_available():
        raise ValueError(f"requested CONCH device is unavailable: {device}")
    model, _ = create_model(model_cfg="conch_ViT-B-16", checkpoint_path=str(ckpt))
    model = model.to(dev).eval()
    vectors: list[list[float]] = []
    with torch_mod.inference_mode():
        for start in range(0, len(unique), batch_size):
            batch = tokens[start:start + batch_size].to(dev)
            encoded = model.encode_text(batch, embed_cls=True)
            encoded = encoded / encoded.norm(dim=-1, keepdim=True)
            if not torch_mod.isfinite(encoded).all():
                raise ValueError("CONCH produced invalid embeddings")
            vectors.extend(encoded.detach().cpu().float().tolist())
    return dict(zip(unique, vectors)), lengths, str(ckpt), str(dev)


def encode_readout_prompt_features(snapshot: Mapping[str, Any], encoder: Mapping[str, Any],
                                   patients: Sequence[str], templates: Mapping[str, Any], *,
                                   columns: Sequence[str] | None = None,
                                   scalar_fields: Sequence[str] | None = None,
                                   checkpoint: str | None = None,
                                   batch_size: int = 64, device: str = "cpu",
                                   r_only: bool = False,
                                   sentence_vectors: Mapping[str, Sequence[float]] | None = None,
                                   token_lengths: Mapping[str, int] | None = None
                                   ) -> dict[str, Any]:
    """Encode the approved CONCH R/V sentences for readout columns.

    ``snapshot`` supplies the content rows, ``encoder`` the readout index used
    by the ordinary readout, and ``templates`` the component-level template
    registry.  Only representation changes: the same patients, column
    identities, three-state R states and raw V values are used, and no
    z-scored ordinary value enters a sentence.
    """
    from .conch_readout import build_column_prompt_view, build_scalar_prompt_view

    ids = [str(pid) for pid in patients]
    view = build_column_prompt_view(snapshot, encoder, ids, templates, columns=columns)
    scalar_view = None
    if scalar_fields:
        scalar_view = build_scalar_prompt_view(snapshot, ids, templates, fields=scalar_fields)
    sentence_values: set[str] = set()
    for source in (view, scalar_view):
        if not source:
            continue
        for node, per_patient in source["sentences"].items():
            if r_only and not str(node).endswith(":R"):
                continue
            sentence_values.update(str(value) for value in per_patient.values())
    if sentence_vectors is None:
        by_sentence, lengths, ckpt, resolved_device = encode_prompt_sentences(
            sentence_values, checkpoint=checkpoint, batch_size=batch_size, device=device)
    else:
        by_sentence = {str(key): [float(value) for value in vector]
                       for key, vector in sentence_vectors.items()}
        missing_sentences = sorted(sentence_values - set(by_sentence))
        if missing_sentences:
            raise ValueError(
                f"shared CONCH sentence vectors miss {len(missing_sentences)} sentences: "
                f"{missing_sentences[:3]}")
        lengths = {str(key): int(value) for key, value in (token_lengths or {}).items()}
        ckpt = str(checkpoint or "")
        resolved_device = str(device)
    features: dict[str, dict[str, list[float]]] = {}
    for source in (view, scalar_view):
        if not source:
            continue
        for node, per_patient in source["sentences"].items():
            if r_only and not str(node).endswith(":R"):
                continue
            features[node] = {pid: by_sentence[sentence] for pid, sentence in per_patient.items()}
    fields = list(view["column_ids"])
    if scalar_view is not None:
        fields.extend(scalar_view["column_ids"])
    return {
        "features": features,
        "patients": ids,
        "fields": fields,
        "prompt_view": view,
        "scalar_prompt_view": scalar_view,
        "token_lengths": lengths,
        "feature_provenance": {
            "encoder": "CONCH",
            "real_conch": True,
            "checkpoint": ckpt,
            "device": resolved_device,
            "token_limit": 127,
            "n_sentences": len(by_sentence),
            "max_tokens": max(lengths.values()) if lengths else 0,
            "template_path": str(templates.get("path", "")),
            "template_schema": str(templates.get("schema", "")),
            "r_only": bool(r_only),
            "readout_columns": len(view["column_ids"]),
            "scalar_fields": len(scalar_view["column_ids"]) if scalar_view else 0,
        },
    }


def _field_value_for_onehot(value: Any) -> Any:
    if isinstance(value, list):
        return "|".join(str(item) for item in value)
    return value


def fit_onehot_encoder(snapshot: Mapping[str, Any], train_ids: Sequence[str], *,
                       fields: Sequence[str] | None = None,
                       rare_threshold: int = 5,
                       r_only: bool = False,
                       r_projection: str | None = None) -> dict[str, Any]:
    """Fit field-identity one-hot/numeric encoding on training patients only.

    R and V are encoded separately.  R categories preserve the original
    placeholder token and the distinct ``missing`` token.  V categories and
    numeric scaling are fitted only on ``train_ids``; test-only categories are
    mapped to ``__OTHER__`` during transform without extending the vocabulary.

    ``r_only=True`` fits only the R block and, with
    ``r_projection='three_state'``, uses the explicit observed/placeholder/
    missing projection.  No V columns or V gate are created.
    """
    from common.types import to_numeric
    from common.field_policy import r_three_state_token

    if r_projection not in (None, "three_state"):
        raise ValueError(f"unsupported R projection: {r_projection!r}")
    patients = [str(pid) for pid in snapshot.get("patients", [])]
    train = [str(pid) for pid in train_ids]
    unknown = sorted(set(train) - set(patients))
    if unknown:
        raise ValueError(f"one-hot training patients absent from snapshot: {unknown[:20]}")
    selected = set(str(field) for field in fields) if fields is not None else None
    blocks: list[dict[str, Any]] = []
    columns: list[dict[str, Any]] = []
    for field, node in snapshot.get("nodes", {}).items():
        if selected is not None and field not in selected:
            continue
        r_values = [str(node["R"][pid]) for pid in train]
        if r_only and r_projection == "three_state":
            r_values = [r_three_state_token(value) for value in r_values]
        r_categories = sorted(set(r_values))
        if "__OTHER__" not in r_categories:
            r_categories.append("__OTHER__")
        r_map = {category: index for index, category in enumerate(r_categories)}
        block: dict[str, Any] = {
            "field": field,
            "r_categories": r_categories,
            "r_map": r_map,
            "v_type": "none",
        }
        if r_only:
            block["r_projection"] = r_projection or "raw"
            pairs = []
        else:
            pairs = [(pid, _field_value_for_onehot(node["V"][pid])) for pid in train if pid in node["V"]]
        numeric_values: list[float] = []
        all_numeric = bool(pairs)
        for _, value in pairs:
            number = to_numeric(value)
            if number is None:
                all_numeric = False
                break
            numeric_values.append(float(number))
        if all_numeric and numeric_values:
            block["v_type"] = "continuous"
            block["v_stats"] = {
                "min": min(numeric_values),
                "max": max(numeric_values),
                "median": float(np.median(numeric_values)),
            }
            block["v_column"] = len(columns)
            columns.append({"field": field, "channel": "V", "name": f"{field}:V"})
        elif pairs:
            counts: dict[str, int] = {}
            for _, value in pairs:
                category = str(value)
                counts[category] = counts.get(category, 0) + 1
            kept = sorted(category for category, count in counts.items() if count >= rare_threshold)
            categories = [*kept, "__OTHER__"]
            block["v_type"] = "nominal"
            block["v_categories"] = categories
            block["v_map"] = {category: index for index, category in enumerate(categories)}
            block["v_offset"] = len(columns)
            for category in categories:
                columns.append({"field": field, "channel": "V", "name": f"{field}:V={category}"})
        block["r_offset"] = len(columns)
        for category in r_categories:
            columns.append({"field": field, "channel": "R", "name": f"{field}:R={category}"})
        block["n_columns"] = (len(columns) - block["r_offset"]) + (
            (len(block.get("v_categories", [])) if block["v_type"] == "nominal" else 1)
            if block["v_type"] != "none" else 0
        )
        blocks.append(block)
    return {
        "encoding": "field_identity_onehot",
        "r_only": bool(r_only),
        "r_projection": r_projection or "",
        "fields": blocks,
        "columns": columns,
        "n_columns": len(columns),
        "rare_threshold": int(rare_threshold),
        "train_patients": train,
        "vocab_scope": "train_only",
    }


def transform_onehot(encoder: Mapping[str, Any], snapshot: Mapping[str, Any],
                     patient_ids: Sequence[str]) -> np.ndarray:
    """Apply a fitted one-hot encoder without changing its vocabulary/scaling."""
    from common.types import to_numeric

    ids = [str(pid) for pid in patient_ids]
    matrix = np.zeros((len(ids), int(encoder["n_columns"])), dtype=np.float32)
    from common.field_policy import r_three_state_token

    for block in encoder["fields"]:
        field = block["field"]
        node = snapshot["nodes"][field]
        r_map = block["r_map"]
        r_offset = int(block["r_offset"])
        other_r = r_map["__OTHER__"]
        projection = str(block.get("r_projection") or "")
        for row, pid in enumerate(ids):
            r_category = str(node["R"][pid])
            if projection == "three_state":
                r_category = r_three_state_token(r_category)
            matrix[row, r_offset + r_map.get(r_category, other_r)] = 1.0
            if encoder.get("r_only") or pid not in node["V"]:
                continue
            value = _field_value_for_onehot(node["V"][pid])
            if block["v_type"] == "continuous":
                number = to_numeric(value)
                stats = block["v_stats"]
                if number is None:
                    raise ValueError(
                        f"observed V is not numeric: field={field} patient={pid} raw={value!r}"
                    )
                if stats["max"] > stats["min"]:
                    matrix[row, int(block["v_column"])] = (float(number) - stats["min"]) / (stats["max"] - stats["min"])
                else:
                    matrix[row, int(block["v_column"])] = 0.0
            elif block["v_type"] == "nominal":
                category = str(value)
                index = block["v_map"].get(category, block["v_map"]["__OTHER__"])
                matrix[row, int(block["v_offset"]) + index] = 1.0
    return matrix


def assert_field_identity(snapshot: Mapping[str, Any], encoder: Mapping[str, Any],
                          *, fields: Sequence[str] | None = None) -> None:
    selected = set(str(field) for field in fields) if fields is not None else None
    expected = [
        str(field) for field in snapshot.get("nodes", {})
        if selected is None or str(field) in selected
    ]
    actual = [block["field"] for block in encoder.get("fields", [])]
    if actual != expected:
        raise ValueError(f"one-hot field identity/order disagrees with snapshot: {actual} vs {expected}")
    for block in encoder["fields"]:
        if block["field"] not in snapshot.get("nodes", {}):
            raise ValueError(f"one-hot field absent from snapshot: {block['field']}")


__all__ = [
    "ThreeArmConfig", "assert_field_identity", "conditional_model_diagnostics",
    "discrete_survival_nll", "encode_snapshot_features", "encoding_manifest",
    "evaluate_diagnostic_reliability", "fit_onehot_encoder", "fit_three_arm",
    "transform_onehot", "validate_field_use",
]
