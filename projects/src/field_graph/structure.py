"""CPU structure stage for the field-information graph.

This module consumes a validated JSON-compatible snapshot and computes
categorical cross-entropy inclusion scores.  It never changes patient support.
"""

from __future__ import annotations

import itertools
import json
import math
import random
from collections import Counter, defaultdict
from typing import Any, Iterable, Sequence

from .data import preflight, require_preflight


DEFAULT_STRUCTURE_CONFIG: dict[str, Any] = {
    "max_set_size": 3,
    "eta": 0.01,
    "near_one_threshold": 0.95,
    "support_min": 2,
    "permutation_repeats": 20,
    "seed": 0,
    "cv_smoothing": 0.1,
    "continuous_bins": 5,
    "source_node_kinds": ["R", "V"],
    "include_management_sources": True,
    "bootstrap_repeats": 0,
    "bootstrap_permutation_repeats": 20,
    "bootstrap_edge_scope": "decisions",
}


def node_id(field_id: str, kind: str) -> str:
    kind = str(kind).upper()
    if kind not in {"R", "V"}:
        raise ValueError(f"node kind must be R or V, got {kind!r}")
    return f"{field_id}:{kind}"


def _token(value: Any) -> str:
    try:
        return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    except TypeError:
        return repr(value)


def _numeric(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _boundaries(values: Iterable[Any], bins: int) -> list[float]:
    # Quantiles are patient-weighted.  Collapsing to unique values would let a
    # rare high value move every boundary and would leak a different support
    # notion into V discretisation.
    numbers = sorted(_numeric(value) for value in values if _numeric(value) is not None)
    if len(numbers) <= 1 or bins < 2:
        return []
    cuts: list[float] = []
    requested = min(int(bins), len(numbers))
    for index in range(1, requested):
        position = (len(numbers) - 1) * index / requested
        lower, upper = int(position), math.ceil(position)
        cut = numbers[lower] if lower == upper else numbers[lower] + (numbers[upper] - numbers[lower]) * (position - lower)
        if not cuts or cut > cuts[-1]:
            cuts.append(cut)
    return cuts


def _encode(value: Any, boundaries: list[float]) -> str:
    number = _numeric(value)
    if boundaries and number is not None:
        return f"bin:{sum(number > cut for cut in boundaries)}"
    return _token(value)


def _entropy(values: list[str]) -> float:
    if not values:
        return float("nan")
    count = Counter(values)
    total = len(values)
    return -sum((n / total) * math.log(n / total) for n in count.values() if n)


def _conditional_entropy(source_values: list[tuple[str, ...]], target_values: list[str]) -> float:
    if not source_values or len(source_values) != len(target_values):
        return float("nan")
    groups: dict[tuple[str, ...], list[str]] = defaultdict(list)
    for source, target in zip(source_values, target_values):
        groups[source].append(target)
    total = len(target_values)
    return sum(len(group) / total * _entropy(group) for group in groups.values())


def _inclusion(source_values: list[tuple[str, ...]], target_values: list[str]) -> float | None:
    h_target = _entropy(target_values)
    if not math.isfinite(h_target) or h_target <= 0:
        return None
    h_cond = _conditional_entropy(source_values, target_values)
    return 1.0 - h_cond / h_target if math.isfinite(h_cond) else None


def _edge_metrics(source_values: list[tuple[str, ...]], target_values: list[str], *, repeats: int, seed: int) -> dict[str, Any]:
    h_target = _entropy(target_values)
    if not math.isfinite(h_target) or h_target <= 0:
        return {"status": "not_applicable", "H_target": 0.0 if math.isfinite(h_target) else None, "F": None, "permutation_F": None, "s": None}
    f_value = _inclusion(source_values, target_values)
    if f_value is None:
        return {"status": "not_estimable", "H_target": h_target, "F": None, "permutation_F": None, "s": None}
    rng = random.Random(seed)
    permuted = list(target_values)
    scores: list[float] = []
    for _ in range(max(0, int(repeats))):
        rng.shuffle(permuted)
        score = _inclusion(source_values, permuted)
        if score is not None:
            scores.append(score)
    baseline = sum(scores) / len(scores) if scores else None
    return {"status": "ok" if baseline is not None else "not_estimable", "H_target": h_target, "F": f_value, "permutation_F": baseline, "s": f_value - baseline if baseline is not None else None}


def _node_values(data: dict[str, Any], field_id: str, kind: str) -> dict[str, Any]:
    return {str(pid): value for pid, value in data["nodes"][field_id][kind].items()}


def _available_ids(data: dict[str, Any], field_id: str, kind: str) -> set[str]:
    # Source V uses an explicit missing token under the R gate so adding a
    # source cannot silently change a target's patient support.  Target V is
    # still restricted to its observed map at the call site.
    return {str(pid) for pid in data["patients"]}


def _node_value(data: dict[str, Any], field_id: str, kind: str, patient_id: str) -> Any:
    values = _node_values(data, field_id, kind)
    if patient_id in values:
        return values[patient_id]
    return "__MISSING_V__" if kind == "V" else "__MISSING_R__"


def _cv_loss(source_values: dict[str, tuple[str, ...]], target_values: dict[str, str], folds: list[dict[str, list[str]]], *, smoothing: float, baseline: bool) -> float | None:
    losses: list[float] = []
    for fold in folds:
        train_ids = [str(pid) for pid in fold["train"] if str(pid) in target_values]
        test_ids = [str(pid) for pid in fold["test"] if str(pid) in target_values]
        if not train_ids or not test_ids:
            continue
        classes = sorted({target_values[pid] for pid in train_ids})
        if not classes:
            continue
        groups: dict[tuple[str, ...], Counter[str]] = defaultdict(Counter)
        for pid in train_ids:
            groups[() if baseline else source_values[pid]][target_values[pid]] += 1
        fold_losses = []
        for pid in test_ids:
            counts = groups.get(() if baseline else source_values[pid], Counter())
            denominator = sum(counts.values()) + smoothing * len(classes)
            numerator = counts.get(target_values[pid], 0) + smoothing
            probability = numerator / denominator if denominator else 0.0
            fold_losses.append(-math.log(max(probability, 1e-12)))
        if fold_losses:
            losses.append(sum(fold_losses) / len(fold_losses))
    return sum(losses) / len(losses) if losses else None


def _source_combinations(field_ids: list[str], max_size: int) -> Iterable[tuple[str, ...]]:
    for size in range(1, max_size + 1):
        yield from itertools.combinations(sorted(field_ids), size)


def _training_only_losses(data, target_field, target_kind, source_fields, source_kinds, bins, smoothing):
    """Fit bins and categorical probability tables inside each training fold."""
    raw = _node_values(data, target_field, target_kind)
    losses, null_losses = [], []
    for fold in data["folds"]:
        train = [pid for pid in fold["train"] if pid in raw]
        test = [pid for pid in fold["test"] if pid in raw]
        if not train or not test:
            return None, None
        target_cuts = _boundaries([raw[pid] for pid in train], bins) if target_kind == "V" else []
        source_cuts = [_boundaries([_node_value(data, f, k, pid) for pid in train], bins)
                       if k == "V" else [] for f, k in zip(source_fields, source_kinds)]
        def target(pid):
            return _encode(raw[pid], target_cuts)
        def source(pid):
            return tuple(_encode(_node_value(data, f, k, pid), cuts)
                         for f, k, cuts in zip(source_fields, source_kinds, source_cuts))
        totals = Counter(target(pid) for pid in train)
        groups = defaultdict(Counter)
        for pid in train:
            groups[source(pid)][target(pid)] += 1
        # Unseen target categories cannot be silently treated as known labels.
        if any(target(pid) not in totals for pid in test):
            return None, None
        classes = len(totals)
        source_loss = null_loss = 0.0
        for pid in test:
            value = target(pid)
            counts = groups[source(pid)]
            source_loss -= math.log((counts[value] + smoothing) / (sum(counts.values()) + smoothing * classes))
            null_loss -= math.log((totals[value] + smoothing) / (len(train) + smoothing * classes))
        losses.append(source_loss / len(test))
        null_losses.append(null_loss / len(test))
    return sum(losses) / len(losses), sum(null_losses) / len(null_losses)


def _source_node_variants(source_fields: tuple[str, ...], kinds: tuple[str, ...]) -> Iterable[tuple[str, ...]]:
    yield from itertools.product(kinds, repeat=len(source_fields))


def _select_decision_sets(edges: list[dict[str, Any]], config: dict[str, Any]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, tuple[str, ...]], list[dict[str, Any]]] = defaultdict(list)
    for edge in edges:
        if edge.get("source_scope") == "dp" and edge.get("status") == "ok" and edge.get("s") is not None:
            grouped[(edge["target"], tuple(edge.get("support_ids", [])))].append(edge)
    output = []
    eta = float(config["eta"])
    for (target, support_key), candidates in sorted(grouped.items()):
        best_s = max(float(item["s"]) for item in candidates)
        near = [item for item in candidates if float(item["s"]) >= best_s - eta]
        min_size = min(len(item["source_fields"]) for item in near)
        near = [item for item in near if len(item["source_fields"]) == min_size]
        near.sort(key=lambda item: (tuple(item["source_fields"]), tuple(item["source_nodes"])))
        output.append({
            "target": target,
            "support_ids": list(support_key),
            "best_s": best_s,
            "eta": eta,
            "sets": [{"source_fields": item["source_fields"], "source_nodes": item["source_nodes"], "s": item["s"], "support_ids": item["support_ids"]} for item in near],
        })
    return output


def _relation_label(forward: dict[str, Any] | None, reverse: dict[str, Any] | None, threshold: float) -> str:
    f = forward.get("s") if forward and forward.get("status") == "ok" else None
    r = reverse.get("s") if reverse and reverse.get("status") == "ok" else None
    if f is None or r is None:
        return "not_estimable"
    if f >= threshold and r >= threshold:
        return "equivalent"
    if f >= threshold and r < threshold:
        return "compressed"
    return "directional_or_unresolved"


def _edge_encoded(data: dict[str, Any], edge: dict[str, Any], patient_ids: Sequence[str]) -> tuple[list[tuple[str, ...]], list[str]]:
    target_field = edge["target_field"]
    target_kind = edge["target_node"]
    target_raw = _node_values(data, target_field, target_kind)
    target_boundaries = edge.get("binning", {}).get("target_boundaries", []) if target_kind == "V" else []
    source_fields = list(edge["source_fields"])
    source_nodes = list(edge["source_nodes"])
    source_boundaries = edge.get("binning", {}).get("source_boundaries", [])
    source_values = []
    target_values = []
    for pid in patient_ids:
        source_values.append(tuple(
            _encode(_node_value(data, field, node.rsplit(":", 1)[1], pid), source_boundaries[index])
            for index, (field, node) in enumerate(zip(source_fields, source_nodes))
        ))
        target_values.append(_encode(target_raw[pid], target_boundaries))
    return source_values, target_values


def bootstrap_structure_edges(data: dict[str, Any], structure: dict[str, Any], *,
                              n_bootstrap: int = 200, permutation_repeats: int = 20,
                              seed: int = 0, scope: str = "decisions") -> dict[str, Any]:
    """Patient-bootstrap intervals for descriptive/decision structure edges."""
    if n_bootstrap < 1:
        raise ValueError("n_bootstrap must be positive")
    all_edges = [edge for edge in structure.get("edges", [])
                 if str(edge.get("fold")) == "all" and edge.get("status") == "ok"]
    selected: list[dict[str, Any]] = []
    if scope == "decisions":
        seen = set()
        for item in structure.get("decision_sets", structure.get("decisions", [])):
            for chosen in item.get("sets", []):
                target = item["target"]
                sources = tuple(chosen.get("source_nodes", []))
                match = next(
                    (edge for edge in all_edges
                     if edge["target"] == target and tuple(edge.get("source_nodes", [])) == sources
                     and tuple(edge.get("support_ids", [])) == tuple(chosen.get("support_ids", []))),
                    None,
                )
                if match is not None:
                    key = (match["target"], tuple(match.get("source_nodes", [])), tuple(match.get("support_ids", [])))
                    if key not in seen:
                        seen.add(key)
                        selected.append(match)
    elif scope == "all":
        selected = all_edges
    else:
        raise ValueError(f"unknown bootstrap edge scope: {scope}")

    intervals = []
    for edge_index, edge in enumerate(selected):
        support = [str(pid) for pid in edge.get("support_ids", [])]
        if len(support) < 2:
            intervals.append({"edge": {k: edge.get(k) for k in ("target", "source_fields", "source_nodes", "fold")},
                              "status": "insufficient_support", "support_n": len(support)})
            continue
        f_values: list[float] = []
        s_values: list[float] = []
        for bootstrap_index in range(n_bootstrap):
            rng = random.Random(seed + edge_index * 100003 + bootstrap_index)
            sample = [support[rng.randrange(len(support))] for _ in range(len(support))]
            source_values, target_values = _edge_encoded(data, edge, sample)
            metrics = _edge_metrics(source_values, target_values, repeats=permutation_repeats,
                                   seed=seed + edge_index * 100003 + bootstrap_index)
            if metrics.get("F") is not None:
                f_values.append(float(metrics["F"]))
            if metrics.get("s") is not None:
                s_values.append(float(metrics["s"]))
        def _quantiles(values: list[float]) -> dict[str, Any]:
            if not values:
                return {"n": 0, "lower": None, "upper": None}
            ordered = sorted(values)
            def q(p: float) -> float:
                if len(ordered) == 1:
                    return ordered[0]
                pos = p * (len(ordered) - 1)
                lo = int(math.floor(pos))
                hi = int(math.ceil(pos))
                if lo == hi:
                    return ordered[lo]
                return ordered[lo] + (ordered[hi] - ordered[lo]) * (pos - lo)
            return {"n": len(values), "lower": q(0.025), "upper": q(0.975)}
        intervals.append({
            "edge": {k: edge.get(k) for k in ("target", "source_fields", "source_nodes", "fold")},
            "support_n": len(support),
            "F": _quantiles(f_values),
            "s": _quantiles(s_values),
            "status": "ok" if f_values and s_values else "partial",
        })
    return {
        "method": "patient_bootstrap",
        "n_bootstrap": n_bootstrap,
        "permutation_repeats": permutation_repeats,
        "scope": scope,
        "n_edges": len(selected),
        "intervals": intervals,
    }


def build_structure(data: dict[str, Any], config: dict[str, Any] | None = None) -> dict[str, Any]:
    """Build one CPU field graph from a validated JSON-compatible snapshot."""

    merged = dict(DEFAULT_STRUCTURE_CONFIG)
    if config:
        merged.update(config)
    merged["max_set_size"] = int(merged["max_set_size"])
    if merged["max_set_size"] < 1 or merged["max_set_size"] > 3:
        raise ValueError("max_set_size must be between 1 and 3")
    kinds = tuple(str(item).upper() for item in merged["source_node_kinds"])
    if not kinds or any(kind not in {"R", "V"} for kind in kinds):
        raise ValueError("source_node_kinds must contain only R and/or V")
    require_preflight(data)
    field_info = data["fields"]
    if isinstance(field_info, list):
        field_info = {str(item.get("field_id", item.get("id", item.get("path")))): item for item in field_info}
    field_info = {str(key): value for key, value in field_info.items()}
    dp_fields = sorted(field_id for field_id, info in field_info.items() if str(info.get("category", "")).upper() in {"D", "P"})
    management_fields = sorted(field_id for field_id, info in field_info.items() if str(info.get("category", "")).upper() == "M")
    all_sources = dp_fields + (management_fields if merged["include_management_sources"] else [])
    edges: list[dict[str, Any]] = []
    target_nodes: list[dict[str, Any]] = []
    bins = int(merged["continuous_bins"])
    seed = int(merged["seed"])
    for target_field in sorted(field_info):
        for target_kind in ("R", "V"):
            target = node_id(target_field, target_kind)
            target_raw = _node_values(data, target_field, target_kind)
            target_nodes.append({"id": target, "field_id": target_field, "kind": target_kind, "n_observed": len(target_raw)})
            source_pool = [field_id for field_id in all_sources if field_id != target_field]
            for source_fields in _source_combinations(source_pool, merged["max_set_size"]):
                source_scope = "dp" if all(field_id in dp_fields for field_id in source_fields) else "dp_m"
                for source_kinds in _source_node_variants(source_fields, kinds):
                    support = set(target_raw)
                    for field_id, kind in zip(source_fields, source_kinds):
                        support &= _available_ids(data, field_id, kind)
                    support = sorted(support)
                    target_boundaries = _boundaries((target_raw[pid] for pid in support), bins) if target_kind == "V" else []
                    source_boundaries = [_boundaries((_node_value(data, field_id, kind, pid) for pid in support), bins) if kind == "V" else [] for field_id, kind in zip(source_fields, source_kinds)]
                    source_values = [tuple(_encode(_node_value(data, field_id, kind, pid), source_boundaries[index]) for index, (field_id, kind) in enumerate(zip(source_fields, source_kinds))) for pid in support]
                    target_values = [_encode(target_raw[pid], target_boundaries) for pid in support]
                    metrics = _edge_metrics(source_values, target_values, repeats=int(merged["permutation_repeats"]), seed=seed + len(edges))
                    if len(support) < int(merged["support_min"]):
                        metrics["status"] = "insufficient_support"
                        metrics["reason"] = f"support {len(support)} < support_min {merged['support_min']}"
                    edge = {
                        "fold": "all",
                        "target": target,
                        "target_field": target_field,
                        "target_node": target_kind,
                        "source_fields": list(source_fields),
                        "source_nodes": [node_id(field_id, kind) for field_id, kind in zip(source_fields, source_kinds)],
                        "source_scope": source_scope,
                        "support_ids": support,
                        "support_n": len(support),
                        "binning": {"target_boundaries": target_boundaries, "source_boundaries": source_boundaries, "target_effective_bins": len(set(target_values)), "source_effective_bins": [len(set(values)) for values in zip(*source_values)] if source_values else []},
                        **metrics,
                    }
                    edge["sources"] = list(edge["source_nodes"])
                    edge["raw_fraction"] = edge.get("F")
                    edge["permutation_baseline"] = edge.get("permutation_F")
                    if edge["status"] == "ok":
                        source_map = {pid: source for pid, source in zip(support, source_values)}
                        target_map = {pid: value for pid, value in zip(support, target_values)}
                        l_source, l_empty = _training_only_losses(data, target_field, target_kind, source_fields, source_kinds, bins, float(merged["cv_smoothing"]))
                        edge["L_source"], edge["L_empty"] = l_source, l_empty
                        edge["v"] = 1.0 - l_source / l_empty if l_source is not None and l_empty not in (None, 0) else None
                        edge["v_status"] = "ok" if edge["v"] is not None else "not_applicable"
                    else:
                        edge.update({"L_source": None, "L_empty": None, "v": None, "v_status": "not_estimable"})
                    edges.append(edge)
    # Management is an explicit context block.  It is not silently truncated
    # to the <=3 D/P search budget and is never represented by patient IDs.
    base_edges = edges
    base_decisions = _select_decision_sets(base_edges, merged)

    def append_context_edge(source_fields: tuple[str, ...], target_field: str, target_kind: str, source_kinds: tuple[str, ...], scope: str) -> None:
        target_raw = _node_values(data, target_field, target_kind)
        support = set(target_raw)
        for field_id, kind in zip(source_fields, source_kinds):
            support &= _available_ids(data, field_id, kind)
        support = sorted(support)
        target_boundaries = _boundaries((target_raw[pid] for pid in support), bins) if target_kind == "V" else []
        source_boundaries = [_boundaries((_node_value(data, field_id, kind, pid) for pid in support), bins) if kind == "V" else [] for field_id, kind in zip(source_fields, source_kinds)]
        source_values = [tuple(_encode(_node_value(data, field_id, kind, pid), source_boundaries[j]) for j, (field_id, kind) in enumerate(zip(source_fields, source_kinds))) for pid in support]
        target_values = [_encode(target_raw[pid], target_boundaries) for pid in support]
        metrics = _edge_metrics(source_values, target_values, repeats=int(merged["permutation_repeats"]), seed=seed + len(edges))
        edge = {"fold": "all", "target": node_id(target_field, target_kind), "target_field": target_field, "target_node": target_kind, "source_fields": list(source_fields), "source_nodes": [node_id(field_id, kind) for field_id, kind in zip(source_fields, source_kinds)], "sources": [node_id(field_id, kind) for field_id, kind in zip(source_fields, source_kinds)], "source_scope": scope, "support_ids": support, "support_n": len(support), "binning": {"target_boundaries": target_boundaries, "source_boundaries": source_boundaries}, **metrics}
        edge["raw_fraction"], edge["permutation_baseline"] = edge.get("F"), edge.get("permutation_F")
        edge.update({"L_source": None, "L_empty": None, "v": None, "v_status": "not_estimable"})
        edges.append(edge)

    if management_fields:
        management = tuple(field_id for field_id in management_fields)
        for target_field in sorted(field_info):
            for target_kind in ("R", "V"):
                fields_for_target = tuple(field_id for field_id in management if field_id != target_field)
                if fields_for_target:
                    append_context_edge(fields_for_target, target_field, target_kind, tuple("R" for _ in fields_for_target), "management_all")
        for item in base_decisions:
            if not item.get("sets"):
                continue
            target_field, target_kind = item["target"].rsplit(":", 1)
            source_fields = tuple(dict.fromkeys(tuple(item["sets"][0]["source_fields"]) + management))
            source_fields = tuple(field_id for field_id in source_fields if field_id != target_field)
            source_kinds_by_field = {source.rsplit(":", 1)[0]: source.rsplit(":", 1)[1] for source in item["sets"][0]["source_nodes"]}
            if source_fields:
                append_context_edge(source_fields, target_field, target_kind, tuple(source_kinds_by_field.get(field_id, "R") for field_id in source_fields), "sstar_plus_management")

    # Keep an all-patient descriptive edge for pairwise smoke/review, and add
    # one independently scored edge per outer-training fold.  Fold edges fit
    # continuous boundaries and inclusion scores on that fold's training
    # support; no test patient is used to choose S*.
    all_edges = edges
    fold_edges: list[dict[str, Any]] = []
    for fold_index, fold in enumerate(data["folds"]):
        train_ids = set(str(pid) for pid in fold["train"])
        for edge in all_edges:
            support = sorted(train_ids.intersection(edge["support_ids"]))
            target_field, target_kind = edge["target_field"], edge["target_node"]
            source_fields = tuple(edge["source_fields"])
            source_kinds = tuple(node.rsplit(":", 1)[1] for node in edge["source_nodes"])
            target_raw = _node_values(data, target_field, target_kind)
            target_boundaries = _boundaries((target_raw[pid] for pid in support), bins) if target_kind == "V" else []
            source_boundaries = [_boundaries((_node_value(data, field_id, kind, pid) for pid in support), bins) if kind == "V" else [] for field_id, kind in zip(source_fields, source_kinds)]
            source_values = [tuple(_encode(_node_value(data, field_id, kind, pid), source_boundaries[j]) for j, (field_id, kind) in enumerate(zip(source_fields, source_kinds))) for pid in support]
            target_values = [_encode(target_raw[pid], target_boundaries) for pid in support]
            metrics = _edge_metrics(source_values, target_values, repeats=int(merged["permutation_repeats"]), seed=seed + fold_index + len(fold_edges))
            clone = dict(edge)
            clone.update(fold=str(fold.get("fold", fold_index)), support_ids=support, support_n=len(support), binning={"target_boundaries": target_boundaries, "source_boundaries": source_boundaries, "target_effective_bins": len(set(target_values)), "source_effective_bins": [len(set(values)) for values in zip(*source_values)] if source_values else []}, **metrics)
            clone["raw_fraction"] = clone.get("F")
            clone["permutation_baseline"] = clone.get("permutation_F")
            clone.update(L_source=None, L_empty=None, v=None, v_status="not_computed_for_training_only_edge")
            fold_edges.append(clone)
    edges = all_edges + fold_edges
    decisions = _select_decision_sets(all_edges, merged)
    fold_decisions = {
        str(fold.get("fold", index)): _select_decision_sets([edge for edge in fold_edges if str(edge.get("fold")) == str(fold.get("fold", index))], merged)
        for index, fold in enumerate(data["folds"])
    }
    relations: list[dict[str, Any]] = []
    field_ids = dp_fields
    threshold = float(merged["near_one_threshold"])
    for left, right in itertools.combinations(field_ids, 2):
        for left_kind, right_kind in itertools.product(("R", "V"), repeat=2):
            forward = next((e for e in edges if e["target"] == node_id(right, right_kind) and e["source_fields"] == [left] and e["source_nodes"] == [node_id(left, left_kind)]), None)
            reverse = next((e for e in edges if e["target"] == node_id(left, left_kind) and e["source_fields"] == [right] and e["source_nodes"] == [node_id(right, right_kind)]), None)
            relations.append({"left": node_id(left, left_kind), "right": node_id(right, right_kind), "forward_s": forward.get("s") if forward else None, "reverse_s": reverse.get("s") if reverse else None, "label": _relation_label(forward, reverse, threshold)})
    deciding_sets: dict[str, dict[str, list[str]]] = defaultdict(dict)
    deciding_support: dict[tuple[str, str], tuple[str, ...]] = {}
    for item in decisions:
        key = (item["target"], "all")
        support = tuple(item.get("support_ids", []))
        if key in deciding_support and deciding_support[key] != support:
            deciding_sets[item["target"]]["all"] = []
        else:
            deciding_support[key] = support
            deciding_sets[item["target"]]["all"] = item["sets"][0]["source_nodes"] if item["sets"] else []
    for fold_key, fold_items in fold_decisions.items():
        for item in fold_items:
            key = (item["target"], fold_key)
            support = tuple(item.get("support_ids", []))
            if key in deciding_support and deciding_support[key] != support:
                deciding_sets[item["target"]][fold_key] = []
            else:
                deciding_support[key] = support
                deciding_sets[item["target"]][fold_key] = item["sets"][0]["source_nodes"] if item["sets"] else []
    result = {
        "schema": "field_graph.structure.v1",
        "dataset": data.get("dataset"),
        "config": merged,
        "preflight": preflight(data),
        "nodes": target_nodes,
        "edges": edges,
        "decision_sets": decisions,
        "deciding_sets": deciding_sets,
        "relations": relations,
        "uncertainty": {"confidence_intervals": False, "status": "not_estimated",
                        "reason": "structure stage reports point estimates; patient bootstrap intervals are not computed here"},
    }
    repeats = int(merged.get("bootstrap_repeats", 0))
    if repeats > 0:
        result["uncertainty"] = bootstrap_structure_edges(
            data,
            result,
            n_bootstrap=repeats,
            permutation_repeats=int(merged.get("bootstrap_permutation_repeats", 20)),
            seed=seed,
            scope=str(merged.get("bootstrap_edge_scope", "decisions")),
        )
    return result


__all__ = ["DEFAULT_STRUCTURE_CONFIG", "bootstrap_structure_edges", "build_structure", "node_id"]
