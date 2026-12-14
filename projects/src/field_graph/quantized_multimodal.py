"""Route two of experiment five 5.1: PCA + k-means quantized P/G modality nodes
joined to the experiment-two pairwise structure graph.

Clinical fields keep pairwise's formal validation (``pairwise._validate``) and
its exact F/s estimators (``pairwise._scores``: F = I(A;B)/H(B), s = F minus
the exact fixed-margin permutation expectation via sklearn's
``expected_mutual_information``).  Modality nodes are special nodes: category
``MODALITY_P`` / ``MODALITY_G``, never inserted into the GDC D/P/M table, with
a single channel ``Q`` whose value is the k-means cluster label on the frozen
common cohort.

Frozen quantization protocol (2026-12-07 handoff):
- one PCA per (dataset, modality), centered, full SVD, smallest number of
  components with cumulative explained variance >= 0.95; no coordinate
  standardization, no whitening, no extra L2 normalization;
- k-means on that PCA representation: main k=5, sensitivity k=3/10,
  init=k-means++, n_init=50, max_iter=300, tol=1e-4, random_state=0,
  algorithm=lloyd; every k uses the same PCA coordinates;
- one fit per (dataset, modality), frozen across all edges of a k.

Per k, the graph is the merge of the once-computed clinical x clinical
pairwise edges of the current common cohort (frozen pairwise estimator) with
the modality edges; equivalence classes and derivation chains are read on
that merged graph, never on the modality edges alone.
"""

from __future__ import annotations

import hashlib
import itertools
from collections import Counter, defaultdict
from typing import Any, Mapping, Sequence

import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

from .data import is_observed_state
from .pairwise import DEFAULTS, TSS, _scores, _validate
from .structure import _boundaries, _encode, _token

PCA_VARIANCE_FLOOR = 0.95
MAIN_K = 5
SENSITIVITY_KS = (3, 10)
KMEANS_PARAMS = dict(init="k-means++", n_init=50, max_iter=300, tol=1e-4,
                     random_state=0, algorithm="lloyd")


def fit_pca(matrix: np.ndarray) -> dict[str, Any]:
    """Centered full-SVD PCA; smallest component count reaching the variance floor."""
    x = np.asarray(matrix, dtype=float)
    n, d = x.shape
    if n < 2 or d < 1:
        raise ValueError(f"PCA needs at least 2 patients and 1 dimension, got {n}x{d}")
    pca = PCA(svd_solver="full")
    pca.fit(x)
    cum = np.cumsum(pca.explained_variance_ratio_)
    n_comp = int(np.searchsorted(cum, PCA_VARIANCE_FLOOR) + 1)
    n_comp = int(min(max(n_comp, 1), len(cum)))
    return {
        "n_samples": n,
        "dim": d,
        "variance_floor": PCA_VARIANCE_FLOOR,
        "n_components": n_comp,
        "cumulative_explained_variance_ratio": float(cum[n_comp - 1]),
        "explained_variance_ratio": [float(v) for v in pca.explained_variance_ratio_],
        "singular_values": [float(v) for v in pca.singular_values_],
        "centered": True,
        "whiten": False,
        "standardized": False,
        "svd_solver": "full",
    }


def fit_kmeans(scores: np.ndarray, patients: Sequence[str], k: int) -> dict[str, Any]:
    """k-means on the frozen PCA representation; labels keyed by patient id."""
    model = KMeans(n_clusters=int(k), **KMEANS_PARAMS)
    model.fit(np.asarray(scores, dtype=float))
    labels = [int(v) for v in model.labels_]
    sizes = Counter(labels)
    return {
        "k": int(k),
        "n_iter": int(model.n_iter_),
        "converged": bool(model.n_iter_ < int(model.max_iter)),
        "n_clusters_actual": len(sizes),
        "cluster_sizes": sorted(sizes.values(), reverse=True),
        "cluster_sizes_by_label": {str(label): int(count) for label, count in sorted(sizes.items())},
        "inertia": float(model.inertia_),
        "labels": {str(patients[i]): int(label) for i, label in enumerate(labels)},
        "params": dict(KMEANS_PARAMS),
    }


def quantize_modality(patients: Sequence[str], matrix: np.ndarray,
                      ks: Sequence[int] = (MAIN_K, *SENSITIVITY_KS)) -> dict[str, Any]:
    """One frozen PCA + one k-means per k on the same PCA coordinates."""
    pca_info = fit_pca(matrix)
    projector = PCA(n_components=pca_info["n_components"], svd_solver="full")
    scores = projector.fit_transform(np.asarray(matrix, dtype=float))
    kmeans = {str(k): fit_kmeans(scores, patients, k) for k in ks}
    return {"pca": pca_info, "pca_scores_n_components": pca_info["n_components"],
            "kmeans": kmeans}


def _support_index(patients: Sequence[str]) -> dict[str, Any]:
    all_idx = np.arange(len(patients))
    supports: dict[str, list[str]] = {}

    def support_id(indices: np.ndarray) -> str:
        ids = [str(patients[i]) for i in indices]
        key = hashlib.sha256("\n".join(ids).encode()).hexdigest()
        supports.setdefault(key, ids)
        return key

    return {"supports": supports, "support_id": support_id,
            "all_idx": all_idx}


def build_quantized_structure(snapshot: Mapping[str, Any],
                              quantizers: Mapping[str, Any],
                              config: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Clinical R/V x P_k/G_k pairwise structure with the four reads, per k.

    The clinical part of ``snapshot`` must pass ``pairwise._validate`` (the
    frozen formal classification is not relaxed); modality nodes are appended
    outside that validation.
    """
    config = dict(config or {})
    unknown = set(config) - set(DEFAULTS)
    if unknown:
        raise ValueError(f"unknown pairwise configuration: {sorted(unknown)}")
    cfg = {**DEFAULTS, **config}
    if not 0 < float(cfg["near_one_threshold"]) <= 1 or int(cfg["continuous_bins"]) < 2:
        raise ValueError("invalid pairwise threshold or continuous bin count")
    if int(cfg["graph_min_support"]) < 2 or int(cfg["graph_min_state_count"]) < 1:
        raise ValueError("invalid graph support thresholds")
    patients, fields, raw = _validate(snapshot)
    from discovery.field_bank_spec import _is_numeric_type, load_official_field_meta

    official = load_official_field_meta()
    bookkeeping = _support_index(patients)
    support_id = bookkeeping["support_id"]
    all_idx = bookkeeping["all_idx"]

    # Clinical nodes: identical construction to pairwise.build_pairwise_structure.
    nodes, values, defined = [], {}, {}
    for field, info in fields.items():
        dtype = official.get(field, {}).get("type", "")
        numeric = field != TSS and _is_numeric_type(dtype)
        for kind in ("R", "V"):
            name = f"{field}:{kind}"
            source = raw[field][kind]
            mask = np.array([pid in source for pid in patients])
            indices = np.flatnonzero(mask)
            observed = [source[patients[i]] for i in indices]
            cuts = _boundaries(observed, int(cfg["continuous_bins"])) if kind == "V" and numeric else []
            if len({_token(v) for v in observed}) <= int(cfg["continuous_bins"]):
                cuts = []
            encoded = np.full(len(patients), -1, dtype=np.int32)
            tokens = [_encode(v, cuts) for v in observed]
            if tokens:
                _, codes = np.unique(tokens, return_inverse=True)
                encoded[indices] = codes
            values[name], defined[name] = encoded, mask
            counts = Counter(tokens)
            nodes.append(dict(node=name, field=field, channel=kind, category=info["category"],
                              support_n=len(indices), support_id=support_id(indices),
                              n_states=len(counts), min_state_count=min(counts.values()) if counts else 0,
                              representation="quantile_bins" if cuts else "original_discrete",
                              boundaries=cuts, schema_type=dtype,
                              support_flag=info.get("support_flag", "")))
    clinical_nodes = list(nodes)

    # Modality nodes: one per (modality, k) on the frozen common cohort.
    for modality in ("P", "G"):
        quantized = quantizers[modality]
        pca_info = quantized["pca"]
        for k_str, kmeans in quantized["kmeans"].items():
            node = f"{modality}_k{k_str}"
            labels = kmeans["labels"]
            missing = sorted(set(patients) - set(labels))
            if missing:
                raise ValueError(f"{node}: quantizer lacks patients: {missing[:10]}")
            encoded = np.full(len(patients), -1, dtype=np.int32)
            tokens = [labels[str(pid)] for pid in patients]
            _, codes = np.unique(tokens, return_inverse=True)
            encoded[all_idx] = codes
            values[node] = encoded
            defined[node] = np.ones(len(patients), dtype=bool)
            counts = Counter(tokens)
            nodes.append(dict(node=node, field=modality, channel="Q",
                              category=f"MODALITY_{modality}",
                              support_n=len(patients), support_id=support_id(all_idx),
                              n_states=len(counts),
                              min_state_count=min(counts.values()) if counts else 0,
                              representation="pca_kmeans_cluster", boundaries=[],
                              schema_type="", support_flag="",
                              k=int(k_str),
                              pca_n_components=pca_info["n_components"],
                              pca_cumulative_explained_variance_ratio=pca_info["cumulative_explained_variance_ratio"],
                              kmeans_n_iter=kmeans["n_iter"],
                              kmeans_converged=kmeans["converged"],
                              kmeans_cluster_sizes=kmeans["cluster_sizes"],
                              kmeans_inertia=kmeans["inertia"]))
    by_node = {node["node"]: node for node in nodes}
    cache: dict[tuple, float] = {}
    ks = sorted({int(node["k"]) for node in nodes if "k" in node})

    # Clinical-only reads (k-independent): co-missing pairs/blocks on R states.
    missing, blocks = [], defaultdict(list)
    for field in fields:
        mask = np.array([not is_observed_state(raw[field]["R"][pid]) for pid in patients],
                        dtype=np.int32)
        if len(set(mask)) > 1:
            blocks[mask.tobytes()].append(field)
    for left, right in itertools.combinations(fields, 2):
        a = np.array([not is_observed_state(raw[left]["R"][p]) for p in patients], dtype=np.int32)
        b = np.array([not is_observed_state(raw[right]["R"][p]) for p in patients], dtype=np.int32)
        score = _scores(a, b, cache)
        union = int(np.count_nonzero(a | b))
        missing.append(dict(left=left, right=right, support_id=support_id(all_idx),
                            both_missing=int(np.count_nonzero(a & b)),
                            jaccard=int(np.count_nonzero(a & b)) / union if union else None,
                            s_left_to_right=score[0]["s"], s_right_to_left=score[1]["s"],
                            identical=bool(np.array_equal(a, b)),
                            variable_left=len(set(a)) > 1, variable_right=len(set(b)) > 1))
    missing_blocks = [dict(block_id=f"B{i:03d}", fields=sorted(group))
                      for i, group in enumerate(sorted(g for g in blocks.values() if len(g) > 1), 1)]

    # Clinical x clinical pairs are built once with the frozen pairwise
    # estimator on the current common cohort (binning, patients and supports
    # all refer to this cohort; they are not copied from the old full-cohort
    # experiment-two run).
    from .pairwise import build_pairwise_structure
    clinical = build_pairwise_structure(snapshot, config)
    bookkeeping["supports"].update(clinical["supports"])
    clinical_edges = [{**edge, "scope": "clinical", "k": "",
                       "source_category": by_node[edge["source"]]["category"],
                       "target_category": by_node[edge["target"]]["category"]}
                      for edge in clinical["edges"]]

    structures: dict[str, dict[str, Any]] = {}
    for k in ks:
        modality_set = {f"P_k{k}", f"G_k{k}"}
        node_names = list(by_node)  # clinical nodes plus all modality nodes
        current_names = [name for name in node_names
                         if "k" not in by_node[name] or by_node[name]["k"] == k]
        edges = list(clinical_edges)
        for left, right in itertools.combinations(current_names, 2):
            if left not in modality_set and right not in modality_set:
                continue
            if by_node[left]["field"] == by_node[right]["field"]:
                continue
            mask = defined[left] & defined[right]
            idx = np.flatnonzero(mask)
            sid = support_id(idx)
            metrics = _scores(values[left][idx], values[right][idx], cache)
            for source, target, metric in ((left, right, metrics[0]), (right, left, metrics[1])):
                sufficient = (len(idx) >= int(cfg["graph_min_support"])
                              and (metric["min_state_count"] or 0) >= int(cfg["graph_min_state_count"]))
                edges.append(dict(source=source, target=target, k=k, scope="modality",
                                  support_n=len(idx), support_id=sid,
                                  coverage=len(idx) / len(patients),
                                  support_sufficient=sufficient,
                                  same_defined_support=by_node[source]["support_id"] == by_node[target]["support_id"],
                                  source_category=by_node[source]["category"],
                                  target_category=by_node[target]["category"],
                                  **metric))
        lookup = {(edge["source"], edge["target"]): edge for edge in edges}
        parent = {name: name for name in current_names}

        def find(name: str) -> str:
            while parent[name] != name:
                parent[name] = parent[parent[name]]
                name = parent[name]
            return name

        def strong(edge: dict) -> bool:
            return (edge["status"] == "ok" and edge["support_sufficient"]
                    and edge["s"] >= float(cfg["near_one_threshold"]))

        for edge in edges:
            reverse = lookup[edge["target"], edge["source"]]
            if (strong(edge) and strong(reverse) and edge["same_defined_support"]
                    and abs(edge["F"] - 1) < 1e-12 and abs(reverse["F"] - 1) < 1e-12):
                a, b = sorted((find(edge["source"]), find(edge["target"])))
                parent[b] = a
        groups = defaultdict(list)
        for name in current_names:
            groups[find(name)].append(name)
        classes = [dict(class_id=f"E{i:03d}", nodes=sorted(group),
                        support_id=by_node[group[0]]["support_id"])
                   for i, group in enumerate(sorted(groups.values()), 1)]
        membership = {name: row["class_id"] for row in classes for name in row["nodes"]}
        derivations = []
        for edge in edges:
            reverse = lookup[edge["target"], edge["source"]]
            if (strong(edge) and edge["same_defined_support"] and abs(edge["F"] - 1) < 1e-12
                    and reverse["F"] is not None and reverse["F"] < 1 - 1e-12):
                derivations.append({**edge, "source_class": membership[edge["source"]],
                                    "target_class": membership[edge["target"]],
                                    "reverse_s": reverse["s"]})
        center = []
        for edge in edges:
            if edge["target"] == TSS + ":V" and edge["scope"] == "modality":
                reverse = lookup[edge["target"], edge["source"]]
                center.append({**edge, "s_tss_to_field": reverse["s"],
                               "F_tss_to_field": reverse["F"]})
        structures[str(k)] = dict(
            schema="field_graph.quantized_multimodal.structure.v1",
            status="complete",
            dataset=snapshot.get("dataset"),
            k=k,
            config=cfg,
            patients=patients,
            nodes=[node for node in nodes if "k" not in node or node["k"] == k],
            edges=edges,
            supports=bookkeeping["supports"],
            equivalence_classes=classes,
            derivation_edges=derivations,
            missing_pairs=missing,
            missing_blocks=missing_blocks,
            center_fingerprints=center,
            scope=dict(
                outcomes_used=False,
                models_trained=False,
                models_trained_note=("no predictive model is trained; the unsupervised "
                                     "PCA + k-means quantization fits are explicit, "
                                     "reported and frozen"),
                encoded_features_used=True,
                surrogates_used=False,
                higher_order_search=False,
                chance_correction="F minus exact fixed-margin permutation expectation",
                value_support="pairwise intersection of defined channels; explicit IDs; no imputed values",
                equivalence="sample partition equivalence on identical support and recorded representation",
                modality_nodes="P_k/G_k k-means clusters on PCA(>=95% variance) of frozen 5.1 patient-level P/G vectors; category MODALITY_* outside the GDC classification",
                quantizer_fit="one PCA + one k-means per (dataset, modality), frozen on the common cohort; every k shares the PCA coordinates",
                graph_scope=("per k the graph merges the once-computed clinical x clinical "
                             "edges of the current cohort (frozen pairwise estimator) with "
                             "the modality edges; equivalence classes and derivation chains "
                             "are read on the merged graph"),
                center_fingerprints="modality -> TSS:V edges only; clinical -> TSS:V rows live in the clinical structure",
            ))
    return dict(schema="field_graph.quantized_multimodal.v1",
                status="complete", dataset=snapshot.get("dataset"),
                config=cfg, patients=patients,
                clinical_nodes=clinical_nodes,
                clinical=clinical,
                per_k=structures)


def restrict_snapshot_to_cohort(snapshot: Mapping[str, Any], cohort: Sequence[str],
                                cohort_rule: dict[str, Any]) -> dict[str, Any]:
    """Restrict a snapshot to the frozen common cohort without touching its fields.

    Labels/folds are stripped (no outcomes read).  R and V maps keep only
    cohort patients; the provenance keeps the original plus an explicit
    restriction record.
    """
    view = {key: value for key, value in snapshot.items()
            if key not in {"labels", "folds"}}
    cohort_set = {str(pid) for pid in cohort}
    snapshot_patients = [str(pid) for pid in view.get("patients") or []]
    missing = sorted(cohort_set - set(snapshot_patients))
    if missing:
        raise ValueError(f"cohort patients absent from snapshot: {missing[:20]}")
    patients = [pid for pid in snapshot_patients if pid in cohort_set]
    nodes = {}
    for field, node in (view.get("nodes") or {}).items():
        nodes[field] = {
            "R": {pid: value for pid, value in node.get("R", {}).items() if pid in cohort_set},
            "V": {pid: value for pid, value in node.get("V", {}).items() if pid in cohort_set},
        }
    view["patients"] = patients
    view["nodes"] = nodes
    provenance = dict(view.get("provenance") or {})
    provenance["quantized_route_cohort"] = dict(cohort_rule)
    provenance["quantized_route_dropped_snapshot_patients"] = sorted(
        set(snapshot_patients) - cohort_set)
    view["provenance"] = provenance
    return view


__all__ = [
    "KMEANS_PARAMS",
    "MAIN_K",
    "PCA_VARIANCE_FLOOR",
    "SENSITIVITY_KS",
    "build_quantized_structure",
    "fit_kmeans",
    "fit_pca",
    "quantize_modality",
    "restrict_snapshot_to_cohort",
]
