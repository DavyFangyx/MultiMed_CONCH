"""Targeted verification for the quantized multimodal structure (route two).

Covers the required cases: independence, many-to-one deterministic mappings,
unique-per-patient categories (F=1 with chance-corrected s=0), constant
targets, bidirectional common support, equivalence/derivation flags through
modality nodes, quantizer geometry (category counts, cluster sizes, patient
order, finite values, convergence) and the frozen cohort restriction.
"""

from __future__ import annotations

import numpy as np
import pytest

from field_graph.pairwise import _scores
from field_graph.quantized_multimodal import (
    build_quantized_structure,
    fit_kmeans,
    fit_pca,
    quantize_modality,
    restrict_snapshot_to_cohort,
)

TSS = "field_signal_03_tss_code"


def _snapshot(patients, value_maps, categories):
    fields = {field: {"category": category, "role": "field"}
              for field, category in categories.items()}
    nodes = {}
    for field, values in value_maps.items():
        nodes[field] = {
            "R": {pid: "observed" for pid in patients},
            "V": {pid: values[pid] for pid in values},
        }
    return {"dataset": "TCGA-TEST", "patients": patients,
            "fields": fields, "nodes": nodes}


def _quantizers(patients, labels_p, labels_g, ks=(5, 3, 10)):
    result = {}
    for modality, labels in (("P", labels_p), ("G", labels_g)):
        matrix = np.zeros((len(patients), 8), dtype=float)
        for i, pid in enumerate(patients):
            matrix[i] = np.array([float(labels[pid]), 0.01 * i, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        quantized = quantize_modality(patients, matrix, ks)
        # Replace k-means output with the intended deterministic partitions so
        # the structural assertions are exact; the quantizer geometry itself is
        # verified separately in test_quantizer_geometry.
        result[modality] = {
            "pca": quantized["pca"],
            "kmeans": {k: {"k": int(k), "n_iter": 1, "converged": True,
                           "n_clusters_actual": len(set(labels.values())),
                           "cluster_sizes": sorted(
                               [sum(1 for v in labels.values() if v == c)
                                for c in set(labels.values())], reverse=True),
                           "inertia": 0.0, "labels": {pid: int(labels[pid])
                                                      for pid in patients},
                           "params": {}} for k in map(str, ks)},
        }
    return result


def test_scores_independent():
    rng = np.random.default_rng(0)
    left = rng.integers(0, 5, 400)
    right = rng.integers(0, 4, 400)
    forward, reverse = _scores(left, right, {})
    assert forward["status"] == "ok"
    assert abs(forward["F"]) < 0.06
    assert abs(forward["s"]) < 0.06
    assert reverse["status"] == "ok"
    assert abs(reverse["F"]) < 0.06
    assert abs(reverse["s"]) < 0.06


def test_scores_many_to_one_deterministic():
    n = 60
    source = np.arange(n) // 10            # 6 states, 10 each
    target = np.arange(n) // 20            # 3 states, 20 each; source refines target
    forward, reverse = _scores(source, target, {})
    assert forward["status"] == "ok"
    assert abs(forward["F"] - 1.0) < 1e-12
    assert forward["s"] > 0.2
    assert reverse["F"] < 1.0


def test_scores_unique_categories_f1_s0():
    n = 50
    source = np.arange(n)
    target = np.random.default_rng(1).permutation(n)
    forward, reverse = _scores(source, target, {})
    assert abs(forward["F"] - 1.0) < 1e-12
    assert abs(forward["s"]) < 1e-9
    assert abs(reverse["F"] - 1.0) < 1e-12
    assert abs(reverse["s"]) < 1e-9


def test_scores_constant_target():
    source = np.arange(40) % 4
    target = np.zeros(40, dtype=int)
    forward, reverse = _scores(source, target, {})
    assert forward["status"] == "constant_target"
    assert forward["F"] is None
    assert reverse["status"] == "ok"


def test_scores_insufficient_support():
    forward, _ = _scores(np.array([0]), np.array([1]), {})
    assert forward["status"] == "insufficient_support"


def test_quantizer_geometry():
    rng = np.random.default_rng(2)
    centers = np.array([[0.0, 0.0], [20.0, 0.0], [0.0, 20.0]])
    n = 90
    matrix = np.vstack([centers[i % 3] + rng.normal(0, 0.05, 2) for i in range(n)])
    matrix = np.hstack([matrix, rng.normal(0, 0.001, (n, 6))])
    patients = [f"P{i:03d}" for i in range(n)]
    quantized = quantize_modality(patients, matrix, (5, 3, 10))
    pca = quantized["pca"]
    assert pca["n_components"] >= 1
    assert pca["cumulative_explained_variance_ratio"] >= 0.95
    for k_str, kmeans in quantized["kmeans"].items():
        assert kmeans["k"] == int(k_str)
        assert sum(kmeans["cluster_sizes"]) == n
        assert 3 <= kmeans["n_clusters_actual"] <= int(k_str)
        assert all(isinstance(v, int) and 0 <= v < int(k_str)
                   for v in kmeans["labels"].values())
        assert sorted(kmeans["labels"]) == sorted(patients)
    k3 = quantized["kmeans"]["3"]
    assert k3["n_clusters_actual"] == 3
    assert sorted(k3["cluster_sizes"], reverse=True) == [30, 30, 30]


def test_structure_equivalence_derivation_center():
    patients = [f"P{i:03d}" for i in range(500)]
    a_values = {pid: ("a0" if i < 100 else "a1") for i, pid in enumerate(patients)}  # 2 states
    c_values = {pid: f"c{min(i // 100, 3)}" for i, pid in enumerate(patients)}       # 4 states
    tss_values = {pid: f"t{i // 50}" for i, pid in enumerate(patients)}              # 10 states
    snapshot = _snapshot(
        patients,
        {"demographic.sex_at_birth": a_values,
         "demographic.race": c_values,
         TSS: tss_values},
        {"demographic.sex_at_birth": "D", "demographic.race": "D", TSS: "M"},
    )
    p_labels = {pid: i // 100 for i, pid in enumerate(patients)}            # 5 states
    g_labels = {pid: i // 100 for i, pid in enumerate(patients)}            # identical partition
    quantizers = _quantizers(patients, p_labels, g_labels, ks=(5, 3, 10))
    result = build_quantized_structure(snapshot, quantizers)
    k5 = result["per_k"]["5"]
    edges = {(e["source"], e["target"]): e for e in k5["edges"]}
    # Bidirectional edges share support.
    for (s, t), edge in edges.items():
        reverse = edges[(t, s)]
        assert reverse["support_id"] == edge["support_id"]
        assert reverse["support_n"] == edge["support_n"]
    # Regression: no cross-k contamination.  Every edge endpoint and every
    # equivalence-class member belongs to the current k's node set.
    node_names = {n["node"] for n in k5["nodes"]}
    for (s, t), edge in edges.items():
        assert s in node_names and t in node_names
        assert edge["k"] == 5 or edge["k"] == ""
    for row in k5["equivalence_classes"]:
        assert set(row["nodes"]) <= node_names
    # P_k5 and G_k5 share the identical partition on identical support.
    pg = edges[("P_k5", "G_k5")]
    gp = edges[("G_k5", "P_k5")]
    assert pg["same_defined_support"] and abs(pg["F"] - 1) < 1e-12 and pg["s"] >= 0.95
    assert gp["same_defined_support"] and abs(gp["F"] - 1) < 1e-12 and gp["s"] >= 0.95
    classes = {tuple(row["nodes"]): row["class_id"] for row in k5["equivalence_classes"]}
    assert any({"P_k5", "G_k5"} <= set(group) for group in classes)
    # P_k5 determines sex_at_birth:V (2 states) but not vice versa.
    pa = edges[("P_k5", "demographic.sex_at_birth:V")]
    ap = edges[("demographic.sex_at_birth:V", "P_k5")]
    assert pa["same_defined_support"] and abs(pa["F"] - 1) < 1e-12 and pa["s"] >= 0.95
    assert ap["F"] < 1.0
    derivations = {(d["source"], d["target"]) for d in k5["derivation_edges"]}
    assert ("P_k5", "demographic.sex_at_birth:V") in derivations
    assert ("demographic.sex_at_birth:V", "P_k5") not in derivations
    # The merged graph keeps the once-computed clinical x clinical pairs
    # (scope=clinical) on the current cohort; race:V (4 states) determines
    # sex_at_birth:V (2 states) with a clinical derivation edge.
    ab = edges[("demographic.sex_at_birth:V", "demographic.race:V")]
    assert ab["scope"] == "clinical"
    assert ("demographic.race:V", "demographic.sex_at_birth:V") in derivations
    # Center fingerprints: only modality edges into TSS:V are listed.
    centers = {(c["source"], c["target"]) for c in k5["center_fingerprints"]}
    assert centers == {("P_k5", TSS + ":V"), ("G_k5", TSS + ":V")}
    # Clinical-only reads are k-independent and present once per k.
    assert k5["missing_blocks"] == []
    assert all(not row["variable_left"] and not row["variable_right"]
               for row in k5["missing_pairs"])


def test_partial_clinical_supports_survive_graph_merge():
    patients = [f"P{i:03d}" for i in range(60)]
    a, b = "demographic.sex_at_birth", "demographic.race"
    snapshot = _snapshot(
        patients,
        {a: {pid: f"a{i % 2}" for i, pid in enumerate(patients)},
         b: {pid: f"b{i % 3}" for i, pid in enumerate(patients)}},
        {a: "D", b: "D"},
    )
    for field, observed in ((a, set(patients[:40])), (b, set(patients[20:]))):
        node = snapshot["nodes"][field]
        node["R"] = {pid: "observed" if pid in observed else "missing"
                     for pid in patients}
        node["V"] = {pid: value for pid, value in node["V"].items()
                     if pid in observed}
    labels = {pid: i % 5 for i, pid in enumerate(patients)}
    result = build_quantized_structure(snapshot, _quantizers(patients, labels, labels))
    for structure in result["per_k"].values():
        supports = structure["supports"]
        for edge in structure["edges"]:
            assert edge["support_id"] in supports
            assert len(supports[edge["support_id"]]) == edge["support_n"]
        edge = next(e for e in structure["edges"]
                    if e["source"] == a + ":V" and e["target"] == b + ":V")
        assert supports[edge["support_id"]] == patients[20:40]


def test_clinical_equivalence_merged_into_graph():
    # Two clinical fields with identical partitions must form an equivalence
    # class through the merged graph even when modality labels are random
    # (clinical equivalence is modality-independent and must not be lost).
    patients = [f"P{i:03d}" for i in range(500)]
    values = {pid: f"v{i // 100}" for i, pid in enumerate(patients)}
    snapshot = _snapshot(patients,
                         {"demographic.sex_at_birth": values,
                          "demographic.race": values},
                         {"demographic.sex_at_birth": "D", "demographic.race": "D"})
    rng = np.random.default_rng(7)
    p_labels = {pid: int(rng.integers(0, 5)) for pid in patients}
    g_labels = {pid: int(rng.integers(0, 5)) for pid in patients}
    quantizers = _quantizers(patients, p_labels, g_labels, ks=(5, 3, 10))
    result = build_quantized_structure(snapshot, quantizers)
    for k_str in ("5", "3", "10"):
        structure = result["per_k"][k_str]
        groups = [set(row["nodes"]) for row in structure["equivalence_classes"]]
        assert any({"demographic.sex_at_birth:V", "demographic.race:V"} <= group
                   for group in groups), f"k={k_str}: clinical equivalence lost"


def test_edge_scope_partition():
    # Every edge is either a clinical pair (scope=clinical) or touches the
    # current k's modality nodes (scope=modality); the two modality nodes are
    # compared only within their own k.
    patients = [f"P{i:03d}" for i in range(40)]
    values = {pid: f"v{i % 4}" for i, pid in enumerate(patients)}
    snapshot = _snapshot(patients, {"demographic.sex_at_birth": values},
                         {"demographic.sex_at_birth": "D"})
    p_labels = {pid: i % 5 for i, pid in enumerate(patients)}
    g_labels = {pid: (i * 7) % 5 for i, pid in enumerate(patients)}
    quantizers = _quantizers(patients, p_labels, g_labels, ks=(5, 3, 10))
    result = build_quantized_structure(snapshot, quantizers)
    for k_str, structure in result["per_k"].items():
        k = int(k_str)
        node_names = {n["node"] for n in structure["nodes"]}
        for edge in structure["edges"]:
            source = edge["source"]
            target = edge["target"]
            assert source in node_names and target in node_names
            if edge["scope"] == "clinical":
                assert not source.startswith(("P_k", "G_k"))
                assert not target.startswith(("P_k", "G_k"))
            else:
                assert edge["scope"] == "modality"
                assert edge["k"] == k
                assert source.startswith(("P_k", "G_k")) or target.startswith(("P_k", "G_k"))
                if source.startswith(("P_k", "G_k")):
                    assert source in {f"P_k{k}", f"G_k{k}"}
                if target.startswith(("P_k", "G_k")):
                    assert target in {f"P_k{k}", f"G_k{k}"}


def test_restrict_snapshot_to_cohort():
    patients = [f"P{i:03d}" for i in range(10)]
    snapshot = _snapshot(patients,
                         {"demographic.sex_at_birth": {pid: f"v{i % 2}"
                                                       for i, pid in enumerate(patients)}},
                         {"demographic.sex_at_birth": "D"})
    snapshot["labels"] = {pid: {"time": 1.0} for pid in patients}
    snapshot["folds"] = [{"train": patients[:5], "test": patients[5:]}]
    cohort = patients[2:8]
    restricted = restrict_snapshot_to_cohort(snapshot, cohort,
                                             {"rule": "synthetic"})
    assert restricted["patients"] == patients[2:8]
    assert "labels" not in restricted and "folds" not in restricted
    node = restricted["nodes"]["demographic.sex_at_birth"]
    assert set(node["R"]) == set(cohort) and set(node["V"]) == set(cohort)
    assert restricted["provenance"]["quantized_route_dropped_snapshot_patients"] \
        == [patients[0], patients[1], patients[8], patients[9]]


def test_fit_pca_variance_floor():
    rng = np.random.default_rng(3)
    matrix = rng.normal(size=(120, 20))
    info = fit_pca(matrix)
    assert info["variance_floor"] == 0.95
    assert info["cumulative_explained_variance_ratio"] >= 0.95
    assert info["n_components"] >= 1
    assert info["centered"] and not info["whiten"] and not info["standardized"]


def test_fit_kmeans_convergence():
    rng = np.random.default_rng(4)
    centers = np.array([[0.0, 0.0], [10.0, 10.0], [0.0, 10.0], [10.0, 0.0], [5.0, 5.0]])
    n = 250
    scores = np.vstack([centers[i % 5] + rng.normal(0, 0.4, 2) for i in range(n)])
    patients = [f"P{i:03d}" for i in range(n)]
    kmeans = fit_kmeans(scores, patients, 5)
    assert kmeans["converged"]
    assert kmeans["n_iter"] < 300
    assert kmeans["n_clusters_actual"] == 5
    assert sum(kmeans["cluster_sizes"]) == n
