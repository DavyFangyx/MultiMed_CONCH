from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from multimodal.relations import (  # noqa: E402
    NotEstimable,
    Source,
    cka,
    center_gram,
    hsic_biased,
    joint_kernel,
    permutation_test,
    rbf_kernel,
    relation_row,
)


def test_center_gram_and_hsic_hand_check() -> None:
    k = np.asarray([[1.0, 0.5], [0.5, 1.0]])
    l = np.asarray([[1.0, 0.0], [0.0, 1.0]])
    kc = center_gram(k)
    lc = center_gram(l)
    expected = float(np.sum(kc * lc) / ((2 - 1) ** 2))
    assert math.isclose(hsic_biased(k, l), expected, rel_tol=0, abs_tol=1e-12)
    denominator = np.linalg.norm(kc, "fro") * np.linalg.norm(lc, "fro")
    assert math.isclose(cka(k, l), float(np.sum(kc * lc) / denominator), rel_tol=0, abs_tol=1e-12)


def test_rbf_constant_and_single_patient_are_not_estimable() -> None:
    ids = ["p1", "p2"]
    constant = Source.from_mapping("c", ids, {"p1": [1.0, 2.0], "p2": [1.0, 2.0]})
    with pytest.raises(NotEstimable):
        rbf_kernel(constant)
    with pytest.raises(NotEstimable):
        rbf_kernel(Source.from_mapping("one", ["p1"], {"p1": [1.0]}))


def test_source_alignment_rejects_unknown_duplicate_and_dim_mismatch() -> None:
    with pytest.raises(ValueError, match="unknown patient"):
        Source.from_mapping("x", ["p1"], {"p2": [1.0]})
    with pytest.raises(ValueError, match="duplicate"):
        Source.from_mapping("x", ["p1", "p1"], {"p1": [1.0]})
    with pytest.raises(ValueError, match="dimension mismatch"):
        Source.from_mapping("x", ["p1", "p2"], {"p1": [1.0], "p2": [1.0, 2.0]})


def test_patient_order_is_reordered_by_id() -> None:
    ids = ["p1", "p2", "p3", "p4"]
    vectors = {pid: [float(i)] for i, pid in enumerate(ids)}
    source = Source.from_mapping("x", list(reversed(ids)), vectors)
    kernel = rbf_kernel(source)
    forward = [pid for pid in ids]
    reverse = list(reversed(ids))
    a = kernel.align(forward)
    b = kernel.align(reverse)
    order = [reverse.index(pid) for pid in forward]
    np.testing.assert_allclose(a, b[np.ix_(order, order)])


def test_v_support_is_not_filled() -> None:
    ids = ["p1", "p2", "p3", "p4"]
    r = Source.from_mapping("v:R", ids, {pid: [float(i)] for i, pid in enumerate(ids)})
    v = Source.from_mapping("v:V", ids, {"p1": [1.0], "p2": [2.0]}, support=["p1", "p2"])
    joint = joint_kernel([rbf_kernel(r), rbf_kernel(v)], "v:joint", support=["p1", "p2"])
    assert set(joint.support) == {"p1", "p2"}
    assert joint.matrix.shape == (2, 2)


def test_joint_kernel_keeps_xor_relation() -> None:
    n = 40
    ids = [f"p{i}" for i in range(n)]
    a = np.asarray([i % 2 for i in range(n)], dtype=float)
    b = np.asarray([(i // 2) % 2 for i in range(n)], dtype=float)
    x = np.logical_xor(a, b).astype(float)
    ka = rbf_kernel(Source.from_mapping("A", ids, {pid: [a[i]] for i, pid in enumerate(ids)}))
    kb = rbf_kernel(Source.from_mapping("B", ids, {pid: [b[i]] for i, pid in enumerate(ids)}))
    kx = rbf_kernel(Source.from_mapping("X", ids, {pid: [x[i]] for i, pid in enumerate(ids)}))
    joint = joint_kernel([ka, kb], "AB")
    assert abs(hsic_biased(kx.matrix, ka.matrix)) < 1e-12
    assert abs(hsic_biased(kx.matrix, kb.matrix)) < 1e-12
    assert hsic_biased(kx.matrix, joint.matrix) > 0.0


def test_support_must_be_declared_and_not_auto_intersected() -> None:
    with pytest.raises(ValueError, match="declare support explicitly"):
        Source.from_mapping("P", ["a", "b", "c", "d"], {"a": [1.0], "b": [2.0], "c": [3.0]})
    a = Source.from_mapping("A", ["a", "b", "c"], {pid: [float(i)] for i, pid in enumerate(["a", "b", "c"])})
    b = Source.from_mapping("B", ["a", "b", "c"], {"b": [1.0], "c": [2.0]}, support=["b", "c"])
    ka = rbf_kernel(a)
    kb = rbf_kernel(b)
    with pytest.raises(ValueError, match="explicit frozen support"):
        relation_row(ka, kb, permutations=5, seed=0)


def test_squared_distances_matches_direct_without_broadcast() -> None:
    from multimodal.relations import _squared_distances

    rng = np.random.default_rng(0)
    x = rng.normal(size=(25, 17))
    direct = np.sum((x[:, None, :] - x[None, :, :]) ** 2, axis=-1)
    np.testing.assert_allclose(_squared_distances(x), direct, atol=1e-10)
    high = rng.normal(size=(40, 4000))
    out = _squared_distances(high)
    assert out.shape == (40, 40)
    assert np.allclose(np.diag(out), 0.0, atol=1e-10)


def test_cli_rejects_outcome_keys_and_requires_pairs() -> None:
    from multimodal.cli import run_relations

    ids = ["p1", "p2", "p3"]
    base = {
        "patients": ids,
        "sources": {name: {"vectors": {pid: [float(i)] for i, pid in enumerate(ids)},
                           "support": ids} for name in ("A", "B")},
        "pairs": [{"target": "A", "source": "B"}],
        "permutations": 5,
        "seed": 0,
    }
    import json
    import tempfile
    from pathlib import Path

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "manifest.json"
        for metadata in ({"labels": {"p1": 1}}, {"event": 1}, {"label": 0}, {"time": 3}):
            bad = dict(base)
            bad["metadata"] = metadata
            path.write_text(json.dumps(bad), encoding="utf-8")
            with pytest.raises(ValueError, match="outcome key"):
                run_relations(path, Path(tmp) / "out")
        bad = dict(base)
        bad["metadata"] = {"labels": {"p1": 1}}
        path.write_text(json.dumps(bad), encoding="utf-8")
        with pytest.raises(ValueError, match="outcome key"):
            run_relations(path, Path(tmp) / "out")
        bad = dict(base)
        bad["pairs"] = []
        path.write_text(json.dumps(bad), encoding="utf-8")
        with pytest.raises(ValueError, match="pairs"):
            run_relations(path, Path(tmp) / "out")


def test_cli_continues_after_not_estimable_source(tmp_path) -> None:
    import json
    from multimodal.cli import run_relations

    ids = ["p1", "p2", "p3", "p4"]
    manifest = {
        "patients": ids,
        "sources": {
            "A": {"vectors": {pid: [1.0] for pid in ids}, "support": ids},
            "B": {"vectors": {pid: [float(i)] for i, pid in enumerate(ids)}, "support": ids},
            "X": {"vectors": {pid: [float(i % 2)] for i, pid in enumerate(ids)}, "support": ids},
            "E": {"vectors": {}, "support": []},
        },
        "pairs": [
            {"target": "X", "source": "A", "support": ids},
            {"target": "X", "source": "B"},
            {"target": "X", "source": "E"},
        ],
        "permutations": 10,
        "seed": 0,
    }
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    result = run_relations(path, tmp_path / "out")
    assert result["status"] == "partial"
    rows = json.loads((tmp_path / "out" / "relations.json").read_text())["rows"]
    assert rows[0]["status"] == "not_estimable"
    assert rows[0]["n"] == len(ids)
    assert rows[0]["support_ids"] == ids
    assert rows[1]["status"] == "ok"
    assert rows[2]["status"] == "not_estimable"
    assert "fewer than 2" in rows[2]["reason"]
    supports = json.loads((tmp_path / "out" / "supports.json").read_text())
    assert supports["sources"]["E"]["status"] == "not_estimable"
    assert supports["sources"]["E"]["dim"] == 0


def test_permutation_is_hashseed_independent(tmp_path) -> None:
    import json
    import os
    import subprocess
    import sys
    from pathlib import Path

    ids = [f"p{i}" for i in range(30)]
    vectors = {pid: [float(i % 2), float((i // 2) % 2)] for i, pid in enumerate(ids)}
    manifest = {
        "patients": ids,
        "sources": {name: {"vectors": vectors, "support": ids} for name in ("A", "B")},
        "pairs": [{"target": "A", "source": "B"}],
        "permutations": 30,
        "seed": 0,
    }
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    outputs = []
    env_base = dict(os.environ)
    env_base["PYTHONPATH"] = str(PROJECT_ROOT / "src")
    for hashseed in ("1", "2"):
        out = tmp_path / f"out_{hashseed}"
        env = dict(env_base, PYTHONHASHSEED=hashseed)
        subprocess.run([sys.executable, "-m", "multimodal.cli", "--stage", "relations",
                        "--manifest", str(path), "--out", str(out)], check=True, env=env,
                       capture_output=True, text=True)
        outputs.append(json.loads((out / "relations.json").read_text())["rows"][0])
    assert outputs[0]["p_value"] == outputs[1]["p_value"]
    assert outputs[0]["permutation_indices_sha256"] == outputs[1]["permutation_indices_sha256"]
    assert outputs[0]["support_ids"] == outputs[1]["support_ids"]


def test_constant_on_frozen_pair_support_is_not_estimable() -> None:
    ids = ["a", "b", "c", "d"]
    a = {"a": 0.0, "b": 0.0, "c": 1.0, "d": 2.0}
    b = {"a": 0.0, "b": 1.0, "c": 2.0, "d": 3.0}
    ka = rbf_kernel(Source.from_mapping("A", ids, {pid: [value] for pid, value in a.items()}))
    kb = rbf_kernel(Source.from_mapping("B", ids, {pid: [value] for pid, value in b.items()}))
    row = relation_row(ka, kb, permutations=5, seed=0, support=["a", "b"])
    assert row["status"] == "not_estimable"
    assert row["n"] == 2
    assert row["support_ids"] == ["a", "b"]
    assert "constant" in row["reason"]
    assert row["hsic"] is None and row["p_value"] is None
    import hashlib

    full_support_hash = hashlib.sha256("\n".join(sorted(ids)).encode()).hexdigest()
    assert row["source_bandwidth_fit_support_sha256"] == full_support_hash
    assert row["source_bandwidth_rule"] == "median_positive_distance_on_source_support"
    other = relation_row(ka, kb, permutations=5, seed=0, support=["a", "b", "c"])
    assert other["status"] == "ok"


def test_duplicate_support_ids_hard_fail_everywhere() -> None:
    ids = ["a", "b", "c"]
    vectors = {pid: [float(i)] for i, pid in enumerate(ids)}
    with pytest.raises(ValueError, match="duplicate"):
        Source.from_mapping("x", ids, vectors, support=["a", "a", "b"])
    source = Source.from_mapping("x", ids, vectors, support=ids)
    kernel = rbf_kernel(source)
    with pytest.raises(ValueError, match="duplicate"):
        rbf_kernel(source, ids=["a", "a"])
    with pytest.raises(ValueError, match="duplicate"):
        joint_kernel([kernel], "j", support=["a", "a"])
    with pytest.raises(ValueError, match="duplicate"):
        relation_row(kernel, kernel, permutations=5, seed=0, support=["a", "a"])
    with pytest.raises(ValueError, match="duplicate"):
        permutation_test(kernel, kernel, permutations=5, seed=0, support=["a", "a"])


def test_cli_unknown_pair_and_joint_references_hard_fail(tmp_path) -> None:
    import json
    from multimodal.cli import run_relations

    ids = ["p1", "p2", "p3"]
    vectors = {pid: [float(i)] for i, pid in enumerate(ids)}
    base = {
        "patients": ids,
        "sources": {name: {"vectors": vectors, "support": ids} for name in ("A", "B")},
        "pairs": [{"target": "A", "source": "B"}],
        "permutations": 5,
        "seed": 0,
    }
    path = tmp_path / "manifest.json"
    for update in (
        {"pairs": [{"target": "A", "source": "NO_SUCH_SOURCE"}]},
        {"joints": {"J": {"members": ["A", "NO_SUCH_SOURCE"], "support": ids}}},
        {"pairs": [{"target": "A", "source": "B", "support": ["p1", "p1"]}]},
        {"pairs": [{"target": "A", "source": "B", "support": ["NO_SUCH_PATIENT"]}]},
        {"joints": {"J": {"members": ["A", "B"], "support": ["p1", "p1"]}}},
        {"permutations": 0},
    ):
        bad = dict(base, **update)
        path.write_text(json.dumps(bad), encoding="utf-8")
        with pytest.raises(ValueError):
            run_relations(path, tmp_path / "out")


def test_cli_reports_heatmap_labels_and_fingerprints(tmp_path) -> None:
    import json
    from multimodal.cli import run_relations

    ids = ["p1", "p2", "p3", "p4"]
    x = {"p1": 0.0, "p2": 1.0, "p3": 0.0, "p4": 1.0}
    a = {"p1": 0.0, "p2": 1.0, "p3": 2.0, "p4": 3.0}
    b = {"p1": 3.0, "p2": 2.0, "p3": 1.0, "p4": 0.0}
    manifest = {
        "patients": ids,
        "sources": {
            "X": {"vectors": {pid: [x[pid]] for pid in ids}, "support": ids},
            "A": {"vectors": {pid: [a[pid]] for pid in ids}, "support": ids},
            "B": {"vectors": {pid: [b[pid]] for pid in ids}, "support": ids},
        },
        "pairs": [
            {"target": "X", "source": "A", "target_channel": "r", "source_channel": "r", "support": ids},
            {"target": "X", "source": "A", "target_channel": "v", "source_channel": "v", "support": ids},
        ],
        "permutations": 10,
        "seed": 0,
    }
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    out = tmp_path / "out"
    first = run_relations(path, out)
    assert first["status"] == "complete"
    fingerprints = json.loads((out / "fingerprints.json").read_text())
    assert set(fingerprints["artifacts"]) >= {"relations.json", "relations.csv", "supports.json",
                                               "relations_heatmap.png", "heatmap_status.json"}
    status = json.loads((out / "heatmap_status.json").read_text())
    assert status["status"] == "complete"
    assert len(set(status["targets"])) == 2
    assert len(set(status["sources"])) == 2
    assert status["duplicate_cells"] == 0
    supports = json.loads((out / "supports.json").read_text())
    for name in ("X", "A", "B"):
        assert supports["sources"][name]["bandwidth_fit_support_sha256"]
        assert supports["sources"][name]["bandwidth_rule"]
    before = {name: (out / name).read_bytes() for name in fingerprints["artifacts"]}
    second = run_relations(path, out)
    assert second == first
    assert {name: (out / name).read_bytes() for name in fingerprints["artifacts"]} == before


def test_cli_smoke_uses_public_relations_path(tmp_path) -> None:
    import json
    from multimodal.cli import synthetic_smoke

    result = synthetic_smoke(tmp_path, n=30, permutations=20)
    assert result["status"] == "complete"
    for name in ("smoke_manifest.json", "relations.json", "relations.csv", "supports.json",
                 "heatmap_status.json", "smoke.json", "smoke_fingerprints.json"):
        assert (tmp_path / name).is_file(), name
    supports = json.loads((tmp_path / "supports.json").read_text())
    assert supports["joints"]["AB"]["members"] == ["A", "B"]
    assert supports["joints"]["AB"]["bandwidth_fit_support_sha256"]
    smoke = json.loads((tmp_path / "smoke.json").read_text())
    assert smoke["joint_hsic"] > 0
    first = synthetic_smoke(tmp_path, n=30, permutations=20)
    assert first["joint_hsic"] == result["joint_hsic"]


def test_permutation_plus_one_and_reproducible() -> None:
    ids = [f"p{i}" for i in range(20)]
    x = np.asarray([i % 2 for i in range(20)], dtype=float)
    y = np.asarray([i % 2 for i in range(20)], dtype=float)
    kx = rbf_kernel(Source.from_mapping("X", ids, {pid: [x[i]] for i, pid in enumerate(ids)}))
    ky = rbf_kernel(Source.from_mapping("Y", ids, {pid: [y[i]] for i, pid in enumerate(ids)}))
    a = permutation_test(kx, ky, permutations=20, seed=0)
    b = permutation_test(kx, ky, permutations=20, seed=0)
    assert a["p_value"] == b["p_value"]
    assert 0 < a["p_value"] <= 1
    assert a["permutation_indices_sha256"] == b["permutation_indices_sha256"]
    numerator = round(a["p_value"] * (a["permutations"] + 1)) - 1
    assert numerator >= 0
