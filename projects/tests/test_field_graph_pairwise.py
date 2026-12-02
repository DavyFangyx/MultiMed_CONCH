"""The structural backbone uses raw fields and cannot depend on outcomes."""
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from field_graph.pairwise import TSS, _scores, build_pairwise_structure

A = "demographic.sex_at_birth"
B = "demographic.race"
C = "demographic.ethnicity"
D = "diagnoses[].clark_level"
E = "diagnoses[].ajcc_pathologic_stage"


class StructureOnly(dict):
    def get(self, key, default=None):
        if key in {"labels", "folds", "features"}:
            raise AssertionError(f"structure accessed forbidden input {key}")
        return super().get(key, default)


def fixture():
    patients = [f"p{i:03d}" for i in range(80)]
    fields = {f: {"category": "M" if f == TSS else "D"} for f in (A, B, C, D, E, TSS)}
    nodes = {f: {"R": {}, "V": {}} for f in fields}
    for i, pid in enumerate(patients):
        for f in fields:
            missing = f in {D, E} and i < 40
            nodes[f]["R"][pid] = ("Unknown" if f == D else "Not Reported") if missing else "observed"
            if not missing:
                nodes[f]["V"][pid] = str(i % 2) if f == C else str(i % 4)
    return StructureOnly(dataset="SYNTHETIC-PAIRWISE", patients=patients, fields=fields, nodes=nodes)


def test_pairwise_equivalence_compression_missing_blocks_and_center():
    s = fixture()
    r = build_pairwise_structure(s)
    lookup = {(e["source"], e["target"]): e for e in r["edges"]}
    assert not r["scope"]["outcomes_used"] and not r["scope"]["models_trained"]
    assert len(r["edges"]) == 4 * len(s["fields"]) * (len(s["fields"]) - 1)
    assert any({A + ":V", B + ":V"} <= set(c["nodes"]) for c in r["equivalence_classes"])
    assert any(e["source"] == A + ":V" and e["target"] == C + ":V" for e in r["derivation_edges"])
    assert lookup[A + ":V", C + ":V"]["F"] == pytest.approx(1)
    assert lookup[C + ":V", A + ":V"]["F"] == pytest.approx(.5)
    assert any({D, E} == set(b["fields"]) for b in r["missing_blocks"])
    assert any(e["source"] == B + ":V" and e["s"] > .95 for e in r["center_fingerprints"])


def test_value_edges_share_explicit_support_without_imputing_missing_values():
    s = fixture()
    before = json.dumps(s["nodes"], sort_keys=True)
    r = build_pairwise_structure(s)
    e = next(e for e in r["edges"] if e["source"] == A + ":V" and e["target"] == D + ":V")
    reverse = next(x for x in r["edges"] if (x["source"], x["target"]) == (e["target"], e["source"]))
    assert e["support_n"] == 40 and e["support_id"] == reverse["support_id"]
    assert not e["same_defined_support"]
    assert r["supports"][e["support_id"]] == s["patients"][40:]
    assert not any({A + ":V", D + ":V"} <= set(c["nodes"]) for c in r["equivalence_classes"])
    assert json.dumps(s["nodes"], sort_keys=True) == before


def test_exact_chance_expectation_matches_all_permutations_and_rejects_unique_ids():
    a = np.array([0, 0, 1, 1])
    _, score = _scores(a, a, {})
    fractions = [_scores(a, np.array(b), {})[0]["F"] for b in itertools.permutations(a)]
    assert score["permutation_F"] == pytest.approx(float(np.mean(fractions)))
    score = _scores(np.arange(20), np.arange(20) % 2, {})[0]
    assert score["F"] == pytest.approx(1)
    assert score["s"] == pytest.approx(0, abs=1e-10)


def test_constant_and_empty_value_targets_are_not_filled_with_scores():
    s = fixture()
    for pid in s["patients"]:
        s["nodes"][D]["R"][pid] = "Not Reported"
    s["nodes"][D]["V"] = {}
    r = build_pairwise_structure(s)
    assert all(e["s"] is None for e in r["edges"] if e["target"].startswith(D + ":"))
    assert any(n["node"] == D + ":V" and n["support_n"] == 0 for n in r["nodes"])


def test_pairwise_rejects_gate_mismatch_and_outcome_fields():
    s = fixture()
    del s["nodes"][A]["V"][s["patients"][0]]
    with pytest.raises(ValueError, match="gate mismatch"):
        build_pairwise_structure(s)
    s = fixture()
    s["fields"][A]["category"] = "O"
    with pytest.raises(ValueError, match="mismatched"):
        build_pairwise_structure(s)


def test_opposite_missingness_is_not_a_comissing_block():
    s = fixture()
    for i, pid in enumerate(s["patients"]):
        s["nodes"][E]["R"][pid] = "observed" if i < 40 else "missing"
        if i < 40:
            s["nodes"][E]["V"][pid] = str(i % 4)
        else:
            del s["nodes"][E]["V"][pid]
    r = build_pairwise_structure(s)
    pair = next(p for p in r["missing_pairs"] if {p["left"], p["right"]} == {D, E})
    assert pair["jaccard"] == 0
    assert not any({D, E} <= set(b["fields"]) for b in r["missing_blocks"])
