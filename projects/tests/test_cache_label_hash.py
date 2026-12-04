"""Cache keys use ordinary run parameters; file hashes/task identities are ignored."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
for item in (ROOT, ROOT / "src"):
    if str(item) not in sys.path:
        sys.path.insert(0, str(item))

from selection.cache import SCHEMA_VERSION, SQLiteCache, make_cache_key
from selection.evaluator import Evaluator

N_FOLDS = 5


class _StubInner:
    def __init__(self, mean=0.7):
        self.mean, self.calls = mean, 0

    def evaluate(self, subset_idx):
        self.calls += 1
        return {"per_fold": [self.mean] * N_FOLDS, "c_index_mean": self.mean}


def _key_args(**overrides):
    args = dict(dataset="TCGA-GBM", landmark_tag="landmark_0", encoding="prompt",
                modality="mlp_clinic_flatten", seed=0, fields=("fa", "fb"))
    args.update(overrides)
    return args


def test_schema_is_plain_and_hash_arguments_do_not_change_key():
    key = make_cache_key(**_key_args())
    assert SCHEMA_VERSION == "e2-plain-v1"
    for extra in (
        {"label_hash": "other"},
        {"bank_fp": "b1"},
        {"encoding_identity": "e1"},
        {"patient_identity": "p1"},
        {"field_index_hash": "fh", "split_hashes": ("s1",), "train_args_hash": "th"},
    ):
        assert make_cache_key(**_key_args(), **extra) == key


def test_ordinary_run_parameters_change_key():
    key = make_cache_key(**_key_args())
    assert make_cache_key(**_key_args(fields_order=("fb", "fa"))) != key
    assert make_cache_key(**_key_args(dataset="TCGA-LGG")) != key
    assert make_cache_key(**_key_args(modality="clinic_cox")) != key
    assert make_cache_key(**_key_args(seed=1)) != key
    assert make_cache_key(**_key_args(fields=("fa",))) != key
    assert make_cache_key(**_key_args(), schema_version="e2-v1") != key


def test_evaluator_reuses_same_ordinary_parameters(tmp_path):
    cache_path = tmp_path / "cache.sqlite"
    fields = ("fa", "fb")
    first = Evaluator(_StubInner(), fields, seed=0, budget=10, cache=cache_path,
                      dataset="TCGA-GBM", landmark_tag="landmark_0",
                      label_hash="label_a")
    first.evaluate(frozenset({"fa"}))
    second = Evaluator(_StubInner(), fields, seed=0, budget=10, cache=cache_path,
                       dataset="TCGA-GBM", landmark_tag="landmark_0",
                       label_hash="label_b")
    result = second.evaluate(frozenset({"fa"}))
    assert result.physical_cache_hit is True
    assert second.physical_trains == 0
    third = Evaluator(_StubInner(), fields, seed=1, budget=10, cache=cache_path,
                      dataset="TCGA-GBM", landmark_tag="landmark_0")
    result = third.evaluate(frozenset({"fa"}))
    assert result.physical_cache_hit is False
    assert third.physical_trains == 1


def test_cache_payload_carries_schema_version(tmp_path):
    cache_path = tmp_path / "cache.sqlite"
    evaluator = Evaluator(_StubInner(), ("fa",), seed=0, budget=10, cache=cache_path,
                          dataset="TCGA-GBM", landmark_tag="landmark_0")
    evaluator.evaluate(frozenset({"fa"}))
    cache = SQLiteCache(cache_path)
    key = make_cache_key(dataset="TCGA-GBM", landmark_tag="landmark_0", encoding="prompt",
                         modality="mlp_clinic_flatten", seed=0, fields=("fa",))
    payload = cache.get(key)
    assert payload["schema_version"] == SCHEMA_VERSION
    assert abs(payload["cv_c_mean"] - 0.7) < 1e-12
