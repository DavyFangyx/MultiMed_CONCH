"""run_nested: end-to-end fold flow with a fake ClinicSubsetEvaluator (no GPU)."""

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT / "src", ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import run_nested  # noqa: E402


class FakeClinicEvaluator:
    """Deterministic stand-in: per_fold count = number of split files in split_dir.

    Score surface: field 0 (age) alone is strong; everything else adds noise,
    so the greedy search should pick [age] and stop on the gain rule.
    """

    instances = []

    def __init__(self, dataset, fields, splits, *, field_bank_dir=None, work_dir=None,
                 modality="mlp_clinic_flatten", seed=0, for_test=False, max_epochs=12,
                 conch_python=None, analyzer_python=None, analyzer_dir=None,
                 extra_args=None, overwrite_embeddings=False, split_dir=None,
                 landmark_tag=None, experiment=None, exp_group=None, label_file=None,
                 results_dir_base=None, **kwargs):
        self.dataset = dataset
        self.fields = list(fields)
        self.split_dir = Path(split_dir)
        self.results_dir_base = results_dir_base
        self.label_file = label_file
        FakeClinicEvaluator.instances.append(self)

    def evaluate(self, subset_idx) -> dict:
        idx = [int(i) for i in subset_idx]
        k = len(sorted(self.split_dir.glob("splits_*.csv")))
        if not idx:
            return {"c_index_mean": 0.5, "per_fold": [0.5] * k, "empty": True}
        base = 0.55 if 0 in idx else 0.50
        noise = 0.001 * (sum(idx) % 7)  # 增量 < delta=0.005:贪心应停在 k_star=1
        return {"c_index_mean": base + noise, "per_fold": [base + noise] * k}


def _split_dir_with(tmp: Path, n_files: int) -> Path:
    d = tmp / f"splits_{n_files}"
    d.mkdir(parents=True, exist_ok=True)
    for i in range(n_files):
        (d / f"splits_{i}.csv").write_text(f",train,val,test\n0,P{i}0,P{i}0,P{i}0\n")
    return d


@pytest.fixture
def nested_env(tmp_path, monkeypatch):
    FakeClinicEvaluator.instances = []
    monkeypatch.setattr(run_nested, "ClinicSubsetEvaluator", FakeClinicEvaluator)
    monkeypatch.setattr(run_nested, "build_nested_dirs",
                        lambda split_dir, out_root: {
                            f: {"inner": _split_dir_with(tmp_path, 4),
                                "test": _split_dir_with(tmp_path, 1)}
                            for f in range(5)})
    monkeypatch.setattr(run_nested, "RESULTS_BASE", tmp_path / "results_base")
    return tmp_path


def test_outer_fold_flow(nested_env, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    fields = ["age", "sex", "race"]
    record = run_nested.run_outer_fold(
        dataset="TCGA-X", tag="landmark_0", modality="mlp_clinic_flatten",
        fields=fields, field_indices=(0, 1, 2), bank_dir=tmp_path,
        split_dir=tmp_path, nested_root=Path("nested_rel"),  # 相对路径:必须被 resolve
        label_hash="lh", index_hash="ih", outer_fold=0, budget=10,
        max_epochs=12, seed=0, conch_python=None, label_file=None,
    )
    assert record["chosen_subset"] == ["age"], record["chosen_subset"]
    assert record["outer_test_c_index"] is not None
    assert record["inner_stop_reason"] in ("gain_stop", "field_space_exhausted", "budget_exhausted")
    inner_dirs = [e for e in FakeClinicEvaluator.instances
                  if e.results_dir_base and str(e.results_dir_base).endswith("/search")]
    test_dirs = [e for e in FakeClinicEvaluator.instances
                 if e.results_dir_base and str(e.results_dir_base).endswith("/test")]
    assert len(inner_dirs) == 1 and len(test_dirs) == 1
    # 外层测试只有 1 个 split 文件 -> k=1 单次训练
    assert len(sorted(test_dirs[0].split_dir.glob("splits_*.csv"))) == 1
    # 内层搜索 4 折
    assert len(sorted(inner_dirs[0].split_dir.glob("splits_*.csv"))) == 4
    # evaluate.py 的 cwd = Clinic_Analyzer:split_dir/results_dir_base 必须绝对路径
    assert inner_dirs[0].split_dir.is_absolute()
    assert Path(inner_dirs[0].results_dir_base).is_absolute()
    assert test_dirs[0].split_dir.is_absolute()
    # 折内产物落盘
    assert (tmp_path / "nested_rel" / "outer_0" / "search" / "result.json").exists()
    assert (tmp_path / "nested_rel" / "outer_0" / "test" / "test_result.json").exists()
    saved = json.loads((tmp_path / "nested_rel" / "outer_0" / "test" / "test_result.json").read_text())
    assert saved["chosen_subset"] == ["age"]


def test_full_nested_aggregate(nested_env, tmp_path):
    import run_nested as rn

    payload = rn.aggregate("TCGA-X", "landmark_0", "mlp_clinic_flatten", 0, 10, 12,
                           [{"outer_fold": f, "chosen_subset": ["age"], "outer_test_c_index": 0.6 + f * 0.01}
                            for f in range(5)], tmp_path / "out")
    assert payload["n_outer_folds"] == 5
    assert payload["field_stability"] == {"age": 5}
    assert abs(payload["outer_test_c_index_mean"] - 0.62) < 1e-12


def test_os_nested_rejects_pfi_dataset_before_training():
    with pytest.raises(ValueError, match="belongs to endpoint PFI"):
        run_nested.main(["--dataset", "TCGA-LGG"])


def test_nested_queue_keeps_pfi_endpoint_and_labels():
    import exp_queue

    args = {
        "dataset": "TCGA-LGG", "endpoint": "PFI", "landmark_time": "0",
        "label_file": "/tmp/pfi_labels.csv", "splits": "/tmp/pfi_splits",
        "out": "/tmp/pfi_nested",
    }
    argv = exp_queue._search_argv_from_conf({"args": args})
    parsed = run_nested.parser().parse_args(argv[1:])
    assert parsed.endpoint == "PFI"
    assert parsed.label_file == args["label_file"]
    assert parsed.splits == args["splits"]
    assert parsed.out == args["out"]


def test_outer_fold_uses_bank_fields_for_indices_not_candidate_list(nested_env, tmp_path, monkeypatch):
    class StrongFake(FakeClinicEvaluator):
        def evaluate(self, subset_idx):
            idx = [int(i) for i in subset_idx]
            k = len(sorted(self.split_dir.glob("splits_*.csv")))
            score = 0.6 if idx else 0.5
            return {"c_index_mean": score, "per_fold": [score] * k}

    monkeypatch.setattr(run_nested, "ClinicSubsetEvaluator", StrongFake)
    monkeypatch.chdir(tmp_path)
    bank_fields = ["a", "b", "c", "age", "x"]
    record = run_nested.run_outer_fold(
        dataset="TCGA-X", tag="landmark_0", modality="mlp_clinic_flatten",
        fields=["age"], field_indices=(3,), bank_dir=tmp_path,
        split_dir=tmp_path, nested_root=Path("nested_rel"),
        label_hash="lh", index_hash="ih", outer_fold=0, budget=10,
        max_epochs=12, seed=0, conch_python=None, label_file=None,
        bank_fields=bank_fields,
    )
    assert record["chosen_subset"] == ["age"]
    # The evaluator must receive the full bank field list and bank-index
    # positions, not the reduced candidate list.
    assert FakeClinicEvaluator.instances[0].fields == bank_fields


def test_pfi_nested_routes_default_labels_splits_and_results(nested_env, monkeypatch):
    import selection.nested_splits as splits

    pfi_root = nested_env / "results_cdr_pfi"
    label = nested_env / "pfi.csv"
    label.write_text("case_id,survival_months,censorship\nP0,12,0\n")
    expected_split = nested_env / "cdr_pfi" / "tcga_lgg"
    seen = {}

    def label_file(dataset, label_file=None, *, endpoint=None):
        seen["label_endpoint"] = endpoint
        return label

    def split_dir(dataset, *, endpoint=None):
        seen["split_endpoint"] = endpoint
        return expected_split

    def fold_sets(path):
        assert path == expected_split
        return [{"val": {f"P{i}"}} for i in range(5)]

    monkeypatch.setattr(run_nested, "default_label_file_for", label_file)
    monkeypatch.setattr(run_nested, "default_analyzer_split_dir", split_dir)
    monkeypatch.setattr(run_nested, "endpoint_results_root", lambda endpoint: pfi_root)
    monkeypatch.setattr(run_nested, "load_field_bank", lambda *a, **k: {"fields": ["age", "sex"]})
    monkeypatch.setattr(splits, "read_fold_sets", fold_sets)
    assert run_nested.main([
        "--dataset", "TCGA-LGG", "--endpoint", "PFI",
        "--field_bank_dir", str(nested_env), "--outer_folds", "0",
        "--legacy_kept",
    ]) == 0
    assert seen == {"label_endpoint": "PFI", "split_endpoint": "PFI"}
    assert (pfi_root / "nested_lm0" / "search" / "TCGA-LGG" / "outer_0" / "search" / "cache.sqlite").is_file()
    output = pfi_root / "nested_lm0" / "search" / "TCGA-LGG"
    assert (output / "nested_result.json").is_file()
    assert json.loads((output / "run_config.json").read_text())["endpoint"] == "PFI"
    assert all(e.label_file == str(label) for e in FakeClinicEvaluator.instances)
