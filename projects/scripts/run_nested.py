"""嵌套交叉验证:外层 5 折只评估,内层在外层训练集上做贪婪搜索与停止判断。

无偏估计口径(Exp02-method02):
  * 外层折 f 的测试患者 = 统一 5 折划分的 val_f;训练患者 = 全集 minus val_f。
  * 内层:在训练患者上跑 A2_greedy(gain_only, delta=0.005, patience=3, seed 0),
    内层 CV = 其余 4 个外层 val 集(见 selection/nested_splits.py);子集由内层
    轨迹决定(k_sig 前缀),不取历史最高分。
  * 外层:用该折内层选出的子集在训练患者上训练一次(k=1),在 val_f 上打分;
    5 个外层折的 c-index 均值 = 无偏估计。

复用隔离:每外层折独立 results_dir_base(results/nested_lm0/{ds}/outer_{f}/),
内层分析与外层测试分 search/test 两个子根;E2 SQLite 缓存按本次运行目录隔离，key 只用普通运行参数。
GPU 由调用方 CUDA_VISIBLE_DEVICES 控制(经 exp_queue 统一 run 执行)。

用法(projects/ 根目录):
  python3 scripts/run_nested.py --dataset TCGA-GBM
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT, ROOT / "src"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from common.paths import (  # noqa: E402
    dataset_field_bank_dir,
    require_landmark_tag,
    test_results_dir,
)
from common.patient_set import (  # noqa: E402
    VALID_ENDPOINTS,
    endpoint_results_root,
    validate_endpoint_for_dataset,
)
from greedy.clinic import ensure_modalities_allowed, parse_modalities  # noqa: E402
from greedy.clinic_evaluator import ClinicSubsetEvaluator  # noqa: E402
from greedy.data import (  # noqa: E402
    default_analyzer_split_dir,
    default_label_file_for,
    load_field_bank,
)
from selection.cache import SQLiteCache  # noqa: E402
from selection.config import MODALITY, budget_cap_for  # noqa: E402
from selection.nested_splits import (  # noqa: E402
    OUTER_FOLD_COUNT,
    build_nested_dirs,
)
from selection.runner import run_one  # noqa: E402

RESULTS_BASE = test_results_dir("nested_lm0")
INNER_N_FOLDS = OUTER_FOLD_COUNT - 1


def parse_outer_folds(raw: str | None) -> list[int]:
    if not raw:
        return list(range(OUTER_FOLD_COUNT))
    folds = sorted({int(x.strip()) for x in raw.split(",") if x.strip()})
    for f in folds:
        if not 0 <= f < OUTER_FOLD_COUNT:
            raise ValueError(f"outer fold {f} out of range [0, {OUTER_FOLD_COUNT})")
    return folds


def run_outer_fold(dataset: str, tag: str, modality: str, fields: list[str],
                   field_indices: tuple[int, ...], bank_dir: Path, split_dir: Path,
                   nested_root: Path, label_hash: str, index_hash: str,
                   outer_fold: int, budget: int, max_epochs: int, seed: int,
                   conch_python, label_file, cache_root: Path | None = None,
                   encoding: str = "prompt", pool_identity: str = "",
                   bank_fields: list[str] | None = None,
                   extra_args: list[str] | None = None,
                   strategy_spec=None,
                   strategy_snapshot: Path | None = None,
                   strategy_inventory: Path | None = None,
                   strategy_pool: str = "formal",
                   bank_fp: str = "",
                   encoding_identity: str = "",
                   patient_identity: str = "") -> dict:
    """内层搜索 + 外层测试,返回单外层折记录。"""
    from greedy.clinic_evaluator import DEFAULT_CONCH_PYTHON

    # split 目录与 results_dir_base 会传给 evaluate.py(其 cwd = Clinic_Analyzer),
    # 相对路径必错位;此处兜底 resolve(2026-11-27 实锤教训)。
    nested_root = Path(nested_root).resolve()
    bank_dir = Path(bank_dir).resolve()
    split_dir = Path(split_dir).resolve()
    fold_root = nested_root / f"outer_{outer_fold}"
    dirs = build_nested_dirs(split_dir, nested_root / "splits")[outer_fold]
    search_base = str(fold_root / "search")
    test_base = str(fold_root / "test")
    all_fields = list(bank_fields or fields)
    extra_args = list(extra_args or [])

    # --- 内层搜索(训练患者上,4 折 CV) ---
    inner_evaluator = ClinicSubsetEvaluator(
        dataset, all_fields, None,
        field_bank_dir=bank_dir,
        work_dir=fold_root / "search" / "clinic",
        modality=modality, seed=seed,
        max_epochs=max_epochs, split_dir=dirs["inner"],
        landmark_tag=tag, conch_python=conch_python or DEFAULT_CONCH_PYTHON,
        label_file=label_file, results_dir_base=search_base,
        extra_args=extra_args,
        strategy_spec=strategy_spec, strategy_snapshot=strategy_snapshot,
        strategy_inventory=strategy_inventory, strategy_pool=strategy_pool,
    )
    cache = SQLiteCache(fold_root / "search" / "cache.sqlite")
    protocol = ("clinic_cox_converged_lbfgs_l2_0.001"
                if modality == "clinic_cox" else "mlp_snn_12")
    search_result = run_one(
        algo="A2_greedy", seed=seed, fields=fields, inner=inner_evaluator,
        output=fold_root / "search", budget=budget, cache=cache,
        fields_order=list(fields), protocol=protocol,
        dataset=dataset, landmark_tag=tag, encoding=encoding, modality=modality,
        field_indices=field_indices, stop_mode="gain_only",
        n_folds=INNER_N_FOLDS, run_id=f"{dataset}-outer{outer_fold}",
    )
    chosen = tuple(search_result.recommended_subset)
    chosen_idx = [all_fields.index(name) for name in chosen]
    (fold_root / "search" / "run_config.json").write_text(json.dumps({
        "dataset": dataset, "landmark_tag": tag, "modality": modality,
        "seed": seed, "outer_fold": outer_fold, "n_inner_folds": INNER_N_FOLDS,
        "split_dir": str(dirs["inner"].resolve()),
        "results_dir_base": search_base, "stop_mode": "gain_only",
        "budget": budget, "max_epochs": max_epochs,
        "protocol": protocol,
        "inner_only": True,
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    # --- 外层测试(训练患者上训练一次,val_f 上打分;不参与任何选择) ---
    test_evaluator = ClinicSubsetEvaluator(
        dataset, all_fields, None,
        field_bank_dir=bank_dir,
        work_dir=fold_root / "test" / "clinic",
        modality=modality, seed=seed,
        max_epochs=max_epochs, split_dir=dirs["test"],
        landmark_tag=tag, conch_python=conch_python or DEFAULT_CONCH_PYTHON,
        label_file=label_file, results_dir_base=test_base,
        extra_args=extra_args,
        strategy_spec=strategy_spec, strategy_snapshot=strategy_snapshot,
        strategy_inventory=strategy_inventory, strategy_pool=strategy_pool,
    )
    raw = test_evaluator.evaluate(chosen_idx)
    per_fold = [float(x) for x in raw.get("per_fold", ())]
    test_c = raw.get("c_index_mean")
    record = {
        "outer_fold": outer_fold,
        "candidate_fields": list(fields),
        "pool_identity": pool_identity,
        "chosen_subset": list(chosen),
        "inner_stop_reason": search_result.stop_reason,
        "inner_recommended_k": getattr(search_result, "recommended_k", None),
        "inner_best_cv_c_mean": getattr(search_result, "best_cv_c_mean", None),
        "outer_test_c_index": float(test_c) if test_c is not None else None,
        "outer_test_per_fold": per_fold,
        "inner_logical_evals": getattr(search_result, "logical_evals", None),
        "inner_physical_trains": getattr(search_result, "physical_trains", None),
        "inner_metadata": getattr(search_result, "metadata", {}),
    }
    (fold_root / "test").mkdir(parents=True, exist_ok=True)
    (fold_root / "test" / "test_result.json").write_text(
        json.dumps({**record, "split_dir": str(dirs["test"].resolve()),
                    "results_dir_base": test_base}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return record


def aggregate(dataset: str, tag: str, modality: str, seed: int, budget: int,
              max_epochs: int, records: list[dict], out: Path) -> dict:
    scores = [r["outer_test_c_index"] for r in records if r["outer_test_c_index"] is not None]
    mean = float(sum(scores) / len(scores)) if scores else None
    if scores and len(scores) > 1:
        std = float(math.sqrt(sum((x - mean) ** 2 for x in scores) / (len(scores) - 1)))
    else:
        std = None
    stability: dict[str, int] = {}
    for record in records:
        for name in record["chosen_subset"]:
            stability[name] = stability.get(name, 0) + 1
    payload = {
        "dataset": dataset, "landmark_tag": tag, "modality": modality,
        "seed": seed, "n_outer_folds": len(records),
        "outer_test_c_index_mean": mean,
        "outer_test_c_index_std": std,
        "outer_test_c_index_list": scores,
        "per_fold": records,
        "field_stability": dict(sorted(stability.items(), key=lambda kv: (-kv[1], kv[0]))),
        "budget": budget, "max_epochs": max_epochs,
        "unbiased": True,
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / "nested_result.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, default=list) + "\n",
        encoding="utf-8",
    )
    return payload


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="嵌套交叉验证字段选择(外层评估,内层搜索)")
    p.add_argument("--dataset", required=True)
    p.add_argument("--endpoint", choices=VALID_ENDPOINTS, default="OS")
    p.add_argument("--landmark_time", default="0")
    p.add_argument("--seed", default="0")
    p.add_argument("--budget_cap", type=int, default=500,
                   help="内层搜索预算上限 min(p(p+1)/2, cap);与 Test_6 同口径")
    p.add_argument("--field_bank_dir", default=None)
    p.add_argument("--inventory", type=Path, default=None,
                   help="accepted inventory directory; required unless --legacy_kept")
    p.add_argument("--pool", choices=("formal", "research"), default="formal")
    p.add_argument("--strategy", type=Path, default=None)
    p.add_argument("--snapshot", type=Path, default=None,
                   help="accepted snapshot for training-side strategy statistics")
    p.add_argument("--legacy_kept", action="store_true",
                   help="explicit legacy mode: use the old bank field list")
    p.add_argument("--splits", default=None)
    p.add_argument("--label_file", default=None)
    p.add_argument("--max_epochs", type=int, default=12)
    p.add_argument("--inner_analyzer", default=MODALITY)
    p.add_argument("--conch_python", default=None)
    p.add_argument("--outer_folds", default=None,
                   help="外层折子集,逗号分隔(默认 0,1,2,3,4;冒烟调试用)")
    p.add_argument("--out", default=None)
    p.add_argument("--workers", type=int, default=1,
                   help="占位:exp_queue job_key 兼容字段,本脚本不使用")
    return p


def main(argv=None) -> int:
    args = parser().parse_args(argv)
    endpoint = validate_endpoint_for_dataset(args.dataset, args.endpoint)
    seed = int(args.seed)
    if seed != 0:
        raise SystemExit("nested CV 只支持 seed 0(与搜索/论文臂同口径)")
    tag = require_landmark_tag(
        "no_mask" if str(args.landmark_time).lower() in {"none", "off"}
        else f"landmark_{int(args.landmark_time)}"
    )
    if tag != "landmark_0":
        raise SystemExit("nested CV 只支持 landmark_0")
    modalities = parse_modalities(args.inner_analyzer)
    ensure_modalities_allowed(args.dataset, modalities)
    modality = modalities[0]

    bank_dir = Path(args.field_bank_dir) if args.field_bank_dir else dataset_field_bank_dir(args.dataset, "prompt", tag)
    loaded = load_field_bank(bank_dir)
    encoding = loaded.get("encoding", "prompt")
    bank_index = loaded.get("index") or {}
    full_fields = list(loaded["fields"])
    from common.field_policy import StrategySpec
    from discovery.candidate_pool import (
        assert_bank_covers_pool,
        compute_field_stats,
        resolve_candidate_pool,
        resolve_or_fail,
    )
    strategy_spec = None
    if args.strategy is not None:
        strategy_spec = StrategySpec.from_dict(json.loads(Path(args.strategy).read_text(encoding="utf-8")))
    stat_rule_names = {"R3_coverage", "R4_degenerate"}
    strategy_needs_stats = bool(strategy_spec) and any(
        str(rule.get("rule") or rule.get("name") or "") in stat_rule_names
        for rule in strategy_spec.rules
    )
    if strategy_spec is None:
        pool = resolve_or_fail(args.dataset, args, bank_index=bank_index)
        base_pool = pool
    else:
        if args.inventory is None:
            raise ValueError("--strategy requires --inventory so statistics can be fitted per fold")
        base_pool_name = "research" if strategy_spec.include_management else args.pool
        base_pool = resolve_candidate_pool(
            args.dataset, inventory_dir=args.inventory, pool=base_pool_name,
        )
        if not strategy_needs_stats:
            # Non-statistical strategies (e.g. verified aliases) are fixed
            # before the folds; statistical rules are fitted per fold inside
            # ClinicSubsetEvaluator.
            pool = resolve_candidate_pool(
                args.dataset, inventory_dir=args.inventory, pool=args.pool,
                strategy=strategy_spec,
            )
            base_pool = pool
        else:
            pool = base_pool
    snapshot = None
    if args.snapshot is not None:
        from field_graph.data import load_snapshot

        snapshot_path = Path(args.snapshot)
        if not snapshot_path.is_absolute():
            from common.paths import PROJECT_ROOT

            snapshot_path = PROJECT_ROOT / snapshot_path
        snapshot = load_snapshot(snapshot_path)
    if strategy_needs_stats and snapshot is None:
        raise ValueError("--strategy with statistical rules requires --snapshot for training-side stats")

    split_dir = Path(args.splits) if args.splits else default_analyzer_split_dir(args.dataset, endpoint=endpoint)
    label_path = default_label_file_for(args.dataset, label_file=args.label_file, endpoint=endpoint)
    if label_path is None:
        raise FileNotFoundError(f"{args.dataset}: {endpoint} label file is missing")
    effective_label_file = args.label_file or (str(label_path) if endpoint == "PFI" else None)

    # 必须 resolve:内层 split 目录与 results_dir_base 都从 out 派生,而 evaluate.py
    # 的 cwd 是 Clinic_Analyzer——相对路径会在孙进程里错位(2026-11-27 实锤:全评估 exit 1)。
    results_base = RESULTS_BASE if endpoint == "OS" else endpoint_results_root(endpoint) / "nested_lm0"
    out = (Path(args.out) if args.out else results_base / "search" / args.dataset).resolve()
    nested_root = out
    outer_folds = parse_outer_folds(args.outer_folds)

    # 划分预检(纯 pandas):任何训练开始前验证分区假设,失败即停不浪费 GPU。
    from selection.nested_splits import read_fold_sets
    fold_sets = read_fold_sets(split_dir)
    all_patients = set().union(*(f['val'] for f in fold_sets))
    print(f"[nested] {args.dataset} partition OK: "
          f"n_patients={len(all_patients)} "
          f"val_sizes={[len(f['val']) for f in fold_sets]}", flush=True)

    records = []
    fold_pools = []
    last_budget = budget_cap_for(len(base_pool.fields) if base_pool is not None else len(full_fields), args.budget_cap)
    for f in outer_folds:
        pool_f = base_pool
        fields_f = list(pool_f.fields) if pool_f is not None else list(full_fields)
        field_indices_f = tuple(full_fields.index(field) for field in fields_f)
        if pool_f is not None:
            assert_bank_covers_pool(bank_index, fields_f)
        pool_identity_f = args.pool if pool_f is not None else "legacy"
        management_args = (
            ["--allow_management_fields"]
            if (pool_f is not None and pool_f.research_diagnostic)
            or (strategy_spec is not None and strategy_spec.include_management)
            else []
        )
        budget_f = budget_cap_for(len(fields_f), args.budget_cap)
        last_budget = budget_f
        fold_pools.append({
            "outer_fold": f,
            "pool_identity": pool_identity_f,
            "fields": fields_f,
            "declared_management": list(pool_f.declared_management) if pool_f else [],
            "strategy_fitted": strategy_needs_stats,
        })
        print(f"[nested] {args.dataset} outer fold {f}: inner search start "
              f"(candidates={len(fields_f)})", flush=True)
        record = run_outer_fold(
            args.dataset, tag, modality, fields_f, field_indices_f, bank_dir, split_dir,
            nested_root, "", "", f, budget_f, args.max_epochs, seed,
            args.conch_python, effective_label_file,
            encoding=encoding, pool_identity=pool_identity_f, bank_fields=full_fields,
            extra_args=management_args,
            strategy_spec=strategy_spec if strategy_needs_stats else None,
            strategy_snapshot=args.snapshot if strategy_needs_stats else None,
            strategy_inventory=args.inventory if strategy_needs_stats else None,
            strategy_pool=args.pool,
        )
        record["pool_identity"] = pool_identity_f
        record["declared_management"] = list(pool_f.declared_management) if pool_f else []
        records.append(record)
        print(f"[nested] {args.dataset} outer fold {f}: "
              f"chosen={record['chosen_subset']} outer_c={record['outer_test_c_index']}",
              flush=True)
    payload = aggregate(args.dataset, tag, modality, seed, last_budget, args.max_epochs,
                        records, out)
    (out / "run_config.json").write_text(json.dumps({
        "dataset": args.dataset, "landmark_tag": tag, "modality": modality,
        "seed": seed, "split_dir": str(split_dir.resolve()),
        "budget_cap": args.budget_cap, "effective_budget": last_budget,
        "max_epochs": args.max_epochs, "outer_folds": outer_folds,
        "nested": True, "endpoint": endpoint,
        "pool_fields": list(base_pool.fields) if base_pool is not None else list(full_fields),
        "inventory_dir": str(args.inventory) if args.inventory else "",
        "pool": args.pool if base_pool is not None else "legacy",
        "strategy": str(args.strategy) if args.strategy else "",
        "fold_pools": fold_pools,
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=2, default=list))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
