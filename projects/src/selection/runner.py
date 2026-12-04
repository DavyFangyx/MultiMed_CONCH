from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from common.paths import dataset_univariate_results_dir, test_results_dir

from .config import MODALITY, N_FOLDS, parse_seeds, budget_cap_for, STOP_MODES, DEFAULT_STOP_MODE
from .evaluator import Evaluator
from .cache import SQLiteCache
from .references import A0Full, A0bTopK, load_univariate_rows
from .search import (AntColonySearcher, AnnealingSearcher, BeamSearcher,
                     ExhaustiveSearcher, GeneticSearcher, GreedySearcher,
                     RandomSearcher, SEASNoEISearcher, SEASNoIntSearcher,
                     SEASNoSemSearcher, SEASSearcher)
from .search.exhaustive import ANCHOR_TIMING_DATASETS, anchor_fields, timing_probe
from .search.seas import load_or_encode_field_semantics


SEARCHERS = {s.name: s for s in (RandomSearcher, GreedySearcher, BeamSearcher,
                                  AnnealingSearcher, GeneticSearcher, AntColonySearcher,
                                  SEASSearcher, SEASNoSemSearcher, SEASNoIntSearcher,
                                  SEASNoEISearcher, ExhaustiveSearcher)}
REFERENCE_ALGOS = ("A0_full", "A0b_topk")  # 参考线,不参与预算竞争(Test_6 口径)


def _univariate_paths(dataset, landmark_tag, seed, modality, csv_path=None, config_path=None):
    # 2026-10-14 口径:单字段先验根 = results/single_lm0/univariate/(paths.py
    # dataset_univariate_results_dir 同款);旧 Test_1a/arm_t0 布局已归档,不再作为默认。
    root = dataset_univariate_results_dir(dataset, "prompt", landmark_tag) / modality
    from common.patient_set import endpoint_for_dataset, endpoint_results_root

    if endpoint_for_dataset(dataset) == "PFI":
        root = endpoint_results_root("PFI") / "univariate" / "prompt" / landmark_tag / dataset / modality
    if int(seed) != 0:
        root = root / f"seed_{seed}"
    return Path(csv_path) if csv_path else root / "field_cindex.csv", Path(config_path) if config_path else root / "run_config.json"


def _parse_folds(value):
    raw = json.loads(value) if isinstance(value, str) else value
    folds = tuple(float(item) for item in raw)
    if len(folds) != 5:
        raise ValueError("univariate result must contain five folds")
    return folds


def load_univariate_prior(dataset, landmark_tag, seed, fields, split_dir, *,
                          csv_path=None, config_path=None, expected_modality="mlp_clinic_flatten"):
    table, config = _univariate_paths(dataset, landmark_tag, seed, expected_modality, csv_path, config_path)
    if not table.exists() or not config.exists():
        raise FileNotFoundError(
            f"missing seed {seed} univariate prior ({table}); run the existing univariate evaluator first"
        )
    rows = load_univariate_rows(
        table, expected_fields=fields, run_config_path=config, expected_seed=seed,
        expected_modality=expected_modality,
    )
    run_config = json.loads(config.read_text(encoding="utf-8"))
    configured_split = run_config.get("split_dir")
    if configured_split and Path(configured_split).resolve() != Path(split_dir).resolve():
        raise ValueError("univariate split directory does not match the current E2 instance")
    by_field = {str(row["field"]): row for row in rows}
    scores = tuple(float(by_field[field]["c_index_mean"]) for field in fields)
    folds = tuple(_parse_folds(by_field[field]["per_fold"]) for field in fields)
    return rows, scores, folds


def run_one(*, algo, seed, fields, inner, output=None, budget=None, cache=None,
            field_index_hash="", split_hashes=(), train_args_hash="", label_hash="",
            pool_identity="", bank_fp="", encoding_identity="", patient_identity="",
            fields_order=None, protocol="", dataset="", landmark_tag="", encoding="prompt",
            modality=MODALITY,
            univariate_scores=None, univariate_folds=None, univariate_rows=None,
            semantic_embeddings=None, field_indices=None, stop_mode=DEFAULT_STOP_MODE,
            n_folds=N_FOLDS, run_id=None):
    started = time.perf_counter()
    ev = Evaluator(inner, fields, seed=seed, budget=budget,
                   cache=cache, field_index_hash=field_index_hash, split_hashes=split_hashes,
                   train_args_hash=train_args_hash, label_hash=label_hash,
                   pool_identity=pool_identity, bank_fp=bank_fp,
                   encoding_identity=encoding_identity, patient_identity=patient_identity,
                   fields_order=fields_order, protocol=protocol,
                   dataset=dataset, landmark_tag=landmark_tag, encoding=encoding,
                   modality=modality,
                   run_id=run_id or f"{getattr(inner, 'dataset', '')}-{seed}", algorithm=algo,
                   jsonl_path=Path(output) / "evaluations.jsonl" if output else None,
                   field_indices=field_indices, n_folds=n_folds)
    if univariate_scores is not None:
        ev.univariate_scores = tuple(univariate_scores)
    if univariate_folds is not None:
        ev.univariate_folds = tuple(tuple(row) for row in univariate_folds)
    if semantic_embeddings is not None:
        ev.semantic_embeddings = np.asarray(semantic_embeddings)
    if algo == "A0_full":
        searcher = A0Full()
    elif algo == "A0b_topk":
        searcher = A0bTopK(univariate_rows or [])
    elif algo == "A2_greedy":
        searcher = SEARCHERS[algo](stop_mode=stop_mode)
    else:
        searcher = SEARCHERS[algo]()
    result = searcher.run(ev, tuple(fields), np.random.default_rng(seed))
    if output:
        out = Path(output); out.mkdir(parents=True, exist_ok=True)
        recommended = ev._seen.get(frozenset(result.recommended_subset))
        payload = dict(result.__dict__)
        payload.update({
            "recommended_cv_c_mean": recommended.cv_c_mean if recommended else (0.5 if not result.recommended_subset else None),
            "recommended_cv_folds": list(recommended.cv_folds) if recommended else ([0.5] * n_folds if not result.recommended_subset else []),
            "recommended_k": len(result.recommended_subset),
            "cache_hits": ev.cache_hits,
            "failure_count": ev.failures,
            "wall_ms": int((time.perf_counter() - started) * 1000),
            "stop_mode": stop_mode,
        })
        (out / "result.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=list) + "\n", encoding="utf-8")
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description="E2 subset selection")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--landmark_time", required=True, help="none or non-negative integer days")
    parser.add_argument("--algo", required=True, choices=sorted((*SEARCHERS, *REFERENCE_ALGOS, "ANCHOR_TIMING")))
    parser.add_argument("--stop_mode", default=DEFAULT_STOP_MODE, choices=STOP_MODES,
                        help="A2_greedy 停止标准:sig=Wilcoxon 显著 + gain(原口径) / gain_only=仅 gain(D4 修订 2026-10-04)")
    parser.add_argument("--budget_cap", type=int, default=None,
                        help="Test_6 截断预算上限 min(p(p+1)/2, cap);默认无上限(原全预算口径)")
    parser.add_argument("--seed", default="0")
    parser.add_argument("--endpoint", default="OS", choices=("OS", "PFI"),
                        help="生存终点配置；默认 OS。PFI 使用隔离的 CDR 标签与 splits。")
    parser.add_argument("--field_bank_dir", default=None)
    parser.add_argument("--inventory", type=Path, default=None,
                        help="accepted inventory directory; required unless --legacy_kept")
    parser.add_argument("--pool", choices=("formal", "research"), default="formal")
    parser.add_argument("--strategy", type=Path, default=None,
                        help="declared strategy JSON for the candidate pool")
    parser.add_argument("--snapshot", type=Path, default=None,
                        help="accepted snapshot for training-side strategy statistics")
    parser.add_argument("--legacy_kept", action="store_true",
                        help="explicit legacy mode: use the old bank field list")
    parser.add_argument("--splits", default=None)
    parser.add_argument("--label_file", default=None, help="覆盖默认 label 文件(如 CDR-PFI 标签)")
    parser.add_argument(
        "--results_dir",
        default=None,
        help="内层 evaluate.py 结果根目录(如 CDR 隔离根 results_cdr_pfi);"
        "缺省沿用旧 results/,reuse 机制会命中旧标签结果",
    )
    parser.add_argument("--out", default=None)
    # 统一口径(2026-10-09 用户拍板):全链 max_epochs=12,与 cindex 链 defaults.conf MAX_EPOCHS=12 对齐;
    # 显式传参而非依赖 evaluate.py 默认(20),防止两链训练配置漂移。
    parser.add_argument("--max_epochs", type=int, default=12)
    parser.add_argument("--inner_analyzer", default=MODALITY,
                        help="E2 内层 Clinic Analyzer，逗号分隔；每个 analyzer 独立成结果目录。例如 mlp_clinic_flatten 或 clinic_cox")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--univariate_csv", default=None)
    parser.add_argument("--univariate_config", default=None)
    parser.add_argument("--semantic_embeddings", default=None, help="Optional precomputed field semantic .npy")
    parser.add_argument("--conch_ckpt", default=None)
    parser.add_argument("--conch_python", default=None)
    parser.add_argument("--semantic_batch_size", type=int, default=64)
    parser.add_argument("--anchor_p", type=int, default=None, help="Run seed 0 in the ANCHOR top-univariate field space (8-15)")
    args = parser.parse_args(argv)
    from common.paths import (DEFAULT_CKPT, DEFAULT_GDC_CLINICAL_DICTIONARY,
                              dataset_field_bank_dir, dataset_field_bank_template_dir)
    from greedy.clinic_evaluator import DEFAULT_CONCH_PYTHON, ClinicSubsetEvaluator
    from greedy.clinic import ensure_modalities_allowed, parse_modalities
    from greedy.data import load_field_bank, default_analyzer_split_dir
    from common.paths import require_landmark_tag
    from common.patient_set import endpoint_results_root, validate_endpoint_for_dataset

    endpoint = validate_endpoint_for_dataset(args.dataset, args.endpoint)
    search_root = test_results_dir("Test_3_search")
    if endpoint == "PFI":
        search_root = endpoint_results_root(endpoint) / "Test_3_search"

    tag = require_landmark_tag("no_mask" if str(args.landmark_time).lower() in {"none", "off"} else f"landmark_{int(args.landmark_time)}")
    modalities = parse_modalities(args.inner_analyzer)
    ensure_modalities_allowed(args.dataset, modalities)
    bank_dir = Path(args.field_bank_dir) if args.field_bank_dir else dataset_field_bank_dir(args.dataset, "prompt", tag)
    loaded = load_field_bank(bank_dir)
    encoding = loaded["encoding"]
    from discovery.candidate_pool import resolve_candidate_pool, resolve_or_fail

    strategy_spec = None
    strategy_needs_stats = False
    if args.strategy is not None:
        from common.field_policy import StrategySpec

        strategy_spec = StrategySpec.from_dict(json.loads(Path(args.strategy).read_text(encoding="utf-8")))
        strategy_needs_stats = any(
            str(rule.get("rule") or rule.get("name") or "") in {"R3_coverage", "R4_degenerate"}
            for rule in strategy_spec.rules
        )
    if strategy_needs_stats:
        if args.snapshot is None:
            raise ValueError("statistical strategy in search requires --snapshot for per-fold stats")
        if args.inventory is None:
            raise ValueError("statistical strategy in search requires --inventory")
        base_pool_name = "research" if strategy_spec.include_management else args.pool
        pool = resolve_candidate_pool(args.dataset, inventory_dir=args.inventory, pool=base_pool_name)
        fields = tuple(pool.fields)
    else:
        pool = resolve_or_fail(args.dataset, args, bank_index=loaded.get("index") or {})
        fields = tuple(pool.fields) if pool is not None else tuple(loaded["fields"])
    full_fields = tuple(loaded["fields"])
    management_args = (
        ["--allow_management_fields"]
        if (pool is not None and pool.research_diagnostic)
        or (strategy_spec is not None and strategy_spec.include_management)
        else []
    )
    split_dir = Path(args.splits) if args.splits else default_analyzer_split_dir(args.dataset, endpoint=endpoint)
    seeds = parse_seeds(args.seed)
    if args.algo == "ANCHOR_TIMING" and (seeds != [0] or args.dataset not in ANCHOR_TIMING_DATASETS):
        parser.error("ANCHOR_TIMING requires --seed 0 and one of TCGA-BRCA, TCGA-LGG, TCGA-CHOL")
    if args.algo == "ANCHOR" and seeds != [0]:
        parser.error("ANCHOR only supports --seed 0")
    if args.anchor_p is not None and seeds != [0]:
        parser.error("restricted ANCHOR-space comparisons only support --seed 0")
    needs_prior = ((args.algo in SEARCHERS and bool(getattr(SEARCHERS[args.algo], "uses_univariate_prior", False)))
                   or args.algo in {"ANCHOR", "A0b_topk"} or args.anchor_p is not None)
    prior_by_seed = {}
    if needs_prior:
        for modality in modalities:
            for seed in seeds:
                prior_by_seed[(modality, seed)] = load_univariate_prior(
                    args.dataset, tag, seed, fields, split_dir,
                    csv_path=args.univariate_csv, config_path=args.univariate_config,
                    expected_modality=modality,
                )
    if args.algo == "ANCHOR" and args.anchor_p is None:
        parser.error("ANCHOR requires --anchor_p in [8, 15], chosen by the timing plan")
    if args.anchor_p is not None:
        if not 8 <= args.anchor_p <= 15:
            parser.error("ANCHOR requires --anchor_p in [8, 15], chosen by the timing plan")
        fields_by_modality = {
            modality: anchor_fields(fields, prior_by_seed[(modality, 0)][0], args.anchor_p)
            for modality in modalities
        }
    else:
        fields_by_modality = {modality: fields for modality in modalities}
    if args.out:
        base_root = Path(args.out)
    elif args.algo == "ANCHOR_TIMING":
        base_root = search_root / "timing" / args.dataset / tag
    elif args.anchor_p is not None and args.algo != "ANCHOR":
        base_root = search_root / "anchor" / "prompt" / tag / args.dataset / args.algo
    else:
        base_root = search_root / "prompt" / tag / args.dataset / args.algo
    from greedy.data import default_label_file_for
    label_path = default_label_file_for(args.dataset, label_file=args.label_file, endpoint=endpoint)
    if label_path is None:
        raise FileNotFoundError(f"{args.dataset}: {endpoint} label file is missing")
    results_dir_base = args.results_dir or (
        str(endpoint_results_root(endpoint)) if endpoint != "OS" else None
    )
    for modality in modalities:
        protocol = ("clinic_cox_converged_lbfgs_l2_0.001"
                    if modality == "clinic_cox" else "mlp_snn_12")
        base = base_root / modality
        fields = fields_by_modality[modality]
        field_indices = tuple(full_fields.index(field) for field in fields)
        semantic = None
        if args.algo in {"SEAS", "SEAS-no-ei"}:
            if args.semantic_embeddings:
                semantic = np.load(args.semantic_embeddings)
            else:
                semantic_root = (test_results_dir("greedy_lm0/semantics") / "anchor" / "prompt" if args.anchor_p is not None
                                 else test_results_dir("greedy_lm0/semantics") / "prompt")
                cache_name = f"field_semantics__{modality}.npy" if args.anchor_p is not None else "field_semantics.npy"
                semantic = load_or_encode_field_semantics(
                    fields,
                    template_csv=dataset_field_bank_template_dir(args.dataset, tag) / "FIELD_BANK.csv",
                    dictionary_csv=DEFAULT_GDC_CLINICAL_DICTIONARY,
                    checkpoint=args.conch_ckpt or DEFAULT_CKPT,
                    cache_path=semantic_root / tag / args.dataset / cache_name,
                    batch_size=args.semantic_batch_size,
                    python_executable=args.conch_python or DEFAULT_CONCH_PYTHON,
                    load_only=True,
                )
        elif args.algo in {"SEAS-no-sem", "SEAS-no-int"}:
            semantic = np.zeros((len(fields), 1), dtype=float)
        for seed in seeds:
            out = base / f"seed_{seed}"
            cache = SQLiteCache(out / "cache.sqlite")
            inner = ClinicSubsetEvaluator(args.dataset, list(full_fields), None, field_bank_dir=bank_dir,
                                          work_dir=out / "clinic", modality=modality, seed=seed,
                                          max_epochs=args.max_epochs, split_dir=split_dir,
                                          landmark_tag=tag, conch_python=args.conch_python,
                                          label_file=str(label_path) if label_path else None,
                                          results_dir_base=results_dir_base,
                                          extra_args=list(management_args),
                                          strategy_spec=strategy_spec if strategy_needs_stats else None,
                                          strategy_snapshot=args.snapshot if strategy_needs_stats else None,
                                          strategy_inventory=args.inventory if strategy_needs_stats else None,
                                          strategy_pool=args.pool)
            if args.algo == "ANCHOR_TIMING":
                timing_evaluator = Evaluator(
                    inner, fields, seed=0, budget=budget_for(len(fields)), cache=cache,
                    fields_order=list(fields), protocol=protocol,
                    dataset=args.dataset, landmark_tag=tag, modality=modality,
                    run_id=f"timing-{args.dataset}-{tag}", algorithm=args.algo,
                    jsonl_path=out / "evaluations.jsonl", field_indices=field_indices,
                )
                payload = timing_probe(timing_evaluator, fields, np.random.default_rng(0), n_uncached=20)
                payload.update({"dataset": args.dataset, "landmark_tag": tag, "modality": modality})
                out.mkdir(parents=True, exist_ok=True)
                (out / "timing.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
                print(json.dumps(payload))
                if not payload["complete"]:
                    raise RuntimeError(
                        f"ANCHOR_TIMING collected {payload['measured_uncached']}/"
                        f"{payload['requested_uncached']} successful uncached evaluations; "
                        f"see {out / 'evaluations.jsonl'}"
                    )
                continue
            prior = prior_by_seed.get((modality, seed))
            if prior and args.anchor_p is not None:
                by_field = {str(row["field"]): row for row in prior[0]}
                scores = tuple(float(by_field[field]["c_index_mean"]) for field in fields)
                folds = tuple(_parse_folds(by_field[field]["per_fold"]) for field in fields)
            else:
                scores, folds = (prior[1], prior[2]) if prior else (None, None)
            a0b_rows = prior[0] if (prior and args.algo == "A0b_topk") else None
            run_budget = 2 ** len(fields) - 1 if args.algo == "ANCHOR" else budget_cap_for(len(fields), args.budget_cap)
            result = run_one(algo=args.algo, seed=seed, fields=fields, inner=inner,
                             output=out, budget=run_budget, cache=cache,
                             fields_order=list(fields), protocol=protocol,
                             dataset=args.dataset, landmark_tag=tag, encoding=encoding, modality=modality,
                             univariate_scores=scores, univariate_folds=folds,
                             univariate_rows=a0b_rows,
                             semantic_embeddings=semantic, field_indices=field_indices,
                             stop_mode=args.stop_mode)
            (out / "run_config.json").write_text(json.dumps({"dataset": args.dataset, "landmark_tag": tag,
                "encoding": encoding, "modality": modality, "seed": seed, "val_equals_test": True,
                "fields": list(fields), "split_dir": str(split_dir.resolve()),
                "pool_fields": list(fields),
                "protocol": protocol,
                "inventory_dir": str(args.inventory) if args.inventory else "",
                "pool": args.pool if pool is not None else "legacy",
                "strategy": str(args.strategy) if args.strategy else "",
                "restricted_anchor": args.anchor_p is not None,
                "p_anchor": args.anchor_p, "stop_mode": args.stop_mode,
                "budget_cap": args.budget_cap, "effective_budget": run_budget,
                "endpoint": endpoint},
                ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            print(json.dumps(result.__dict__, ensure_ascii=False, default=list))
        if args.algo == "ANCHOR_TIMING":
            continue
        from .report import write_algorithm_aggregate
        write_algorithm_aggregate(base)


if __name__ == "__main__":
    main()
