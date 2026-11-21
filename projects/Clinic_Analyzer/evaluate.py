#!/usr/bin/env python3
"""Thin Clinic Analyzer entry: evaluate one clinic_dir with one or more modalities.

训练时索引(2026-10-13 拍板):clinic_dir 可指向 field bank 的 embeddings/pt;
--field_template/--field_greedy 给出字段名单来源,本入口现场解析
名单 ∩ bank 字段 → 位号 → --field_idx 透传 analyzer 选列。不物化切片文件。
解析结果与 bank 指纹写 {results_dir}/field_resolution.json 留痕。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from timeit import default_timer as timer

from dataset_deployment.registry import ensure_modalities_allowed, resolve_clinic_eval_job

DEFAULT_EXP_GROUP = "encode_eval"
ANALYZER_MODALITIES = {
    "mlp_clinic_mean",
    "mlp_clinic_flatten",
    "snn_clinic_mean",
    "snn_clinic_flatten",
    "clinic_cox",
    "survgc_f",
    "survpc_f",
    "survpgc_f",
    "hgcn",
}


def parse_modalities(raw: str) -> list[str]:
    modalities = [item.strip() for item in raw.split(",") if item.strip()]
    if not modalities:
        raise ValueError("modality is empty")

    unknown = [item for item in modalities if item not in ANALYZER_MODALITIES]
    if unknown:
        valid = ", ".join(sorted(ANALYZER_MODALITIES))
        raise ValueError(f"unsupported modality: {unknown}. expected one of: {valid}")
    return modalities


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate a generated clinic embedding directory."
    )
    parser.add_argument(
        "--clinic_dir",
        required=True,
        help="Path to a clinic embedding pt dir under outputs/{dataset}/field_bank, greedy, schemes, or A_manual.",
    )
    parser.add_argument(
        "--modality",
        required=True,
        help="One modality, or a comma-separated list such as mlp_clinic_mean,mlp_clinic_flatten.",
    )
    parser.add_argument(
        "--exp_group",
        default=DEFAULT_EXP_GROUP,
        help=f"Results group under results/ (default: {DEFAULT_EXP_GROUP}).",
    )
    parser.add_argument(
        "--run_name",
        default=None,
        help="Override the run_name inferred from clinic_dir (default: {study}__{scheme}).",
    )
    parser.add_argument(
        "--field_template",
        default=None,
        help="Fields.json template (work arms); resolved against the bank at train time.",
    )
    parser.add_argument(
        "--field_greedy",
        default=None,
        help="Search result.json (reach arms); recommended_subset resolved at train time.",
    )
    parser.add_argument(
        "--bank_fp",
        default=None,
        help="Expected bank fingerprint (sha256 of field list, first 16); mismatch fails loudly.",
    )
    return parser


def _bank_index_path(clinic_dir: str) -> Path:
    """bank 的 field_index.json = clinic_dir(embeddings/pt)上两级。"""
    return Path(clinic_dir).parent.parent / "field_index.json"


def _bank_fingerprint(fields: list[str]) -> str:
    blob = json.dumps(list(fields), ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]


def resolve_field_indices(clinic_dir, field_template=None, field_greedy=None, bank_fp=None):
    """名单 ∩ bank 字段 → (位号, 保留字段, 指纹);无字段名单 → (None, None, None)。

    与 src/manual_pipeline/arm_names.py 的 enqueue 侧实现同语义(fork 边界:
    本文件不 import projects/src)。指纹不一致 = 明确失败(bank 已重建)。
    """
    if not field_template and not field_greedy:
        return None, None, None
    index_path = _bank_index_path(clinic_dir)
    if not index_path.exists():
        raise FileNotFoundError(f"bank field_index 缺失: {index_path}")
    bank_fields = json.loads(index_path.read_text(encoding="utf-8"))["fields"]
    fp = _bank_fingerprint(bank_fields)
    if bank_fp and bank_fp != fp:
        raise SystemExit(
            f"[evaluate] bank 指纹不一致: conf={bank_fp} disk={fp} "
            f"({index_path})——bank 已重建,请重新 enqueue"
        )
    if field_template:
        wanted = [str(f) for f in json.loads(Path(field_template).read_text(encoding="utf-8"))["fields"]]
    else:
        payload = json.loads(Path(field_greedy).read_text(encoding="utf-8"))
        wanted = [str(f) for f in (payload.get("recommended_subset") or [])]
    keep = [f for f in wanted if f in bank_fields]
    idx = [bank_fields.index(f) for f in keep]
    return idx, keep, fp


def write_field_resolution(results_dir, *, indices, fields, bank_fp, field_template, field_greedy):
    path = Path(results_dir)
    path.mkdir(parents=True, exist_ok=True)
    (path / "field_resolution.json").write_text(
        json.dumps(
            {
                "field_idx": list(indices or []),
                "fields": list(fields or []),
                "bank_fp": bank_fp,
                "field_template": field_template,
                "field_greedy": field_greedy,
            },
            ensure_ascii=False,
            indent=2,
        ) + "\n",
        encoding="utf-8",
    )


def _option_value(argv: list[str], flag: str) -> str | None:
    if flag not in argv:
        return None
    index = argv.index(flag)
    if index + 1 >= len(argv):
        return None
    return argv[index + 1]


def run_one(
    clinic_dir: str,
    study: str,
    run_name: str,
    modality: str,
    exp_group: str,
    extra_argv: list[str] | None = None,
    field_template: str | None = None,
    field_greedy: str | None = None,
    bank_fp: str | None = None,
) -> Path:
    from datasets.dataset_survival import SurvivalDatasetFactory
    from main import _write_filter_log, main
    from utils.general_utils import _prepare_for_experiment
    from utils.process_args import _process_args

    extra_argv = list(extra_argv or [])
    extra_study = _option_value(extra_argv, "--study")
    if extra_study and extra_study != study:
        raise ValueError(
            f"--study={extra_study} does not match clinic_dir study={study}"
        )

    indices, fields, fp = resolve_field_indices(
        clinic_dir, field_template=field_template, field_greedy=field_greedy, bank_fp=bank_fp
    )
    if indices is not None:
        extra_argv.extend(["--field_idx", ",".join(str(i) for i in indices)])

    argv = extra_argv + [
        "--study", study,
        "--clinic_dir", clinic_dir,
        "--modality", modality,
        "--exp_group", exp_group,
        "--run_name", run_name,
    ]
    args = _process_args(argv)
    args = _prepare_for_experiment(args)
    if indices is not None:
        write_field_resolution(
            args.results_dir,
            indices=indices,
            fields=fields,
            bank_fp=fp,
            field_template=field_template,
            field_greedy=field_greedy,
        )
    args.dataset_factory = SurvivalDatasetFactory(
        study=args.study,
        label_file=args.label_file,
        omics_dir=args.omics_dir,
        data_dir=args.data_root_dir,
        clinical_file=args.clinical_file,
        seed=args.seed,
        print_info=True,
        n_bins=args.n_classes,
        label_col=args.label_col,
        eps=1e-6,
        num_patches=args.num_patches,
        type_of_pathway=args.type_of_path,
        modality=args.modality,
        gene_dir=args.gene_dir,
    )
    _write_filter_log(args)
    main(args)
    return Path(args.results_dir)


def main_cli(argv=None) -> int:
    parser = build_parser()
    ns, extra_argv = parser.parse_known_args(argv)
    job = resolve_clinic_eval_job(ns.clinic_dir)
    modalities = parse_modalities(ns.modality)
    ensure_modalities_allowed(str(job["study"]), modalities)
    clinic_dir = str(job["clinic_dir"])
    run_name = ns.run_name or str(job["run_name"])

    print(f"[evaluate] clinic_dir={clinic_dir}")
    print(f"[evaluate] study={job['study']} scheme={job['scheme']} run_name={run_name}")
    print(f"[evaluate] modalities={','.join(modalities)}")
    if extra_argv:
        print(f"[evaluate] extra_args={' '.join(extra_argv)}")

    start = timer()
    for modality in modalities:
        print(f"[evaluate] start modality={modality}")
        results_dir = run_one(
            clinic_dir=clinic_dir,
            study=str(job["study"]),
            run_name=run_name,
            modality=modality,
            exp_group=ns.exp_group,
            extra_argv=extra_argv,
            field_template=ns.field_template,
            field_greedy=ns.field_greedy,
            bank_fp=ns.bank_fp,
        )
        print(f"[evaluate] done modality={modality} results_dir={results_dir}")
    print(f"[evaluate] finished in {timer() - start:.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main_cli())
