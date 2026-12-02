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

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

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
    "survpg_f",
    "survp_f",
    "survg_f",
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


def enforce_field_policy(fields: list[str], *, allow_management: bool = False) -> dict[str, str]:
    """Check the fields actually fed to a model against the authoritative table.

    Formal training (default) accepts only D/P.  A research diagnostic run may
    pass ``allow_management=True`` to admit M after explicit declaration.  O is
    always rejected.  Unclassified fields are rejected, never guessed.
    """
    from field_graph.data import _AUXILIARY_FIELDS, _classification_candidates, authoritative_categories

    authority = authoritative_categories()
    categories: dict[str, str] = {}
    for field in fields:
        category = next((authority[key] for key in _classification_candidates(field, {}) if key in authority), None)
        if category is None and field in _AUXILIARY_FIELDS:
            category = "M"
        if category is None:
            raise ValueError(f"field is absent from authoritative classification: {field}")
        categories[field] = category
    bad = {
        field: category for field, category in categories.items()
        if category not in {"D", "P"} and not (allow_management and category == "M")
    }
    if bad:
        raise ValueError(
            f"formal training rejects non-D/P fields: {bad}; "
            "O is always rejected and M requires an explicit research-diagnostic declaration"
        )
    return categories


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
        "--field_full",
        action="store_true",
        help="Use ALL bank fields (full arms); no field list needed, resolved at train time.",
    )
    parser.add_argument(
        "--field_joint",
        action="store_true",
        help="Joint-paragraph bank (joint arms): matrix rows = paragraph tokens, no row slicing; "
        "field list in bank index is provenance only.",
    )
    parser.add_argument(
        "--allow_management_fields",
        action="store_true",
        help="Research diagnostic only: explicitly allow M management fields. O is always rejected.",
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


def resolve_field_indices(clinic_dir, field_template=None, field_greedy=None, field_full=False, field_joint=False, bank_fp=None, allow_management_fields=False):
    """名单 ∩ bank 字段 → (位号, 保留字段, 指纹);无字段名单 → (None, None, None)。

    field_full = 全字段臂(bank 全部字段,不做选择)。
    field_joint = 整段臂(矩阵全行 = 段落 token,不做行切片;bank 字段名单仅作溯源)。
    与 src/manual_pipeline/arm_names.py 的 enqueue 侧实现同语义；实际字段的
    D/P 检查复用 projects/src/field_graph.data 的权威分类映射。指纹不一致 =
    明确失败(bank 已重建)。
    """
    index_path = _bank_index_path(clinic_dir)
    if not index_path.exists():
        raise FileNotFoundError(
            f"cannot confirm the actual model fields: bank field_index missing: {index_path}"
        )
    bank_fields = [str(f) for f in json.loads(index_path.read_text(encoding="utf-8"))["fields"]]
    fp = _bank_fingerprint(bank_fields)
    if bank_fp and bank_fp != fp:
        raise SystemExit(
            f"[evaluate] bank 指纹不一致: conf={bank_fp} disk={fp} "
            f"({index_path})——bank 已重建,请重新 enqueue"
        )
    if not field_template and not field_greedy and not field_full and not field_joint:
        enforce_field_policy(bank_fields, allow_management=allow_management_fields)
        return None, bank_fields, fp
    if field_joint:
        fields = [str(f) for f in bank_fields]
        enforce_field_policy(fields, allow_management=allow_management_fields)
        return None, fields, fp
    if field_full:
        wanted = [str(f) for f in bank_fields]
    elif field_template:
        wanted = [str(f) for f in json.loads(Path(field_template).read_text(encoding="utf-8"))["fields"]]
    else:
        payload = json.loads(Path(field_greedy).read_text(encoding="utf-8"))
        wanted = [str(f) for f in (payload.get("recommended_subset") or [])]
    missing = [field for field in wanted if field not in bank_fields]
    if missing:
        raise ValueError(
            f"requested field list is not fully covered by the encoded bank; "
            f"missing {len(missing)} fields: {missing}"
        )
    keep = list(wanted)
    enforce_field_policy(keep, allow_management=allow_management_fields)
    idx = [bank_fields.index(f) for f in keep]
    return idx, keep, fp


def write_field_resolution(results_dir, *, indices, fields, bank_fp, field_template, field_greedy, field_full=False, field_joint=False,
                           allow_management_fields=False):
    path = Path(results_dir)
    path.mkdir(parents=True, exist_ok=True)
    (path / "field_resolution.json").write_text(
        json.dumps(
            {
                "field_idx": list(indices or []),
                "fields": list(fields or []),
                "field_categories": enforce_field_policy(
                    list(fields or []), allow_management=allow_management_fields
                ) if fields else {},
                "field_policy": "research_diagnostic_allow_management" if allow_management_fields else "formal_dp_only",
                "bank_fp": bank_fp,
                "field_template": field_template,
                "field_greedy": field_greedy,
                "field_full": bool(field_full),
                "field_joint": bool(field_joint),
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
    field_full: bool = False,
    field_joint: bool = False,
    bank_fp: str | None = None,
    allow_management_fields: bool = False,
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
        clinic_dir,
        field_template=field_template,
        field_greedy=field_greedy,
        field_full=field_full,
        field_joint=field_joint,
        bank_fp=bank_fp,
        allow_management_fields=allow_management_fields,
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
    if fp is not None:
        write_field_resolution(
            args.results_dir,
            indices=indices,
            fields=fields,
            bank_fp=fp,
            field_template=field_template,
            field_greedy=field_greedy,
            field_full=field_full,
            field_joint=field_joint,
            allow_management_fields=allow_management_fields,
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
            field_full=bool(ns.field_full),
            field_joint=bool(ns.field_joint),
            bank_fp=ns.bank_fp,
            allow_management_fields=bool(ns.allow_management_fields),
        )
        print(f"[evaluate] done modality={modality} results_dir={results_dir}")
    print(f"[evaluate] finished in {timer() - start:.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main_cli())
