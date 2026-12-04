"""Enqueue A_manual embeddings into Clinic_Analyzer run.sh snapshots and write c-index tables."""

from __future__ import annotations

import csv
import json
import os
import subprocess
import time
from pathlib import Path

from common.paths import RESULTS_ROOT, config_family_dir, test_results_dir

from greedy.clinic import (
    DEFAULT_INNER_MODALITY,
    MULTIMODAL_DISPLAY,
    MULTIMODAL_MODALITIES,
    MULTIMODAL_STUDIES,
    parse_modalities,
    read_cindex,
    results_dir,
)
from greedy.data import DEFAULT_ANALYZER_SPLIT_ROOT, display_to_study

from .arm_names import (
    bank_dir,
    bank_embeddings,
    bank_fingerprint,
    greedy_result_json,
    joint_bank_dir,
    parse_arm_scheme,
    template_json,
)
from .baseline import resolve_baseline_schemes
from .config import PAPER_SCHEMES, SCHEME_CONFIG, resolve_scheme_names, schemes_for_dataset
from .landmark import landmark_dir
from .landmark_labels import build_landmark_label_file, format_risk_set_summary
from .paths import PROJECT_ROOT, dataset_baseline_embedding_dir, dataset_embedding_dir


DEFAULT_ANALYZER_MODALITY = DEFAULT_INNER_MODALITY
DEFAULT_RESULTS_ROOT = RESULTS_ROOT
ARM_A_RESULTS = "paper_raw"           # 配置口径:F=paper × T=raw（旧 Test_2b/arm_A）
ARM_B_RESULTS = "paper_lm0"           # 配置口径:F=paper × T=lm0（旧 Test_2b/arm_B，共享 deleak 臂）


def _arm_exp_group(arm: str) -> str:
    """analyzer 树的 arm 子目录（相对 results/）：新名优先、旧名回退（命名公约）。"""
    return test_results_dir(arm).relative_to(RESULTS_ROOT).as_posix()


DEFAULT_EXP_GROUP = _arm_exp_group(ARM_A_RESULTS)
ANALYZER_EXP_GROUP = f"{DEFAULT_EXP_GROUP}/runs"
DEFAULT_LANDMARK_EXP_GROUP = _arm_exp_group(ARM_B_RESULTS)
LANDMARK_ANALYZER_EXP_GROUP = f"{DEFAULT_LANDMARK_EXP_GROUP}/runs"
# 当前活跃用途 = Test_3 臂 B'/C；Test_2b 历史批次队列在 Test_2b_arms（旧名同为 configs/A_manual）。
DEFAULT_QUEUE_ROOT = config_family_dir("Test_3_arms")
DEFAULT_ANALYZER_DIR = PROJECT_ROOT / "Clinic_Analyzer"
QUEUE_BUCKETS = ("queue", "running", "done", "failed")


def resolve_cindex_schemes(scheme: str, encoding: str) -> list[str]:
    encoding = str(encoding or "all").strip().lower()
    if encoding not in {"all", "text", "baseline"}:
        raise ValueError(f"unsupported cindex encoding: {encoding}")
    try:
        return resolve_scheme_names(scheme)
    except ValueError:
        if encoding == "text":
            raise
        return resolve_baseline_schemes(scheme)


def bound_scheme_name(scheme: str) -> str:
    if scheme.startswith("baseline__"):
        return scheme.split("__", 1)[1]
    return scheme


def expand_cindex_jobs(schemes: list[str], encoding: str) -> list[dict[str, str]]:
    encoding = str(encoding or "all").strip().lower()
    jobs = []
    seen = set()
    for scheme in schemes:
        name = bound_scheme_name(scheme)
        candidates = []
        if name in PAPER_SCHEMES:
            if encoding in {"all", "text"}:
                candidates.append({"encoding": "prompt", "scheme": name, "bound_scheme": name})
            if encoding in {"all", "baseline"}:
                candidates.append({"encoding": "baseline", "scheme": f"baseline__{name}", "bound_scheme": name})
        elif name in SCHEME_CONFIG:
            # 已注册的自定义方案（templates/manual_schemes/{scheme}，如 paper_*）：与论文方案
            # 同款展开（text + baseline__ 双条）。此前只认静态 PAPER_SCHEMES，Test_3 只能靠
            # 吸收后白名单直接放开（无需进程内补丁）。
            if encoding in {"all", "text"}:
                candidates.append({"encoding": "prompt", "scheme": name, "bound_scheme": name})
            if encoding in {"all", "baseline"}:
                candidates.append({"encoding": "baseline", "scheme": f"baseline__{name}", "bound_scheme": name})
        else:
            raise ValueError(
                f"未知 cindex 方案: {scheme}; 已注册方案: {sorted(SCHEME_CONFIG)}"
            )
        for job in candidates:
            key = (job["encoding"], job["scheme"])
            if key in seen:
                continue
            seen.add(key)
            jobs.append(job)
    return jobs


def scheme_output_dir(
    dataset_name: str,
    scheme: str,
    baseline_out: str,
    landmark_subdir: str = "",
) -> Path:
    name = bound_scheme_name(scheme)
    if scheme.startswith("baseline__"):
        root = Path(dataset_baseline_embedding_dir(dataset_name, baseline_out))
        path = root / "baseline" / name
    else:
        path = Path(dataset_embedding_dir(dataset_name)) / name
    return landmark_dir(path, landmark_subdir) / "embeddings" / "pt"


def result_table_dir(
    dataset_name: str,
    results_root: Path | str | None = None,
    landmark_tag: str = "",
) -> Path:
    root = Path(results_root) if results_root else DEFAULT_RESULTS_ROOT
    group = DEFAULT_LANDMARK_EXP_GROUP if landmark_tag else DEFAULT_EXP_GROUP
    return root / group / dataset_name


def analyzer_results_base(results_root: Path | str | None = None) -> Path:
    root = Path(results_root) if results_root else DEFAULT_RESULTS_ROOT
    return root


def analyzer_exp_group(landmark_tag: str = "") -> str:
    return LANDMARK_ANALYZER_EXP_GROUP if landmark_tag else ANALYZER_EXP_GROUP


def landmark_scheme_name(scheme: str, landmark_tag: str = "") -> str:
    """Row/run scheme label: the landmark arm is part of the scheme name.

    Keeps both arms of Test_1b as separate rows of one table (the CSV row key is
    (scheme, encoding, modality)) and matches Clinic_Analyzer's own convention
    of folding the landmark tag into the scheme (e.g. prompt__landmark_0).
    """
    return f"{scheme}__{landmark_tag}" if landmark_tag else scheme


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


CINDEX_CSV_FIELDS = [
    "dataset",
    "scheme",
    "encoding",
    "modality",
    "clinic_dir",
    "results_dir",
    "log_path",
    "skipped",
    "val_c_index_mean",
    "val_c_index_std",
    "test_c_index_mean",
    "test_c_index_std",
    "source",
]


def _row_key(row: dict) -> tuple[str, str, str]:
    return (
        str(row.get("scheme") or ""),
        str(row.get("encoding") or ""),
        str(row.get("modality") or ""),
    )


def _load_json(path: Path):
    path = Path(path)
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _load_csv_rows(path: Path) -> list[dict]:
    path = Path(path)
    if not path.exists():
        return []
    with path.open(encoding="utf-8", newline="") as f:
        return [{key: row.get(key, "") for key in CINDEX_CSV_FIELDS} for row in csv.DictReader(f)]


def _write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CINDEX_CSV_FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in CINDEX_CSV_FIELDS})


def _merge_cindex_rows(existing: list[dict], incoming: list[dict]) -> tuple[list[dict], list[dict]]:
    merged = list(existing or [])
    seen = {_row_key(row) for row in merged}
    added = []
    for row in incoming:
        key = _row_key(row)
        if key in seen:
            continue
        seen.add(key)
        merged.append(row)
        added.append(row)
    return merged, added


def _merge_run_config(existing: dict | None, incoming: dict, rows: list[dict]) -> dict:
    config = dict(existing or {})
    config.update(incoming)
    config["rows"] = rows
    config["schemes"] = sorted({str(row.get("scheme") or "") for row in rows if row.get("scheme")})
    config["modalities"] = sorted({str(row.get("modality") or "") for row in rows if row.get("modality")})
    encodings = sorted({str(row.get("encoding") or "") for row in rows if row.get("encoding")})
    config["encoding"] = encodings[0] if len(encodings) == 1 else ",".join(encodings)
    config["modality"] = ",".join(config["modalities"])
    config["log_paths"] = [row.get("log_path") for row in rows]
    return config


def _bash_quote(value: str) -> str:
    return "'" + str(value).replace("'", '\'"\'"\'') + "'"


def conf_filename(study: str, scheme: str, modality: str, landmark_tag: str = "",
                  family: str = "", encoding: str = "", identity_tag: str = "") -> str:
    name = f"{family}{study}__{scheme}"
    if landmark_tag:
        name = f"{name}__{landmark_tag}"
    name = f"{name}__{modality}"
    if encoding:
        name = f"{name}__{encoding}"
    if identity_tag:
        name = f"{name}__id_{identity_tag}"
    return f"{name}.conf"


def conf_text(
    *,
    study: str,
    scheme: str,
    modality: str,
    clinic_dir: Path | str,
    split_dir: Path | str,
    results_base: Path | str,
    seed: int = 0,
    max_epochs: int | None = None,
    landmark_tag: str = "",
    exp_group: str | None = None,
    label_file: Path | str | None = None,
    field_template: Path | str | None = None,
    field_greedy: Path | str | None = None,
    field_full: bool = False,
    field_joint: bool = False,
    bank_fp: str | None = None,
    task_id: str | None = None,
    pool_id: str | None = None,
    strategy_id: str | None = None,
    onehot_snapshot: Path | str | None = None,
    onehot_fields: str | None = None,
    fixed_final_epoch: bool = False,
    run_name: str | None = None,
) -> str:
    if run_name is None:
        run_name = f"{study}__{scheme}"
        if landmark_tag:
            run_name = f"{run_name}__{landmark_tag}"
    lines = [
        "KIND=cindex",
        f"EXP_GROUP={_bash_quote(exp_group or ANALYZER_EXP_GROUP)}",
        f"RUN_NAME={_bash_quote(run_name)}",
        f"PRESET={_bash_quote(modality)}",
        f"STUDY={_bash_quote(study)}",
        f"CLINIC_DIR_PATH={_bash_quote(str(Path(clinic_dir)))}",
        f"SPLIT_DIR_PATH={_bash_quote(str(Path(split_dir)))}",
        f"RESULTS_BASE={_bash_quote(str(Path(results_base)))}",
        "WANDB_MODE=disabled",
        f"SEED={int(seed)}",
    ]
    if field_template is not None:
        # 训练时索引:字段名单 = 论文模板 fields.json,run 时现场解析
        lines.append(f"FIELD_TEMPLATE={_bash_quote(str(Path(field_template)))}")
    if field_greedy is not None:
        # 训练时索引:字段名单 = 搜索 result.json 的 recommended_subset
        lines.append(f"FIELD_GREEDY={_bash_quote(str(Path(field_greedy)))}")
    if field_full:
        # 全字段臂:字段 = bank field_index 全部字段,不做选择
        lines.append("FIELD_FULL=1")
    if field_joint:
        # 整段臂:bank 矩阵全行 = 段落 token,训练时不切片(字段名单仅作溯源)
        lines.append("FIELD_JOINT=1")
    if bank_fp is not None:
        # bank 指纹:bank 重建后 conf 语义漂移 → 训练时失败
        lines.append(f"BANK_FP={_bash_quote(str(bank_fp))}")
    if task_id is not None:
        lines.append(f"TASK_ID={_bash_quote(str(task_id))}")
    if pool_id is not None:
        lines.append(f"POOL_ID={_bash_quote(str(pool_id))}")
    if strategy_id is not None:
        lines.append(f"STRATEGY_ID={_bash_quote(str(strategy_id))}")
    if onehot_snapshot is not None:
        lines.append(f"ONEHOT_SNAPSHOT={_bash_quote(str(Path(onehot_snapshot)))}")
    if onehot_fields is not None:
        lines.append(f"ONEHOT_FIELDS={_bash_quote(str(onehot_fields))}")
    if fixed_final_epoch:
        lines.append("FIXED_FINAL_EPOCH=1")
    if label_file is not None:
        # Test_1b risk set + time-origin shift: run.sh prefers LABEL_FILE_PATH over
        # the default metadata CSV; the split files stay untouched.
        lines.append(f"LABEL_FILE_PATH={_bash_quote(str(Path(label_file)))}")
    if max_epochs is not None:
        lines.append(f"MAX_EPOCHS={int(max_epochs)}")
    return "\n".join(lines) + "\n"


def ensure_queue_dirs(root: Path | str | None = None) -> Path:
    root = Path(root) if root else DEFAULT_QUEUE_ROOT
    for name in QUEUE_BUCKETS:
        (root / name).mkdir(parents=True, exist_ok=True)
    return root


def existing_conf_path(root: Path, name: str, buckets: tuple[str, ...] = ("queue", "running", "done")) -> Path | None:
    for bucket in buckets:
        path = root / bucket / name
        if path.exists():
            return path
    return None


def _write_exclusive(path: Path, content: str) -> bool:
    path.parent.mkdir(parents=True, exist_ok=True)
    flags = os.O_CREAT | os.O_EXCL | os.O_WRONLY
    try:
        fd = os.open(path, flags, 0o644)
    except FileExistsError:
        return False
    with os.fdopen(fd, "w", encoding="utf-8") as handle:
        handle.write(content)
    return True


def _claim_path(src: Path, dest: Path) -> bool:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        return False
    try:
        os.link(src, dest)
    except FileExistsError:
        return False
    except FileNotFoundError:
        return False
    except OSError:
        return False
    try:
        os.unlink(src)
    except FileNotFoundError:
        pass
    return dest.exists() and not src.exists()


def _move_conf(path: Path, bucket: str) -> Path:
    path = Path(path)
    dest = path.parent.parent / bucket / path.name
    dest.parent.mkdir(parents=True, exist_ok=True)
    if path.resolve() != dest.resolve():
        os.replace(path, dest)
    return dest


def _conf_prefix() -> str:
    return os.environ.get("CINDEX_CONF_PREFIX", "")


def claim_conf(root: Path) -> Path | None:
    """按 CINDEX_CONF_PREFIX 前缀原子认领(机制 = queue_core.claim)。

    2026-10-13 起与 univariate/search 同机制:认领即盖 claimed_pid,
    stale-running 回收有据可查(此前 cindex conf 无 PID,卡死无法自动回收)。
    """
    from queue_core import claim

    return claim(root, _conf_prefix())


def mark_done(path: Path) -> Path:
    from queue_core import mark_done as _done

    return _done(path)


def mark_failed(path: Path, error: str | None = None) -> Path:
    from queue_core import mark_failed as _failed

    return _failed(path, error)


def existing_result_dir(out_dir: Path) -> Path | None:
    # 5 折齐全才算完整结果;被杀中途的半成品(部分 fold)不得复用(否则 conf 会被
    # 静默 mark_done,报告拿到残缺行)。
    if len(list(out_dir.glob("val_result_fold*.csv"))) >= 5:
        return out_dir
    return None


def parse_conf(path: Path) -> dict[str, str]:
    payload = {}
    for raw in Path(path).read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        payload[key.strip()] = value.strip().strip("'").strip('"')
    return payload


def _split_dir_for(dataset_name: str) -> Path:
    return DEFAULT_ANALYZER_SPLIT_ROOT / display_to_study(dataset_name)


def iter_cindex_jobs(
    *,
    dataset_name: str,
    schemes: list[str],
    datasets: dict,
    baseline_out: str,
    encoding: str = "all",
    modalities: list[str] | tuple[str, ...] | str = DEFAULT_ANALYZER_MODALITY,
    conf_prefix: str = "",
    results_root: Path | str | None = None,
    seed: int = 0,
    max_epochs: int | None = None,
    landmark_tag: str = "",
    landmark_time=None,
    greedy_result_json_override: Path | str | None = None,
    identity_tag: str = "",
    pool_id: str = "",
    strategy_id: str = "",
    task_id: str = "",
) -> list[dict]:
    if not dataset_name:
        raise ValueError("cindex 需要 --dataset，不能走单 JSON 模式")
    # F×T 臂方案(训练时索引,bank 模式)与 legacy 方案(baseline__*/D*/L0-L5,物化目录)分线。
    arm_schemes: list[tuple[str, dict]] = []
    legacy_schemes: list[str] = []
    for scheme in schemes:
        parsed = parse_arm_scheme(scheme)
        if parsed is not None:
            arm_schemes.append((scheme, parsed))
        else:
            legacy_schemes.append(scheme)
    bound_schemes = schemes_for_dataset(
        [bound_scheme_name(scheme) for scheme in legacy_schemes],
        dataset_name,
        datasets,
    )
    skipped = [scheme for scheme in legacy_schemes if bound_scheme_name(scheme) not in bound_schemes]
    if skipped:
        print(f"  skip unbound schemes: {skipped}")
    jobs = expand_cindex_jobs(bound_schemes, "text" if encoding == "onehot" else encoding)
    if isinstance(modalities, str):
        modality_list = parse_modalities(modalities)
    else:
        modality_list = list(modalities)
    study = display_to_study(dataset_name)
    split_dir = _split_dir_for(dataset_name)
    results_base = analyzer_results_base(results_root)
    exp_group = analyzer_exp_group(landmark_tag)
    clinic_subdir = landmark_tag
    # The time-origin shift is a fixed protocol step (requirement ③), so each
    # landmark arm has exactly one run/conf/row tag.
    run_tag = landmark_tag
    label_file, label_stats = _landmark_label_file(
        study=study,
        landmark_time=landmark_time,
        results_root=results_root,
    )
    slide_label_file, slide_label_stats = _slide_landmark_label_file(
        study=study,
        landmark_time=landmark_time,
        results_root=results_root,
    )
    out = []
    # ① F×T 臂方案:clinic_dir = bank embeddings/pt,字段名单训练时解析(不物化切片)。
    for scheme, info in arm_schemes:
        if info["dataset"] != dataset_name:
            raise ValueError(f"{scheme} 绑定的数据集 {info['dataset']} != 作业数据集 {dataset_name}")
        t = info["t"]
        if t == "lm0" and landmark_time is None:
            raise ValueError(f"{scheme} 是 lm0 臂,但 landmark_time=None(应为 0)")
        if t == "raw" and landmark_time is not None:
            raise ValueError(f"{scheme} 是 raw 臂,但 landmark_time={landmark_time}(应为 None)")
        bank_encoding = "onehot" if encoding == "onehot" else "prompt"
        if info["kind"] == "joint":
            clinic_dir = bank_embeddings(joint_bank_dir(dataset_name, t))
        else:
            clinic_dir = bank_embeddings(bank_dir(dataset_name, t, encoding=bank_encoding))
        if not clinic_dir.is_dir():
            print(f"  skip missing bank: {scheme} -> {clinic_dir}")
            continue
        field_template = field_greedy = None
        field_full = field_joint = False
        if info["kind"] == "work":
            field_template = template_json(info["work"])
            if not field_template.exists():
                print(f"  skip missing template: {scheme} -> {field_template}")
                continue
        elif info["kind"] == "full":
            field_full = True
        elif info["kind"] == "joint":
            field_joint = True
        else:
            field_greedy = (
                Path(greedy_result_json_override)
                if greedy_result_json_override is not None
                else greedy_result_json(dataset_name)
            )
            if not field_greedy.exists():
                print(f"  skip missing search result: {scheme} -> {field_greedy}（先跑 Test_3 搜索）")
                continue
        if info["kind"] == "joint":
            bank_fp = bank_fingerprint(joint_bank_dir(dataset_name, t))
        else:
            bank_fp = bank_fingerprint(bank_dir(dataset_name, t, encoding=bank_encoding))
        for modality in modality_list:
            if modality in MULTIMODAL_MODALITIES:
                if study not in MULTIMODAL_STUDIES:
                    print(f"  skip {modality} for {dataset_name}: multimodal models are {MULTIMODAL_DISPLAY} only")
                    continue
                if slide_label_file is None:
                    print(f"  skip {modality} for {dataset_name}: 缺 slide 级 label"
                          f"（先跑 scripts/build_slide_metadata.py 生成 metadata_slide/{study}.csv）")
                    continue
            job_label_file = slide_label_file if modality in MULTIMODAL_MODALITIES else label_file
            job_label_stats = slide_label_stats if modality in MULTIMODAL_MODALITIES else label_stats
            resolved_identity = bank_fp if identity_tag == "auto" else identity_tag
            run_name = f"{study}__{scheme}__{run_tag}" if run_tag else f"{study}__{scheme}"
            if resolved_identity:
                run_name = f"{run_name}__id_{resolved_identity}"
            out.append(
                {
                    "dataset": dataset_name,
                    "study": study,
                    "scheme": scheme,
                    "row_scheme": scheme,       # T 已在名里,不叠 __landmark 后缀
                    "bound_scheme": scheme,
                    "encoding": bank_encoding,
                    "modality": modality,
                    "clinic_dir": clinic_dir,
                    "split_dir": split_dir,
                    "results_base": results_base,
                    "exp_group": exp_group,
                    "landmark_tag": landmark_tag,
                    "landmark_run_tag": run_tag,
                    "landmark_time": landmark_time,
                    "label_file": job_label_file,
                    "label_stats": job_label_stats,
                    "field_template": field_template,
                    "field_greedy": field_greedy,
                    "field_full": field_full,
                    "field_joint": field_joint,
                    "bank_fp": bank_fp,
                    "run_name": run_name,
                    "conf_name": conf_filename(study, scheme, modality, run_tag,
                                                family=conf_prefix,
                                                encoding="" if bank_encoding == "prompt" else bank_encoding,
                                                identity_tag=resolved_identity),
                    "task_id": task_id or resolved_identity,
                    "pool_id": pool_id,
                    "strategy_id": strategy_id,
                    "seed": int(seed),
                    "max_epochs": max_epochs,
                    "out_dir": results_dir(
                        DEFAULT_ANALYZER_DIR,
                        exp_group,
                        run_name,
                        modality,
                        results_dir_base=results_base,
                    ),
                }
            )
    # ② legacy 物化目录线(baseline__*/D*/L0-L5):scheme_output_dir + 注册表门。
    for job in jobs:
        clinic_dir = scheme_output_dir(
            dataset_name,
            job["scheme"],
            baseline_out,
            landmark_subdir=clinic_subdir,
        )
        if not clinic_dir.is_dir():
            print(f"  skip missing embeddings: {job['scheme']} -> {clinic_dir}")
            continue
        for modality in modality_list:
            if modality in MULTIMODAL_MODALITIES:
                if study not in MULTIMODAL_STUDIES:
                    print(f"  skip {modality} for {dataset_name}: multimodal models are {MULTIMODAL_DISPLAY} only")
                    continue
                if slide_label_file is None:
                    print(f"  skip {modality} for {dataset_name}: 缺 slide 级 label"
                          f"（先跑 scripts/build_slide_metadata.py 生成 metadata_slide/{study}.csv）")
                    continue
            job_label_file = slide_label_file if modality in MULTIMODAL_MODALITIES else label_file
            row_scheme = landmark_scheme_name(job["scheme"], run_tag)
            run_name = f"{study}__{row_scheme}"
            out.append(
                {
                    "dataset": dataset_name,
                    "study": study,
                    "scheme": job["scheme"],
                    "row_scheme": row_scheme,
                    "bound_scheme": job["bound_scheme"],
                    "encoding": job["encoding"],
                    "modality": modality,
                    "clinic_dir": clinic_dir,
                    "split_dir": split_dir,
                    "results_base": results_base,
                    "exp_group": exp_group,
                    "landmark_tag": landmark_tag,
                    "landmark_run_tag": run_tag,
                    "landmark_time": landmark_time,
                    "label_file": job_label_file,
                    "label_stats": slide_label_stats if modality in MULTIMODAL_MODALITIES else label_stats,
                    "run_name": run_name,
                    "conf_name": conf_filename(study, job["scheme"], modality, run_tag,
                                                family=conf_prefix),
                    "seed": int(seed),
                    "max_epochs": max_epochs,
                    "out_dir": results_dir(
                        DEFAULT_ANALYZER_DIR,
                        exp_group,
                        run_name,
                        modality,
                        results_dir_base=results_base,
                    ),
                }
            )
    return out


def _slide_landmark_label_file(
    *,
    study: str,
    landmark_time,
    results_root: Path | str | None = None,
) -> tuple[Path | None, dict | None]:
    """多模态（WSI filter）专用 label：slide 级表上做同样的 landmark 三要件派生。

    case 级 label 的 slide_id 与 P/uni_v1/*.pt 命名不匹配（WSI filter kept=0）；
    slide 级表 = scripts/build_slide_metadata.py 的 metadata_slide/{study}.csv
    （按 slide 枚举 + case_id 左连接 case 级表）。产物落
    results/labels/{study}__landmark_{T}_slide.csv，与 case 级文件并存、互不覆盖。
    metadata_slide 未生成时返回 (None, None)，多模态 conf 相应跳过。
    """
    slide_src = DEFAULT_ANALYZER_DIR / "data" / "datasets_csv" / "metadata_slide" / f"{study}.csv"
    if not slide_src.is_file():
        return None, None
    if landmark_time is None:
        # raw 臂(mask 关)对照:slide 级原表,不做 landmark 派生(与 case 级 raw 同口径)
        return slide_src, None
    label_file, stats = build_landmark_label_file(
        study=study,
        landmark_time=landmark_time,
        analyzer_dir=DEFAULT_ANALYZER_DIR,
        label_file=slide_src,
        results_root=results_root,
        out_path=Path(results_root) / "labels" / f"{study}__landmark_{int(landmark_time)}_slide.csv",
    )
    print(f"  [landmark T={int(landmark_time)} slide] {format_risk_set_summary(stats)} -> {label_file}")
    return label_file, stats


def _landmark_label_file(
    *,
    study: str,
    landmark_time,
    results_root: Path | str | None = None,
) -> tuple[Path | None, dict | None]:
    """Derived label CSV (risk set + time shift) for a numeric landmark arm.

    landmark_time None (landmark-off arm) keeps the original label file: the
    reported-value arm must be bit-for-bit the control.
    """
    if landmark_time is None:
        return None, None
    label_file, stats = build_landmark_label_file(
        study=study,
        landmark_time=landmark_time,
        results_root=results_root,
    )
    print(
        f"  [landmark T={int(landmark_time)}] {format_risk_set_summary(stats)}"
        f" -> {label_file}"
    )
    return label_file, stats


def enqueue_cindex_jobs(
    jobs: list[dict],
    *,
    queue_root: Path | str | None = None,
) -> dict:
    root = ensure_queue_dirs(queue_root)
    created = []
    existing = []
    retried = []
    for job in jobs:
        name = job["conf_name"]
        found = existing_conf_path(root, name)
        if found is not None:
            existing.append(found)
            continue
        content = conf_text(
            study=job["study"],
            scheme=job["scheme"],
            modality=job["modality"],
            clinic_dir=job["clinic_dir"],
            split_dir=job["split_dir"],
            results_base=job["results_base"],
            seed=job.get("seed", 0),
            max_epochs=job.get("max_epochs"),
            landmark_tag=job.get("landmark_run_tag", job.get("landmark_tag", "")),
            exp_group=job.get("exp_group"),
            label_file=job.get("label_file"),
            field_template=job.get("field_template"),
            field_greedy=job.get("field_greedy"),
            field_full=bool(job.get("field_full", False)),
            field_joint=bool(job.get("field_joint", False)),
            bank_fp=job.get("bank_fp"),
            task_id=job.get("task_id"),
            pool_id=job.get("pool_id"),
            strategy_id=job.get("strategy_id"),
        )
        failed = root / "failed" / name
        dest = root / "queue" / name
        if failed.exists():
            dest.write_text(content, encoding="utf-8")
            failed.unlink()
            err = failed.with_suffix(".err")
            err.unlink(missing_ok=True)
            retried.append(dest)
            created.append(dest)
            continue
        if _write_exclusive(dest, content):
            created.append(dest)
        else:
            found = existing_conf_path(root, name)
            if found is not None:
                existing.append(found)
    return {"root": root, "created": created, "existing": existing, "retried": retried}


def run_claimed_conf(
    claimed: Path,
    *,
    analyzer_dir: Path | str | None = None,
    reuse: bool = True,
) -> Path:
    claimed = Path(claimed)
    payload = parse_conf(claimed)
    run_name = payload["RUN_NAME"]
    modality = payload["PRESET"]
    results_base = Path(payload.get("RESULTS_BASE") or DEFAULT_RESULTS_ROOT)
    out_dir = results_dir(
        DEFAULT_ANALYZER_DIR,
        payload.get("EXP_GROUP", ANALYZER_EXP_GROUP),
        run_name,
        modality,
        results_dir_base=results_base,
    )
    if reuse and existing_result_dir(out_dir) is not None:
        print(f"[cindex] reuse existing results: {out_dir}")
        return mark_done(claimed)
    analyzer_dir = Path(analyzer_dir or DEFAULT_ANALYZER_DIR)
    proc = subprocess.run(
        ["bash", str(analyzer_dir / "run.sh"), str(claimed)],
        cwd=str(analyzer_dir),
        check=False,
    )
    if proc.returncode != 0:
        dest = mark_failed(claimed, error=f"run.sh exited {proc.returncode}")
        raise RuntimeError(
            f"Clinic_Analyzer failed for {claimed.name} (exit {proc.returncode}). See {dest} and {out_dir / 'run.log'}"
        )
    return mark_done(claimed)


def wait_for_idle(root: Path, *, poll_seconds: float = 10.0) -> None:
    root = Path(root)
    while True:
        queued = list((root / "queue").glob(f"{_conf_prefix()}*.conf"))
        running = list((root / "running").glob(f"{_conf_prefix()}*.conf"))
        if not queued and not running:
            return
        if queued:
            return
        print(f"[cindex] queue empty, but {len(running)} task(s) still running; waiting...")
        time.sleep(poll_seconds)


def drain_queue(
    root: Path,
    *,
    reuse: bool = True,
    poll_seconds: float = 10.0,
    workers: int = 1,
) -> None:
    workers = max(1, int(workers))

    def _one_worker(worker_id: int | None = None) -> None:
        prefix = f"[cindex] worker={worker_id} " if worker_id is not None else "[cindex] "
        while True:
            claimed = claim_conf(root)
            if claimed is None:
                wait_for_idle(root, poll_seconds=poll_seconds)
                if not list((root / "queue").glob(f"{_conf_prefix()}*.conf")):
                    return
                continue
            gpu = os.environ.get("CUDA_VISIBLE_DEVICES", "")
            print(f"{prefix}claim {claimed.name} gpu={gpu}")
            try:
                dest = run_claimed_conf(claimed, reuse=reuse)
                print(f"{prefix}done {dest.name}")
            except Exception as exc:
                print(f"{prefix}fail {claimed.name}: {exc}")

    if workers == 1:
        _one_worker()
        return

    from concurrent.futures import ThreadPoolExecutor, as_completed

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(_one_worker, idx) for idx in range(workers)]
        for future in as_completed(futures):
            future.result()


def summarize_dataset(
    *,
    dataset_name: str,
    jobs: list[dict],
    results_root: Path | str | None = None,
    encoding: str,
    modality: str,
    landmark_tag: str = "",
) -> list[dict]:
    rows = []
    for job in jobs:
        out_dir = Path(job["out_dir"])
        reuse_dir = existing_result_dir(out_dir)
        if reuse_dir is None:
            print(f"  skip missing results: {job['scheme']} {job['modality']} -> {out_dir}")
            continue
        payload = read_cindex(reuse_dir)
        row = {
            "dataset": dataset_name,
            "scheme": job.get("row_scheme") or job["scheme"],
            "encoding": job["encoding"],
            "modality": job["modality"],
            "clinic_dir": str(job["clinic_dir"]),
            "results_dir": payload.get("results_dir") or str(out_dir),
            "log_path": str(out_dir / "run.log"),
            "skipped": True,
            "val_c_index_mean": payload.get("val_c_index_mean"),
            "val_c_index_std": payload.get("val_c_index_std"),
            "test_c_index_mean": payload.get("test_c_index_mean"),
            "test_c_index_std": payload.get("test_c_index_std"),
            "source": payload.get("source"),
            "per_fold": payload.get("per_fold"),
            "val_per_fold": payload.get("val_per_fold"),
            "test_per_fold": payload.get("test_per_fold"),
        }
        rows.append(row)
        print(
            "  {}: val={} test={} modality={} log={}".format(
                row["scheme"],
                row["val_c_index_mean"],
                row["test_c_index_mean"],
                job["modality"],
                row["log_path"],
            )
        )
    out_dir = result_table_dir(dataset_name, results_root, landmark_tag=landmark_tag)
    out_dir.mkdir(parents=True, exist_ok=True)
    existing_config = _load_json(out_dir / "run_config.json") or {}
    existing_rows = list(existing_config.get("rows") or [])
    if not existing_rows:
        existing_rows = _load_csv_rows(out_dir / "cindex.csv")
    merged_rows, added_rows = _merge_cindex_rows(existing_rows, rows)
    skipped = len(rows) - len(added_rows)
    if skipped:
        print(f"[cindex] keep {skipped} existing table row(s), add {len(added_rows)}")
    incoming = {
        "dataset": dataset_name,
        "encoding": encoding,
        "modality": modality,
        "results_dir": str(out_dir),
    }
    _write_csv(out_dir / "cindex.csv", merged_rows)
    _write_json(
        out_dir / "run_config.json",
        _merge_run_config(_load_json(out_dir / "run_config.json"), incoming, merged_rows),
    )
    return merged_rows


def evaluate_dataset_schemes(
    *,
    dataset_name: str,
    schemes: list[str],
    datasets: dict,
    baseline_out: str,
    encoding: str = "all",
    modality: str = DEFAULT_ANALYZER_MODALITY,
    results_root: Path | str | None = None,
    reuse: bool = True,
    max_epochs: int | None = None,
    seed: int = 0,
    extra_args: list[str] | None = None,
    queue_root: Path | str | None = None,
    run_queue: bool = True,
    poll_seconds: float = 10.0,
    workers: int = 1,
    landmark_tag: str = "",
    landmark_time=None,
) -> list[dict]:
    del extra_args
    jobs = iter_cindex_jobs(
        dataset_name=dataset_name,
        schemes=schemes,
        datasets=datasets,
        baseline_out=baseline_out,
        encoding=encoding,
        modalities=modality,
        results_root=results_root,
        seed=seed,
        max_epochs=max_epochs,
        landmark_tag=landmark_tag,
        landmark_time=landmark_time,
    )
    queued = enqueue_cindex_jobs(jobs, queue_root=queue_root)
    root = queued["root"]
    print(f"[cindex] queue={root} created={len(queued['created'])} existing={len(queued['existing'])} retried={len(queued.get('retried', []))}")
    if run_queue:
        gpu = os.environ.get("CUDA_VISIBLE_DEVICES", "")
        print(f"[cindex] workers={max(1, int(workers))} gpu={gpu}")
        drain_queue(root, reuse=reuse, poll_seconds=poll_seconds, workers=workers)
    return summarize_dataset(
        dataset_name=dataset_name,
        jobs=jobs,
        results_root=results_root,
        encoding=encoding,
        modality=modality,
        landmark_tag=landmark_tag,
    )


def run_cindex_queue(
    *,
    jobs: list[dict],
    baseline_out: str,
    encoding: str = "all",
    modality: str = DEFAULT_ANALYZER_MODALITY,
    results_root: Path | str | None = None,
    reuse: bool = True,
    max_epochs: int | None = None,
    seed: int = 0,
    queue_root: Path | str | None = None,
    poll_seconds: float = 10.0,
    workers: int = 1,
    landmark_setting=None,
) -> dict[str, list[dict]]:
    landmark_tag = getattr(landmark_setting, "arm_tag", "") or ""
    landmark_time = getattr(landmark_setting, "landmark_time", None)
    if landmark_tag:
        print(
            f"[cindex] landmark arm={landmark_tag} "
            f"(table -> {DEFAULT_LANDMARK_EXP_GROUP}, runs -> {LANDMARK_ANALYZER_EXP_GROUP})"
        )
        if landmark_time is not None:
            print(
                f"[cindex] risk set + time origin: gt <= {int(landmark_time)}d excluded, "
                f"label time -= {int(landmark_time)}d (fixed protocol step)"
            )
    jobs_by_dataset = {}
    all_jobs = []
    for job in jobs:
        dataset_name = job["name"]
        source = job.get("source") or "gdc"
        print(f"\n######## Dataset: {dataset_name} [{source}] ########")
        eval_jobs = iter_cindex_jobs(
            dataset_name=dataset_name,
            schemes=list(job.get("schemes") or []),
            datasets=job.get("datasets") or {},
            baseline_out=baseline_out,
            encoding=encoding,
            modalities=modality,
            results_root=results_root,
            seed=seed,
            max_epochs=max_epochs,
            landmark_tag=landmark_tag,
            landmark_time=landmark_time,
        )
        key = f"{dataset_name}[{source}]"
        jobs_by_dataset[key] = eval_jobs
        all_jobs.extend(eval_jobs)
    queued = enqueue_cindex_jobs(all_jobs, queue_root=queue_root)
    root = queued["root"]
    print(f"[cindex] queue={root} created={len(queued['created'])} existing={len(queued['existing'])} retried={len(queued.get('retried', []))}")
    gpu = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    print(f"[cindex] workers={max(1, int(workers))} gpu={gpu}")
    drain_queue(root, reuse=reuse, poll_seconds=poll_seconds, workers=workers)
    summaries = {}
    for dataset_name, jobs in jobs_by_dataset.items():
        summaries[dataset_name] = summarize_dataset(
            dataset_name=dataset_name,
            jobs=jobs,
            results_root=results_root,
            encoding=encoding,
            modality=modality,
            landmark_tag=landmark_tag,
        )
    return summaries
