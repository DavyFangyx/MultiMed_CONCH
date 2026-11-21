"""Dataset registry helpers shared by discovery and greedy workflows."""

from __future__ import annotations

import json
from pathlib import Path

# Historical display name kept so existing outputs/templates/analyzer paths stay valid.
DATASET_ALIASES = {
    "TCGA-LIHC": "TCGA_LIHC",
    "CPTAC-3": "CPTAC",
    "MMRF-COMMPASS": "MMRF",
}


def load_dataset_configs(config_path: str) -> dict:
    path = Path(config_path).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(f"数据集配置不存在: {path}")
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise ValueError(f"数据集配置必须是 JSON object: {path}")
    for config in data.values():
        if not isinstance(config, dict) or not config.get("clinic_files"):
            continue
        resolved_files = []
        for raw_path in config["clinic_files"]:
            file_path = Path(raw_path).expanduser()
            resolved_files.append(
                str(file_path if file_path.is_absolute() else (path.parent / file_path).resolve())
            )
        config["clinic_files"] = resolved_files
    return data


def canonical_dataset_name(dataset_name: str, datasets: dict) -> str:
    if dataset_name in datasets:
        return dataset_name
    alias = DATASET_ALIASES.get(dataset_name)
    if alias and alias in datasets:
        return alias
    return dataset_name


def resolve_dataset_names(dataset_arg: str | None, datasets: dict) -> list[str]:
    if not dataset_arg:
        return []
    if dataset_arg == "all":
        return list(datasets.keys())

    names = [x.strip() for x in dataset_arg.split(",") if x.strip()]
    resolved = []
    unknown = []
    for name in names:
        canonical = canonical_dataset_name(name, datasets)
        if canonical in datasets:
            resolved.append(canonical)
        else:
            unknown.append(name)
    if unknown:
        raise ValueError(f"未知 dataset: {unknown}; 可用: {sorted(datasets)}")
    return resolved


def get_dataset_config(dataset_name: str, datasets: dict) -> dict:
    return dict(datasets[canonical_dataset_name(dataset_name, datasets)])


def get_dataset_clinic_files(dataset_name: str, datasets: dict) -> list:
    cfg = datasets[canonical_dataset_name(dataset_name, datasets)]
    files = cfg.get("clinic_files", [])
    if not files:
        raise ValueError(f"dataset '{dataset_name}' 没有配置 clinic_files")
    return list(files)


def get_dataset_project_ids(dataset_name: str, datasets: dict) -> list:
    cfg = datasets[canonical_dataset_name(dataset_name, datasets)]
    return list(cfg.get("project_ids", []))


def dataset_jobs(
    dataset_arg: str | None,
    datasets: dict,
    *,
    json_path: str,
) -> list[dict]:
    names = resolve_dataset_names(dataset_arg, datasets)
    if not names:
        return [
            {
                "name": None,
                "json_paths": [json_path],
                "project_ids": [],
            }
        ]
    return [
        {
            "name": name,
            "json_paths": get_dataset_clinic_files(name, datasets),
            "project_ids": get_dataset_project_ids(name, datasets),
        }
        for name in names
    ]

