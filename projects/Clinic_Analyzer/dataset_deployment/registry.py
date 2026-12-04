from __future__ import annotations

from dataclasses import dataclass
import os
import re
from pathlib import Path


DEFAULT_STUDY = "tcga_coad"
DEFAULT_WSI_EXPERIMENT = "uni_v1"
DEFAULT_CLINIC_EXPERIMENT = "prompt"
DEFAULT_GENE_EXPERIMENT = "scFoundation_embedding_gene_raw"
MULTIMODAL_MODALITIES = {"survgc_f", "survpgc_f", "survpg_f", "survp_f", "survg_f"}
MULTIMODAL_STUDIES = {
    "tcga_brca",
    "tcga_coad",
    "tcga_kirc",
    "tcga_kirp",
    "tcga_lihc",
    "tcga_luad",
    "tcga_lusc",
}
MULTIMODAL_DISPLAY = "BRCA, COAD, KIRC, KIRP, LIHC, LUAD, LUSC"
# HGCN graphs are assembled under SurvPGC_Workspace/hgcn data for these studies.
HGCN_STUDIES = {
    "tcga_brca",
    "tcga_coad",
    "tcga_kich",
    "tcga_kirc",
    "tcga_kirp",
    "tcga_lihc",
    "tcga_prad",
    "tcga_read",
    "tcga_stad",
}
HGCN_DISPLAY = "BRCA, COAD, KICH, KIRC, KIRP, LIHC, PRAD, READ, STAD"

PROJECTS_ROOT = Path(__file__).resolve().parents[2]
ANALYZER_ROOT = Path(__file__).resolve().parents[1]
SURVPGC_ROOT = Path(
    os.environ.get("SURVPGC_ROOT", PROJECTS_ROOT.parents[2] / "SurvPGC_github_init")
).expanduser()
CLINIC_OUTPUT_ROOT = PROJECTS_ROOT / "outputs"
ANALYZER_DATA_ROOT = ANALYZER_ROOT / "data"
ANALYZER_SPLIT_ROOT = ANALYZER_DATA_ROOT / "splits"


@dataclass(frozen=True)
class DatasetConfig:
    study: str
    display_name: str
    metadata_csv: str
    clinical_csv: str
    rna_dir: str
    split_dir: str
    workspace_root: str
    enabled: bool = True

    @property
    def study_subtype(self) -> str:
        return self.study.replace("tcga_", "", 1)


def _cfg(study: str, display_name: str) -> DatasetConfig:
    subtype = study.replace("tcga_", "", 1)
    return DatasetConfig(
        study=study,
        display_name=display_name,
        metadata_csv=f"datasets_csv/metadata/{study}.csv",
        clinical_csv=f"datasets_csv/clinical_data/{study}_clinical.csv",
        rna_dir=f"datasets_csv/raw_rna_data/combine/{subtype}",
        split_dir=f"splits/5foldcv/{study}",
        workspace_root=f"SurvPGC_Workspace/{study}",
        enabled=True,
    )


DATASET_CONFIGS: dict[str, DatasetConfig] = {
    "tcga_acc": _cfg("tcga_acc", "TCGA-ACC"),
    "tcga_blca": _cfg("tcga_blca", "TCGA-BLCA"),
    "tcga_brca": _cfg("tcga_brca", "TCGA-BRCA"),
    "tcga_cesc": _cfg("tcga_cesc", "TCGA-CESC"),
    "tcga_chol": _cfg("tcga_chol", "TCGA-CHOL"),
    "tcga_coad": _cfg("tcga_coad", "TCGA-COAD"),
    "tcga_dlbc": _cfg("tcga_dlbc", "TCGA-DLBC"),
    "tcga_esca": _cfg("tcga_esca", "TCGA-ESCA"),
    "tcga_gbm": _cfg("tcga_gbm", "TCGA-GBM"),
    "tcga_hnsc": _cfg("tcga_hnsc", "TCGA-HNSC"),
    "tcga_kich": _cfg("tcga_kich", "TCGA-KICH"),
    "tcga_kirc": _cfg("tcga_kirc", "TCGA-KIRC"),
    "tcga_kirp": _cfg("tcga_kirp", "TCGA-KIRP"),
    "tcga_laml": _cfg("tcga_laml", "TCGA-LAML"),
    "tcga_lgg": _cfg("tcga_lgg", "TCGA-LGG"),
    "tcga_lihc": _cfg("tcga_lihc", "TCGA_LIHC"),
    "tcga_luad": _cfg("tcga_luad", "TCGA-LUAD"),
    "tcga_lusc": _cfg("tcga_lusc", "TCGA-LUSC"),
    "tcga_meso": _cfg("tcga_meso", "TCGA-MESO"),
    "tcga_ov": _cfg("tcga_ov", "TCGA-OV"),
    "tcga_paad": _cfg("tcga_paad", "TCGA-PAAD"),
    "tcga_pcpg": _cfg("tcga_pcpg", "TCGA-PCPG"),
    "tcga_prad": _cfg("tcga_prad", "TCGA-PRAD"),
    "tcga_read": _cfg("tcga_read", "TCGA-READ"),
    "tcga_sarc": _cfg("tcga_sarc", "TCGA-SARC"),
    "tcga_skcm": _cfg("tcga_skcm", "TCGA-SKCM"),
    "tcga_stad": _cfg("tcga_stad", "TCGA-STAD"),
    "tcga_tgct": _cfg("tcga_tgct", "TCGA-TGCT"),
    "tcga_thca": _cfg("tcga_thca", "TCGA-THCA"),
    "tcga_thym": _cfg("tcga_thym", "TCGA-THYM"),
    "tcga_ucec": _cfg("tcga_ucec", "TCGA-UCEC"),
    "tcga_ucs": _cfg("tcga_ucs", "TCGA-UCS"),
    "tcga_uvm": _cfg("tcga_uvm", "TCGA-UVM"),
    "cptac": _cfg("cptac", "CPTAC"),
    "mmrf": _cfg("mmrf", "MMRF"),
}


def list_enabled_studies() -> list[str]:
    return [study for study, config in DATASET_CONFIGS.items() if config.enabled]


def ensure_modalities_allowed(study: str, modalities) -> None:
    if isinstance(modalities, str):
        items = [modalities]
    else:
        items = [item for item in modalities if item]
    blocked = [item for item in items if item in MULTIMODAL_MODALITIES]
    if blocked:
        if study in MULTIMODAL_STUDIES:
            pass
        else:
            blocked_text = ", ".join(dict.fromkeys(blocked))
            raise ValueError(
                f"{blocked_text} 只支持 {MULTIMODAL_DISPLAY}；"
                f"{study} 只能用 clinic 单模态 (mlp/snn/cox clinic)"
            )
    hgcn_requested = [item for item in items if item == "hgcn"]
    if hgcn_requested and study not in HGCN_STUDIES:
        raise ValueError(
            f"hgcn 只支持 {HGCN_DISPLAY}；"
            f"{study} 没有组装好的 HGCN 图数据 (SurvPGC_Workspace/hgcn data)"
        )


def get_dataset_config(study: str) -> DatasetConfig:
    try:
        return DATASET_CONFIGS[study]
    except KeyError as exc:
        valid = ", ".join(sorted(DATASET_CONFIGS))
        raise ValueError(f"Unknown study '{study}'. Expected one of: {valid}") from exc


LANDMARK_OFF_TAG = "no_mask"  # 原 static_only(更名前为 landmark_none),2026-10-08 更名(spec §2.5)
STATIC_ONLY_TAG = "static_only"  # 2026-10-08 新语义:稳定字段子集(剔除 diagnoses[]/follow_ups[])
_LANDMARK_TAG_RE = re.compile(rf"^(?:{LANDMARK_OFF_TAG}|{STATIC_ONLY_TAG}|landmark_(\d+))$")
_SCHEME_RUN_TAG_RE = re.compile(rf"^(?:{LANDMARK_OFF_TAG}|{STATIC_ONLY_TAG}|landmark_(\d+))_(L2|L3|L5)$")


def clinic_embedding_dir(study: str, clinic_experiment: str = DEFAULT_CLINIC_EXPERIMENT, landmark_tag: str | None = None) -> Path:
    config = get_dataset_config(study)
    path = CLINIC_OUTPUT_ROOT / config.display_name / "field_bank" / clinic_experiment
    if landmark_tag:
        path = path / landmark_tag
    return path / "embeddings" / "pt"


def clinic_experiment_from_dir(clinic_dir: str | Path) -> str:
    path = Path(clinic_dir)
    if path.name == "pt":
        path = path.parent
    if path.name == "embeddings":
        path = path.parent
    if _LANDMARK_TAG_RE.fullmatch(path.name) or _SCHEME_RUN_TAG_RE.fullmatch(path.name):
        path = path.parent
    return path.name


def _study_from_display_name(display_name: str) -> str:
    for study, config in DATASET_CONFIGS.items():
        if config.display_name == display_name:
            return study
    valid = ", ".join(sorted(config.display_name for config in DATASET_CONFIGS.values()))
    raise ValueError(f"Unknown clinic dataset '{display_name}'. Expected one of: {valid}")


def resolve_clinic_dir(clinic_dir: str | Path) -> Path:
    path = Path(clinic_dir).expanduser().resolve()
    if path.name != "pt":
        pt_dir = path / "embeddings" / "pt"
        if pt_dir.is_dir():
            path = pt_dir
        else:
            pt_dir = path / "pt"
        if pt_dir.is_dir():
            path = pt_dir
    if not path.is_dir():
        raise FileNotFoundError(f"clinic_dir does not exist: {clinic_dir}")
    return path


def resolve_clinic_eval_job(clinic_dir: str | Path) -> dict[str, str | Path]:
    path = resolve_clinic_dir(clinic_dir)
    parts = path.parts
    expected = (
        '.../{dataset}/[longitudinal/]field_bank/{encoding}/{landmark_tag}/embeddings/pt '
        'or .../{dataset}/[longitudinal/]greedy/{encoding}/{landmark_tag}/subsets/{scheme}/embeddings/pt '
        'or .../{dataset}/schemes/{landmark_tag}_{L2|L3|L5}/embeddings/pt '
        'or .../{dataset}/A_manual/{L0-L5|D0-D5|paper_scheme}/embeddings/pt '
        'or .../{dataset}/A_manual/baseline/{paper_scheme}/embeddings/pt '
        'or .../{dataset}/A_manual/HGCN_clinic/{L0-L5} (hgcn modality)'
    )
    if 'HGCN_clinic' in parts:
        idx = parts.index('HGCN_clinic')
        if idx < 2 or idx + 1 >= len(parts) or parts[idx - 1] != 'A_manual':
            raise ValueError(f'clinic_dir must look like {expected}, got: {path}')
        display_name = parts[idx - 2]
        scheme_name = parts[idx + 1]
        study = _study_from_display_name(display_name)
        return {
            'clinic_dir': path,
            'study': study,
            'scheme': f'HGCN_clinic__{scheme_name}',
            'encoding': 'hgcn',
            'landmark_tag': LANDMARK_OFF_TAG,
            'display_name': display_name,
            'run_name': f'{study}__HGCN_clinic__{scheme_name}',
        }
    if len(parts) < 6 or parts[-1] != 'pt' or parts[-2] != 'embeddings':
        raise ValueError(f'clinic_dir must look like {expected}, got: {path}')

    encoding = None
    landmark_tag = None
    if 'field_bank' in parts:
        idx = parts.index('field_bank')
        if idx == 0 or idx + 2 >= len(parts) - 2:
            raise ValueError(f'clinic_dir must look like {expected}, got: {path}')
        parent = parts[idx - 1]
        if parent == 'longitudinal':
            if idx < 2:
                raise ValueError(f'clinic_dir must look like {expected}, got: {path}')
            display_name = parts[idx - 2]
            experiment = 'longitudinal'
        else:
            display_name = parent
            experiment = ''
        encoding = parts[idx + 1]
        if encoding.endswith('_inventory'):
            # outputs/{dataset}/field_bank/{prompt|onehot}_inventory/{policy}/{bank_version}/{pool}/{fit_tag}/{tag}/...
            tail = list(parts[idx + 2:])
            tag_index = next((i for i, value in enumerate(tail)
                              if _LANDMARK_TAG_RE.fullmatch(value)), None)
            if tag_index is None or tag_index < 2:
                raise ValueError(f'clinic_dir inventory bank path is incomplete: {path}')
            landmark_tag = tail[tag_index]
            pool = tail[tag_index - 2]
            fit_tag = tail[tag_index - 1]
            encoding = encoding[:-len('_inventory')]
            scheme = f'{encoding}_inventory__{pool}__{fit_tag}__{landmark_tag}'
        else:
            landmark_tag = parts[idx + 2]
            if encoding not in {'prompt', 'onehot', 'joint_prompt'}:
                raise ValueError(f'clinic_dir encoding must be prompt, onehot or joint_prompt, got: {path}')
            if not _LANDMARK_TAG_RE.fullmatch(landmark_tag):
                raise ValueError(f'clinic_dir landmark_tag must be landmark_none or landmark_{{N}}, got: {path}')
            scheme = f'{encoding}__{landmark_tag}'
        if experiment:
            scheme = f'{experiment}__{scheme}'
    elif 'greedy' in parts:
        idx = parts.index('greedy')
        if idx == 0 or 'subsets' not in parts[idx + 1:]:
            raise ValueError(f'clinic_dir must look like {expected}, got: {path}')
        parent = parts[idx - 1]
        if parent == 'longitudinal':
            if idx < 2:
                raise ValueError(f'clinic_dir must look like {expected}, got: {path}')
            display_name = parts[idx - 2]
            experiment = 'longitudinal'
        else:
            display_name = parent
            experiment = ''
        encoding = parts[idx + 1] if idx + 1 < len(parts) else None
        maybe_tag = parts[idx + 2] if idx + 2 < len(parts) else None
        if encoding not in {'prompt', 'onehot', 'joint_prompt'}:
            raise ValueError(f'clinic_dir encoding must be prompt, onehot or joint_prompt, got: {path}')
        if maybe_tag and _LANDMARK_TAG_RE.fullmatch(maybe_tag):
            landmark_tag = maybe_tag
        subset_idx = parts.index('subsets', idx + 1)
        if subset_idx + 1 >= len(parts) - 2:
            raise ValueError(f'clinic_dir must look like {expected}, got: {path}')
        subset_scheme = parts[subset_idx + 1]
        scheme = f'{encoding}__{landmark_tag}__{subset_scheme}' if landmark_tag else f'{encoding}__{subset_scheme}'
        if experiment:
            scheme = f'{experiment}__{scheme}'
    elif 'A_manual' in parts:
        idx = parts.index('A_manual')
        if idx == 0 or idx + 1 >= len(parts) - 2:
            raise ValueError(f'clinic_dir must look like {expected}, got: {path}')
        display_name = parts[idx - 1]
        scheme_name = parts[idx + 1]
        if scheme_name == 'baseline':
            if idx + 2 >= len(parts) - 2:
                raise ValueError(f'clinic_dir must look like {expected}, got: {path}')
            scheme_name = parts[idx + 2]
            encoding = 'baseline'
            scheme = f'baseline__{scheme_name}'
        elif scheme_name.startswith('D'):
            encoding = 'baseline'
            scheme = scheme_name
        else:
            encoding = 'prompt'
            scheme = scheme_name
        landmark_tag = LANDMARK_OFF_TAG
    elif 'schemes' in parts:
        idx = parts.index('schemes')
        if idx == 0 or idx + 1 >= len(parts) - 2:
            raise ValueError(f'clinic_dir must look like {expected}, got: {path}')
        display_name = parts[idx - 1]
        run_tag = parts[idx + 1]
        match = _SCHEME_RUN_TAG_RE.fullmatch(run_tag)
        if not match:
            raise ValueError(
                f'clinic_dir scheme run tag must be landmark_none_L2/L3/L5 or landmark_{{N}}_L2/L3/L5, got: {path}'
            )
        landmark_tag, encoding = run_tag.rsplit('_', 1)
        scheme = run_tag
    else:
        raise ValueError(f'clinic_dir must look like {expected}, got: {path}')

    study = _study_from_display_name(display_name)
    return {
        'clinic_dir': path,
        'study': study,
        'scheme': scheme,
        'encoding': encoding,
        'landmark_tag': landmark_tag,
        'display_name': display_name,
        'run_name': f'{study}__{scheme}',
    }


def infer_standard_paths(
    study: str,
    repo_root: str | Path = ".",
    *,
    which_splits: str = "5foldcv",
    type_of_path: str = "combine",
    wsi_experiment: str = DEFAULT_WSI_EXPERIMENT,
    clinic_experiment: str = DEFAULT_CLINIC_EXPERIMENT,
    gene_experiment: str = DEFAULT_GENE_EXPERIMENT,
) -> dict[str, Path]:
    config = get_dataset_config(study)
    survpgc_root = SURVPGC_ROOT
    analyzer_root = ANALYZER_DATA_ROOT
    workspace_root = survpgc_root / config.workspace_root
    local_label = analyzer_root / config.metadata_csv
    local_clinical = analyzer_root / config.clinical_csv
    local_split = analyzer_root / "splits" / which_splits / config.study
    return {
        # label / clinical 仅本地（2026-10-06 解耦：PGC 回退已删）
        "label_file": local_label,
        "clinical_file": local_clinical,
        "omics_dir": survpgc_root / config.rna_dir.replace("/combine/", f"/{type_of_path}/"),
        "split_dir": local_split,
        "workspace_root": workspace_root,
        "data_root_dir": workspace_root / "P" / wsi_experiment,
        "clinic_dir": clinic_embedding_dir(study, clinic_experiment),
        "gene_dir": workspace_root / "G" / gene_experiment,
        "local_label_file": local_label,
        "local_clinical_file": local_clinical,
        "local_split_dir": local_split,
    }
