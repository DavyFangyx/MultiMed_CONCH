from __future__ import annotations

from pathlib import Path

from dataset_deployment.registry import SURVPGC_ROOT


HGCN_WSI_EXPERIMENT = "kimianet"
HGCN_GENE_EXPERIMENT = "msigdb_gsea_families"
HGCN_CLINIC_SCHEMES = {f"L{i}" for i in range(6)}
PACK_FILENAMES = ("patients.pkl", "sur_and_time.pkl", "all_data.pkl")


def resolve_study_name(study: str) -> str:
    study = str(study).strip()
    if not study:
        raise ValueError("study is required")
    if not study.startswith("tcga_"):
        study = f"tcga_{study.lower()}"
    return study.lower()


def hgcn_data_root() -> Path:
    return Path(SURVPGC_ROOT) / "SurvPGC_Workspace" / "hgcn data"


def native_study_dir(study: str) -> Path:
    return hgcn_data_root() / resolve_study_name(study)


def hgcn_study_dir(study: str) -> Path:
    return native_study_dir(study)


def hgcn_modality_dirs(study: str, *, clinic_scheme: str = "L0") -> dict[str, Path]:
    root = hgcn_study_dir(study)
    scheme = str(clinic_scheme).strip().upper()
    if not scheme.startswith("L"):
        scheme = f"L{scheme}"
    if scheme not in HGCN_CLINIC_SCHEMES:
        raise ValueError(f"Unsupported clinic scheme: {scheme}")
    return {
        "data_root_dir": root / "P" / HGCN_WSI_EXPERIMENT,
        "gene_dir": root / "G" / HGCN_GENE_EXPERIMENT,
        "clinic_dir": root / "C" / scheme,
    }


def hgcn_pack_dir(
    study: str,
    *,
    wsi_experiment: str,
    gene_experiment: str,
    clinic_scheme: str,
) -> Path:
    return (
        hgcn_study_dir(study)
        / "pack"
        / f"{wsi_experiment}__{gene_experiment}__{clinic_scheme}"
    )
