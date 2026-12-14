"""Fixed tau (months) configuration for the RF binarization target.

The per-cancer tau values are explicit user-frozen constants; there is no tau
search, no quantile/percentile derivation, and no KM-based tau selection.
An ordinary ``tau`` override parameter may exist at the CLI level for
sensitivity checks, but the screening driver never searches tau.
"""

from __future__ import annotations

TAU_OS_12 = {"TCGA-GBM", "TCGA-LAML", "TCGA-PAAD"}
TAU_OS_36 = {
    "TCGA-BLCA",
    "TCGA-HNSC",
    "TCGA-KIRC",
    "TCGA-LUAD",
    "TCGA-LUSC",
    "TCGA-OV",
    "TCGA-SKCM",
    "TCGA-STAD",
    "TCGA_LIHC",
}
TAU_PFI_12 = {"TCGA-DLBC", "TCGA-READ", "TCGA-TGCT"}
TAU_PFI_36 = {"TCGA-BRCA", "TCGA-LGG", "TCGA-PRAD", "TCGA-THCA", "TCGA-THYM"}

TAU_MONTHS = {
    "OS": {**{d: 12 for d in TAU_OS_12}, **{d: 36 for d in TAU_OS_36}},
    "PFI": {**{d: 12 for d in TAU_PFI_12}, **{d: 36 for d in TAU_PFI_36}},
}


def tau_months_for(dataset: str, endpoint: str) -> int:
    """Return the frozen tau for a dataset/endpoint; unlisted datasets raise."""
    endpoint = str(endpoint or "OS").strip().upper()
    if endpoint not in TAU_MONTHS:
        raise ValueError(f"unsupported endpoint {endpoint!r}; expected OS or PFI")
    table = TAU_MONTHS[endpoint]
    if dataset not in table:
        raise ValueError(
            f"no fixed tau for {dataset} under endpoint {endpoint}; "
            "tau is an explicit per-cancer constant, not a searched parameter"
        )
    return table[dataset]
