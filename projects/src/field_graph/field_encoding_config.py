"""External, machine-readable type/thermometer/binary configuration for ordinary encoding.

Ordered field types keep the name ``ordinal`` (``ORDINAL_FIELDS`` /
``ordinal_spec``); the non-default cumulative 0/1 encoding built from those
levels is registered as ``thermometer``.  One shared source of truth for the
graph side and the prediction side: ``resolve_field_kind`` follows the official
GDC dictionary type, then the explicit overrides below.  Nothing in this module
reads survival outcomes or model C; the encoder never selects a kind or level
from data.

Ordered levels must come from an external fixed definition.  Where the
external system has substages or mixed grading systems that cannot be forced
into a single total order, those values are listed as ``pending`` and are NOT
silently ordered; the encoder reports them explicitly.
"""
from __future__ import annotations

from typing import Any

# Extra tokens that mark a placeholder VALUE for staging/grading fields (the
# shared missingness vocabulary covers unknown/not reported/not evaluated, but
# the TNM placeholders TX/NX/MX/GX/Stage X need an explicit list).  These are
# field-scoped: they must never drop a legitimate "X" in an unrelated
# unordered field.
STAGE_PLACEHOLDER_VALUES = {
    "tx", "nx", "mx", "gx", "stage x", "x",
    "not evaluated", "cannot be assessed", "indeterminate",
}

# --- C-level same-day object semantics (declaration only; E consumes) ---
# Fields whose same-day values are meaningful parts of one object and must be
# joined rather than picked.  This is the single source of the rule;
# discovery.landmark must not carry its own copy.
SAME_DAY_JOIN_FIELDS = frozenset({
    "diagnoses[].laterality",
    "diagnoses[].tissue_or_organ_of_origin",
    "diagnoses[].sites_of_involvement",
})

# Explicit official array[enum] fields whose values are member sets, not one
# composite category.  This is a declaration, never inferred from delimiters:
# the same ``|`` in a scalar aggregate (e.g. ``prior_treatment=No | Yes``) stays
# the already-adjudicated unordered one-hot category.
SET_FIELDS = frozenset({
    "diagnoses[].ann_arbor_b_symptoms_described_array",
    "diagnoses[].pathology_details[].tumor_level_prostate",
    "diagnoses[].sites_of_involvement",
    "diagnoses[].treatments[].route_of_administration",
    "diagnoses[].treatments[].treatment_anatomic_sites",
    "diagnoses[].weiss_assessment_findings",
    "exposures[].chemical_exposure_type",
    "exposures[].occupation_type",
    "follow_ups[].imaging_anatomic_site",
    "follow_ups[].other_clinical_attributes[].comorbidities",
    "follow_ups[].other_clinical_attributes[].risk_factors",
    "follow_ups[].other_clinical_attributes[].viral_hepatitis_serology_tests",
})

# Field-scoped sentinel exceptions: ``NA`` is a legal tissue-source-site code
# for this derived field (barcode second segment), but remains a placeholder in
# every other field.  The global missingness vocabulary is unchanged.
FIELD_REAL_TOKENS = {
    "field_signal_03_tss_code": frozenset({"na"}),
}

# LEGACY same-day grouping key for the old atomic treatment scalar extraction
# (``landmark._same_day_resolution``), retained so old snapshots can still be
# read.  The current mainline treatment_event object key is different and is
# defined in ``treatment_group.py``: parent diagnosis x treatment_type x
# days_to_treatment_start.  End day and cycle count are object content there,
# never key attributes.  Do not use this constant for new treatment objects.
TREATMENT_OBJECT_KEY_ATTRS = (
    "days_to_treatment_start",
    "days_to_treatment_end",
    "number_of_cycles",
    "treatment_type",
)
STAGE_CONTEXT_FIELDS = {
    "diagnoses[].ajcc_clinical_m", "diagnoses[].ajcc_clinical_n",
    "diagnoses[].ajcc_clinical_stage", "diagnoses[].ajcc_clinical_t",
    "diagnoses[].ajcc_pathologic_m", "diagnoses[].ajcc_pathologic_n",
    "diagnoses[].ajcc_pathologic_stage", "diagnoses[].ajcc_pathologic_t",
    "diagnoses[].figo_stage", "diagnoses[].tumor_grade",
}

# Field type: ordinal.  Levels are ordered worst-last (index 0 = best/mildest).
# `pending` lists the real observed values the external system does not fix
# into a total order; they are reported, never force-ordered.
ORDINAL_FIELDS: dict[str, dict[str, Any]] = {
    "diagnoses[].ajcc_clinical_m": {
        "levels": ["M0", "M1"],
        "evidence": "AJCC Cancer Staging Manual, 8th ed., M category (M0 no distant metastasis < M1)",
        "scope": "TCGA cases with AJCC M recorded; mixed AJCC editions flagged in raw values",
        "pending": ["M1a", "M1b", "M1c"],
    },
    "diagnoses[].ajcc_clinical_n": {
        "levels": ["N0", "N1", "N2", "N3"],
        "evidence": "AJCC Cancer Staging Manual, 8th ed., N category (N0 < N1 < N2 < N3)",
        "scope": "TCGA cases with AJCC N recorded",
        "pending": ["N2a", "N2b", "N2c"],
    },
    "diagnoses[].ajcc_clinical_stage": {
        "levels": ["Stage I", "Stage II", "Stage III", "Stage IV"],
        "evidence": "AJCC Cancer Staging Manual, 8th ed., overall clinical stage (I < II < III < IV); lettered substages left pending",
        "scope": "TCGA cases with AJCC clinical stage",
        "pending": ["Stage IVA", "Stage IVB", "Stage IVC"],
    },
    "diagnoses[].ajcc_clinical_t": {
        "levels": ["T1", "T2", "T3", "T4"],
        "evidence": "AJCC Cancer Staging Manual, 8th ed., T category (T1 < T2 < T3 < T4)",
        "scope": "TCGA cases with AJCC T recorded",
        "pending": ["T2a", "T2b", "T3a", "T3b", "T4a", "T4b"],
    },
    "diagnoses[].ajcc_pathologic_m": {
        "levels": ["M0", "M1"],
        "evidence": "AJCC Cancer Staging Manual, 8th ed., M category (M0 < M1)",
        "scope": "TCGA cases with AJCC pathologic M",
        "pending": ["M1a", "M1b", "M1c"],
    },
    "diagnoses[].ajcc_pathologic_n": {
        "levels": ["N0", "N1", "N2", "N3"],
        "evidence": "AJCC Cancer Staging Manual, 8th ed., N category (N0 < N1 < N2 < N3)",
        "scope": "TCGA cases with AJCC pathologic N",
        "pending": ["N1a", "N1b", "N2a", "N2b", "N2c", "N3a", "N3b"],
    },
    "diagnoses[].ajcc_pathologic_stage": {
        "levels": ["Stage 0", "Stage I", "Stage II", "Stage III", "Stage IV"],
        "evidence": "AJCC Cancer Staging Manual, 8th ed., overall pathologic stage (0 < I < II < III < IV); lettered substages left pending",
        "scope": "TCGA cases with AJCC pathologic stage",
        "pending": ["Stage 0a", "Stage 0is", "Stage IA", "Stage IB", "Stage IIA",
                    "Stage IIB", "Stage IIC", "Stage IIIA", "Stage IIIB", "Stage IIIC",
                    "Stage IVA", "Stage IVB", "Stage IVC"],
    },
    "diagnoses[].ajcc_pathologic_t": {
        "levels": ["T0", "T1", "T2", "T3", "T4"],
        "evidence": "AJCC Cancer Staging Manual, 8th ed., T category (T0 < T1 < T2 < T3 < T4); Tis/Ta are non-invasive descriptors left pending",
        "scope": "TCGA cases with AJCC pathologic T",
        "pending": ["T1a", "T1b", "T1c", "T2a", "T2b", "T3a", "T3b",
                    "T4a", "T4b", "Ta", "Tis"],
    },
    "diagnoses[].calgb_risk_group": {
        "levels": ["Favorable", "Intermediate/Normal", "Poor"],
        "evidence": "CALGB 8461 risk stratification for adult AML (cytogenetic risk groups)",
        "scope": "AML (TCGA-LAML)",
        "pending": [],
    },
    "diagnoses[].child_pugh_classification": {
        "levels": ["A", "B", "C"],
        "evidence": "Child-Pugh classification (Pugh RN et al., Br J Surg 1973; A best < B < C worst)",
        "scope": "Liver cancer (TCGA-LIHC)",
        "pending": [],
    },
    "diagnoses[].ishak_fibrosis_score": {
        "levels": ["0 - No Fibrosis", "1,2 - Portal Fibrosis", "3,4 - Fibrous Septa",
                   "5 - Nodular Formation and Incomplete Cirrhosis", "6 - Established Cirrhosis"],
        "evidence": "Ishak K et al., J Hepatol 1995; Histological grading and staging of chronic hepatitis",
        "scope": "Liver cancer (TCGA-LIHC)",
        "pending": [],
    },
    "diagnoses[].pathology_details[].extranodal_extension": {
        "levels": ["No Extranodal Extension", "Microscopic Extension", "Gross Extension"],
        "evidence": "AJCC head-and-neck pathology descriptor for extranodal extension (none < microscopic < gross)",
        "scope": "Head and neck (TCGA-HNSC)",
        "pending": [],
    },
    "diagnoses[].pathology_details[].vascular_invasion_type": {
        "levels": ["No Vascular Invasion", "Micro", "Macro"],
        "evidence": "pathology vascular-invasion extent descriptor (none < micro < macro)",
        "scope": "TCGA cases with vascular invasion type recorded",
        "pending": [],
    },
    "diagnoses[].tumor_grade": {
        "levels": ["G1", "G2", "G3", "G4"],
        "evidence": "GDC tumor_grade numeric grades G1<G2<G3<G4 (NCI tumor grade definition); "
                   "BLCA uses the independent two-tier Low Grade < High Grade system instead "
                   "(NCI bladder PDQ / SEER bladder grade training)",
        "scope": "per-cancer grading system; same number across cancers is not the same biological scale",
        "dataset_overrides": {
            "TCGA-BLCA": {"levels": ["Low Grade", "High Grade"],
                          "evidence": "NCI bladder cancer treatment PDQ / SEER bladder cancer evaluation grade: two-tier Low Grade < High Grade"},
        },
        "pending": ["GB", "High Grade", "Low Grade", "GX"],
    },
}

# Kind: binary.  One column; zero_level -> 0, one_level -> 1.  Direction follows
# the official GDC enumeration order (No before Yes) or the standard presence
# flag; documented per field so the direction is fixed, never data-driven.
BINARY_FIELDS: dict[str, dict[str, str]] = {
    "demographic.sex_at_birth": {"zero": "female", "one": "male",
                                 "evidence": "GDC enum order (Female, Male)"},
    "diagnoses[].melanoma_known_primary": {"zero": "No", "one": "Yes",
                                           "evidence": "presence flag; GDC enum order (No, Yes)"},
    "diagnoses[].ulceration_indicator": {"zero": "No", "one": "Yes",
                                         "evidence": "presence flag; GDC enum (No, Yes)"},
    "diagnoses[].prior_malignancy": {"zero": "no", "one": "yes",
                                     "evidence": "presence flag; GDC enum order (no, yes)"},
    "diagnoses[].synchronous_malignancy": {"zero": "No", "one": "Yes",
                                           "evidence": "presence flag; GDC enum order (No, Yes)"},
    "diagnoses[].prior_treatment": {"zero": "No", "one": "Yes",
                                    "evidence": "presence flag; GDC enum order (No, Yes)"},
    "diagnoses[].pathology_details[].consistent_pathology_review": {"zero": "No", "one": "Yes",
                                                                     "evidence": "presence flag; GDC enum order (No, Yes)"},
    "diagnoses[].treatments[].treatment_or_therapy": {"zero": "No", "one": "Yes",
                                                      "evidence": "presence flag; GDC enum order (No, Yes)"},
    "exposures[].alcohol_history": {"zero": "No", "one": "Yes",
                                    "evidence": "presence flag; GDC enum order (No, Yes)"},
    "family_histories[].relative_with_cancer_history": {"zero": "no", "one": "yes",
                                                         "evidence": "presence flag; GDC enum order (no, yes)"},
    "diagnoses[].pathology_details[].lymphatic_invasion_present": {"zero": "No", "one": "Yes",
                                                                    "evidence": "presence flag; GDC enum order (No, Yes)"},
    "diagnoses[].pathology_details[].vascular_invasion_present": {"zero": "No", "one": "Yes",
                                                                   "evidence": "presence flag; GDC enum order (No, Yes)"},
    "diagnoses[].pathology_details[].extracapsular_extension_present": {"zero": "No", "one": "Yes",
                                                                         "evidence": "presence flag; GDC enum order (No, Yes)"},
    "diagnoses[].pathology_details[].perineural_invasion_present": {"zero": "No", "one": "Yes",
                                                                     "evidence": "presence flag; GDC enum order (No, Yes)"},
    "diagnoses[].pathology_details[].margin_status": {"zero": "Uninvolved", "one": "Involved",
                                                       "evidence": "pathology margin status; Involved is the positive finding"},
}

# Per-field extra placeholder values (observed placeholders specific to one
# field's official enum; never applied to unrelated unordered fields).
BINARY_FIELD_PLACEHOLDERS: dict[str, set[str]] = {
    "diagnoses[].pathology_details[].margin_status": {"Indeterminate"},
}

# Explicit unordered overrides (official type absent or project-injected).
UNORDERED_OVERRIDES = {
    "field_signal_03_tss_code": "project-injected unordered tissue source site code",
    # Official-enum fields that must never be flipped to continuous by parsing:
    "diagnoses[].figo_staging_edition_year": "edition year is a categorical label, not a number",
    "diagnoses[].ajcc_staging_system_edition": "edition label is a categorical label, not a number",
}

# Real observed values/fields whose order cannot be fixed from the external
# system yet.  They are reported to the user, never force-ordered, never
# silently encoded as 0, and never used to drop patients.
TO_ADJUDICATE: dict[str, str] = {
    "diagnoses[].tumor_grade":
        "GB and multi-system aggregate strings (e.g. Gx | High Grade) remain "
        "pending; per-dataset level lists are adopted (G1-G4 except BLCA Low<High)",
    "diagnoses[].figo_stage":
        "FIGO lettered substages (IA..IIIC) order not fixed in this config",
    "diagnoses[].prior_treatment":
        "aggregated 'No | Yes' is a legal multi-record category (one-hot); "
        "record selection/aggregation unchanged",
    "diagnoses[].ajcc_clinical_stage":
        "lettered substages Stage IVA/IVB/IVC left pending",
    "diagnoses[].ajcc_pathologic_t":
        "Ta/Tis and lettered substages left pending",
    "diagnoses[].ajcc_pathologic_n":
        "lettered substages (N1a..N3b) left pending",
    "diagnoses[].ajcc_pathologic_m":
        "lettered substages M1a/M1b/M1c left pending",
    "diagnoses[].ajcc_clinical_t":
        "lettered substages (T2a..T4b) left pending",
    "diagnoses[].ajcc_clinical_n":
        "lettered substages (N2a/N2b/N2c) left pending",
}


def ordinal_spec(field: str, dataset: str | None = None) -> dict[str, Any]:
    """Resolve the ordinal spec for one dataset (dataset-specific systems)."""
    base = dict(ORDINAL_FIELDS[field])
    override = (base.get("dataset_overrides") or {}).get(str(dataset or ""))
    if override:
        merged = dict(base)
        merged["levels"] = list(override.get("levels", base.get("levels", [])))
        merged["evidence"] = override.get("evidence", base.get("evidence", ""))
        merged["pending"] = [*(base.get("pending") or []),
                             *(override.get("pending") or [])]
        return merged
    return base


def placeholder_tokens_for(field: str) -> set[str]:
    """Field-scoped placeholder tokens (staging X + per-field extras)."""
    tokens = set()
    if field in STAGE_CONTEXT_FIELDS:
        tokens.update(STAGE_PLACEHOLDER_VALUES)
    tokens.update(BINARY_FIELD_PLACEHOLDERS.get(field, set()))
    return tokens


def legal_real_tokens_for(field: str) -> set[str]:
    """Field-scoped sentinel tokens that are legal real values for this field."""
    return set(FIELD_REAL_TOKENS.get(field, ()))


def resolve_field_kind(field: str, official_meta: dict[str, dict[str, str]],
                       *, allow_thermometer: bool = False) -> str:
    """numeric | unordered | binary | thermometer | pending.

    ``ordinal`` remains the field's ordered type; ``thermometer`` is the
    non-default cumulative 0/1 encoding built from its levels.  User ruling
    (2026-12-08): every discrete field (ordinal, unordered and legal aggregate
    categories) defaults to plain one-hot with rare=1; continuous fields keep
    their raw values under train-fold mean/std z-scoring.  Official GDC type
    wins for numeric vs categorical; a numeric-looking enum value never flips a
    field to continuous.  The thermometer cumulative reference exists as an
    isolated non-default reference only (``allow_thermometer=True``), never
    auto-selected: 这种编码方式确实存在，但它并不是目前生存分析中最主流、最常见的有序变量编码方式。

    A field with no official type must be covered by an explicit override
    (e.g. the injected TSS code); otherwise it is ``pending`` and the encoder
    reports it instead of silently falling back to one-hot.

    Binary direction is fixed only for entities that hold a single record per
    patient (``demographic.*``). Fields under an array entity (``diagnoses[]``,
    ``pathology_details[]``, ``treatments[]``, ``exposures[]``,
    ``family_histories[]``) can collapse multiple records into a legal
    aggregate such as ``No | Yes``; they are encoded as unordered categories,
    never rejected by a one-column binary rule.
    """
    from discovery.field_bank_spec import _is_numeric_type

    if field in BINARY_FIELDS:
        return "binary" if "[]" not in field else "unordered"
    if allow_thermometer and field in ORDINAL_FIELDS:
        return "thermometer"
    if field in UNORDERED_OVERRIDES:
        return "unordered"
    official = official_meta.get(field) or {}
    type_text = str(official.get("type", "")).strip()
    if not type_text:
        return "pending"
    if field in SET_FIELDS or type_text.startswith("array[enum]"):
        return "set"
    if _is_numeric_type(type_text):
        return "numeric"
    return "unordered"


def pending_note(field: str, dataset: str | None = None) -> str:
    if field in ORDINAL_FIELDS:
        spec = ordinal_spec(field, dataset)
        pending = spec.get("pending") or []
        if pending:
            return "pending levels: " + ", ".join(pending)
    return TO_ADJUDICATE.get(field, "")


def config_rows() -> list[dict[str, str]]:
    """Machine-readable supplemental table (thermometer/binary/evidence/pending)."""
    rows: list[dict[str, str]] = [{
        "field": "(default policy)", "kind": "onehot_rare1",
        "levels": "all discrete fields = one-hot, rare=1 (no category merge)",
        "evidence": "user ruling 2026-12-08: continuous keeps raw value under "
                   "train-fold mean/std z-score (ddof=0), missing mean-filled -> 0",
        "scope": "official type wins; numeric-looking enum never flips to continuous; "
                 "missing/unknown official type without explicit override -> pending",
        "pending": "",
    }]
    for field, spec in sorted(ORDINAL_FIELDS.items()):
        rows.append({
            "field": field, "kind": "thermometer_reference_only",
            "levels": " < ".join(spec["levels"]),
            "evidence": spec["evidence"],
            "scope": spec["scope"],
            "pending": ", ".join(spec.get("pending") or []),
        })
        for dataset, override in sorted((spec.get("dataset_overrides") or {}).items()):
            rows.append({
                "field": field, "kind": "thermometer_reference_only",
                "levels": " < ".join(override.get("levels", [])),
                "evidence": override.get("evidence", ""),
                "scope": f"{spec['scope']}; dataset override {dataset}",
                "pending": ", ".join([*(spec.get("pending") or []),
                                      *(override.get("pending") or [])]),
            })
    for field, spec in sorted(BINARY_FIELDS.items()):
        multi_record = "[]" in field
        rows.append({
            "field": field,
            "kind": "unordered_multi_record" if multi_record else "binary",
            "levels": f"{spec['zero']}=0, {spec['one']}=1",
            "evidence": spec["evidence"],
            "scope": ("multi-record entity: collapse aggregates (e.g. 'No | Yes') "
                      "are legal one-hot categories; direction levels only flag "
                      "values outside No/Yes" if multi_record else "single-record entity"),
            "pending": "",
        })
    for field, reason in sorted(TO_ADJUDICATE.items()):
        rows.append({
            "field": field, "kind": "advisory",
            "levels": "", "evidence": "", "scope": "", "pending": reason,
        })
    return rows


__all__ = [
    "BINARY_FIELD_PLACEHOLDERS", "BINARY_FIELDS", "FIELD_REAL_TOKENS",
    "ORDINAL_FIELDS", "SET_FIELDS", "STAGE_CONTEXT_FIELDS",
    "STAGE_PLACEHOLDER_VALUES", "TO_ADJUDICATE", "UNORDERED_OVERRIDES",
    "config_rows", "legal_real_tokens_for", "ordinal_spec", "pending_note",
    "placeholder_tokens_for", "resolve_field_kind",
]
