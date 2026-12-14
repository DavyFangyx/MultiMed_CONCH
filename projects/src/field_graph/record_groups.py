"""Aggregator for the remaining record-object groups.

Each module owns its own extraction/spec; this file only merges the group
declarations and per-patient object rows for the shared snapshot/inventory
content layer.  It is not an encoding framework.
"""
from __future__ import annotations

from typing import Any, Mapping, Sequence

from . import exposure_group, family_group, oca_group, treatment_group

MODULES = (family_group, exposure_group, treatment_group, oca_group)
ALL_SPECS: dict[str, dict[str, Any]] = {}
for module in MODULES:
    ALL_SPECS.update({name: dict(spec) for name, spec in module.SPECS.items()})

# Source family -> component names that are registered in the logical group.
SOURCE_FAMILIES = {
    "family_histories[]": sorted({c for m in (family_group,) for s in m.SPECS.values() for c in s.get("components", [])}),
    "exposures[]": sorted({c for m in (exposure_group,) for s in m.SPECS.values() for c in s.get("components", [])}),
    "diagnoses[].treatments[]": sorted({c for m in (treatment_group,) for s in m.SPECS.values() for c in s.get("components", [])}),
    "follow_ups[].other_clinical_attributes[]": sorted({c for m in (oca_group,) for s in m.SPECS.values() for c in s.get("components", [])}),
}


def build_patient_record_groups(case: Mapping[str, Any], landmark: Mapping[str, Any],
                                patient: str, dataset: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for module in MODULES:
        builder = getattr(module, f"build_patient_{module.__name__.split('_')[0]}_groups", None)
        # explicit names (kept clear rather than relying on module naming)
        if module is family_group:
            builder = module.build_patient_family_groups
        elif module is exposure_group:
            builder = module.build_patient_exposure_groups
        elif module is treatment_group:
            builder = module.build_patient_treatment_groups
        elif module is oca_group:
            builder = module.build_patient_oca_groups
        if builder is None:
            raise AttributeError(f"missing builder in {module.__name__}")
        rows.extend(builder(case, landmark, patient, dataset))
    return rows


def inventory_group_rows(cases: Mapping[str, Mapping[str, Any]], split_ids: Sequence[str],
                         dataset: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for module in MODULES:
        rows.extend(module.inventory_group_rows(cases, split_ids, dataset))
    return rows


def patient_group_content(snapshot: Mapping[str, Any], patient: str,
                          group: str, *, include_unselected: bool = False) -> list[dict[str, Any]]:
    """Read complete object rows for one patient/group from snapshot content.

    By default only D/E selected content is returned.  ``include_unselected``
    is an explicit audit/source view and does not delete source rows from the
    snapshot.
    """
    if group not in ALL_SPECS and group not in (snapshot.get("groups") or {}):
        raise KeyError(f"unknown record group: {group}")
    rows = [row for row in (snapshot.get("object_rows") or {}).get(str(patient), [])
            if row.get("group") == group]
    if include_unselected:
        return rows
    return [row for row in rows if row.get("selected", 1) == 1]
