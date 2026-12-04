#!/usr/bin/env python3
"""Compare two accepted field-pool inventories unit by unit.

The new inventory keeps the same CSV schema as the accepted ``RV分离`` version
plus two complete-R-state columns (``r_state_frequency``, ``r_state_count``).
This script reports every unit whose pool membership, admission basis, support
or R-state status changed, so the R-state correction can be reviewed without
re-reading the whole registry.

Usage (projects/ root):
  python scripts/field_pool_inventory_diff.py \
    --old results/field_pool_inventory_20261202_RV分离 \
    --new results/field_pool_inventory_20261202_RSTATE \
    --out results/field_pool_inventory_20261202_RSTATE/diff_vs_RV分离
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


BOOL_FIELDS = ("in_formal_dp_pool", "in_research_pool", "r_variable", "v_variable")
INT_FIELDS = ("support_n", "r_state_count", "value_unique_count", "observed_patients",
              "placeholder_patients", "missing_patients", "split_patients")
FLOAT_FIELDS = ("coverage",)
TEXT_FIELDS = ("category", "role", "formal_admission_basis", "support_basis",
               "support_flag", "r_temporal_status", "temporal_status",
               "current_use", "formal_exclusion_reason", "research_exclusion_reason")


def _read_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8-sig") as handle:
        return json.load(handle)


def _read_registry(path: Path) -> dict[tuple[str, str], dict[str, str]]:
    registry = path / "field_registry.csv"
    if not registry.is_file():
        raise FileNotFoundError(f"field_registry.csv missing: {registry}")
    with registry.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = [dict(row) for row in csv.DictReader(handle)]
    result = {}
    for row in rows:
        key = (str(row.get("dataset", "")).strip(), str(row.get("field_path", "")).strip())
        if not all(key):
            raise ValueError(f"registry row lacks dataset/field_path in {registry}: {row}")
        if key in result:
            raise ValueError(f"duplicate registry row in {registry}: {key}")
        result[key] = row
    return result


def _as_bool(value) -> bool:
    return str(value).strip().lower() in {"1", "true", "yes", "y"}


def _as_int(value) -> int:
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return 0


def _as_float(value) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def _normal(value: str, field_name: str):
    if field_name in BOOL_FIELDS:
        return _as_bool(value)
    if field_name in INT_FIELDS:
        return _as_int(value)
    if field_name in FLOAT_FIELDS:
        return _as_float(value)
    return str(value or "")


def _has_value(row: dict[str, str], name: str) -> bool:
    value = row.get(name)
    return value is not None and str(value).strip() != ""


def _write_csv(path: Path, columns: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def diff_inventories(old_dir: Path, new_dir: Path, out_dir: Path) -> dict:
    old = _read_registry(old_dir)
    new = _read_registry(new_dir)
    old_keys, new_keys = set(old), set(new)
    keys = sorted(old_keys | new_keys)

    units: list[dict] = []
    membership: list[dict] = []
    support: list[dict] = []
    r_state: list[dict] = []
    added: list[dict] = []
    removed: list[dict] = []

    for key in keys:
        dataset, field = key
        left = old.get(key)
        right = new.get(key)
        if left is None:
            added.append({"dataset": dataset, "field_path": field})
            continue
        if right is None:
            removed.append({"dataset": dataset, "field_path": field})
            continue

        changed = []
        row = {"dataset": dataset, "field_path": field, "new_only_r_state": False}
        for name in (*TEXT_FIELDS, *BOOL_FIELDS, *INT_FIELDS, *FLOAT_FIELDS):
            old_value = _normal(left.get(name, ""), name)
            new_value = _normal(right.get(name, ""), name)
            row[f"old_{name}"] = old_value
            row[f"new_{name}"] = new_value
            if not _has_value(left, name):
                # The old inventory predates this column; its absence is not a
                # semantic change.  Count it once as new metadata.
                if name in {"r_state_count", "r_state_frequency"} and _has_value(right, name):
                    row["new_only_r_state"] = True
                continue
            if old_value != new_value:
                changed.append(name)
        # Complete-state frequency is only present in the new inventory.
        row["old_r_state_frequency"] = left.get("r_state_frequency", "")
        row["new_r_state_frequency"] = right.get("r_state_frequency", "")
        if row["old_r_state_frequency"] and row["old_r_state_frequency"] != row["new_r_state_frequency"]:
            changed.append("r_state_frequency")
        row["changed"] = "|".join(changed)
        row["n_changed"] = len(changed)
        units.append(row)

        if (
            _as_bool(left.get("in_formal_dp_pool")) != _as_bool(right.get("in_formal_dp_pool"))
            or _as_bool(left.get("in_research_pool")) != _as_bool(right.get("in_research_pool"))
        ):
            membership.append({
                "dataset": dataset, "field_path": field,
                "old_in_formal": _as_bool(left.get("in_formal_dp_pool")),
                "new_in_formal": _as_bool(right.get("in_formal_dp_pool")),
                "old_in_research": _as_bool(left.get("in_research_pool")),
                "new_in_research": _as_bool(right.get("in_research_pool")),
                "old_reason": left.get("formal_exclusion_reason", "") or left.get("research_exclusion_reason", ""),
                "new_reason": right.get("formal_exclusion_reason", "") or right.get("research_exclusion_reason", ""),
            })
        if (
            _as_int(left.get("support_n")) != _as_int(right.get("support_n"))
            or str(left.get("support_basis", "")) != str(right.get("support_basis", ""))
            or str(left.get("support_flag", "")) != str(right.get("support_flag", ""))
        ):
            support.append({
                "dataset": dataset, "field_path": field,
                "old_basis": left.get("support_basis", ""), "new_basis": right.get("support_basis", ""),
                "old_n": _as_int(left.get("support_n")), "new_n": _as_int(right.get("support_n")),
                "old_flag": left.get("support_flag", ""), "new_flag": right.get("support_flag", ""),
            })
        old_r_state_count = left.get("r_state_count", "") if _has_value(left, "r_state_count") else None
        if (
            (old_r_state_count is not None and _as_int(old_r_state_count) != _as_int(right.get("r_state_count")))
            or str(left.get("r_temporal_status", "")) != str(right.get("r_temporal_status", ""))
        ):
            r_state.append({
                "dataset": dataset, "field_path": field,
                "old_r_state_count": old_r_state_count,
                "new_r_state_count": _as_int(right.get("r_state_count")),
                "old_r_temporal_status": left.get("r_temporal_status", ""),
                "new_r_temporal_status": right.get("r_temporal_status", ""),
                "old_placeholder": _as_int(left.get("placeholder_patients")),
                "new_r_state_frequency": right.get("r_state_frequency", ""),
            })

    old_preflight = _read_json(old_dir / "preflight.json")
    new_preflight = _read_json(new_dir / "preflight.json")
    summary = {
        "old_dir": str(old_dir),
        "new_dir": str(new_dir),
        "old_policy_version": (old_preflight.get("policy") or {}).get("version", ""),
        "new_policy_version": (new_preflight.get("policy") or {}).get("version", ""),
        "old_status": old_preflight.get("status"),
        "new_status": new_preflight.get("status"),
        "units_old": len(old),
        "units_new": len(new),
        "units_compared": len(units),
        "units_added": len(added),
        "units_removed": len(removed),
        "units_changed": sum(1 for row in units if row["n_changed"]),
        "units_with_new_r_state_metadata": sum(1 for row in units if row["new_only_r_state"]),
        "membership_changes": len(membership),
        "support_changes": len(support),
        "r_state_changes": len(r_state),
        "changed_field_counts": {},
        "totals_old": old_preflight.get("totals", {}),
        "totals_new": new_preflight.get("totals", {}),
    }
    changed_counts: dict[str, int] = {}
    for row in units:
        for name in row["changed"].split("|") if row["changed"] else []:
            changed_counts[name] = changed_counts.get(name, 0) + 1
    summary["changed_field_counts"] = dict(sorted(changed_counts.items()))

    columns = ["dataset", "field_path", "n_changed", "changed"]
    for name in (*TEXT_FIELDS, *BOOL_FIELDS, *INT_FIELDS, *FLOAT_FIELDS):
        columns.extend([f"old_{name}", f"new_{name}"])
    columns.extend(["old_r_state_frequency", "new_r_state_frequency"])
    _write_csv(out_dir / "diff_units.csv", columns, units)
    _write_csv(out_dir / "membership_changes.csv", [
        "dataset", "field_path", "old_in_formal", "new_in_formal",
        "old_in_research", "new_in_research", "old_reason", "new_reason",
    ], membership)
    _write_csv(out_dir / "support_changes.csv", [
        "dataset", "field_path", "old_basis", "new_basis", "old_n", "new_n", "old_flag", "new_flag",
    ], support)
    _write_csv(out_dir / "r_state_changes.csv", [
        "dataset", "field_path", "old_r_state_count", "new_r_state_count",
        "old_r_temporal_status", "new_r_temporal_status", "old_placeholder", "new_r_state_frequency",
    ], r_state)
    _write_csv(out_dir / "added_units.csv", ["dataset", "field_path"], added)
    _write_csv(out_dir / "removed_units.csv", ["dataset", "field_path"], removed)
    _write_json(out_dir / "diff_summary.json", summary)
    return summary


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--old", type=Path, required=True)
    parser.add_argument("--new", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    summary = diff_inventories(args.old, args.new, args.out)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
