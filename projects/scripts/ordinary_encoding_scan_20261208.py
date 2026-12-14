#!/usr/bin/env python3
"""Scan the real pool for ordinary-encoding support: per-field, per-dataset
counts of OK / placeholder / unknown-level / conflict / non-numeric values.

Read-only over the accepted research snapshots; writes the supplemental
tables used for the user's ruling.  No training, no outcome read.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path("/data/fangyuxuan/projects/medical_dl/trident_project/CONCH-main/projects")
sys.path.insert(0, str(ROOT / "src"))
OUT = ROOT / "results/ordinary_encoding_20261208"
SNAP = ROOT / "results/field_pool_snapshots_20261202_RSTATE/research"

from field_graph.field_encoding_config import (  # noqa: E402
    BINARY_FIELDS, config_rows, ordinal_spec, placeholder_tokens_for,
    resolve_field_kind,
)
from field_graph.shared_rv_view import part_state, split_parts  # noqa: E402
from discovery.field_bank_spec import load_official_field_meta  # noqa: E402
from common.types import to_numeric  # noqa: E402


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    meta = load_official_field_meta()
    rows = []
    for dataset_dir in sorted(SNAP.iterdir()):
        if not dataset_dir.is_dir():
            continue
        dataset = dataset_dir.name
        snapshot = json.loads((dataset_dir / "snapshot.json").read_text(encoding="utf-8"))
        for field, node in snapshot.get("nodes", {}).items():
            kind = resolve_field_kind(field, meta)
            if kind == "pending":
                rows.append({
                    "dataset": dataset, "field": field, "kind": kind,
                    "n_V_observed": len(node.get("V", {})),
                    "ok": 0, "placeholder": 0, "missing": 0, "conflict": 0,
                    "unknown_level": 0, "non_numeric": 0, "pending_field": 1,
                    "examples": "pending: no official GDC type and no explicit override",
                })
                continue
            if kind == "unordered" and field in BINARY_FIELDS:
                # Multi-record binary: legal aggregates such as "No | Yes" are
                # category values, not errors. Reported explicitly so the old
                # frozen-snapshot aggregates stay visible.
                v = node.get("V", {})
                counts = {"ok": 0, "placeholder": 0, "missing": 0, "conflict": 0,
                          "unknown_level": 0, "non_numeric": 0}
                examples = {key: [] for key in counts}
                extra = placeholder_tokens_for(field)
                spec = BINARY_FIELDS[field]
                allowed = {spec["zero"].strip().lower(), spec["one"].strip().lower()}
                for pid, value in v.items():
                    parts = _split_parts_check(value)
                    real, placeholder, missing = part_state(parts, extra)
                    if not real:
                        bucket = "placeholder" if placeholder else "missing"
                        counts[bucket] += 1
                        if len(examples[bucket]) < 4:
                            examples[bucket].append(f"{pid}:{value!r}")
                        continue
                    distinct = sorted(set(real))
                    if len(distinct) > 1:
                        counts["conflict"] += 1
                        if len(examples["conflict"]) < 4:
                            examples["conflict"].append(f"{pid}:{value!r}")
                    elif distinct[0].strip().lower() in allowed:
                        counts["ok"] += 1
                    else:
                        counts["unknown_level"] += 1
                        if len(examples["unknown_level"]) < 4:
                            examples["unknown_level"].append(f"{pid}:{distinct[0]!r}")
                rows.append({
                    "dataset": dataset, "field": field,
                    "kind": "unordered_multi_binary",
                    "n_V_observed": len(v),
                    "ok": counts["ok"], "placeholder": counts["placeholder"],
                    "missing": counts["missing"], "conflict": counts["conflict"],
                    "unknown_level": counts["unknown_level"],
                    "non_numeric": counts["non_numeric"],
                    "pending_field": 0,
                    "examples": " ; ".join(
                        f"{key}={','.join(examples[key])}" for key in examples if examples[key]),
                })
                continue
            if kind == "unordered":
                continue
            v = node.get("V", {})
            counts = {"ok": 0, "placeholder": 0, "missing": 0, "conflict": 0,
                      "unknown_level": 0, "non_numeric": 0}
            examples = {key: [] for key in counts}
            extra = placeholder_tokens_for(field)
            for pid, value in v.items():
                parts = _split_parts_check(value)
                real, placeholder, missing = part_state(parts, extra)
                if not real:
                    counts["placeholder" if placeholder else "missing"] += 1
                    bucket = "placeholder" if placeholder else "missing"
                    if len(examples[bucket]) < 4:
                        examples[bucket].append(f"{pid}:{value!r}")
                    continue
                distinct = sorted(set(real))
                if kind == "numeric":
                    number = _numeric_check(real)
                    if number == "conflict" or number is None:
                        counts["non_numeric"] += 1
                        if len(examples["non_numeric"]) < 4:
                            examples["non_numeric"].append(f"{pid}:{value!r}")
                    else:
                        counts["ok"] += 1
                    continue
                if len(distinct) > 1:
                    counts["conflict"] += 1
                    if len(examples["conflict"]) < 4:
                        examples["conflict"].append(f"{pid}:{value!r}")
                    continue
                if kind == "thermometer":
                    levels = {str(level) for level in ordinal_spec(field, dataset)["levels"]}
                    if distinct[0] in levels:
                        counts["ok"] += 1
                    else:
                        counts["unknown_level"] += 1
                        if len(examples["unknown_level"]) < 4:
                            examples["unknown_level"].append(f"{pid}:{distinct[0]!r}")
                elif kind == "binary":
                    spec = BINARY_FIELDS[field]
                    if distinct[0].lower() in (spec["zero"].lower(), spec["one"].lower()):
                        counts["ok"] += 1
                    else:
                        counts["unknown_level"] += 1
                        if len(examples["unknown_level"]) < 4:
                            examples["unknown_level"].append(f"{pid}:{distinct[0]!r}")
            rows.append({
                "dataset": dataset, "field": field, "kind": kind,
                "n_V_observed": len(v),
                "ok": counts["ok"], "placeholder": counts["placeholder"],
                "missing": counts["missing"], "conflict": counts["conflict"],
                "unknown_level": counts["unknown_level"],
                "non_numeric": counts["non_numeric"],
                "pending_field": 0,
                "examples": " ; ".join(
                    f"{key}={','.join(examples[key])}" for key in examples if examples[key]),
            })
    frame = pd.DataFrame(rows).sort_values(["dataset", "field"])
    frame.to_csv(OUT / "Main_pending_and_conflicts.csv", index=False, encoding="utf-8-sig")
    config = pd.DataFrame(config_rows())
    config.to_csv(OUT / "Main_encoding_config.csv", index=False, encoding="utf-8-sig")
    problems = frame[frame[["conflict", "unknown_level", "non_numeric", "pending_field"]].sum(axis=1) > 0]
    print(json.dumps({
        "rows": int(len(frame)),
        "fields_with_problems": int(len(problems)),
        "conflicts": int(frame.conflict.sum()),
        "unknown_level": int(frame.unknown_level.sum()),
        "non_numeric": int(frame.non_numeric.sum()),
        "pending_fields": int(frame.pending_field.sum()),
        "out": str(OUT),
    }, ensure_ascii=False, indent=2))
    return 0


def _split_parts_check(value):
    return split_parts(value)


def _numeric_check(real):
    numbers = []
    for part in real:
        number = to_numeric(part)
        if number is None:
            return None
        numbers.append(float(number))
    if not numbers:
        return None
    if len({str(n) for n in numbers}) > 1:
        return "conflict"
    return numbers[0]


if __name__ == "__main__":
    raise SystemExit(main())
