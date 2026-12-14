"""Candidate field pools from the accepted inventory and declared strategies.

New mainline entries must resolve candidates here (or from an accepted task
manifest) and fail when the source is missing.  Legacy ``kept_fields`` / bank
field lists are only reachable through an explicit ``legacy`` flag.
"""

from __future__ import annotations

import csv
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from common.field_policy import StrategySpec, apply_strategy


def _canonical(payload: Any) -> str:
    return json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _fingerprint(payload: Any) -> str:
    return hashlib.sha256(_canonical(payload).encode("utf-8")).hexdigest()[:16]


def read_registry(inventory_dir: str | Path, dataset: str) -> list[dict[str, str]]:
    path = Path(inventory_dir) / "field_registry.csv"
    if not path.is_file():
        raise FileNotFoundError(f"accepted inventory registry missing: {path}")
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = [
            {key: str(value).strip() for key, value in raw.items()}
            for raw in csv.DictReader(handle)
            if str(raw.get("dataset", "")).strip() == dataset
        ]
    if not rows:
        raise ValueError(f"accepted inventory has no rows for {dataset}: {path}")
    return rows


def _pool_rows(rows: Sequence[Mapping[str, str]], pool: str) -> list[dict[str, str]]:
    if pool == "formal":
        return [dict(row) for row in rows if str(row.get("in_formal_dp_pool", "")).lower() == "true"]
    if pool == "research":
        return [dict(row) for row in rows if str(row.get("in_research_pool", "")).lower() == "true"]
    raise ValueError(f"unsupported pool: {pool!r}")


@dataclass(frozen=True)
class CandidatePool:
    dataset: str
    pool: str
    fields: tuple[str, ...]
    identity: dict[str, Any]
    strategy_fingerprint: str
    inventory_dir: str
    declared_management: tuple[str, ...] = ()
    research_diagnostic: bool = False

    @property
    def fingerprint(self) -> str:
        return _fingerprint(self.identity)


def resolve_candidate_pool(
    dataset: str,
    *,
    inventory_dir: str | Path,
    pool: str = "formal",
    strategy: StrategySpec | Mapping[str, Any] | str | Path | None = None,
    stats: Mapping[str, Mapping[str, Any]] | None = None,
) -> CandidatePool:
    """Resolve the ordered candidate fields for one dataset.

    ``strategy`` may be a StrategySpec, a mapping, or a JSON path.  Threshold
    statistics must be training-side; no full-cohort fallback is applied here.
    """
    rows = read_registry(inventory_dir, dataset)
    pool_rows = _pool_rows(rows, pool)
    if not pool_rows:
        raise ValueError(f"accepted inventory pool {pool} is empty for {dataset}")
    strategy_fingerprint = ""
    excluded: dict[str, str] = {}
    declared_management: list[str] = []
    if strategy is not None:
        if isinstance(strategy, (str, Path)):
            payload = json.loads(Path(strategy).read_text(encoding="utf-8"))
            spec = StrategySpec.from_dict(payload)
            strategy_source = str(strategy)
        elif isinstance(strategy, StrategySpec):
            spec = strategy
            strategy_source = "inline"
        else:
            spec = StrategySpec.from_dict(dict(strategy))
            strategy_source = "inline"
        if spec.base_pool != pool:
            raise ValueError(
                f"strategy base_pool={spec.base_pool!r} disagrees with requested pool {pool!r}"
            )
        stat_rules = {"R3_coverage", "R4_degenerate"}
        if stats is None and any(
            str(rule.get("rule") or rule.get("name") or "") in stat_rules
            for rule in spec.rules
        ):
            raise ValueError(
                f"strategy {spec.strategy_id!r} needs training-side stats; "
                "inner/search fold strategy fitting is pending, so registry/full-cohort "
                "statistics are not accepted"
            )
        result = apply_strategy(spec, rows, stats=stats)
        allowed = set(result["fields"])
        # B+M must actually admit M: the source set is the research pool when
        # management fields are declared, otherwise the requested base pool.
        source_rows = _pool_rows(rows, "research") if spec.include_management else pool_rows
        fields = [row["field_path"] for row in source_rows if row["field_path"] in allowed]
        excluded = dict(result["excluded"])
        declared_management = list(result.get("declared_management") or [])
        strategy_fingerprint = result["strategy_fingerprint"]
        strategy_identity = result["strategy_identity"]
        strategy_status = result["strategy_status"]
        strategy_source_meta = strategy_source
    else:
        fields = [row["field_path"] for row in pool_rows]
        declared_management = []
        strategy_identity = {}
        strategy_status = ""
        strategy_source_meta = ""

    fingerprints_path = Path(inventory_dir) / "fingerprints.json"
    policy_version = ""
    pool_order_sha = ""
    if fingerprints_path.is_file():
        fingerprints = json.loads(fingerprints_path.read_text(encoding="utf-8"))
        policy_version = str((fingerprints.get("pool_policy") or {}).get("version", ""))
        pool_key = "formal_dp" if pool == "formal" else "research"
        pool_order_sha = str(((fingerprints.get("pools") or {}).get(pool_key) or {}).get("order_sha256", ""))
    identity = {
        "dataset": dataset,
        "inventory_dir": str(inventory_dir),
        "inventory_policy_version": policy_version,
        "pool": pool,
        "pool_order_sha256": pool_order_sha,
        "strategy_fingerprint": strategy_fingerprint,
        "strategy_status": strategy_status,
        "strategy_source": strategy_source_meta,
        "stats_fingerprint": _fingerprint(stats) if stats is not None else "",
        "declared_management": sorted(declared_management),
        "research_diagnostic": bool(declared_management) or pool == "research",
    }
    return CandidatePool(
        dataset=dataset,
        pool=pool,
        fields=tuple(fields),
        identity={**identity, "fields": [str(field) for field in fields]},
        strategy_fingerprint=strategy_fingerprint,
        inventory_dir=str(inventory_dir),
        declared_management=tuple(declared_management),
        research_diagnostic=bool(declared_management) or pool == "research",
    )


def compute_field_stats(
    snapshot: Mapping[str, Any],
    train_ids: Sequence[str],
    fields: Sequence[str],
) -> dict[str, dict[str, Any]]:
    """Training-side coverage/unique/mode/R-variation from the accepted snapshot."""
    train = [str(pid) for pid in train_ids]
    if not train:
        raise ValueError("training stats require non-empty train patients")
    if len(set(train)) != len(train):
        raise ValueError("training patient list contains duplicates")
    patients = snapshot.get("patients")
    if patients:
        known = {str(pid) for pid in patients}
    else:
        known = set().union(*(set(str(pid) for pid in (node.get("R") or {}))
                              for node in (snapshot.get("nodes") or {}).values()))
    unknown = sorted(set(train) - known)
    if unknown:
        raise ValueError(f"training patients absent from snapshot: {unknown[:20]}")
    stats: dict[str, dict[str, Any]] = {}
    for field in [str(field) for field in fields]:
        node = snapshot.get("nodes", {}).get(field)
        if node is None:
            raise KeyError(f"field absent from snapshot nodes: {field}")
        missing_r = sorted(set(train) - set(str(pid) for pid in (node.get("R") or {})))
        if missing_r:
            raise ValueError(f"training patients lack R state for {field}: {missing_r[:20]}")
        observed = [pid for pid in train if pid in node.get("V", {})]
        values = [str(node["V"][pid]) for pid in observed]
        counts: dict[str, int] = {}
        for value in values:
            counts[value] = counts.get(value, 0) + 1
        mode_share = (max(counts.values()) / len(values)) if values else 0.0
        r_states = {str(node["R"][pid]) for pid in train if pid in node.get("R", {})}
        stats[field] = {
            "coverage": len(observed) / len(train),
            "unique_count": len(counts),
            "mode_share": mode_share,
            "r_variable": len(r_states) > 1,
            "n_train": len(train),
        }
    return stats


def assert_bank_covers_pool(bank_index: Mapping[str, Any], fields: Sequence[str]) -> list[int]:
    bank_fields = [str(field) for field in bank_index.get("fields") or []]
    missing = [field for field in fields if field not in bank_fields]
    if missing:
        raise ValueError(
            f"candidate fields are not covered by the encoded bank ({len(missing)} missing): {missing[:10]}"
        )
    return [bank_fields.index(field) for field in fields]


def physical_rows_for_fields(bank_index: Mapping[str, Any], fields: Sequence[str]) -> list[int]:
    from discovery.inventory_bank import physical_rows

    return physical_rows(bank_index, fields)


def fields_for_physical_rows(bank_index: Mapping[str, Any], rows: Sequence[int]) -> list[str]:
    """Map physical row indices back to logical fields for guards."""
    fields = [str(field) for field in bank_index.get("fields") or []]
    layout = bank_index.get("row_layout") or {}
    if layout.get("kind") == "field_channel_rows":
        row_field = [int(value) for value in layout.get("row_field_index") or []]
        selected: list[str] = []
        for row in rows:
            if row < 0 or row >= len(row_field):
                raise ValueError(f"physical row out of range: {row}")
            selected.append(fields[row_field[row]])
        return list(dict.fromkeys(selected))
    if layout.get("kind") == "field_rows":
        for row in rows:
            if row < 0 or row >= len(fields):
                raise ValueError(f"physical row out of range: {row}")
        return [fields[row] for row in rows]
    if (bank_index.get("column_layout") or {}).get("kind") in {"per_field_blocks", "per_field_r_blocks"}:
        for row in rows:
            if row < 0 or row >= len(fields):
                raise ValueError(f"physical row out of range: {row}")
        return [fields[row] for row in rows]
    for row in rows:
        if row < 0 or row >= len(fields):
            raise ValueError(f"physical row out of range: {row}")
    return [fields[row] for row in rows]


def validate_inventory_bank(bank_index: Mapping[str, Any]) -> dict[str, Any]:
    """Require inventory provenance and a field set compatible with its pool."""
    if not (bank_index.get("schema") or bank_index.get("encoding_family")):
        return {"status": "legacy_bank"}
    inventory = bank_index.get("inventory") or {}
    missing = [key for key in ("inventory_dir", "inventory_pool", "inventory_policy_version")
               if not inventory.get(key)]
    if missing:
        raise ValueError(f"inventory bank lacks provenance keys: {missing}")
    from common.paths import PROJECT_ROOT
    from field_graph.data import _inventory_pool_rows

    inventory_dir = Path(inventory["inventory_dir"])
    if not inventory_dir.is_absolute():
        candidates = [PROJECT_ROOT / inventory_dir, PROJECT_ROOT.parent / inventory_dir]
        if str(inventory_dir).startswith("projects/"):
            candidates.insert(0, PROJECT_ROOT.parent / inventory_dir)
            candidates.append(PROJECT_ROOT / str(inventory_dir)[len("projects/"):])
        elif str(inventory_dir).startswith("results/"):
            candidates.insert(0, PROJECT_ROOT / inventory_dir)
            candidates.append(PROJECT_ROOT.parent / inventory_dir)
        inventory_dir = next(
            (candidate for candidate in candidates
             if (candidate / "field_registry.csv").is_file()),
            PROJECT_ROOT / inventory_dir,
        )
    rows, metadata = _inventory_pool_rows(
        inventory_dir, str(bank_index.get("dataset", "")), str(inventory["inventory_pool"])
    )
    pool_fields = [str(row["field_path"]) for row in rows]
    bank_fields = [str(field) for field in bank_index.get("fields") or []]
    readout_meta = bank_index.get("semantic_readout") or {}
    readout_fields = [str(field) for field in (readout_meta.get("columns") or [])]
    readout_categories = {str(field): str(value)
                          for field, value in (readout_meta.get("categories") or {}).items()}
    if readout_fields:
        readout_path = Path(str(readout_meta.get("index") or ""))
        if not readout_path.is_file():
            raise FileNotFoundError(
                f"inventory prompt bank readout index missing: {readout_path}")
        readout_index = json.loads(readout_path.read_text(encoding="utf-8"))
        actual = {str(column["id"]): column for column in readout_index.get("columns") or []}
        missing = [field for field in readout_fields if field not in actual]
        if missing:
            raise ValueError(
                f"prompt bank readout columns absent from readout index: {missing[:10]}")
        mismatched = [field for field in readout_fields
                      if readout_categories.get(field)
                      != str(actual[field].get("component_category"))]
        if mismatched:
            raise ValueError(
                f"prompt bank readout categories disagree with the index: {mismatched[:10]}")
    extra = [field for field in bank_fields
             if field not in pool_fields and field not in set(readout_fields)]
    if extra:
        raise ValueError(
            f"inventory bank contains fields outside the declared pool: {extra[:10]}"
        )
    return {
        "status": "inventory_bank",
        "pool_fields": pool_fields,
        "bank_fields": bank_fields,
        "readout_fields": readout_fields,
        "readout_categories": readout_categories,
        "field_subset": bool(bank_index.get("field_subset")),
        "inventory_pool_order_sha256": metadata.get("inventory_pool_order_sha256"),
    }


def add_inventory_pool_args(parser) -> None:
    """Shared CLI arguments for new-mainline search/training entries."""
    parser.add_argument("--inventory", type=Path, default=None,
                        help="accepted inventory directory; required unless --legacy_kept")
    parser.add_argument("--pool", choices=("formal", "research"), default="formal")
    parser.add_argument("--strategy", type=Path, default=None,
                        help="declared strategy JSON (experiment-two arm or frozen experiment-three)")
    parser.add_argument("--legacy_kept", action="store_true",
                        help="explicit legacy mode: read the old bank/kept field list")


def resolve_or_fail(
    dataset: str,
    args,
    *,
    bank_index: Mapping[str, Any] | None = None,
) -> CandidatePool | None:
    """Resolve the new-mainline pool; legacy requires an explicit flag."""
    if getattr(args, "inventory", None) is None:
        if not getattr(args, "legacy_kept", False):
            raise ValueError(
                "new mainline requires --inventory (or an accepted task manifest); "
                "pass --legacy_kept only for explicit legacy reproduction"
            )
        return None
    pool = resolve_candidate_pool(
        dataset,
        inventory_dir=args.inventory,
        pool=getattr(args, "pool", "formal"),
        strategy=getattr(args, "strategy", None),
    )
    if bank_index is not None:
        assert_bank_covers_pool(bank_index, pool.fields)
    return pool


__all__ = [
    "CandidatePool",
    "add_inventory_pool_args",
    "assert_bank_covers_pool",
    "compute_field_stats",
    "fields_for_physical_rows",
    "physical_rows_for_fields",
    "read_registry",
    "resolve_candidate_pool",
    "resolve_or_fail",
    "validate_inventory_bank",
]
