#!/usr/bin/env python3
"""R3/R4 statistics and dry-run job plan.

Read-only: this CLI never trains, enqueues or writes a model queue.  It reads
the given snapshots and inventory registry directly, computes coverage and
value-concentration statistics, and emits a field×model×view×fold plan.
No manifest, file hash or receipt is required.

Usage (projects/ root):
  python scripts/r3r4_profile.py stats \
    --snapshots-dir results/field_pool_snapshots_20261202_RSTATE/research \
    --inventory results/field_pool_inventory_20261202_RSTATE \
    --out results/r3r4_profile_20261203/stats
  python scripts/r3r4_profile.py plan \
    --snapshots-dir results/field_pool_snapshots_20261202_RSTATE/research \
    --inventory results/field_pool_inventory_20261202_RSTATE \
    --out results/r3r4_profile_20261203/plan
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
for _path in (ROOT, ROOT / "src"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from common.field_policy import POOL_POLICY_VERSION  # noqa: E402
from common.run_record import run_record  # noqa: E402
from discovery.candidate_pool import resolve_candidate_pool  # noqa: E402
from discovery.r3r4 import (  # noqa: E402
    MODEL_VIEWS,
    build_job_plan,
    compute_field_stats,
    registry_constant_stats,
    write_plan_bundle,
    write_stats_bundle,
)
from field_graph.data import load_snapshot  # noqa: E402


def _datasets(snapshots_dir: Path, raw: str | None) -> list[str]:
    if raw:
        return [value.strip() for value in raw.split(",") if value.strip()]
    return sorted(path.parent.name for path in snapshots_dir.glob("*/snapshot.json"))


def _load_stats(
    snapshots_dir: Path,
    inventory: Path,
    datasets: list[str],
    pool: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rows: list[dict[str, Any]] = []
    registry_rows: list[dict[str, Any]] = []
    for dataset in datasets:
        snapshot_path = snapshots_dir / dataset / "snapshot.json"
        if not snapshot_path.is_file():
            raise FileNotFoundError(f"snapshot missing: {snapshot_path}")
        snapshot = load_snapshot(snapshot_path)
        expected = resolve_candidate_pool(dataset, inventory_dir=inventory, pool=pool).fields
        # Project explicitly to the requested accepted pool.  A formal request
        # must not inherit M rows merely because the research snapshot has them.
        rows.extend(compute_field_stats(snapshot, fields=expected, expected_fields=expected))
        extra = registry_constant_stats(inventory, dataset, pool=pool)
        snapshot_fields = set(str(field) for field in snapshot.get("fields", {}))
        registry_rows.extend(row for row in extra if row["field"] not in snapshot_fields)
    return rows, registry_rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for command in ("stats", "plan"):
        item = sub.add_parser(command)
        item.add_argument("--snapshots-dir", type=Path, required=True)
        item.add_argument("--inventory", type=Path, required=True)
        item.add_argument("--out", type=Path, required=True)
        item.add_argument("--pool", choices=("formal", "research"), default="research")
        item.add_argument("--datasets", default=None)
    args = parser.parse_args(argv)
    datasets = _datasets(args.snapshots_dir, args.datasets)
    with run_record(args.out, stage=f"r3r4.profile.{args.command}", config={
        "command": args.command,
        "snapshots_dir": args.snapshots_dir,
        "inventory": args.inventory,
        "out": args.out,
        "pool": args.pool,
        "datasets": datasets,
    }) as record:
        rows, registry_rows = _load_stats(args.snapshots_dir, args.inventory, datasets, args.pool)
        all_rows = rows + registry_rows
        if args.command == "stats":
            summary = write_stats_bundle(
                args.out, all_rows,
                source={
                    "snapshots_dir": str(args.snapshots_dir),
                    "inventory": str(args.inventory),
                    "pool": args.pool,
                    "policy_version": POOL_POLICY_VERSION,
                    "training": False,
                    "queue": False,
                },
            )
            record["summary"] = summary
            print(json.dumps({"status": "complete", "out": str(args.out), **summary},
                             ensure_ascii=False))
            return 0

        stats_dir = args.out.parent / "stats"
        if not (stats_dir / "field_stats.csv").is_file():
            write_stats_bundle(
                stats_dir, all_rows,
                source={"snapshots_dir": str(args.snapshots_dir), "inventory": str(args.inventory),
                        "pool": args.pool},
            )
        task_rows, fold_rows = build_job_plan(all_rows, out_root=args.out.parent / "runs", pool=args.pool,
                                              models=MODEL_VIEWS)
        summary = write_plan_bundle(args.out, task_rows, fold_rows,
                                    stats_path=stats_dir / "field_stats.csv", pool=args.pool)
        record["summary"] = summary
        print(json.dumps({"status": "complete", "out": str(args.out), **summary},
                         ensure_ascii=False))
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
