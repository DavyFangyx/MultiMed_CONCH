#!/usr/bin/env python3
"""Write a content manifest for an accepted-pool snapshot root.

The manifest records, per dataset and pool, the snapshot file hash, patient and
field counts, the exact field-order hash used for reuse and the accepted
inventory provenance (directory, policy version, pool order hash).  Dates are
for reading only; these content hashes are the version identity.

Usage (projects/ root):
  python scripts/field_pool_snapshot_manifest.py \
    --snapshots-root results/field_pool_snapshots_20261202_RSTATE
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _field_order_sha256(dataset: str, fields: list[str]) -> str:
    text = "\n".join(f"{dataset}\t{field}" for field in fields) + ("\n" if fields else "")
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def build_manifest(root: Path) -> dict:
    manifest: dict = {"snapshots_root": str(root), "pools": {}}
    for pool_dir in sorted(path for path in root.iterdir() if path.is_dir()):
        pool = pool_dir.name
        entries: dict[str, dict] = {}
        for snapshot_path in sorted(pool_dir.glob("*/snapshot.json")):
            snapshot = json.loads(snapshot_path.read_text(encoding="utf-8"))
            dataset = str(snapshot.get("dataset", ""))
            provenance = snapshot.get("provenance", {}) if isinstance(snapshot.get("provenance"), dict) else {}
            fields = [str(field) for field in snapshot.get("fields", {})]
            entries[dataset] = {
                "snapshot_sha256": _sha256(snapshot_path),
                "pool": snapshot.get("pool", pool),
                "patients": len(snapshot.get("patients", [])),
                "fields": len(fields),
                "field_order_sha256": _field_order_sha256(dataset, fields),
                "inventory_dir": provenance.get("inventory_dir", ""),
                "inventory_policy_version": provenance.get("inventory_policy_version", ""),
                "inventory_pool_order_sha256": provenance.get("inventory_pool_order_sha256", ""),
                "inventory_dataset_order_sha256": provenance.get("inventory_dataset_order_sha256", ""),
            }
        if entries:
            manifest["pools"][pool] = entries
    if not manifest["pools"]:
        raise FileNotFoundError(f"no pool/*/snapshot.json under {root}")
    return manifest


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshots-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)
    out = args.out or (args.snapshots_root / "snapshot_fingerprints.json")
    manifest = build_manifest(args.snapshots_root)
    out.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "status": "complete",
        "out": str(out),
        "pools": {pool: len(entries) for pool, entries in manifest["pools"].items()},
    }, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
