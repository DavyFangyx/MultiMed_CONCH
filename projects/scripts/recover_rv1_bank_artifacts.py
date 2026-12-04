#!/usr/bin/env python3
"""Create a verified recovery copy of the removed SKCM rv1 bank artifacts.

The rv1 directories under ``outputs/TCGA-SKCM/field_bank/{prompt,onehot}_inventory/
field-pool-inventory-2026-12-02-rstate/{formal,research}/landmark_0`` were removed
on 2026-12-02.  This script does **not** delete anything.  It reconstructs a
recovery copy from the rv2 banks:

* prompt: matrices/masks are deterministic and identical to rv1; the index is
  rv2 metadata.
* onehot: gate columns are zeroed to restore the pre-fix rv1 semantics; v_mask,
  encoder and all other columns are unchanged.
* if ``/tmp/bank_onehot_skcm`` survives, it is copied as the exact rv1 research
  one-hot artifact and compared with the reconstruction.

Usage (projects/ root, SurvPGC python for torch):
  python scripts/recover_rv1_bank_artifacts.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
POLICY = "field-pool-inventory-2026-12-02-rstate"
REMOVED = [
    "outputs/TCGA-SKCM/field_bank/prompt_inventory/field-pool-inventory-2026-12-02-rstate/formal/landmark_0",
    "outputs/TCGA-SKCM/field_bank/prompt_inventory/field-pool-inventory-2026-12-02-rstate/research/landmark_0",
    "outputs/TCGA-SKCM/field_bank/onehot_inventory/field-pool-inventory-2026-12-02-rstate/formal/landmark_0",
    "outputs/TCGA-SKCM/field_bank/onehot_inventory/field-pool-inventory-2026-12-02-rstate/research/landmark_0",
]
REMOVAL_COMMAND = (
    "rm -rf outputs/TCGA-SKCM/field_bank/prompt_inventory/"
    "field-pool-inventory-2026-12-02-rstate/{formal,research} "
    "outputs/TCGA-SKCM/field_bank/onehot_inventory/"
    "field-pool-inventory-2026-12-02-rstate/{formal,research}"
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _copy_tree(source: Path, target: Path) -> None:
    if target.exists():
        shutil.rmtree(target)
    shutil.copytree(source, target)


def _prompt_source(pool: str) -> Path:
    return (ROOT / "outputs" / "TCGA-SKCM" / "field_bank" / "prompt_inventory"
            / POLICY / "rv2" / pool / "nofit" / "landmark_0")


def _onehot_source(pool: str) -> Path:
    return (ROOT / "outputs" / "TCGA-SKCM" / "field_bank" / "onehot_inventory"
            / POLICY / "rv2" / pool / "fold0" / "landmark_0")


def _verify_prompt(root: Path, expected_fields: int) -> dict:
    import torch

    index = json.loads((root / "field_index.json").read_text(encoding="utf-8"))
    paths = sorted((root / "embeddings" / "pt").glob("*.pt"))
    bad = []
    for path in paths:
        payload = torch.load(path, map_location="cpu")
        matrix = payload["matrix"]
        mask = payload["mask"]
        if matrix.shape != (2 * expected_fields, 512) or mask.shape != (2 * expected_fields,):
            bad.append(path.name)
        if not torch.isfinite(matrix).all():
            bad.append(path.name)
    return {
        "n_files": len(paths),
        "shape_ok": not bad,
        "bad_examples": bad[:5],
        "matrix_rule": "2p x 512, deterministic from accepted snapshot + CONCH checkpoint",
        "index_format": index.get("schema"),
    }


def _verify_onehot(root: Path, expected_fields: int) -> dict:
    import torch

    index = json.loads((root / "field_index.json").read_text(encoding="utf-8"))
    layout = index["column_layout"]["fields"]
    paths = sorted((root / "embeddings" / "pt").glob("*.pt"))
    gate_nonzero = 0
    bad = []
    for path in paths:
        payload = torch.load(path, map_location="cpu")
        matrix = payload["matrix"]
        v_mask = payload["v_mask"]
        if matrix.shape != (expected_fields, int(index["width"])) or v_mask.shape != (expected_fields,):
            bad.append(path.name)
            continue
        for i, field in enumerate(index["fields"]):
            if float(matrix[i, layout[field]["gate_column"]].abs()) > 0:
                gate_nonzero += 1
    return {
        "n_files": len(paths),
        "shape_ok": not bad,
        "bad_examples": bad[:5],
        "gate_columns_zero": gate_nonzero == 0,
        "gate_nonzero_cells": gate_nonzero,
        "matrix_rule": "rv2 matrices with gate columns zeroed to restore pre-fix rv1 semantics",
    }


def _compare_trees(left: Path, right: Path, limit: int = 5) -> dict:
    import torch

    left_paths = sorted((left / "embeddings" / "pt").glob("*.pt"))
    right_paths = sorted((right / "embeddings" / "pt").glob("*.pt"))
    if [p.name for p in left_paths] != [p.name for p in right_paths]:
        return {"same_patients": False}
    compared = 0
    differences = 0
    for a, b in zip(left_paths[:limit], right_paths[:limit]):
        da = torch.load(a, map_location="cpu")
        db = torch.load(b, map_location="cpu")
        for key in ("matrix", "v_mask"):
            if key in da and key in db and not torch.equal(da[key], db[key]):
                differences += 1
        compared += 1
    return {"same_patients": True, "compared_files": compared, "value_differences": differences}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "outputs" / "_recovery" / "rv1_20261202")
    args = parser.parse_args(argv)
    out = args.out
    out.mkdir(parents=True, exist_ok=True)

    manifest: dict = {
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "removed_paths": REMOVED,
        "removal_command": REMOVAL_COMMAND,
        "note": (
            "Directories were removed by the execution agent on 2026-12-02. "
            "Prompt matrices are deterministic and reproducible; one-hot gate "
            "columns were reconstructed to the pre-fix zero state. Exact rv1 "
            "index bytes were not backed up and are not recoverable."
        ),
        "recovery": {},
    }

    for pool in ("formal", "research"):
        source = _prompt_source(pool)
        target = out / "prompt" / pool / "landmark_0"
        _copy_tree(source, target)
        (target / "RECOVERY_NOTE.json").write_text(json.dumps({
            "recovered_from": str(source),
            "rv1_equivalence": "matrices/masks identical; index is rv2 metadata",
        }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        manifest["recovery"][f"prompt/{pool}"] = _verify_prompt(
            target, int(json.loads((target / "field_index.json").read_text())["n_fields"])
        )

        source = _onehot_source(pool)
        target = out / "onehot" / pool / "landmark_0"
        _copy_tree(source, target)
        index = json.loads((target / "field_index.json").read_text(encoding="utf-8"))
        layout = index["column_layout"]["fields"]
        import torch

        for path in sorted((target / "embeddings" / "pt").glob("*.pt")):
            payload = torch.load(path, map_location="cpu")
            matrix = payload["matrix"]
            for i, field in enumerate(index["fields"]):
                matrix[i, layout[field]["gate_column"]] = 0.0
            payload["matrix"] = matrix
            torch.save(payload, path)
        (target / "RECOVERY_NOTE.json").write_text(json.dumps({
            "recovered_from": str(source),
            "rv1_equivalence": "gate columns zeroed to restore the pre-fix rv1 matrix semantics",
        }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        manifest["recovery"][f"onehot/{pool}"] = _verify_onehot(
            target, int(index["n_fields"])
        )

    exact = Path("/tmp/bank_onehot_skcm")
    if exact.is_dir():
        target = out / "onehot" / "research_exact_rv1_tmp" / "landmark_0"
        _copy_tree(exact, target)
        manifest["recovery"]["onehot/research_exact_rv1_tmp"] = {
            **_verify_onehot(target, int(json.loads((target / "field_index.json").read_text())["n_fields"])),
            "source": str(exact),
            "note": "exact pre-fix rv1 research one-hot artifact copied from /tmp",
        }
        manifest["recovery"]["onehot/research_reconstruction_check"] = _compare_trees(
            out / "onehot" / "research" / "landmark_0", target
        )
    else:
        manifest["recovery"]["onehot/research_exact_rv1_tmp"] = {
            "available": False,
            "note": "/tmp/bank_onehot_skcm no longer exists",
        }

    (out / "RECOVERY_MANIFEST.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({"status": "complete", "out": str(out),
                      "recovery": manifest["recovery"]}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
