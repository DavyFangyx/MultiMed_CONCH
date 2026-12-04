"""Materialize a field subset as Clinic_Analyzer-ready clinic embeddings."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path


def subset_scheme_name(subset_idx) -> str:
    idx = [int(i) for i in list(subset_idx)]
    key = ",".join(str(i) for i in sorted(idx))
    digest = hashlib.md5(key.encode("utf-8")).hexdigest()[:10]
    return f"G{len(idx)}_{digest}"


def subset_embedding_dir(
    dataset: str,
    scheme: str,
    embeddings_root: Path,
    encoding: str = "prompt",
    landmark_tag: str | None = None,
    experiment: str | None = None,
) -> Path:
    from common.paths import (
        encoding_and_landmark_tag_from_path,
        experiment_from_path,
        experiment_path_parts,
        require_landmark_tag,
        validate_encoding,
    )

    encoding = validate_encoding(encoding)
    tag = landmark_tag
    if tag is None:
        _, inferred = encoding_and_landmark_tag_from_path(embeddings_root)
        tag = inferred
    tag = require_landmark_tag(tag)
    experiment = experiment if experiment is not None else experiment_from_path(embeddings_root)
    root = Path(embeddings_root) / dataset
    for part in experiment_path_parts(experiment):
        root = root / part
    return root / "greedy" / encoding / tag / "subsets" / scheme / "embeddings" / "pt"


def _as_payload(obj):
    import torch

    mask = None
    v_mask = None
    if isinstance(obj, dict):
        if "matrix" in obj:
            tensor = obj["matrix"]
        elif "features" in obj:
            tensor = obj["features"]
        else:
            tensor = next(v for v in obj.values() if hasattr(v, "dim"))
        mask = obj.get("mask")
        v_mask = obj.get("v_mask")
    else:
        tensor = obj
    tensor = tensor.detach().cpu().float() if hasattr(tensor, "detach") else tensor
    if tensor.dim() == 1:
        tensor = tensor.unsqueeze(0)
    if tensor.dim() != 2:
        raise ValueError(f"unsupported field-bank tensor shape: {tuple(tensor.shape)}")
    if mask is not None:
        mask = torch.as_tensor(mask).detach().cpu().bool().reshape(-1)
    if v_mask is not None:
        v_mask = torch.as_tensor(v_mask).detach().cpu().bool().reshape(-1)
    return tensor, mask, v_mask


def _as_matrix(obj):
    return _as_payload(obj)[0]


def materialize_subset_embeddings(
    field_bank_dir: Path | str,
    subset_idx,
    out_pt_dir: Path | str,
    fields: list[str] | None = None,
    overwrite: bool = False,
) -> dict:
    """Slice field-bank rows into a raw [n_subset, 512] .pt per patient.

    Clinic_Analyzer expects .../{scheme}/embeddings/pt/{case_id}.pt
    as a tensor, not the field-bank dict payload.
    """
    import torch

    bank = Path(field_bank_dir)
    if (bank / "embeddings" / "pt").is_dir():
        src_dir = bank / "embeddings" / "pt"
    elif (bank / "pt").is_dir():
        src_dir = bank / "pt"
    else:
        src_dir = bank
    paths = sorted(src_dir.glob("*.pt"))
    if not paths:
        raise FileNotFoundError(f"no field-bank .pt files under {src_dir}")

    idx = [int(i) for i in list(subset_idx)]
    if not idx:
        raise ValueError("cannot materialize an empty subset")

    index_path = bank / "field_index.json"
    source_index = json.loads(index_path.read_text(encoding="utf-8")) if index_path.exists() else {}
    source_fields = [str(field) for field in (source_index.get("fields") or [])]
    tokens_per_field = 1
    if source_index:
        try:
            tokens_per_field = max(
                int(source_index.get("rows_per_field") or source_index.get("tokens_per_field") or 1),
                1,
            )
        except (TypeError, ValueError):
            tokens_per_field = 1

    out_pt_dir = Path(out_pt_dir)
    out_pt_dir.mkdir(parents=True, exist_ok=True)
    existing = list(out_pt_dir.glob("*.pt"))
    meta_path = out_pt_dir.parent / "fields.json"
    scheme_index_path = out_pt_dir.parent.parent / "field_index.json"
    if existing and not overwrite and len(existing) == len(paths):
        try:
            old_meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            old_meta = {}
        if (
            old_meta.get("subset_idx") == idx
            and old_meta.get("source_field_index") == str(index_path)
            and old_meta.get("source_fields") == source_fields
            and scheme_index_path.exists()
        ):
            return {
                "clinic_dir": str(out_pt_dir),
                "n_patients": len(existing),
                "n_fields": len(idx),
                "skipped": True,
            }

    n_saved = 0
    feat_dim = None
    for src in paths:
        matrix, mask, v_mask = _as_payload(torch.load(src, map_location="cpu"))
        rows = []
        selected_rows: list[int] = []
        for field_idx in idx:
            start = int(field_idx) * tokens_per_field
            stop = start + tokens_per_field
            if start < 0 or stop > matrix.shape[0]:
                raise IndexError(
                    f"subset idx {idx} out of range for {src} with {matrix.shape[0]} rows "
                    f"and tokens_per_field={tokens_per_field}"
                )
            rows.append(matrix[start:stop])
            selected_rows.extend(range(start, stop))
        sliced = rows[0] if len(rows) == 1 else torch.cat(rows, dim=0)
        feat_dim = int(sliced.shape[1])
        payload = {"matrix": sliced.contiguous()}
        if mask is not None:
            if mask.shape[0] != matrix.shape[0]:
                raise ValueError(f"bank mask length disagrees with matrix rows: {src}")
            payload["mask"] = mask[torch.as_tensor(selected_rows, dtype=torch.long)].contiguous()
        if v_mask is not None:
            n_source_fields = len(source_index.get("fields") or [])
            if n_source_fields and v_mask.shape[0] != n_source_fields:
                raise ValueError(f"bank v_mask length disagrees with logical fields: {src}")
            payload["v_mask"] = v_mask[torch.as_tensor(idx, dtype=torch.long)].contiguous()
        torch.save(payload if len(payload) > 1 else sliced.contiguous(), out_pt_dir / src.name)
        n_saved += 1

    bank_fields = [str(field) for field in (fields if fields is not None else source_index.get("fields") or [])]
    subset_fields = [bank_fields[i] for i in idx] if bank_fields else [str(i) for i in idx]
    meta = {
        "subset_idx": idx,
        "fields": subset_fields,
        "n_patients": n_saved,
        "n_fields": len(idx),
        "feat_dim": feat_dim,
        "source_field_bank": str(src_dir),
        "source_field_index": str(index_path),
        "source_fields": source_fields,
        "tokens_per_field": tokens_per_field,
    }
    with open(out_pt_dir.parent / "fields.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
        f.write("\n")
    subset_index = dict(source_index)
    subset_index.update({
        "fields": subset_fields,
        "n_fields": len(idx),
        "rows_per_field": tokens_per_field,
        "n_rows": len(idx) * tokens_per_field,
        "subset_idx": idx,
        "source_field_index": str(index_path),
        "source_fields": source_fields,
        "source_field_bank": str(src_dir),
    })
    if (source_index.get("row_layout") or {}).get("kind") == "field_channel_rows":
        from discovery.inventory_bank import prompt_rv_layout

        subset_index["row_layout"] = prompt_rv_layout(subset_fields)
        subset_index.pop("column_layout", None)
    elif (source_index.get("column_layout") or {}).get("kind") == "per_field_blocks":
        layout = json.loads(json.dumps(source_index["column_layout"]))
        layout["fields"] = {field: layout["fields"][field] for field in subset_fields}
        subset_index["column_layout"] = layout
        subset_index.pop("row_layout", None)
    with open(scheme_index_path, "w", encoding="utf-8") as f:
        json.dump(subset_index, f, ensure_ascii=False, indent=2)
        f.write("\n")
    return {"clinic_dir": str(out_pt_dir), "skipped": False, **meta}


def materialize_subset_embeddings_with_python(
    python_exe: str | Path,
    field_bank_dir: Path | str,
    subset_idx,
    out_pt_dir: Path | str,
    fields: list[str] | None = None,
    overwrite: bool = False,
) -> dict:
    try:
        import torch  # noqa: F401

        return materialize_subset_embeddings(
            field_bank_dir, subset_idx, out_pt_dir, fields=fields, overwrite=overwrite
        )
    except Exception as primary_exc:
        payload = {
            "field_bank_dir": str(field_bank_dir),
            "subset_idx": [int(i) for i in list(subset_idx)],
            "out_pt_dir": str(out_pt_dir),
            "fields": list(fields or []),
            "overwrite": bool(overwrite),
        }
        src_root = str(Path(__file__).resolve().parents[1])
        env = os.environ.copy()
        env["PYTHONPATH"] = os.pathsep.join(
            part for part in (src_root, env.get("PYTHONPATH", "")) if part
        )
        proc = subprocess.run(
            [str(python_exe), "-m", "greedy.embeddings", json.dumps(payload)],
            check=False,
            capture_output=True,
            text=True,
            cwd=str(Path(__file__).resolve().parents[2]),
            env=env,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                "failed to materialize subset embeddings\n"
                f"in-process error: {type(primary_exc).__name__}: {primary_exc}\n"
                "fallback error:\n"
                + (proc.stderr or proc.stdout or f"exit code {proc.returncode}")
            ) from primary_exc
        return json.loads(proc.stdout.strip().splitlines()[-1])


def main(argv=None):
    raw = (argv or sys.argv[1:])[0]
    payload = json.loads(raw)
    result = materialize_subset_embeddings(
        payload["field_bank_dir"],
        payload["subset_idx"],
        payload["out_pt_dir"],
        fields=payload.get("fields") or None,
        overwrite=bool(payload.get("overwrite", False)),
    )
    print(json.dumps(result))


if __name__ == "__main__":
    main()
