#!/usr/bin/env python3
"""CPU-only R3/R4 smoke: real one-field encodings + actual model forward/train.

This is intentionally a smoke, not a five-fold experiment: one real KIRC field,
one outer split, one epoch.  It reads prebuilt R/V and R-only field banks and
trains tiny MLP/SNN/Cox heads on CPU.  It never writes a queue and never
touches test outcomes for model selection.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for _path in (ROOT, ROOT / "src", ROOT / "Clinic_Analyzer"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from field_graph.data import load_snapshot  # noqa: E402
from field_graph.prediction import (  # noqa: E402
    discrete_survival_nll,
    _baseline_logits,
    _time_grid,
)
from field_graph.summary import _concordance  # noqa: E402
from discovery.r3r4 import availability_v  # noqa: E402


def _write_json(path: Path, payload: Any) -> None:
    text = json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    if path.exists():
        if path.read_text(encoding="utf-8") == text:
            return
        raise FileExistsError(f"refusing to overwrite different existing output: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _load_prompt(bank: Path, patients: list[str], token_count: int) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    matrices: dict[str, np.ndarray] = {}
    masks: dict[str, np.ndarray] = {}
    for pid in patients:
        payload = __import__("torch").load(bank / "embeddings" / "pt" / f"{pid}.pt", map_location="cpu")
        matrix = np.asarray(payload["matrix"], dtype=np.float32)
        if matrix.shape[0] != token_count:
            raise ValueError(f"{bank}: {pid} rows {matrix.shape[0]} != {token_count}")
        masks[pid] = np.asarray(payload.get("mask", np.ones(token_count)), dtype=bool)
        matrices[pid] = matrix
    return matrices, masks


def _load_onehot(bank: Path, patients: list[str], token_count: int = 1) -> dict[str, np.ndarray]:
    matrices = {}
    for pid in patients:
        payload = __import__("torch").load(bank / "embeddings" / "pt" / f"{pid}.pt", map_location="cpu")
        matrix = np.asarray(payload["matrix"], dtype=np.float32)
        if matrix.shape[0] != token_count:
            raise ValueError(f"{bank}: {pid} rows {matrix.shape[0]} != {token_count}")
        matrices[pid] = matrix
    return matrices


def _fit_nn(model, matrices, masks, train_ids, times, events, epochs: int, seed: int, kind: str):
    import torch

    torch.manual_seed(seed)
    torch.set_num_threads(2)
    x = torch.as_tensor(np.stack([matrices[pid] for pid in train_ids]), dtype=torch.float32)
    m = torch.as_tensor(np.stack([masks[pid] for pid in train_ids]), dtype=torch.bool)
    t = np.asarray(times, dtype=float)
    e = np.asarray(events, dtype=bool)
    edges = _time_grid(t, 4)
    bins = np.minimum(np.searchsorted(edges, t, side="right"), len(edges) - 1)
    y = torch.as_tensor(bins, dtype=torch.long)
    censor = torch.as_tensor(~e, dtype=torch.long)
    if kind == "cox":
        optimizer = torch.optim.Adam(model.parameters(), lr=5e-4)
        for _ in range(epochs):
            model.train()
            optimizer.zero_grad()
            risk = model(x_clinic=x, clinic_mask=m).reshape(-1)
            order = torch.argsort(torch.as_tensor(t), descending=True)
            logcum = torch.logcumsumexp(risk[order], dim=0)
            loss = -(risk[order] - logcum)[torch.as_tensor(e)[order]].mean()
            loss.backward()
            optimizer.step()
        with torch.no_grad():
            logits = model(x_clinic=x, clinic_mask=m)
        return logits.cpu().numpy(), edges, float(loss.detach())
    else:
        optimizer = torch.optim.Adam(model.parameters(), lr=5e-4)
        for _ in range(epochs):
            model.train()
            optimizer.zero_grad()
            logits = model(x_clinic=x, clinic_mask=m)
            hazards = torch.sigmoid(logits).clamp(1e-7, 1 - 1e-7)
            log_surv = torch.log1p(-hazards).cumsum(dim=1)
            prev = torch.cat([torch.zeros((len(y), 1)), log_surv], dim=1).gather(1, y[:, None]).squeeze(1)
            at = hazards.log().gather(1, y[:, None]).squeeze(1)
            this = log_surv.gather(1, y[:, None]).squeeze(1)
            uncensored = torch.where(censor.bool(), torch.zeros_like(prev), -(prev + at))
            neg_l = torch.where(censor.bool(), -this, uncensored)
            loss = (0.5 * neg_l + 0.5 * uncensored).mean()
            loss.backward()
            optimizer.step()
        with torch.no_grad():
            logits = model(x_clinic=x, clinic_mask=m)
        return logits.cpu().numpy(), edges, float(loss.detach())


def _eval_model(model, matrices, masks, ids, times, events, kind: str, edges):
    import torch

    x = torch.as_tensor(np.stack([matrices[pid] for pid in ids]), dtype=torch.float32)
    m = torch.as_tensor(np.stack([masks[pid] for pid in ids]), dtype=torch.bool)
    model.eval()
    with torch.no_grad():
        raw = model(x_clinic=x, clinic_mask=m)
    if kind == "cox":
        risk = raw.reshape(-1).cpu().numpy()
        return {"c": _concordance(times, events, risk), "nll": None, "nll_patient": None,
                "risk": risk.tolist()}
    logits = raw.cpu().numpy()
    nll = discrete_survival_nll(logits, np.asarray(times), np.asarray(events, dtype=bool), edges)
    surv = np.cumprod(1.0 - 1.0 / (1.0 + np.exp(-np.clip(logits, -60, 60))), axis=1)
    risk = -surv.sum(axis=1)
    return {"c": _concordance(times, events, risk), "nll": float(nll.mean()), "nll_patient": nll.tolist(),
            "risk": risk.tolist()}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--snapshot", type=Path,
                        default=ROOT / "results/field_pool_snapshots_20261202_RSTATE/research/TCGA-KIRC/snapshot.json")
    parser.add_argument("--field", default="demographic.age_at_index")
    parser.add_argument("--prompt-full", type=Path, required=True)
    parser.add_argument("--prompt-r", type=Path, required=True)
    parser.add_argument("--onehot-full", type=Path, required=True)
    parser.add_argument("--onehot-r", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=1)
    args = parser.parse_args(argv)

    import torch
    from models.model_single_clinic import CoxClinic, MLPClinic, SNNClinic

    torch.manual_seed(0)
    snapshot = load_snapshot(args.snapshot)
    patients = [str(pid) for pid in snapshot["patients"]]
    labels = snapshot["labels"]
    fold = snapshot["folds"][0]
    train_ids = [str(pid) for pid in fold["train"]]
    test_ids = [str(pid) for pid in fold["test"]]
    train_times = [float(labels[pid]["time"]) for pid in train_ids]
    train_events = [bool(labels[pid]["event"]) for pid in train_ids]
    test_times = [float(labels[pid]["time"]) for pid in test_ids]
    test_events = [bool(labels[pid]["event"]) for pid in test_ids]

    p_full, m_full = _load_prompt(args.prompt_full, patients, 2)
    p_r, m_r = _load_prompt(args.prompt_r, patients, 1)
    o_full = _load_onehot(args.onehot_full, patients, 1)
    o_r = _load_onehot(args.onehot_r, patients, 1)
    prompt_dim = p_r[patients[0]].shape[1]
    onehot_full_dim = o_full[patients[0]].shape[1]
    onehot_r_dim = o_r[patients[0]].shape[1]

    results: dict[str, Any] = {}
    trained_models: dict[str, Any] = {}
    for name, model, matrices, masks, kind in (
        ("mlp_full", MLPClinic(input_dim=prompt_dim, n_classes=4, clinic_num_tokens=2,
                               pooling="flatten", projection_dim=32), p_full, m_full, "nn"),
        ("mlp_r_only", MLPClinic(input_dim=prompt_dim, n_classes=4, clinic_num_tokens=1,
                                 pooling="flatten", projection_dim=32), p_r, m_r, "nn"),
        ("snn_full", SNNClinic(input_dim=prompt_dim, n_classes=4, clinic_num_tokens=2,
                               pooling="flatten"), p_full, m_full, "nn"),
        ("snn_r_only", SNNClinic(input_dim=prompt_dim, n_classes=4, clinic_num_tokens=1,
                                 pooling="flatten"), p_r, m_r, "nn"),
        ("cox_full", CoxClinic(input_dim=onehot_full_dim, clinic_num_tokens=1), o_full,
         {pid: np.ones(1, dtype=bool) for pid in patients}, "cox"),
        ("cox_r_only", CoxClinic(input_dim=onehot_r_dim, clinic_num_tokens=1), o_r,
         {pid: np.ones(1, dtype=bool) for pid in patients}, "cox"),
    ):
        logits, edges, loss = _fit_nn(model, matrices, masks, train_ids, train_times, train_events,
                                       epochs=args.epochs, seed=0, kind=kind)
        trained_models[name] = model
        eval_result = _eval_model(model, matrices, masks, test_ids, test_times, test_events, kind, edges)
        baseline_logits = np.tile(_baseline_logits(np.asarray(train_times), np.asarray(train_events, dtype=bool), edges),
                                  (len(test_ids), 1))
        baseline_nll = discrete_survival_nll(baseline_logits, np.asarray(test_times),
                                             np.asarray(test_events, dtype=bool), edges)
        v = (availability_v(eval_result["nll_patient"], baseline_nll)
             if eval_result["nll_patient"] is not None else None)
        results[name] = {
            "status": "ok", "model": name.split("_")[0], "view": "r_only" if "r_only" in name else "full",
            "train_loss": loss, "test_c": eval_result["c"], "test_nll": eval_result["nll"],
            "v": v, "baseline_nll": float(baseline_nll.mean()),
        }
    checks: dict[str, Any] = {}
    for name in ("mlp_r_only", "snn_r_only", "cox_r_only"):
        kind = "cox" if "cox" in name else "nn"
        matrices = o_r if kind == "cox" else p_r
        masks = ({pid: np.ones(1, dtype=bool) for pid in patients}
                 if kind == "cox" else m_r)
        edges = _time_grid(np.asarray(train_times, dtype=float), 4)
        first = _eval_model(trained_models[name], matrices, masks, test_ids,
                            test_times, test_events, kind, edges)
        second = _eval_model(trained_models[name], matrices, masks, test_ids,
                             test_times, test_events, kind, edges)
        checks[f"{name}_deterministic"] = first["risk"] == second["risk"]
    payload_first = __import__("torch").load(
        args.prompt_r / "embeddings" / "pt" / f"{patients[0]}.pt", map_location="cpu")
    onehot_index = json.loads((args.onehot_r / "field_index.json").read_text(encoding="utf-8"))
    checks.update({
        "r_only_prompt_has_no_v_mask": "v_mask" not in payload_first,
        "prompt_r_rows": int(payload_first["matrix"].shape[0]),
        "onehot_r_has_no_v_block": (onehot_index.get("column_layout") or {}).get("kind") == "per_field_r_blocks",
    })
    payload = {
        "status": "complete",
        "dataset": snapshot.get("dataset"), "field": args.field, "fold": 0,
        "train_n": len(train_ids), "test_n": len(test_ids),
        "epochs": args.epochs, "cpu_only": True, "queue_written": False,
        "prompt_dim": prompt_dim, "onehot_full_dim": onehot_full_dim, "onehot_r_dim": onehot_r_dim,
        "prompt_full_rows": 2, "prompt_r_rows": 1,
        "results": results,
        "checks": checks,
        "banks": {name: str(path) for name, path in (
            ("prompt_full", args.prompt_full), ("prompt_r", args.prompt_r),
            ("onehot_full", args.onehot_full), ("onehot_r", args.onehot_r))},
        "note": "one-field, one-fold, 1-epoch smoke; not a formal result",
    }
    _write_json(args.out / "smoke.json", payload)
    print(json.dumps({"status": "complete", "out": str(args.out),
                      "models": list(results)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
