#!/usr/bin/env python3
"""Diagnostic probe: why SNN single-field screening fails the J criterion.

Read-only with respect to formal products; writes per-cancer diagnostic JSON
into results/screening_baseline_20261206/neural/diagnostics/.  Pure CPU.

Experiments per (dataset, field):
1. 12-epoch SNN trajectory (formal protocol): per-epoch eval NLL (alpha=0,
   sum), CI, per-bin mean predicted hazard vs baseline hazard, classifier
   bias, max grad norm, train-mode vs eval-mode logits on fixed input.
2. Extended 48-epoch trajectory (same seed, same run; checkpoints 12/24/48),
   marked diagnostic — never adopted into the formal protocol.
3. Bias-only fit (classifier bias trainable, all weights frozen): can the
   constant baseline hazard be reached under the formal optimizer config?
4. MLP same-field control (12-epoch trajectory, formal protocol).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
for extra in (str(ROOT / "src"), str(ROOT / "Clinic_Analyzer")):
    if extra not in sys.path:
        sys.path.insert(0, extra)

from common.patient_set import (  # noqa: E402
    display_to_study,
    endpoint_label_path,
    endpoint_split_root,
)
from screening_baseline.data import (  # noqa: E402
    align_cohort_labels,
    cohort_from_splits,
    encode_screening_matrix,
)
from screening_baseline.neural_screen import (  # noqa: E402
    build_neural_rows,
    cohort_cindex,
    cohort_risk,
    fit_cohort_bins,
    null_baseline_nll,
)
from utils.loss_func import nll_loss  # noqa: E402
from custom_optims.radam import RAdam  # noqa: E402
from transformers import get_cosine_schedule_with_warmup  # noqa: E402
from models.model_single_clinic import MLPClinic, SNNClinic  # noqa: E402

SNAPSHOT_ROOT = ROOT / "results" / "field_pool_snapshots_20261202_RSTATE"
OUT_ROOT = ROOT / "results" / "screening_baseline_20261206" / "neural" / "diagnostics"
FIELDS = {
    "TCGA-BLCA": "demographic.age_at_index",
    "TCGA-GBM": "demographic.age_at_index",
}
SEED = 0
LR = 0.0005
WEIGHT_DECAY = 0.001


def _make_model(name: str, width: int, n_fields: int, seed: int):
    torch.manual_seed(seed)
    if name == "mlp_clinic_flatten":
        return MLPClinic(input_dim=width, n_classes=4,
                         clinic_num_tokens=n_fields, dropout=0.1,
                         pooling="flatten")
    return SNNClinic(input_dim=width, n_classes=4,
                     clinic_num_tokens=n_fields,
                     model_size_omic="small", pooling="flatten")


def _score(model, x, y, c, times, delta, device):
    model.eval()
    with torch.no_grad():
        logits = model(x_clinic=x.to(device)).cpu().detach().numpy()
    nll = float(nll_loss(torch.as_tensor(logits, dtype=torch.float32),
                         y[:, None], c[:, None], alpha=0.0,
                         reduction="sum").item())
    risk = cohort_risk(logits)
    ci = cohort_cindex(risk, times, delta)
    hazards = 1.0 / (1.0 + np.exp(-logits))
    return {"nll": nll, "ci": ci, "hazard_mean": hazards.mean(axis=0).tolist()}


def _train_one(model_name, x, y, c, times, delta, epochs, seed, record_every=1):
    device = torch.device("cpu")
    torch.manual_seed(seed)
    width = x.shape[2]
    n_patients = x.shape[0]
    model = _make_model(model_name, width, x.shape[1], seed).to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = RAdam(params, lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, num_warmup_steps=1 * n_patients,
        num_training_steps=n_patients * epochs,
    )
    xd, yd, cd = x.to(device), y.to(device), c.to(device)
    trajectory = []
    for epoch in range(1, epochs + 1):
        model.train()
        order = torch.randperm(n_patients)
        max_grad = 0.0
        for i in order.tolist():
            optimizer.zero_grad()
            h = model(x_clinic=xd[i:i + 1])
            loss = nll_loss(h, yd[i:i + 1, None], cd[i:i + 1, None],
                            alpha=0.0, reduction="sum")
            loss.backward()
            max_grad = max(max_grad,
                           max(float(p.grad.abs().max()) for p in params
                               if p.grad is not None))
            optimizer.step()
            scheduler.step()
        if epoch % record_every == 0 or epoch == epochs:
            scored = _score(model, x, y, c, times, delta, device)
            trajectory.append({
                "epoch": epoch,
                "nll": scored["nll"],
                "ci": scored["ci"],
                "hazard_mean": scored["hazard_mean"],
                "max_grad": max_grad,
                "classifier_bias": model.classifier.bias.detach().cpu()
                .numpy().tolist(),
            })
    return model, trajectory


def _bias_only(model_name, x, y, c, times, delta, epochs, seed):
    device = torch.device("cpu")
    torch.manual_seed(seed)
    model = _make_model(model_name, x.shape[2], x.shape[1], seed).to(device)
    for p in model.parameters():
        p.requires_grad = False
    model.classifier.bias.requires_grad = True
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = RAdam(params, lr=LR, weight_decay=0.0)
    xd, yd, cd = x.to(device), y.to(device), c.to(device)
    for _ in range(epochs):
        model.train()
        order = torch.randperm(x.shape[0])
        for i in order.tolist():
            optimizer.zero_grad()
            h = model(x_clinic=xd[i:i + 1])
            loss = nll_loss(h, yd[i:i + 1, None], cd[i:i + 1, None],
                            alpha=0.0, reduction="sum")
            loss.backward()
            optimizer.step()
    return _score(model, x, y, c, times, delta, device)


def _calibration_shift(model_name, x, seed):
    """train vs eval logits on a fixed batch (dropout calibration shift)."""
    torch.manual_seed(seed)
    model = _make_model(model_name, x.shape[2], x.shape[1], seed)
    with torch.no_grad():
        model.train()
        train_logits = model(x_clinic=x).numpy()
        model.eval()
        eval_logits = model(x_clinic=x).numpy()
    return {"train_mode_mean": float(train_logits.mean()),
            "eval_mode_mean": float(eval_logits.mean()),
            "mean_abs_diff": float(np.abs(train_logits - eval_logits).mean())}


def run_cancer(dataset: str, field: str) -> dict:
    study = display_to_study(dataset)
    snapshot = json.loads(
        (SNAPSHOT_ROOT / "formal" / dataset / "snapshot.json").read_text(
            encoding="utf-8"))
    cohort = cohort_from_splits(endpoint_split_root("OS") / study)
    labels = align_cohort_labels(cohort["patients"],
                                 pd.read_csv(endpoint_label_path(dataset, "OS")))
    candidate = [str(f) for f in snapshot["fields"]]
    design = encode_screening_matrix(snapshot, cohort["patients"], candidate)
    neural_rows = build_neural_rows(snapshot, cohort["patients"], design)
    keep = [neural_rows["field_index"][field]]
    rows = torch.as_tensor(neural_rows["rows"][:, keep, :], dtype=torch.float32)
    bins_info = fit_cohort_bins(labels["times"], labels["delta"].astype(bool))
    y = torch.as_tensor(bins_info["bins"], dtype=torch.int64)
    c = torch.as_tensor(labels["censorship"].astype(np.int64),
                        dtype=torch.int64)
    null = null_baseline_nll(bins_info["bins"],
                             labels["delta"].astype(bool))
    result = {
        "dataset": dataset,
        "field": field,
        "n_patients": len(cohort["patients"]),
        "null_nll": null["nll"],
        "baseline_hazards": [float(h) for h in null["hazards"]],
        "width": rows.shape[2],
    }
    for model_name in ("snn_clinic_flatten", "mlp_clinic_flatten"):
        model, traj = _train_one(model_name, rows, y, c, labels["times"],
                                 labels["delta"].astype(bool), epochs=12,
                                 seed=SEED)
        result[f"{model_name}_traj12"] = traj
        result[f"{model_name}_calib_shift"] = _calibration_shift(
            model_name, rows, SEED)
        result[f"{model_name}_bias_only12"] = _bias_only(
            model_name, rows, y, c, labels["times"],
            labels["delta"].astype(bool), epochs=12, seed=SEED)
    # extended trajectory (diagnostic only, same seed, same run)
    _, traj48 = _train_one("snn_clinic_flatten", rows, y, c, labels["times"],
                           labels["delta"].astype(bool), epochs=48, seed=SEED,
                           record_every=4)
    result["snn_traj48"] = traj48
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", default="TCGA-BLCA,TCGA-GBM")
    args = parser.parse_args()
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    for dataset in args.datasets.split(","):
        field = FIELDS.get(dataset)
        if field is None:
            raise SystemExit(f"no diagnostic field configured for {dataset}")
        print(f"[diag] {dataset} field={field}", flush=True)
        result = run_cancer(dataset, field)
        out = OUT_ROOT / f"{dataset}__{field.replace('[]', '_').replace('.', '_')}.json"
        out.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n",
                       encoding="utf-8")
        for model in ("snn_clinic_flatten", "mlp_clinic_flatten"):
            traj = result[f"{model}_traj12"]
            print(f"  {model}: final nll={traj[-1]['nll']:.3f} "
                  f"(null {result['null_nll']:.3f}) ci={traj[-1]['ci']:.4f} "
                  f"hazard_mean={[round(h,3) for h in traj[-1]['hazard_mean']]}")
        print(f"  snn bias_only12 nll={result['snn_clinic_flatten_bias_only12']['nll']:.3f}")
        print(f"  snn traj48 final nll={result['snn_traj48'][-1]['nll']:.3f}")
    print(f"outputs written to {OUT_ROOT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
