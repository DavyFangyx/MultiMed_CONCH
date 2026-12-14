#!/usr/bin/env python3
"""Follow-up controlled diagnostics for the SNN empty-set mechanism (CPU).

Supplements (does not replace) screening_baseline_snn_diagnostics.py.  All
runs are diagnostic-only; the formal protocol and products are untouched.

1. Loop alignment: this script's training loop vs the current
   screening_baseline.neural_screen.train_and_score (CPU) must give identical
   single-field NLL for BLCA/GBM age_at_index.
2. Trained-checkpoint calibration: on the 12-epoch trained SNN, fixed input,
   RNG saved/restored, 64 train-mode dropout forwards (no parameter updates)
   vs eval forward: per-bin signed mean logit difference, MC std, and the
   average NLL of train-mode MC logits vs eval logits.
3. AlphaDropout p=0 control: identical structure/seed/12 epochs/scheduler/L2/
   loss with only the first-block dropout set to 0 (model built locally for
   diagnosis; the repository model is not modified).
4. Short continuation: the formal 12-epoch model continues for 12 more epochs
   with a re-specified constant LR (marked protocol change) — isolates
   "more optimization steps" from "different schedule from scratch".
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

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
    train_and_score,
)
from utils.loss_func import nll_loss  # noqa: E402
from custom_optims.radam import RAdam  # noqa: E402
from transformers import get_cosine_schedule_with_warmup  # noqa: E402
from models.model_single_clinic import SNNClinic  # noqa: E402
from models.model_utils import SNN_Block, init_max_weights  # noqa: E402

SNAPSHOT_ROOT = ROOT / "results" / "field_pool_snapshots_20261202_RSTATE"
OUT_ROOT = ROOT / "results" / "screening_baseline_20261206" / "neural" / "diagnostics"
FIELDS = {
    "TCGA-BLCA": "demographic.age_at_index",
    "TCGA-GBM": "demographic.age_at_index",
}
SEED = 0
LR = 0.0005
WEIGHT_DECAY = 0.001


class SNNClinicNoDrop(nn.Module):
    """SNNClinic structure with the first-block dropout forced to 0 (diagnostic)."""

    def __init__(self, input_dim, n_classes=4, clinic_num_tokens=6,
                 pooling="flatten"):
        super().__init__()
        hidden = [256, 256]
        self.input_dim = input_dim
        self.clinic_num_tokens = clinic_num_tokens
        self.pooling = pooling
        blocks = [SNN_Block(dim1=input_dim, dim2=hidden[0], dropout=0.0)]
        for idx in range(len(hidden) - 1):
            blocks.append(SNN_Block(dim1=hidden[idx], dim2=hidden[idx + 1],
                                    dropout=0.1))
        self.encoder = nn.Sequential(*blocks)
        classifier_in_dim = (hidden[-1] if pooling == "mean"
                             else hidden[-1] * clinic_num_tokens)
        self.classifier = nn.Linear(classifier_in_dim, n_classes)
        init_max_weights(self)

    def forward(self, **kwargs):
        x = kwargs.get("x_clinic")
        h = self.encoder(x)
        if self.pooling == "mean":
            pooled = h.mean(dim=1)
        else:
            pooled = h.reshape(h.shape[0], -1)
        return self.classifier(pooled)


def _build_model(name, width, n_fields, seed):
    torch.manual_seed(seed)
    if name == "snn_clinic_flatten":
        return SNNClinic(input_dim=width, n_classes=4,
                         clinic_num_tokens=n_fields,
                         model_size_omic="small", pooling="flatten")
    return SNNClinicNoDrop(input_dim=width, n_classes=4,
                           clinic_num_tokens=n_fields, pooling="flatten")


def _score(model, x, y, c, times, delta):
    model.eval()
    with torch.no_grad():
        logits = model(x_clinic=x).detach().numpy()
    nll = float(nll_loss(torch.as_tensor(logits, dtype=torch.float32),
                         y[:, None], c[:, None], alpha=0.0,
                         reduction="sum").item())
    ci = cohort_cindex(cohort_risk(logits), times, delta)
    return nll, ci


def _train_loop(model_name, x, y, c, times, delta, epochs, seed,
                record_mc=False):
    torch.manual_seed(seed)
    width, n_fields = x.shape[2], x.shape[1]
    n_patients = x.shape[0]
    model = _build_model(model_name, width, n_fields, seed)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = RAdam(params, lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, num_warmup_steps=1 * n_patients,
        num_training_steps=n_patients * epochs)
    for _ in range(epochs):
        model.train()
        order = torch.randperm(n_patients)
        for i in order.tolist():
            optimizer.zero_grad()
            h = model(x_clinic=x[i:i + 1])
            loss = nll_loss(h, y[i:i + 1, None], c[i:i + 1, None],
                            alpha=0.0, reduction="sum")
            loss.backward()
            optimizer.step()
            scheduler.step()
    return model, optimizer


def _mc_calibration(model, x, y, c, times, delta, n_reps=64):
    """Trained-checkpoint train-mode MC vs eval (RNG saved/restored)."""
    model.eval()
    with torch.no_grad():
        eval_logits = model(x_clinic=x).detach().numpy()
    rng_state = torch.get_rng_state()
    model.train()
    collected = []
    with torch.no_grad():
        for _ in range(n_reps):
            collected.append(model(x_clinic=x).detach().numpy())
    torch.set_rng_state(rng_state)
    model.eval()
    train_logits = np.stack(collected)  # [reps, n, 4]
    signed_diff = (train_logits.mean(axis=0) - eval_logits)  # per-bin signed
    mc_std = train_logits.std(axis=0).mean(axis=0)
    eval_nll = float(nll_loss(torch.as_tensor(eval_logits, dtype=torch.float32),
                              y[:, None], c[:, None], alpha=0.0,
                              reduction="sum").item())
    mc_nlls = [
        float(nll_loss(torch.as_tensor(r, dtype=torch.float32),
                       y[:, None], c[:, None], alpha=0.0,
                       reduction="sum").item())
        for r in collected
    ]
    mc_eval_ci = cohort_cindex(cohort_risk(eval_logits), times, delta)
    return {
        "per_bin_signed_diff_train_mc_minus_eval": signed_diff.mean(axis=0).tolist(),
        "mc_std_per_bin_mean": mc_std.tolist(),
        "eval_nll": eval_nll,
        "mc_train_nll_mean": float(np.mean(mc_nlls)),
        "mc_train_nll_min": float(np.min(mc_nlls)),
        "mc_train_nll_max": float(np.max(mc_nlls)),
        "eval_ci": mc_eval_ci,
    }


def run_cancer(dataset: str, field: str) -> dict:
    study = display_to_study(dataset)
    snapshot = json.loads(
        (SNAPSHOT_ROOT / "formal" / dataset / "snapshot.json").read_text(
            encoding="utf-8"))
    cohort = cohort_from_splits(endpoint_split_root("OS") / study)
    labels = align_cohort_labels(cohort["patients"],
                                 pd.read_csv(endpoint_label_path(dataset, "OS")))
    design = encode_screening_matrix(snapshot, cohort["patients"],
                                     list(snapshot["fields"]))
    neural_rows = build_neural_rows(snapshot, cohort["patients"], design)
    keep = [neural_rows["field_index"][field]]
    rows = torch.as_tensor(neural_rows["rows"][:, keep, :], dtype=torch.float32)
    bins_info = fit_cohort_bins(labels["times"], labels["delta"].astype(bool))
    y = torch.as_tensor(bins_info["bins"], dtype=torch.int64)
    c = torch.as_tensor(labels["censorship"].astype(np.int64),
                        dtype=torch.int64)
    times = labels["times"]
    delta = labels["delta"].astype(bool)
    null = null_baseline_nll(bins_info["bins"], delta)

    # 1. loop alignment with the current train_and_score (CPU)
    module_score = train_and_score("snn_clinic_flatten",
                                   rows.numpy(), bins_info["bins"],
                                   labels["censorship"].astype(np.int64),
                                   times, delta, epochs=12, seed=SEED,
                                   device="cpu")
    # 2. trained-checkpoint MC calibration (snn + snn-nodrop)
    result = {
        "dataset": dataset, "field": field,
        "n_patients": len(cohort["patients"]),
        "null_nll": null["nll"],
        "baseline_hazards": [float(h) for h in null["hazards"]],
        "width": rows.shape[2],
        "train_and_score_cpu": {
            "status": module_score["status"],
            "nll": module_score.get("nll"),
            "ci": module_score.get("ci"),
            "error": module_score.get("error"),
        },
    }
    for name in ("snn_clinic_flatten", "snn_nodrop"):
        model, _ = _train_loop(name, rows, y, c, times, delta, epochs=12,
                               seed=SEED)
        nll, ci = _score(model, rows, y, c, times, delta)
        mc = _mc_calibration(model, rows, y, c, times, delta)
        result[name] = {
            "final_nll": nll, "final_ci": ci, "mc_calibration": mc,
        }
    # 3. short continuation from the formal 12-epoch model (LR re-specified,
    #    marked protocol change; isolates optimization steps from schedule)
    model12, _ = _train_loop("snn_clinic_flatten", rows, y, c, times, delta,
                             epochs=12, seed=SEED)
    params = [p for p in model12.parameters() if p.requires_grad]
    cont_optimizer = RAdam(params, lr=1e-4, weight_decay=WEIGHT_DECAY)
    for _ in range(12):
        model12.train()
        order = torch.randperm(rows.shape[0])
        for i in order.tolist():
            cont_optimizer.zero_grad()
            h = model12(x_clinic=rows[i:i + 1])
            loss = nll_loss(h, y[i:i + 1, None], c[i:i + 1, None],
                            alpha=0.0, reduction="sum")
            loss.backward()
            cont_optimizer.step()
    cont_nll, cont_ci = _score(model12, rows, y, c, times, delta)
    result["continuation_12_plus_12_lr1e-4_protocol_change"] = {
        "nll": cont_nll, "ci": cont_ci,
    }
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", default="TCGA-BLCA,TCGA-GBM")
    args = parser.parse_args()
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    for dataset in args.datasets.split(","):
        field = FIELDS.get(dataset)
        if field is None:
            raise SystemExit(f"no diagnostic field for {dataset}")
        print(f"[diag2] {dataset} field={field}", flush=True)
        result = run_cancer(dataset, field)
        out = OUT_ROOT / f"{dataset}__{field.replace('[]', '_').replace('.', '_')}__v2.json"
        out.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n",
                       encoding="utf-8")
        print(f"  train_and_score(cpu) nll={result['train_and_score_cpu']['nll']}")
        print(f"  snn loop nll={result['snn_clinic_flatten']['final_nll']:.3f} "
              f"mc per-bin signed diff={[round(v,3) for v in result['snn_clinic_flatten']['mc_calibration']['per_bin_signed_diff_train_mc_minus_eval']]}")
        print(f"  snn_nodrop nll={result['snn_nodrop']['final_nll']:.3f}")
        print(f"  continuation nll={result['continuation_12_plus_12_lr1e-4_protocol_change']['nll']:.3f}")
    print(f"outputs written to {OUT_ROOT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
