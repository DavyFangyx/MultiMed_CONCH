#!/usr/bin/env python3
"""Deterministic one-fold MLP convergence probe (diagnostic only).

Reconstructs the actual BLCA fold0 training inputs for one prompt field,
loads the formal 12-epoch checkpoint and the 24-epoch diagnostic checkpoint,
and computes deterministic full-train loss, gradient norm, parameter change,
and train C at the final checkpoint.  No training, no formal overwrite.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sksurv.metrics import concordance_index_censored

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT / "Clinic_Analyzer", ROOT / "src"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from datasets.dataset_survival import SurvivalDatasetFactory  # noqa: E402
from models.model_single_clinic import MLPClinic  # noqa: E402
from utils.loss_func import NLLSurvLoss  # noqa: E402

DATASET = "TCGA-BLCA"
STUDY = "tcga_blca"
FIELD = "diagnoses[].ajcc_pathologic_n"
BANK = ROOT / "outputs/TCGA-BLCA/field_bank/prompt_inventory/field-pool-inventory-2026-12-02-rstate/rv2/research/nofit/landmark_0"
FORMAL = ROOT / "results/r3r4_20261203/runs/TCGA-BLCA__diagnoses_ajcc_pathologic_n__mlp_clinic_flatten__full/mlp_clinic_flatten/s_0_checkpoint.pt"
DIAG24 = ROOT / "results/mlp_convergence_diagnostic_20261203/diag/mlp_diag_ajcc_n_24ep/mlp_clinic_flatten/s_0_checkpoint.pt"
FORMAL_DIR = ROOT / "results/r3r4_20261203/runs/TCGA-BLCA__diagnoses_ajcc_pathologic_n__mlp_clinic_flatten__full/mlp_clinic_flatten"
BIN_SUPPORT = FORMAL_DIR / "bin_support_fold0.json"
OUT = ROOT / "results/mlp_convergence_diagnostic_20261203/probe_ajcc_n_fold0_binfix.json"


def load_model(path: Path) -> MLPClinic:
    return torch.load(path, map_location="cpu", weights_only=False)


def build_inputs(factory, train_ids):
    index = json.loads((BANK / "field_index.json").read_text(encoding="utf-8"))
    rows = index["row_layout"]["field_rows"][FIELD]
    pts = []
    masks = []
    for pid in train_ids:
        payload = torch.load(BANK / "embeddings/pt" / f"{pid}.pt", map_location="cpu",
                             weights_only=False)
        matrix = payload["matrix"].float()
        mask = payload["mask"].bool()
        pts.append(matrix[rows])
        masks.append(mask[rows])
    clinic = torch.stack(pts, dim=0)
    clinic_mask = torch.stack(masks, dim=0)
    labels = factory.label_data.drop_duplicates("case_id").set_index("case_id")
    support = json.loads(BIN_SUPPORT.read_text(encoding="utf-8"))
    bins = support["bins"]
    y_values = []
    y_global = []
    for pid in train_ids:
        time_value = float(labels.loc[pid, "survival_months"])
        binned = pd.cut([time_value], bins=bins, labels=False,
                        right=False, include_lowest=True)[0]
        y_values.append(int(binned))
        y_global.append(int(labels.loc[pid, "disc_label"]))
    y = torch.tensor(y_values, dtype=torch.long)
    c = torch.tensor([int(labels.loc[pid, "censorship"]) for pid in train_ids], dtype=torch.long)
    time = torch.tensor([float(labels.loc[pid, "survival_months"]) for pid in train_ids], dtype=torch.float)
    return clinic, clinic_mask, y, c, time, bins, y_global


def deterministic_loss(model, loss_fn, clinic, clinic_mask, y, c, time):
    model.eval()
    model.zero_grad(set_to_none=True)
    logits = model(x_clinic=clinic, clinic_mask=clinic_mask)
    loss = loss_fn(h=logits, y=y, t=time, c=c)
    return logits, loss


def grad_norm(model):
    total = 0.0
    for parameter in model.parameters():
        if parameter.grad is not None:
            total += float(parameter.grad.float().norm()) ** 2
    return float(total) ** 0.5


def risk_from_logits(logits):
    hazards = torch.sigmoid(logits)
    survival = torch.cumprod(1 - hazards, dim=1)
    return (-survival.sum(dim=1)).detach().numpy()


def main() -> int:
    split = pd.read_csv(ROOT / "Clinic_Analyzer/data/splits/5foldcv" / STUDY / "splits_0.csv",
                        index_col=0)
    train_ids = [str(value) for value in split["train"].dropna()]
    factory = SurvivalDatasetFactory(
        study=STUDY,
        label_file=str(ROOT / "Clinic_Analyzer/data/datasets_csv/metadata" / f"{STUDY}.csv"),
        omics_dir=None,
        seed=0,
        print_info=False,
        n_bins=4,
        label_col="survival_months",
        data_dir=None,
        eps=1e-6,
        num_patches=4096,
        type_of_pathway="combine",
        clinical_file=str(ROOT / "Clinic_Analyzer/data/datasets_csv/clinical_data" / f"{STUDY}_clinical.csv"),
        modality="mlp_clinic_flatten",
        gene_dir=None,
    )
    clinic, clinic_mask, y, c, time, bins, y_global = build_inputs(factory, train_ids)
    y_mismatch = int(sum(1 for a, b in zip(y.tolist(), y_global) if a != b))
    loss_fn = NLLSurvLoss(alpha=0.5)

    torch.manual_seed(0)
    initial = MLPClinic(input_dim=512, n_classes=4, clinic_num_tokens=2,
                        dropout=0.1, pooling="flatten")
    formal = load_model(FORMAL)
    diag24 = load_model(DIAG24)

    result = {
        "dataset": DATASET,
        "field": FIELD,
        "fold": 0,
        "n_train": len(train_ids),
        "steps_per_epoch": len(train_ids),
        "epochs_formal": 12,
        "optimizer": "custom_optims.radam.RAdam",
        "lr": 5e-4,
        "scheduler": "cosine with warmup",
        "warmup_epochs": 1,
        "fold_bins": bins,
        "bin_support": str(BIN_SUPPORT),
        "y_fold_vs_global_mismatch": y_mismatch,
    }
    for name, model, checkpoint in [
        ("initial_seed0", initial, "reconstructed"),
        ("formal_epoch12", formal, str(FORMAL)),
        ("diag_epoch24", diag24, str(DIAG24)),
    ]:
        logits, loss = deterministic_loss(model, loss_fn, clinic, clinic_mask, y, c, time)
        mean_loss = float(loss) / len(train_ids)
        (loss / len(train_ids)).backward()
        gnorm_mean = grad_norm(model)
        risk = risk_from_logits(logits)
        try:
            train_c = float(concordance_index_censored(
                (c.numpy() == 0), time.numpy(), risk, tied_tol=1e-8)[0])
        except Exception:
            train_c = None
        result[name] = {
            "deterministic_train_loss_mean": mean_loss,
            "grad_norm_mean_objective": gnorm_mean,
            "grad_norm_sum_objective": gnorm_mean * len(train_ids),
            "train_c": train_c,
        }
        model.zero_grad(set_to_none=True)

    base = formal.state_dict()
    for name, model in [("initial_seed0", initial), ("diag_epoch24", diag24)]:
        other = model.state_dict()
        num = sum(float((other[k] - base[k]).float().norm()) ** 2 for k in base) ** 0.5
        den = sum(float(base[k].float().norm()) ** 2 for k in base) ** 0.5
        result[f"weight_change_{name}_vs_formal"] = {
            "absolute_l2": num, "relative_l2": num / max(den, 1e-12),
        }
    # initial -> formal
    num = 0.0
    den = 0.0
    init_sd = initial.state_dict()
    for k in base:
        num += float((base[k] - init_sd[k]).float().norm()) ** 2
        den += float(init_sd[k].float().norm()) ** 2
    result["weight_change_formal_vs_initial"] = {
        "absolute_l2": num ** 0.5, "relative_l2": (num ** 0.5) / max(den ** 0.5, 1e-12),
    }
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
