"""MLP/SNN stepwise field screening on the discrete-survival NLL.

Both runners use the existing MLPClinic / SNNClinic flatten structures on the
structured R/V one-hot rows (same encoder as the classic Cox screening, fitted
once on the whole cohort; no Cox identifiability reduction — the full padded
per-field row layout is the model input and its width stays fixed across
candidates).  Time bins are fitted once per cancer on the full screening
cohort (quartile semantics over uncensored times, 4 bins) and shared by every
candidate.

Training: fixed seed, 12 epochs, batch size 1, a fixed-seed per-epoch shuffle
(RandomSampler-equivalent, every patient exactly once per epoch), RAdam
lr=0.0005 with L2 weight_decay=0.001, cosine schedule with 1 warmup epoch,
pure discrete NLL (alpha=0, reduction='sum').  Scoring: eval()+no_grad, the
full-cohort NLL sum with NO L2 term, and the cohort C-index.

Score: J(S) = 2 * NLL_sum(S) + 2 * len(S) — a field-penalized AIC-style
criterion (``field_penalized_score``, distinct from the classic Cox partial
AIC); the constant baseline hazards are shared by every subset and are not
penalized.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .stepwise import run_stepwise_core

N_BINS = 4
EPS = 1e-6
PENALTY_PER_FIELD = 2.0
SCORE_COEFFICIENT = 2.0
MAX_EPOCHS = 12
LR = 0.0005
WEIGHT_DECAY = 0.001
SEED = 0

MODEL_NAMES = ("mlp_clinic_flatten", "snn_clinic_flatten")


def _validate_binary(values, name: str, length: int) -> np.ndarray:
    raw = np.asarray(values)
    if raw.ndim != 1 or len(raw) != length:
        raise ValueError(
            f"{name}: expected 1-D array of length {length}, got {raw.shape}"
        )
    if not np.all(np.isin(raw, [0, 1])):
        raise ValueError(f"{name} contains values outside {{0, 1}}")
    return raw.astype(np.int64)


def _validate_bins(bins, length: int, n_bins: int) -> np.ndarray:
    raw = np.asarray(bins)
    if raw.ndim != 1 or len(raw) != length:
        raise ValueError(
            f"bins: expected 1-D array of length {length}, got {raw.shape}"
        )
    if not np.issubdtype(raw.dtype, np.number):
        raise ValueError("bins must be numeric")
    values = raw.astype(float)
    if not np.all(values == np.floor(values)):
        raise ValueError("bins must be integers; fractional labels are rejected")
    bins_int = values.astype(np.int64)
    if not ((bins_int >= 0) & (bins_int < n_bins)).all():
        raise ValueError(f"bins outside [0, {n_bins})")
    return bins_int


def _validate_times(times, length: int) -> np.ndarray:
    raw = np.asarray(times, dtype=float)
    if raw.ndim != 1 or len(raw) != length:
        raise ValueError(
            f"times: expected 1-D array of length {length}, got {raw.shape}"
        )
    if not np.isfinite(raw).all():
        raise ValueError("times contain NaN or infinite values")
    if (raw <= 0).any():
        raise ValueError("times must be > 0")
    return raw


def fit_cohort_bins(times, delta, n_bins: int = N_BINS, eps: float = EPS) -> dict:
    """Fixed quartile bins over the full screening cohort (4-bin semantics).

    Quantile edges come from the uncensored cohort times; the first/last edges
    use the cohort min/max so every screening patient has a legal bin by
    construction.  Inputs are validated up front (finite positive times,
    strict 0/1 deltas); fractional bin labels are never produced.
    """
    times = _validate_times(times, len(times))
    delta = _validate_binary(delta, "delta", len(times)).astype(bool)
    uncensored = times[delta]
    if len(uncensored) < n_bins:
        raise ValueError(
            f"only {len(uncensored)} uncensored patients for n_bins={n_bins}"
        )
    _, q_bins = pd.qcut(uncensored, q=n_bins, retbins=True, labels=False)
    q_bins = np.asarray(q_bins, dtype=float)
    q_bins[0] = float(times.min()) - eps
    q_bins[-1] = float(times.max()) + eps
    if len(np.unique(q_bins)) != len(q_bins):
        raise ValueError("cohort times do not yield distinct bins")
    labels = pd.cut(times, bins=q_bins, right=False, include_lowest=True,
                    labels=False)
    bins = _validate_bins(labels, len(times), n_bins)
    return {"edges": q_bins, "bins": bins, "n_bins": n_bins}


def null_baseline_nll(bins, delta, n_bins: int = N_BINS) -> dict:
    """MLE per-bin baseline hazards and total NLL on the same discrete loss.

    h_b = d_b / n_b with d_b = events in bin b, n_b = patients at risk entering
    bin b (surviving through bin b: y > b or censored at y == b).  Bins with
    no risk set contribute nothing.  Boundary hazards use stable log terms
    (0 * log is skipped, never NaN).
    """
    bins = _validate_bins(bins, len(bins), n_bins)
    delta = _validate_binary(delta, "delta", len(bins)).astype(bool)
    nll = 0.0
    hazards = np.zeros(n_bins, dtype=np.float64)
    d_list: list[int] = []
    n_list: list[int] = []
    for b in range(n_bins):
        at_risk = bins >= b
        n_b = int(at_risk.sum())
        d_b = int(((bins == b) & delta).sum())
        n_list.append(n_b)
        d_list.append(d_b)
        if n_b == 0:
            continue
        h_b = d_b / n_b
        hazards[b] = h_b
        if d_b > 0:
            nll -= d_b * np.log(h_b)
        survivors = n_b - d_b
        if survivors > 0:
            nll -= survivors * np.log1p(-h_b)
    return {"nll": float(nll), "hazards": hazards, "d": d_list, "n": n_list}


def cohort_risk(logits: np.ndarray) -> np.ndarray:
    hazards = 1.0 / (1.0 + np.exp(-logits))
    survival = np.cumprod(1.0 - hazards, axis=1)
    return -survival.sum(axis=1)


def cohort_cindex(risk: np.ndarray, times, delta) -> float:
    from sksurv.metrics import concordance_index_censored

    times = _validate_times(times, len(times))
    delta = _validate_binary(delta, "delta", len(times)).astype(bool)
    result = concordance_index_censored(delta, times, risk, tied_tol=1e-8)
    return float(result[0])


def build_neural_rows(snapshot: dict, patients: list[str], design: dict):
    """Per-field padded R/V rows [n_patients, n_fields, width] + gate."""
    if design.get("layout_kind") == "ordinary":
        from field_graph.ordinary_encoding import (
            ordinary_layout, ordinary_rows_from_encoder,
        )
        layout = ordinary_layout(design["encoder"])
        rows = ordinary_rows_from_encoder(
            design["encoder"], layout, snapshot, patients
        )
    else:
        from discovery.inventory_bank import onehot_rows_from_encoder, onehot_rv_layout
        layout = onehot_rv_layout(design["encoder"])
        rows, _gates = onehot_rows_from_encoder(
            design["encoder"], layout, snapshot, patients
        )
    field_index = {field: i for i, field in enumerate(design["field_order"])}
    return {"rows": rows, "width": int(layout["width"]),
            "field_index": field_index}


def _make_model(name: str, width: int, n_fields: int, seed: int):
    import torch

    from models.model_single_clinic import MLPClinic, SNNClinic

    if name not in MODEL_NAMES:
        raise ValueError(
            f"unknown model name {name!r}; expected one of {MODEL_NAMES}"
        )
    torch.manual_seed(seed)
    if name == "mlp_clinic_flatten":
        return MLPClinic(input_dim=width, n_classes=N_BINS,
                         clinic_num_tokens=n_fields, dropout=0.1,
                         pooling="flatten")
    return SNNClinic(input_dim=width, n_classes=N_BINS,
                     clinic_num_tokens=n_fields,
                     model_size_omic="small", pooling="flatten")


def train_and_score(model_name: str, rows_subset: np.ndarray, bins, censor,
                    times, delta, *, epochs: int = MAX_EPOCHS,
                    seed: int = SEED, lr: float = LR,
                    weight_decay: float = WEIGHT_DECAY,
                    device: str = "cpu") -> dict:
    """Train the fixed-config network from a fresh seed, then score on the cohort.

    The returned ``nll`` is the pure discrete NLL sum over the full cohort
    (alpha=0, reduction='sum', eval + no_grad); the L2 term participates in
    training only and is never part of the scored NLL.  Non-finite loss,
    gradients, parameters or logits fail the step with a recorded reason.
    """
    import torch

    from utils.loss_func import nll_loss

    rows_subset = np.asarray(rows_subset)
    if rows_subset.ndim != 3:
        raise ValueError(
            f"rows_subset: expected [n_patients, n_fields, width], "
            f"got {rows_subset.shape}"
        )
    if not np.isfinite(rows_subset).all():
        raise ValueError("rows_subset contains NaN or infinite values")
    n_patients = rows_subset.shape[0]
    times = _validate_times(times, n_patients)
    delta = _validate_binary(delta, "delta", n_patients).astype(bool)
    bins = _validate_bins(bins, n_patients, N_BINS)
    censor = _validate_binary(censor, "censor", n_patients)
    if not np.array_equal(censor, 1 - delta.astype(np.int64)):
        raise ValueError("censor must equal 1 - delta for every patient")
    if int(epochs) != epochs or epochs < 1:
        raise ValueError(f"epochs must be a positive integer, got {epochs!r}")
    epochs = int(epochs)

    try:
        from custom_optims.radam import RAdam
        from transformers import get_cosine_schedule_with_warmup
    except ImportError as exc:  # noqa: BLE001
        raise RuntimeError(
            f"required training dependencies unavailable: {exc}"
        ) from exc

    target_device = torch.device(device)
    if target_device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable; refusing CPU fallback")
    torch.manual_seed(seed)
    x = torch.as_tensor(rows_subset, dtype=torch.float32, device=target_device)
    y = torch.as_tensor(bins, dtype=torch.int64, device=target_device)
    c = torch.as_tensor(censor, dtype=torch.int64, device=target_device)
    n_fields = rows_subset.shape[1]
    model = _make_model(model_name, int(rows_subset.shape[2]), n_fields, seed).to(target_device)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = RAdam(params, lr=lr, weight_decay=weight_decay)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, num_warmup_steps=1 * n_patients,
        num_training_steps=n_patients * epochs,
    )
    try:
        model.train()
        for _ in range(epochs):
            # RandomSampler-equivalent fixed-seed shuffle; every patient exactly
            # once per epoch, no bootstrap.
            order = torch.randperm(n_patients)
            for i in order.tolist():
                optimizer.zero_grad()
                h = model(x_clinic=x[i:i + 1])
                loss = nll_loss(h, y[i:i + 1, None], c[i:i + 1, None],
                                alpha=0.0, reduction="sum")
                if not torch.isfinite(loss):
                    raise RuntimeError(f"non-finite training loss at step {i}")
                loss.backward()
                if any(not torch.isfinite(p.grad).all()
                       for p in params if p.grad is not None):
                    raise RuntimeError(f"non-finite gradient at step {i}")
                optimizer.step()
                scheduler.step()
        if any(not torch.isfinite(p).all() for p in model.parameters()):
            raise RuntimeError("non-finite model parameters after training")
        model.eval()
        with torch.no_grad():
            logits_tensor = model(x_clinic=x)
            if not torch.isfinite(logits_tensor).all():
                raise RuntimeError("non-finite model logits")
            logits = logits_tensor.detach().cpu().numpy()
        nll = float(nll_loss(logits_tensor,
                             y[:, None], c[:, None],
                             alpha=0.0, reduction="sum").item())
        if not np.isfinite(nll):
            return {"status": "failed", "error": "non-finite scored NLL"}
        risk = cohort_risk(logits)
        ci = cohort_cindex(risk, times, delta)
        if not np.isfinite(ci):
            return {"status": "failed", "error": "non-finite cohort C-index"}
        return {"status": "ok", "nll": nll, "ci": ci,
                "n_fields": int(n_fields), "epochs": int(epochs)}
    except Exception as exc:  # noqa: BLE001 — failures are recorded, not masked
        return {"status": "failed", "error": f"{type(exc).__name__}: {exc}"}


def run_neural_stepwise(
    model_name: str,
    neural_rows: dict,
    field_order: list[str],
    heuristic: list[str],
    bins,
    censor,
    times,
    delta,
    *,
    epochs: int = MAX_EPOCHS,
    seed: int = SEED,
    device: str = "cpu",
) -> dict:
    """Field-penalized-NLL forward screening for one neural model.

    The empty set baseline is the fitted per-bin baseline hazard MLE with
    C-index 0.5 and zero field penalty; every candidate retrains the same
    fixed config from the same seed (no warm start).
    """
    if model_name not in MODEL_NAMES:
        raise ValueError(
            f"unknown model name {model_name!r}; expected one of {MODEL_NAMES}"
        )
    if int(epochs) != epochs or epochs < 1:
        raise ValueError(f"epochs must be a positive integer, got {epochs!r}")
    n_patients = neural_rows["rows"].shape[0]
    times = _validate_times(times, n_patients)
    delta = _validate_binary(delta, "delta", n_patients).astype(bool)
    bins = _validate_bins(bins, n_patients, N_BINS)
    censor = _validate_binary(censor, "censor", n_patients)
    if not np.array_equal(censor, 1 - delta.astype(np.int64)):
        raise ValueError("censor must equal 1 - delta for every patient")
    unknown = sorted(set(field_order) - set(neural_rows["field_index"]))
    if unknown:
        raise ValueError(f"field_order contains fields outside the rows: {unknown}")
    for field in heuristic:
        if field not in neural_rows["field_index"]:
            raise ValueError(f"heuristic field absent from rows: {field!r}")
    null = null_baseline_nll(bins, delta)
    score_null = SCORE_COEFFICIENT * null["nll"]
    field_index = neural_rows["field_index"]

    def evaluate(candidate: list[str]) -> dict:
        keep = [field_index[f] for f in candidate]
        rows_subset = neural_rows["rows"][:, keep, :]
        fit = train_and_score(model_name, rows_subset, bins, censor, times,
                              delta, epochs=epochs, seed=seed, device=device)
        if fit["status"] == "ok":
            fit["field_penalized_score"] = (
                SCORE_COEFFICIENT * fit["nll"]
                + PENALTY_PER_FIELD * fit["n_fields"]
            )
            fit["score"] = fit["field_penalized_score"]
        return fit

    outcome = run_stepwise_core(heuristic, evaluate, ci_null=0.5,
                                score_null=score_null)
    outcome["nll_null"] = null["nll"]
    outcome["baseline_hazards"] = [float(h) for h in null["hazards"]]
    outcome["baseline_d"] = null["d"]
    outcome["baseline_n"] = null["n"]
    outcome["score_label"] = "field_penalized_score"
    outcome["field_penalty"] = PENALTY_PER_FIELD
    outcome["score_coefficient"] = SCORE_COEFFICIENT
    outcome["n_warning"] = sum(1 for s in outcome["steps"]
                               if s.get("status") == "ok" and s.get("warning"))
    outcome["model"] = model_name
    return outcome
