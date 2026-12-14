from ast import Lambda
import json
import numpy as np
import os
import pandas as pd
from pathlib import Path
from utils.file_utils import _save_pkl
from custom_optims.radam import RAdam
from models.model_single_clinic import CoxClinic, MLPClinic, SNNClinic
from models.model_SurvPGC_foundation import SurvPGC_F
from models.model_SurvPG_foundation import SurvPG_F
from models.model_SurvGC_foundation import SurvGC_F
from models.model_SurvPC_foundation import SurvPC_F
from models.model_SurvP_foundation import SurvP_F
from models.model_SurvG_foundation import SurvG_F
from sksurv.metrics import concordance_index_censored, concordance_index_ipcw, brier_score
from sksurv.util import Surv
from utils.survival_metrics import (
    AUC_LANDMARK_MONTHS,
    IBS_GRID_MONTHS,
    MIN_EVENTS_FOR_AUC,
    breslow_survival,
    compute_ibs,
    compute_landmark_aucs,
    interpolate_survival,
)

from transformers import (
    get_constant_schedule_with_warmup,
    get_linear_schedule_with_warmup,
    get_cosine_schedule_with_warmup
)

import torch
import torch.optim as optim
try:
    import wandb
except ImportError:  # pragma: no cover
    wandb = None

from utils.general_utils import _get_split_loader, _print_network, _save_splits
from utils.loss_func import NLLSurvLoss, NLLDiffSurvLoss, CoxSurvLoss
from utils.wandb_utils import finish_wandb_run, init_wandb_run


CLINIC_MODALITIES = {
    "mlp_clinic_mean", "mlp_clinic_flatten",
    "snn_clinic_mean", "snn_clinic_flatten",
    "clinic_cox",
}
ANALYZER_MODALITIES = CLINIC_MODALITIES | {"survgc_f", "survpc_f", "survpgc_f", "survpg_f", "survp_f", "survg_f", "hgcn"}


def _wandb_enabled(args):
    return wandb is not None and getattr(args, "wandb_run", None) is not None


def _wandb_log(args, payload, step=None):
    if not _wandb_enabled(args):
        return
    clean_payload = {}
    for key, value in payload.items():
        if isinstance(value, torch.Tensor):
            value = value.detach().cpu().item()
        elif isinstance(value, np.generic):
            value = value.item()
        clean_payload[key] = value
    wandb.log(clean_payload, step=step)


def _optuna_report_and_prune(args, metric, step):
    trial = getattr(args, "optuna_trial", None)
    if trial is None:
        return
    trial.report(float(metric), step=step)
    if trial.should_prune():
        pruned_exception = getattr(args, "optuna_pruned_exception", None)
        if pruned_exception is None:
            raise RuntimeError("Optuna pruning requested but no pruning exception class was provided.")
        raise pruned_exception(f"Pruned at epoch {step} with val_cindex={metric:.4f}")


def _tensor_to_numpy_safe(tensor, dtype=None):
    array = np.asarray(tensor.detach().cpu().tolist(), dtype=dtype)
    return array


def _save_model_checkpoint(model, path, args):
    torch.save(model, path)


def _load_model_checkpoint(model, path, args):
    """Load a checkpoint into the already-constructed model when possible."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        model.load_state_dict(checkpoint["model_state_dict"])
        return model.to(device)
    if isinstance(checkpoint, torch.nn.Module):
        return checkpoint.to(device)
    return checkpoint


def _get_splits(datasets, cur, args):
    r"""
    Summarize the train and val splits and return them individually

    Args:
        - datasets : tuple
        - cur : Int
        - args: argspace.Namespace

    Return:
        - train_split : SurvivalDataset
        - val_split : SurvivalDataset
        - test_split :SurvivalDataset

    """

    print('\nTraining Fold {}!'.format(cur))
    print('\nInit train/val/test splits...', end=' ')
    train_split, val_split, test_split = datasets
    _save_splits(datasets, ['train', 'val', 'test'], os.path.join(args.results_dir, 'splits_{}.csv'.format(cur)))
    print('Done!')
    print("Training on {} samples".format(len(train_split)))
    print("Validating on {} samples".format(len(val_split)))
    print("Testing on {} samples".format(len(test_split)))

    return train_split, val_split, test_split


def _init_loss_function(args):
    r"""
    Init the survival loss function

    Args:
        - args : argspace.Namespace

    Returns:
        - loss_fn : NLLSurvLoss or NLLRankSurvLoss

    """
    print('\nInit loss function...', end=' ')
    if args.bag_loss == 'nll_surv':
        loss_fn = NLLSurvLoss(alpha=args.alpha_surv)
    elif args.bag_loss == 'nll_diff_surv':
        loss_fn = NLLDiffSurvLoss(beta=args.beta_surv)
    elif args.bag_loss == 'cox_surv':
        loss_fn = CoxSurvLoss()
    else:
        raise NotImplementedError
    print('Done!')
    return loss_fn

def _init_optim(args, model):
    r"""
    Init the optimizer

    Args:
        - args : argspace.Namespace
        - model : torch model

    Returns:
        - optimizer : torch optim
    """
    print('\nInit optimizer ...', end=' ')
    trainable_params = filter(lambda p: p.requires_grad, model.parameters())

    if args.opt == "adam":
        optimizer = optim.Adam(trainable_params, lr=args.lr)
    elif args.opt == 'sgd':
        optimizer = optim.SGD(trainable_params, lr=args.lr, momentum=0.9, weight_decay=args.reg)
    elif args.opt == "adamW":
        optimizer = optim.AdamW(trainable_params, lr=args.lr, weight_decay=args.reg)
    elif args.opt == "radam":
        optimizer = RAdam(trainable_params, lr=args.lr, weight_decay=args.reg)
    elif args.opt == "lamb":
        optimizer = Lambda(trainable_params, lr=args.lr, weight_decay=args.reg)
    else:
        raise NotImplementedError

    return optimizer


def _infer_clinic_shape(clinic_dir, check_n=20):
    """Infer clinic token count and feature dim from serialized tensors."""
    import glob

    paths = sorted(glob.glob(os.path.join(clinic_dir, "*.pt")))
    if not paths:
        raise FileNotFoundError(f"No .pt under {clinic_dir}")

    def _shape_of(path):
        tensor = torch.load(path, map_location="cpu")
        if isinstance(tensor, dict):
            if "matrix" in tensor:
                tensor = tensor["matrix"]
            elif "features" in tensor:
                tensor = tensor["features"]
            else:
                tensor = next(iter(tensor.values()))
        tensor = tensor.float()
        if tensor.dim() == 1:
            return 1, int(tensor.shape[0])
        if tensor.dim() == 2:
            return int(tensor.shape[0]), int(tensor.shape[1])
        raise ValueError(f"Unsupported clinic tensor shape {tuple(tensor.shape)} in {path}")

    ref_shape = _shape_of(paths[0])
    for path in paths[1:check_n]:
        cur_shape = _shape_of(path)
        if cur_shape != ref_shape:
            raise ValueError(f"Clinic shape mismatch: {ref_shape} vs {cur_shape} ({path})")
    return ref_shape

def _init_model(args, current_fold=None):
    print('\nInit Model...', end=' ')
    clinic_num_tokens, clinic_feat_dim = _infer_clinic_shape(args.clinic_dir)
    if getattr(args, "field_idx", None):
        # 训练时索引(2026-10-13 拍板):模型 token 数 = 选列数,不是 bank 全字段数。
        # 数据侧 SurvivalDataset 已按 field_idx 选行(x.shape[1] = 选列数),
        # 模型侧推断自 bank 的 clinic_num_tokens 不覆盖会 token mismatch。
        clinic_num_tokens = len([x for x in str(args.field_idx).split(",") if x.strip()])
    if getattr(args, "_onehot_num_tokens", None):
        clinic_num_tokens = int(args._onehot_num_tokens)
    if getattr(args, "_onehot_feat_dim", None):
        clinic_feat_dim = int(args._onehot_feat_dim)
    print(f"[clinic] dir={args.clinic_dir} tokens={clinic_num_tokens} feat_dim={clinic_feat_dim}")

    if args.modality == 'survpgc_f':
        model = SurvPGC_F(
            num_classes=args.n_classes,
            clinic_embedding_dim=clinic_feat_dim,
            clinic_num_tokens=clinic_num_tokens,
            wsi_embedding_dim=args.encoding_dim,
        )
    elif args.modality == 'survpg_f':
        model = SurvPG_F(
            num_classes=args.n_classes,
            wsi_embedding_dim=args.encoding_dim,
        )
    elif args.modality == 'survpc_f':
        model = SurvPC_F(
            num_classes=args.n_classes,
            clinic_embedding_dim=clinic_feat_dim,
            clinic_num_tokens=clinic_num_tokens,
            wsi_embedding_dim=args.encoding_dim,
        )
    elif args.modality == 'survgc_f':
        model = SurvGC_F(
            num_classes=args.n_classes,
            clinic_embedding_dim=clinic_feat_dim,
            clinic_num_tokens=clinic_num_tokens,
        )
    elif args.modality == 'survp_f':
        model = SurvP_F(
            num_classes=args.n_classes,
            wsi_embedding_dim=args.encoding_dim,
        )
    elif args.modality == 'survg_f':
        model = SurvG_F(
            num_classes=args.n_classes,
        )
    elif args.modality == 'mlp_clinic_flatten':
        model = MLPClinic(
            input_dim=clinic_feat_dim,
            n_classes=args.n_classes,
            clinic_num_tokens=clinic_num_tokens,
            dropout=0.1,
            pooling='flatten',
        )
    elif args.modality == 'mlp_clinic_mean':
        model = MLPClinic(
            input_dim=clinic_feat_dim,
            n_classes=args.n_classes,
            clinic_num_tokens=clinic_num_tokens,
            dropout=0.1,
            pooling='mean',
        )
    elif args.modality == 'snn_clinic_mean':
        model = SNNClinic(
            input_dim=clinic_feat_dim,
            n_classes=args.n_classes,
            clinic_num_tokens=clinic_num_tokens,
            model_size_omic=args.single_model_size if args.single_model_size in {"small", "big"} else "small",
            pooling='mean',
        )
    elif args.modality == 'snn_clinic_flatten':
        model = SNNClinic(
            input_dim=clinic_feat_dim,
            n_classes=args.n_classes,
            clinic_num_tokens=clinic_num_tokens,
            model_size_omic=args.single_model_size if args.single_model_size in {"small", "big"} else "small",
            pooling='flatten',
        )
    elif args.modality == 'clinic_cox':
        model = CoxClinic(
            input_dim=clinic_feat_dim,
            clinic_num_tokens=clinic_num_tokens,
        )
    else:
        raise NotImplementedError(f'Unsupported modality: {args.modality}')

    if torch.cuda.is_available():
        model = model.to(torch.device('cuda'))

    print('Done!')
    _print_network(args.results_dir, model)
    return model


def _init_loaders(args, train_split, val_split, test_split):
    r"""
    Init dataloaders for the train and val datasets

    Args:
        - args : argspace.Namespace
        - train_split : SurvivalDataset
        - val_split : SurvivalDataset

    Returns:
        - train_loader : Pytorch Dataloader
        - val_loader : Pytorch Dataloader

    """

    print('\nInit Loaders...', end=' ')
    disable_cox_batch_override = False
    if train_split:
        train_loader = _get_split_loader(
            args,
            train_split,
            training=True,
            testing=False,
            weighted=args.weighted_sample,
            batch_size=args.batch_size,
            disable_cox_batch_override=disable_cox_batch_override,
        )
    else:
        train_loader = None

    if val_split:
        val_loader = _get_split_loader(
            args,
            val_split,
            testing=False,
            batch_size=1,
            disable_cox_batch_override=disable_cox_batch_override,
        )
    else:
        val_loader = None

    if test_split:
        test_loader = _get_split_loader(
            args,
            test_split,
            testing=False,
            batch_size=1,
            disable_cox_batch_override=disable_cox_batch_override,
        )
    else:
        test_loader = None
    print('Done!')

    return train_loader, val_loader, test_loader

def _extract_survival_metadata(train_loader, val_loader, test_loader, include_val_test=True):
    r"""
    Extract censorship and survival times for the survival metric reference.

    New fixed-epoch tasks pass ``include_val_test=False`` so the IPCW censoring
    reference comes from outer-training patients only.  Legacy calls keep the
    historical train+val+test concatenation.
    """
    loaders = [train_loader]
    if include_val_test:
        loaders.extend([val_loader, test_loader])

    all_censorships = np.concatenate(
        [loader.dataset.metadata[loader.dataset.censorship_var].to_numpy()
         for loader in loaders],
        axis=0)
    all_event_times = np.concatenate(
        [loader.dataset.metadata[loader.dataset.label_col].to_numpy()
         for loader in loaders],
        axis=0)

    return Surv.from_arrays(event=(1-all_censorships).astype(bool), time=all_event_times)

def _source_label_arrays(loader):
    """Return source-precision labels in dataset metadata order.

    The tensors passed through the training batch are float32.  NLL scoring
    needs the original float64 label time so a value at the global last edge
    is not rejected because of a float32 rounding artifact.
    """
    metadata = loader.dataset.metadata
    label_col = loader.dataset.label_col
    censorship_var = loader.dataset.censorship_var
    id_column = "case_id" if "case_id" in metadata.columns else "slide_id"
    patient_ids = [str(value) for value in metadata[id_column].tolist()]
    if id_column == "slide_id":
        patient_ids = [value[:12] for value in patient_ids]
    times = np.asarray(metadata[label_col], dtype=np.float64)
    censorships = np.asarray(metadata[censorship_var], dtype=np.float64)
    if not (len(patient_ids) == len(times) == len(censorships)):
        raise ValueError(
            "source label arrays do not align with metadata rows: "
            f"ids={len(patient_ids)} time={len(times)} censor={len(censorships)}"
        )
    return patient_ids, times, censorships


def _build_nll_train_metadata(loader, *, patient_ids=None, risks=None):
    """Build the true training-fold NLL baseline metadata.

    This is deliberately separate from the legacy IPCW/censoring reference
    (train+val+test): NLL baselines must use only the training fold.  Patient
    IDs, source float64 times and events are validated; missing, extra,
    duplicate or non-0/1 rows are hard failures.
    """
    ids, times, censorships = _source_label_arrays(loader)
    if len(set(ids)) != len(ids):
        raise ValueError("source training metadata has duplicate patient IDs")
    if patient_ids is None:
        selected_ids = list(ids)
        selected_times = np.asarray(times, dtype=np.float64)
        selected_censorships = np.asarray(censorships, dtype=np.float64)
        selected_risks = None
    else:
        selected_ids = [str(pid) for pid in patient_ids]
        if len(set(selected_ids)) != len(selected_ids):
            raise ValueError("NLL training patient IDs contain duplicates")
        missing = sorted(set(ids) - set(selected_ids))
        extra = sorted(set(selected_ids) - set(ids))
        if missing or extra:
            raise ValueError(
                "NLL training patient support differs from source labels: "
                f"missing={missing[:10]} extra={extra[:10]}"
            )
        lookup = {pid: index for index, pid in enumerate(ids)}
        indices = [lookup[pid] for pid in selected_ids]
        selected_times = np.asarray(times, dtype=np.float64)[indices]
        selected_censorships = np.asarray(censorships, dtype=np.float64)[indices]
        if risks is None:
            raise ValueError("NLL training risks are required when patient IDs are supplied")
        selected_risks = np.asarray(risks, dtype=np.float64)
        if len(selected_risks) != len(selected_ids):
            raise ValueError(
                f"NLL training risks length {len(selected_risks)} != patients {len(selected_ids)}"
            )
        if not np.all(np.isfinite(selected_risks)):
            raise ValueError("NLL training risks contain non-finite values")
    events = 1.0 - selected_censorships
    if not np.all(np.isfinite(selected_times)) or np.any(selected_times <= 0.0):
        raise ValueError("NLL training source times must be finite and >0")
    if (not np.all(np.isfinite(events))
            or not np.isin(events, (0.0, 1.0)).all()):
        raise ValueError("NLL training source events must be exactly 0/1")
    return {
        "patient_ids": selected_ids,
        "time": selected_times,
        "event": events.astype(bool),
        "risk": selected_risks,
        "source": "train_fold_source_labels",
    }


def _collect_train_survival_risks_with_ids(args, model, train_loader, loss_fn,
                                           strict_metrics=False):
    r"""
    Run the model over the training fold and return (times, events, risks, ids).

    The first three values keep the historical tuple used by legacy survival
    metrics.  ``ids`` is returned separately so NLL scoring can align source
    float64 labels by patient ID without changing the legacy metric path.
    """
    eval_loader = _get_split_loader(
        args,
        train_loader.dataset,
        training=False,
        testing=False,
        batch_size=max(1, int(getattr(args, "batch_size", 1) or 1)),
        disable_cox_batch_override=True,
    )
    train_results, _, _, _, _, _, _, _, _ = _summary(
        args, args.dataset_factory, model, args.modality, eval_loader, loss_fn, None,
        strict_metrics=strict_metrics,
    )
    patient_ids = list(train_results)
    times = np.array([train_results[i]['time'] for i in patient_ids], dtype=np.float64)
    censorships = np.array([train_results[i]['censorship'] for i in patient_ids], dtype=np.float64)
    risks = np.array([train_results[i]['risk'] for i in patient_ids], dtype=np.float64)
    return times, (1.0 - censorships) > 0.5, risks, patient_ids


def _collect_train_survival_risks(args, model, train_loader, loss_fn, strict_metrics=False):
    r"""
    Historical public wrapper: return only (times, events, risks) for the
    legacy Cox Breslow metric baseline.
    """
    times, events, risks, _ = _collect_train_survival_risks_with_ids(
        args, model, train_loader, loss_fn, strict_metrics=strict_metrics
    )
    return times, events, risks

def _unpack_data(modality, device, data):
    clinic_mask = None
    if modality in CLINIC_MODALITIES:
        data_WSI = data[0]
        mask = None
        data_clinic = data[1].to(device)
        data_omics = None
        y_disc, event_time, censor, clinical_data_list = data[2], data[3], data[4], data[5]
        clinic_mask = data[6].to(device) if data[6] is not None else None
    elif modality == "survpgc_f":
        data_WSI = data[0].to(device)
        data_omics = data[1].to(device)
        data_clinic = data[2].to(device)
        if data[7][0, 0] == 1:
            mask = None
        else:
            mask = data[7].to(device)
        y_disc, event_time, censor, clinical_data_list = data[3], data[4], data[5], data[6]
        clinic_mask = data[8].to(device)
    elif modality == "survpg_f":
        data_WSI = data[0].to(device)
        data_clinic = None
        data_omics = data[1].to(device)
        if data[6][0, 0] == 1:
            mask = None
        else:
            mask = data[6].to(device)
        y_disc, event_time, censor, clinical_data_list = data[2], data[3], data[4], data[5]
    elif modality == "survpc_f":
        data_WSI = data[0].to(device)
        data_clinic = data[1].to(device)
        data_omics = None
        if data[6][0, 0] == 1:
            mask = None
        else:
            mask = data[6].to(device)
        y_disc, event_time, censor, clinical_data_list = data[2], data[3], data[4], data[5]
        clinic_mask = data[7].to(device)
    elif modality == "survgc_f":
        data_WSI = data[0].to(device)
        data_clinic = data[1].to(device)
        data_omics = data[2].to(device)
        mask = None
        y_disc, event_time, censor, clinical_data_list = data[3], data[4], data[5], data[6]
        clinic_mask = data[7].to(device)
    elif modality == "survp_f":
        data_WSI = data[0].to(device)
        data_clinic = None
        data_omics = None
        if data[1][0, 0] == 1:
            mask = None
        else:
            mask = data[1].to(device)
        y_disc, event_time, censor, clinical_data_list = data[2], data[3], data[4], data[5]
    elif modality == "survg_f":
        data_WSI = None
        data_clinic = None
        data_omics = data[0].to(device)
        mask = None
        y_disc, event_time, censor, clinical_data_list = data[1], data[2], data[3], data[4]
    else:
        raise ValueError('Unsupported modality:', modality)

    y_disc, event_time, censor = y_disc.to(device), event_time.to(device), censor.to(device)
    return data_WSI, mask, y_disc, event_time, censor, data_omics, clinical_data_list, data_clinic, clinic_mask


def _process_data_and_forward(args, model, modality, device, data):
    data_WSI, mask, y_disc, event_time, censor, data_omics, clinical_data_list, data_clinic, clinic_mask = _unpack_data(modality, device, data)

    if modality == 'survpgc_f' and args.bag_loss == 'nll_surv':
        out = model(
            x_path=data_WSI.to(device),
            x_omic=data_omics.to(device),
            x_clinic=data_clinic.to(device),
            clinic_mask=clinic_mask,
            return_attn=False,
            bag_loss=args.bag_loss,
        )
    elif modality == 'survpgc_f' and args.bag_loss == 'nll_diff_surv':
        tensor1, tensor2, out = model(
            x_path=data_WSI.to(device),
            x_omic=data_omics.to(device),
            x_clinic=data_clinic.to(device),
            clinic_mask=clinic_mask,
            return_attn=False,
            bag_loss=args.bag_loss,
        )
    elif modality == "survpc_f":
        out = model(
            x_path=data_WSI.to(device),
            x_clinic=data_clinic.to(device),
            clinic_mask=clinic_mask,
            return_attn=False,
        )
    elif modality == "survpg_f":
        out = model(
            x_path=data_WSI.to(device),
            x_omic=data_omics.to(device),
            return_attn=False,
        )
    elif modality == "survgc_f":
        out = model(
            x_path=data_WSI.to(device),
            x_clinic=data_clinic.to(device),
            clinic_mask=clinic_mask,
            x_omic=data_omics.to(device),
            return_attn=False,
        )
    elif modality == "survp_f":
        out = model(
            x_path=data_WSI.to(device),
            return_attn=False,
        )
    elif modality == "survg_f":
        out = model(
            x_omic=data_omics.to(device),
            return_attn=False,
        )
    elif modality in CLINIC_MODALITIES:
        out = model(
            x_path=data_WSI.to(device),
            x_clinic=data_clinic.to(device),
            clinic_mask=clinic_mask,
            return_attn=False,
        )
    else:
        raise ValueError('Unsupported modality:', modality)

    if len(out.shape) == 1:
        out = out.unsqueeze(0)

    if modality == 'survpgc_f' and args.bag_loss == 'nll_diff_surv':
        return tensor1, tensor2, out, y_disc, event_time, censor, clinical_data_list
    return out, y_disc, event_time, censor, clinical_data_list


def _calculate_risk(h, bag_loss='nll_surv'):
    r"""
    Take the logits of the model and calculate the risk for the patient

    Args:
        - h : torch.Tensor

    Returns:
        - risk : torch.Tensor

    """
    if bag_loss == 'cox_surv':
        risk = _tensor_to_numpy_safe(h.reshape(-1), dtype=np.float64)
        return risk, None

    hazards = torch.sigmoid(h)
    survival = torch.cumprod(1 - hazards, dim=1)
    risk = _tensor_to_numpy_safe(-torch.sum(survival, dim=1), dtype=np.float64)
    return risk, _tensor_to_numpy_safe(survival, dtype=np.float64)

def _update_arrays(all_risk_scores, all_censorships, all_event_times, all_clinical_data, event_time, censor, risk, clinical_data_list):
    r"""
    Update the arrays with new values

    Args:
        - all_risk_scores : List
        - all_censorships : List
        - all_event_times : List
        - all_clinical_data : List
        - event_time : torch.Tensor
        - censor : torch.Tensor
        - risk : torch.Tensor
        - clinical_data_list : List

    Returns:
        - all_risk_scores : List
        - all_censorships : List
        - all_event_times : List
        - all_clinical_data : List

    """
    all_risk_scores.append(risk)
    all_censorships.append(_tensor_to_numpy_safe(censor, dtype=np.float64))
    all_event_times.append(_tensor_to_numpy_safe(event_time, dtype=np.float64))
    if clinical_data_list is not None:
        all_clinical_data.extend(list(clinical_data_list))
    return all_risk_scores, all_censorships, all_event_times, all_clinical_data


def _train_loop_survival(args, epoch, model, modality, loader, optimizer, scheduler, loss_fn):
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.train()

    total_loss = 0.
    all_risk_scores = []
    all_censorships = []
    all_event_times = []
    all_clinical_data = []

    for batch_idx, data in enumerate(loader):
        optimizer.zero_grad()

        if args.bag_loss == 'nll_surv':
            h, y_disc, event_time, censor, clinical_data_list = _process_data_and_forward(args, model, modality, device, data)
            loss = loss_fn(h=h, y=y_disc, t=event_time, c=censor)
            loss_value = loss.item()
            loss = loss / y_disc.shape[0]
        elif args.bag_loss == 'nll_diff_surv':
            tensor1, tensor2, h, y_disc, event_time, censor, clinical_data_list = _process_data_and_forward(args, model, modality, device, data)
            loss = loss_fn(tensor1, tensor2, h=h, y=y_disc, t=event_time, c=censor)
            loss_value = loss.item()
            loss = loss / y_disc.shape[0]
        elif args.bag_loss == 'cox_surv':
            h, y_disc, event_time, censor, clinical_data_list = _process_data_and_forward(args, model, modality, device, data)
            loss = loss_fn(h=h, t=event_time, c=censor)
            loss_value = loss.item()
        else:
            raise ValueError('Unsupported loss function:', args.bag_loss)

        risk, _ = _calculate_risk(h, args.bag_loss)
        all_risk_scores, all_censorships, all_event_times, all_clinical_data = _update_arrays(
            all_risk_scores, all_censorships, all_event_times, all_clinical_data, event_time, censor, risk, clinical_data_list
        )

        if args.bag_loss == 'cox_surv':
            total_loss += loss_value * event_time.shape[0]
        else:
            total_loss += loss_value

        loss.backward()
        optimizer.step()
        scheduler.step()

        if (batch_idx % 20) == 0:
            print("batch: {}, loss: {:.3f}".format(batch_idx, loss.item()))

    total_loss /= len(loader.dataset)
    all_risk_scores = np.concatenate(all_risk_scores, axis=0)
    all_censorships = np.concatenate(all_censorships, axis=0)
    all_event_times = np.concatenate(all_event_times, axis=0)
    try:
        c_index = concordance_index_censored((1-all_censorships).astype(bool), all_event_times, all_risk_scores, tied_tol=1e-08)[0]
    except ValueError as exc:
        print(f"Warning: train c-index unavailable ({exc}); set to 0.")
        c_index = 0.

    print('Epoch: {}, train_loss: {:.4f}, train_c_index: {:.4f}'.format(epoch, total_loss, c_index))
    return c_index, total_loss


def _calculate_metrics(args, loader, dataset_factory, survival_train, all_risk_scores, all_censorships, all_event_times, all_risk_by_bin_scores, train_survival_risks=None, metrics_status_path=None, strict_metrics=False, patient_ids=None):
    r"""
    Calculate various survival metrics

    Metrics follow the shared conventions in utils/survival_metrics.py:
      - IBS integrated over the monthly grid [1..60], only for folds whose
        test follow-up covers the grid (otherwise NaN)
      - time-dependent (cumulative/dynamic) AUC at the landmarks 24 / 60
        months, only for folds whose test follow-up covers the landmark and
        with at least MIN_EVENTS_FOR_AUC events by the landmark (otherwise NaN)
      - discrete models use their survival columns interpolated between bin
        edges; cox models use the Breslow baseline hazard estimated on the
        training fold (train_survival_risks)

    Args:
        - args : argspace.Namespace (kept for signature compatibility, unused)
        - loader : Pytorch dataloader (kept for signature compatibility, unused)
        - dataset_factory : SurvivalDatasetFactory
        - survival_train : np.array (censoring cohort, see _extract_survival_metadata)
        - all_risk_scores : np.array
        - all_censorships : np.array
        - all_event_times : np.array
        - all_risk_by_bin_scores : np.array
        - train_survival_risks : (times, events, risks) tuple of the training
          fold, required for cox_surv models; None leaves those metrics as 0.

    Returns:
        - c_index : Float
        - c_index_ipcw : Float
        - BS : np.array
        - IBS : Float (nan if the fold cannot support the grid)
        - iauc : Float (mean over the available landmark AUCs, nan if none)
        - iauc_list : List (per-landmark AUCs, [auc24, auc60], nan if unavailable)

    """

    status = {}

    def note_metric(name, state, reason="", value=None):
        entry = {"status": state}
        if reason:
            entry["reason"] = str(reason)
        if value is not None:
            entry["value"] = value
        status[name] = entry

    edges = np.asarray(dataset_factory.bins[1:], dtype=np.float64)  # [q1, q2, q3, tmax+eps]

    all_risk_scores = np.asarray(all_risk_scores, dtype=np.float64)
    all_censorships = np.asarray(all_censorships, dtype=np.float64)
    all_event_times = np.asarray(all_event_times, dtype=np.float64)
    if all_risk_by_bin_scores is not None:
        all_risk_by_bin_scores = np.asarray(all_risk_by_bin_scores, dtype=np.float64)

    if strict_metrics:
        # New protocol: invalid arrays are a data/protocol failure, never a
        # silent row drop.  Harrell C and every downstream metric share the
        # same complete patient set.
        if not (len(all_risk_scores) == len(all_censorships) == len(all_event_times)):
            raise ValueError(
                "metric arrays have different lengths: "
                f"risk={len(all_risk_scores)} censor={len(all_censorships)} "
                f"time={len(all_event_times)}"
            )
        if all_risk_by_bin_scores is not None and len(all_risk_by_bin_scores) != len(all_risk_scores):
            raise ValueError(
                "all_risk_by_bin_scores length "
                f"{len(all_risk_by_bin_scores)} != risk length {len(all_risk_scores)}"
            )
        if patient_ids is not None:
            ids = [str(pid) for pid in patient_ids]
            if len(ids) != len(all_risk_scores):
                raise ValueError(
                    f"patient_ids length {len(ids)} != risk length {len(all_risk_scores)}"
                )
            if any(not pid for pid in ids):
                raise ValueError("patient_ids contains an empty ID")
            if len(set(ids)) != len(ids):
                raise ValueError("patient_ids contains duplicate IDs")
        if not np.isfinite(all_risk_scores).all():
            bad = int((~np.isfinite(all_risk_scores)).sum())
            raise ValueError(f"non-finite risk scores: {bad} row(s)")
        if not np.isfinite(all_event_times).all():
            bad = int((~np.isfinite(all_event_times)).sum())
            raise ValueError(f"non-finite event times: {bad} row(s)")
        if (all_event_times < 0).any():
            bad = int((all_event_times < 0).sum())
            raise ValueError(f"negative event times: {bad} row(s)")
        if not np.isfinite(all_censorships).all() or not np.isin(all_censorships, (0.0, 1.0)).all():
            raise ValueError("censorship must be finite 0/1 values")
    else:
        #---> legacy: delete NaN risks and corresponding elements
        original_risk_scores = all_risk_scores
        nan_mask = np.argwhere(np.isnan(original_risk_scores))
        all_risk_scores = np.delete(all_risk_scores, nan_mask)
        all_censorships = np.delete(all_censorships, nan_mask)
        all_event_times = np.delete(all_event_times, nan_mask)
        if all_risk_by_bin_scores is not None:
            all_risk_by_bin_scores = np.delete(all_risk_by_bin_scores, nan_mask, axis=0)
    #<---

    try:
        c_index = concordance_index_censored((1-all_censorships).astype(bool), all_event_times, all_risk_scores, tied_tol=1e-08)[0]
        note_metric("cindex", "ok", value=float(c_index))
    except ValueError as exc:
        if strict_metrics:
            print(f'Warning: c-index unavailable ({exc}); set to NaN.')
            c_index = float('nan')
            note_metric("cindex", "not_estimable", reason=exc)
        else:
            print(f'Warning: c-index unavailable ({exc}); set to 0.')
            c_index = 0.
            note_metric("cindex", "not_estimable_legacy_zero", reason=exc)
    c_index_ipcw, BS, IBS, iauc, iauc_list = 0., 0., 0., 0., 0.

    #---> drop negative observed times (data quirk, a few BRCA rows) from the
    # IPCW-weighted metric path. 注意（S10a 控制流门槛）: c-index 刻意保持在 drop
    # 之前计算——val c-index 参与最优 epoch / optuna 决策，必须与旧版逐位一致；
    # 负时间样本均为"删失 + 全局最小时间"的行，不构成任何可比对，故 c-index 数值不变。
    keep = all_event_times >= 0.0
    if not keep.all():
        all_risk_scores = all_risk_scores[keep]
        all_censorships = all_censorships[keep]
        all_event_times = all_event_times[keep]
        if all_risk_by_bin_scores is not None:
            all_risk_by_bin_scores = all_risk_by_bin_scores[keep]
        if survival_train is not None:
            cohort_keep = survival_train["time"] >= 0.0
            survival_train = Surv.from_arrays(
                event=survival_train["event"][cohort_keep],
                time=survival_train["time"][cohort_keep],
            )
    #<---

    # change the datatype of survival test to calculate metrics
    try:
        survival_test = Surv.from_arrays(event=(1-all_censorships).astype(bool), time=all_event_times)
    except Exception as exc:
        if strict_metrics:
            print(f"Problem converting survival test datatype; non-cindex metrics not estimable. ({exc})")
            c_index_ipcw = float('nan')
            BS = np.full(len(IBS_GRID_MONTHS), np.nan)
            IBS = float('nan')
            iauc = float('nan')
            iauc_list = [float('nan')] * len(AUC_LANDMARK_MONTHS)
            for name in ("cindex_ipcw", "bs", "ibs", "iauc"):
                note_metric(name, "not_estimable", reason=f"survival_test conversion failed: {exc}")
            _write_metrics_status(metrics_status_path, status)
        else:
            print(f"Problem converting survival test datatype, so all metrics 0. ({exc})")
        return c_index, c_index_ipcw, BS, IBS, iauc, iauc_list

    if survival_train is None and strict_metrics:
        c_index_ipcw = float('nan')
        BS = np.full(len(IBS_GRID_MONTHS), np.nan)
        IBS = float('nan')
        iauc = float('nan')
        iauc_list = [float('nan')] * len(AUC_LANDMARK_MONTHS)
        for name in ("cindex_ipcw", "bs", "ibs", "iauc"):
            note_metric(name, "not_applicable",
                        reason="survival_train is None (train-risk collection only)")
        _write_metrics_status(metrics_status_path, status)
        return c_index, c_index_ipcw, BS, IBS, iauc, iauc_list

    # cindex2 (cindex_ipcw)
    try:
        c_index_ipcw = concordance_index_ipcw(survival_train, survival_test, estimate=all_risk_scores)[0]
        note_metric("cindex_ipcw", "ok", value=float(c_index_ipcw))
    except Exception as exc:
        print(f'An error occured while computing c-index ipcw: {exc}')
        if strict_metrics:
            c_index_ipcw = float('nan')
            note_metric("cindex_ipcw", "not_estimable", reason=exc)
        else:
            c_index_ipcw = 0.
            note_metric("cindex_ipcw", "not_estimable_legacy_zero", reason=exc)

    if survival_train is None:
        return c_index, c_index_ipcw, BS, IBS, iauc, iauc_list

    # survival estimates at the shared grid / landmarks
    estimate_grid = None
    if all_risk_by_bin_scores is not None:
        # discrete models: risk_by_bin columns are S(t) at the bin edges
        estimate_grid = interpolate_survival(all_risk_by_bin_scores, edges, IBS_GRID_MONTHS)
        estimate_landmarks = 1.0 - interpolate_survival(all_risk_by_bin_scores, edges, np.asarray(AUC_LANDMARK_MONTHS, dtype=np.float64))
    elif train_survival_risks is not None:
        # cox models: S(t|x) from the Breslow baseline hazard of the training fold
        train_times, train_events, train_risks = train_survival_risks
        estimate_grid = breslow_survival(train_times, train_events, train_risks, all_risk_scores, IBS_GRID_MONTHS)
        estimate_landmarks = 1.0 - breslow_survival(train_times, train_events, train_risks, all_risk_scores, np.asarray(AUC_LANDMARK_MONTHS, dtype=np.float64))

    if estimate_grid is None:
        if strict_metrics:
            BS = np.full(len(IBS_GRID_MONTHS), np.nan)
            IBS = float('nan')
            iauc = float('nan')
            iauc_list = [float('nan')] * len(AUC_LANDMARK_MONTHS)
            for name in ("bs", "ibs", "iauc"):
                note_metric(name, "not_estimable",
                            reason="no survival estimate grid (model output does not support IBS/AUC)")
            _write_metrics_status(metrics_status_path, status)
        return c_index, c_index_ipcw, BS, IBS, iauc, iauc_list

    test_min = float(all_event_times.min())
    test_max = float(all_event_times.max())

    # brier score / IBS over the monthly grid (only when the fold supports it)
    if test_min <= 1.0 and test_max >= 60.0:
        try:
            _, BS = brier_score(survival_train, survival_test, estimate=estimate_grid, times=IBS_GRID_MONTHS)
            IBS = compute_ibs(survival_train, survival_test, estimate_grid, IBS_GRID_MONTHS)
            if not np.isfinite(IBS):
                note_metric("ibs", "not_estimable", reason="compute_ibs returned non-finite")
            else:
                note_metric("ibs", "ok", value=float(IBS))
            note_metric("bs", "ok")
        except Exception as exc:
            print(f'An error occured while computing BS/IBS: {exc}')
            if strict_metrics:
                BS = np.full(len(IBS_GRID_MONTHS), np.nan)
                IBS = float('nan')
                note_metric("bs", "not_estimable", reason=exc)
                note_metric("ibs", "not_estimable", reason=exc)
            else:
                BS = 0.
                IBS = float('nan')
                note_metric("bs", "not_estimable_legacy_zero", reason=exc)
                note_metric("ibs", "not_estimable_legacy_zero", reason=exc)
    else:
        if strict_metrics:
            BS = np.full(len(IBS_GRID_MONTHS), np.nan)
            IBS = float('nan')
            note_metric("bs", "not_estimable",
                        reason="test follow-up does not cover the IBS grid [1..60]")
            note_metric("ibs", "not_estimable",
                        reason="test follow-up does not cover the IBS grid [1..60]")
        else:
            BS, IBS = 0., float('nan')

    # landmark AUCs (risk direction: 1 - S)
    available_landmarks = []
    for landmark in AUC_LANDMARK_MONTHS:
        n_events = int(
            (((1.0 - all_censorships) > 0.5) & (all_event_times <= landmark)).sum()
        )
        if (
            test_min <= landmark <= test_max
            and n_events >= MIN_EVENTS_FOR_AUC.get(landmark, 5)
        ):
            available_landmarks.append(landmark)

    iauc_list = [float('nan')] * len(AUC_LANDMARK_MONTHS)
    iauc = float('nan')
    if available_landmarks:
        try:
            estimate = estimate_landmarks[:, [AUC_LANDMARK_MONTHS.index(lm) for lm in available_landmarks]]
            aucs = compute_landmark_aucs(survival_train, survival_test, estimate, available_landmarks)
            for landmark, value in zip(available_landmarks, aucs):
                iauc_list[AUC_LANDMARK_MONTHS.index(landmark)] = value
            finite = [value for value in iauc_list if np.isfinite(value)]
            iauc = float(np.mean(finite)) if finite else float('nan')
            if np.isfinite(iauc):
                note_metric("iauc", "ok", value=float(iauc))
            else:
                note_metric("iauc", "not_estimable", reason="no finite landmark AUC")
        except Exception as exc:
            print(f'An error occured while computing iauc: {exc}')
            iauc = float('nan')
            iauc_list = [float('nan')] * len(AUC_LANDMARK_MONTHS)
            note_metric("iauc", "not_estimable", reason=exc)
    else:
        note_metric("iauc", "not_estimable",
                    reason="no landmark covered or insufficient events")

    _write_metrics_status(metrics_status_path, status)
    return c_index, c_index_ipcw, BS, IBS, iauc, iauc_list

def _dump_metrics_input(path, payload):
    r"""
    Best-effort per-fold dump of the raw metric inputs (offline recompute hook).

    Side-effect free with respect to the training run: any failure only prints a
    warning.  The payload must contain everything
    results_display/scripts/Test_5_q_recompute.py needs to reproduce
    _calculate_metrics bit-for-bit offline (source=metrics_input_dump).
    """
    try:
        _save_pkl(path, payload)
    except Exception as exc:
        print(f"Warning: could not save metric-input dump {path}: {exc}")


def _write_metrics_status(path, status):
    if not path:
        return
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(status, ensure_ascii=False, indent=2,
                                  allow_nan=True, default=float) + "\n",
                      encoding="utf-8")


def _summary(args, dataset_factory, model, modality, loader, loss_fn, survival_train=None, train_survival_risks=None, metrics_input_path=None, metrics_status_path=None, strict_metrics=False, nll_train=None):
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.eval()

    total_loss = 0.
    loss_not_estimable = False
    loss_reason = ""
    all_risk_scores = []
    all_risk_by_bin_scores = []
    all_censorships = []
    all_event_times = []
    all_clinical_data = []
    all_logits = []
    all_patient_ids = []

    metadata = loader.dataset.metadata
    id_column = "case_id" if "case_id" in metadata.columns else "slide_id"
    slide_ids = metadata[id_column]
    sampler = getattr(loader, "sampler", None)
    if sampler is not None and "Sequential" not in type(sampler).__name__:
        raise ValueError(
            "_summary requires a sequential evaluation loader for patient-id alignment; "
            f"got {type(sampler).__name__}"
        )
    patient_offset = 0
    with torch.no_grad():
        for data in loader:
            data_WSI, mask, y_disc, event_time, censor, data_omics, clinical_data_list, data_clinic, clinic_mask = _unpack_data(modality, device, data)

            if modality == "survpgc_f" and args.bag_loss == 'nll_surv':
                h = model(
                    x_path=data_WSI.to(device),
                    x_omic=data_omics.to(device),
                    x_clinic=data_clinic.to(device),
                    clinic_mask=clinic_mask,
                    return_attn=args.return_attn,
                    bag_loss=args.bag_loss,
                )
            elif modality == "survpgc_f" and args.bag_loss == 'nll_diff_surv':
                tensor1, tensor2, h = model(
                    x_path=data_WSI.to(device),
                    x_omic=data_omics.to(device),
                    x_clinic=data_clinic.to(device),
                    clinic_mask=clinic_mask,
                    return_attn=args.return_attn,
                    bag_loss=args.bag_loss,
                )
            elif modality == "survpc_f":
                h = model(
                    x_path=data_WSI.to(device),
                    x_clinic=data_clinic.to(device),
                    clinic_mask=clinic_mask,
                    return_attn=args.return_attn,
                )
            elif modality == "survpg_f":
                h = model(
                    x_path=data_WSI.to(device),
                    x_omic=data_omics.to(device),
                    return_attn=args.return_attn,
                )
            elif modality == "survgc_f":
                h = model(
                    x_path=data_WSI.to(device),
                    x_clinic=data_clinic.to(device),
                    clinic_mask=clinic_mask,
                    x_omic=data_omics.to(device),
                    return_attn=args.return_attn,
                )
            elif modality == "survp_f":
                h = model(
                    x_path=data_WSI.to(device),
                    return_attn=args.return_attn,
                )
            elif modality == "survg_f":
                h = model(
                    x_omic=data_omics.to(device),
                    return_attn=args.return_attn,
                )
            elif modality in CLINIC_MODALITIES:
                clinic_kwargs = {"clinic_mask": clinic_mask} if clinic_mask is not None else {}
                h = model(
                    x_path=data_WSI.to(device),
                    x_clinic=data_clinic.to(device),
                    return_attn=args.return_attn,
                    **clinic_kwargs,
                )
            else:
                raise ValueError('Unsupported modality:', modality)

            if len(h.shape) == 1:
                h = h.unsqueeze(0)

            if args.bag_loss in ('nll_surv', 'nll_diff_surv'):
                y_tensor = torch.as_tensor(y_disc)
                y_float = y_tensor.float()
                # pandas may encode a missing discrete label as the int64
                # sentinel; a negative label is never a valid bin.
                if not torch.isfinite(y_float).all() or bool((y_float < 0).any()):
                    # Out-of-support evaluation patients keep their time/event/risk
                    # and enter C/IPCW; the discrete NLL is undefined for the full
                    # evaluated cohort, so report it missing rather than averaging
                    # a subset.
                    loss_not_estimable = True
                    loss_reason = (
                        "discrete label is undefined for at least one evaluation "
                        "patient (test time outside the fold's training bins); "
                        "NLL/loss is not estimable on the full evaluated cohort"
                    )
                    loss_value = float('nan')
                elif loss_not_estimable:
                    loss_value = float('nan')
                else:
                    if args.bag_loss == 'nll_surv':
                        loss = loss_fn(h=h, y=y_disc, t=event_time, c=censor)
                    else:
                        loss = loss_fn(input1=tensor1, input2=tensor2, h=h,
                                       y=y_disc, t=event_time, c=censor)
                    loss_value = loss.item()
            elif args.bag_loss == 'cox_surv':
                loss = loss_fn(h=h, t=event_time, c=censor)
                loss_value = loss.item()
            else:
                raise ValueError('Unsupported loss function:', args.bag_loss)
            risk, risk_by_bin = _calculate_risk(h, args.bag_loss)
            if risk_by_bin is not None:
                all_risk_by_bin_scores.append(risk_by_bin)
            all_risk_scores, all_censorships, all_event_times, clinical_data_list = _update_arrays(
                all_risk_scores, all_censorships, all_event_times, all_clinical_data, event_time, censor, risk, clinical_data_list
            )
            all_logits.append(_tensor_to_numpy_safe(h, dtype=np.float64))
            if args.bag_loss == 'cox_surv':
                total_loss += loss_value * event_time.shape[0]
            else:
                total_loss += loss_value
            batch_n = int(event_time.reshape(-1).shape[0])
            batch_ids = [str(value) for value in slide_ids.values[patient_offset:patient_offset + batch_n]]
            if len(batch_ids) != batch_n:
                raise ValueError(
                    "_summary evaluated more patients than the sequential metadata supports: "
                    f"offset={patient_offset}, batch={batch_n}, metadata={len(slide_ids)}"
                )
            all_patient_ids.extend(batch_ids)
            patient_offset += batch_n

    if patient_offset != len(slide_ids):
        raise ValueError(
            "_summary requires each dataset patient exactly once in metadata order: "
            f"evaluated={patient_offset}, metadata={len(slide_ids)}"
        )
    if len(set(all_patient_ids)) != len(all_patient_ids):
        raise ValueError("_summary produced duplicate patient IDs; refusing to overwrite patients")
    total_loss = float('nan') if loss_not_estimable else total_loss / len(loader.dataset)
    all_risk_scores = np.concatenate(all_risk_scores, axis=0)
    all_risk_by_bin_scores = np.concatenate(all_risk_by_bin_scores, axis=0) if len(all_risk_by_bin_scores) > 0 else None
    all_censorships = np.concatenate(all_censorships, axis=0)
    all_event_times = np.concatenate(all_event_times, axis=0)
    all_logits = np.concatenate(all_logits, axis=0)

    patient_results = {}
    for i, patient_id in enumerate(all_patient_ids):
        case_id = str(patient_id)
        if id_column == "slide_id":
            case_id = case_id[:12]
        patient_results[case_id] = {}
        patient_results[case_id]["time"] = all_event_times[i]
        patient_results[case_id]["risk"] = all_risk_scores[i]
        patient_results[case_id]["censorship"] = all_censorships[i]
        patient_results[case_id]["clinical"] = all_clinical_data[i]
        patient_results[case_id]["logits"] = all_logits[i]

    metric_kwargs = {}
    if metrics_status_path is not None:
        metric_kwargs["metrics_status_path"] = metrics_status_path
    if strict_metrics:
        metric_kwargs["strict_metrics"] = True
        metric_kwargs["patient_ids"] = list(all_patient_ids)
    c_index, c_index2, BS, IBS, iauc, iauc_list = _calculate_metrics(
        args, loader, dataset_factory, survival_train, all_risk_scores, all_censorships,
        all_event_times, all_risk_by_bin_scores, train_survival_risks,
        **metric_kwargs,
    )
    if loss_not_estimable and metrics_status_path is not None:
        status_path = Path(metrics_status_path)
        try:
            metric_status = json.loads(status_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            metric_status = {}
        metric_status["loss"] = {"status": "not_estimable", "reason": loss_reason}
        status_path.write_text(
            json.dumps(metric_status, ensure_ascii=False, indent=2, allow_nan=True) + "\n",
            encoding="utf-8",
        )
    source_patient_ids = None
    source_event_times = None
    source_censorships = None
    if metrics_input_path is not None:
        # Source labels are kept beside the batch tensors: the batch time is
        # float32, while NLL scoring must use the original float64 value.
        source_patient_ids, source_event_times, source_censorships = _source_label_arrays(loader)
        evaluated_ids = [str(pid) for pid in all_patient_ids]
        if id_column == "slide_id":
            evaluated_ids = [pid[:12] for pid in evaluated_ids]
        if source_patient_ids != evaluated_ids:
            raise ValueError(
                "source label patient IDs do not align with evaluated patient IDs"
            )
    if metrics_input_path is not None:
        # raw (row-level, pre-filter) inputs of _calculate_metrics + the exact
        # metrics it returned; the offline script re-applies the same filters.
        _dump_metrics_input(
            metrics_input_path,
            {
                "modality": modality,
                "bag_loss": args.bag_loss,
                "split_key": getattr(loader.dataset, "split_key", None),
                "metric_protocol": "strict_v1" if strict_metrics else "legacy_v0",
                "strict_metrics": bool(strict_metrics),
                "loss_status": "not_estimable" if loss_not_estimable else "ok",
                "loss_reason": loss_reason,
                "loss_value": float(total_loss),
                "censoring_reference_scope": ("train_only" if strict_metrics
                                              else "legacy_train_val_test"),
                "censoring_reference_n": (None if survival_train is None
                                          else int(len(survival_train["time"]))),
                "metrics_status_path": None if metrics_status_path is None else str(metrics_status_path),
                "patient_ids": (
                    list(all_patient_ids)
                    if len(all_patient_ids) == len(all_risk_scores) else None
                ),
                "patient_ids_available": int(len(all_patient_ids) == len(all_risk_scores)),
                "edges": np.asarray(dataset_factory.bins[1:], dtype=np.float64),
                "all_risk_scores": all_risk_scores,
                "all_censorships": all_censorships,
                "all_event_times": all_event_times,
                "all_risk_by_bin_scores": all_risk_by_bin_scores,
                "train_survival_risks": None if train_survival_risks is None else tuple(
                    np.asarray(part) for part in train_survival_risks
                ),
                "survival_train_time": None if survival_train is None else np.asarray(survival_train["time"], dtype=np.float64),
                "survival_train_event": None if survival_train is None else np.asarray(survival_train["event"], dtype=bool),
                "source_patient_ids": None if source_patient_ids is None else list(source_patient_ids),
                "source_event_times": None if source_event_times is None else np.asarray(source_event_times, dtype=np.float64),
                "source_censorships": None if source_censorships is None else np.asarray(source_censorships, dtype=np.float64),
                "nll_train_patient_ids": None if nll_train is None else list(nll_train["patient_ids"]),
                "nll_train_time": None if nll_train is None else np.asarray(nll_train["time"], dtype=np.float64),
                "nll_train_event": None if nll_train is None else np.asarray(nll_train["event"], dtype=bool),
                "nll_train_risk": None if nll_train is None or nll_train.get("risk") is None else np.asarray(nll_train["risk"], dtype=np.float64),
                "nll_train_source": None if nll_train is None else nll_train.get("source"),
                "slide_ids": list(all_patient_ids),
                "metrics": {
                    "cindex": float(c_index),
                    "cindex_ipcw": float(c_index2),
                    "bs": BS,
                    "ibs": IBS,
                    "iauc": iauc,
                    "iauc_list": list(iauc_list),
                },
            },
        )
    return patient_results, c_index, c_index2, BS, IBS, iauc, iauc_list, total_loss, []


def _cox_fit_converged(grad_max, grad_tol, loss_initial, loss_final, finite_parameters):
    """Convergence boundary for the clinic Cox L-BFGS fit.

    A zero-iteration fit is valid when the initial (already stationary) point
    meets the unchanged gradient tolerance and the loss and parameters are
    finite.  A high gradient, non-finite loss/gradient, or non-finite
    parameters is not converged.
    """
    return bool(
        np.isfinite(grad_max) and grad_max <= grad_tol
        and np.isfinite(loss_initial) and np.isfinite(loss_final)
        and finite_parameters
    )


def _fit_clinic_cox_converged(args, model, train_loader, loss_fn, fold):
    """Fit the linear clinic Cox risk head to its training objective.

    MLP/SNN keep the epoch protocol.  The clinic Cox branch has a convex
    Breslow partial-likelihood objective, so a deterministic L-BFGS fit is
    used instead of twelve RAdam updates.  The checkpoint and downstream
    prediction path remain the ordinary torch module path.
    """
    dataset = train_loader.dataset
    if len(dataset) == 0:
        raise ValueError("clinic Cox training dataset is empty")
    original_device = next(model.parameters()).device
    device = torch.device("cpu")
    eval_loader = _get_split_loader(
        args, dataset, training=False, testing=False,
        batch_size=max(1, len(dataset)), disable_cox_batch_override=True,
    )
    batch = next(iter(eval_loader))
    data_WSI, mask, y_disc, event_time, censor, data_omics, clinical_data_list, data_clinic, clinic_mask = \
        _unpack_data(args.modality, device, batch)
    x_clinic = data_clinic.to(device=device, dtype=torch.float64)
    if clinic_mask is not None:
        clinic_mask = clinic_mask.to(device=device).bool()
    times = event_time.to(device=device, dtype=torch.float64).reshape(-1)
    censors = censor.to(device=device, dtype=torch.float64).reshape(-1)
    if len(times) != len(dataset) or times.numel() == 0:
        raise ValueError(
            f"clinic Cox fit received {times.numel()} patients for dataset size {len(dataset)}"
        )
    n_events = int((censors == 0).sum().item())
    if n_events == 0:
        raise ValueError("clinic Cox fit has no training events")

    # Deterministic zero initialization and float64 optimization.
    for parameter in model.parameters():
        parameter.data.zero_()
    model = model.to(device=device).double()

    raw_max_iter = getattr(args, "cox_max_iter", 1000)
    if isinstance(raw_max_iter, bool) or not isinstance(raw_max_iter, (int, np.integer)):
        raise ValueError("cox_max_iter must be a positive integer")
    max_iter = int(raw_max_iter)
    if max_iter <= 0:
        raise ValueError("cox_max_iter must be a positive integer")
    l2 = float(getattr(args, "reg", 0.001) or 0.0)
    grad_tol = float(getattr(args, "cox_grad_tol", 1e-6))
    loss_tol = float(getattr(args, "cox_loss_tol", 1e-9))
    if not np.isfinite(l2) or l2 < 0:
        raise ValueError("clinic Cox lambda must be finite and non-negative")
    if not np.isfinite(grad_tol) or grad_tol <= 0:
        raise ValueError("clinic Cox gradient tolerance must be finite and positive")
    if not np.isfinite(loss_tol) or loss_tol <= 0:
        raise ValueError("clinic Cox objective-change tolerance must be finite and positive")

    def closure():
        model.zero_grad(set_to_none=True)
        h = model(x_clinic=x_clinic, clinic_mask=clinic_mask).reshape(-1)
        data_loss = loss_fn(h=h, t=times, c=censors)
        penalty = 0.5 * l2 * sum(parameter.pow(2).sum() for parameter in model.parameters())
        total = data_loss + penalty
        total.backward()
        return total

    loss_initial = float(closure().detach().cpu())
    iterations = 0
    restarts = 0
    loss_final = loss_initial
    grad_max = float("inf")
    while True:
        remaining = max_iter - iterations
        if remaining <= 0:
            break
        optimizer = torch.optim.LBFGS(
            model.parameters(),
            lr=1.0,
            max_iter=remaining,
            tolerance_grad=0.0,
            tolerance_change=0.0,
            history_size=50,
            line_search_fn="strong_wolfe",
        )
        optimizer.step(closure)
        loss_final = float(closure().detach().cpu())
        state = optimizer.state.get(next(model.parameters()), {}) or {}
        iterations += int(state.get("n_iter", 0))
        grad_max = max(
            (float(parameter.grad.detach().abs().max().cpu())
             for parameter in model.parameters() if parameter.grad is not None),
            default=0.0,
        )
        if np.isfinite(grad_max) and grad_max <= grad_tol:
            break
        if iterations >= max_iter or restarts >= 5:
            break
        restarts += 1
    finite_parameters = all(
        bool(torch.isfinite(parameter).all()) for parameter in model.parameters())
    converged = _cox_fit_converged(
        grad_max, grad_tol, loss_initial, loss_final, finite_parameters)
    report = {
        "modality": "clinic_cox",
        "fold": int(fold),
        "solver": "LBFGS",
        "dtype": "float64",
        "lambda": l2,
        "max_iter": max_iter,
        "iterations": iterations,
        "restarts": restarts,
        "gradient_max": grad_max,
        "gradient_tolerance": grad_tol,
        "objective_change_tolerance": loss_tol,
        "loss_initial": loss_initial,
        "loss_final": loss_final,
        "converged": converged,
        "n_train": int(times.numel()),
        "n_events": n_events,
    }
    model.float().to(original_device)
    report_path = Path(args.results_dir) / f"cox_fit_fold{int(fold)}.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(
        "Cox L-BFGS fit: loss {:.6f} -> {:.6f}, iter={}, grad_max={:.3e}, "
        "converged={}".format(loss_initial, loss_final, iterations, grad_max, converged)
    )
    if not converged:
        raise RuntimeError(
            "clinic Cox fit did not reach the gradient tolerance after "
            f"{iterations} iterations (grad_max={grad_max:.3e}, report={report_path}); "
            "refusing to save a normal checkpoint or score this fold"
        )
    return report


def _get_lr_scheduler(args, optimizer, dataloader):
    scheduler_name = args.lr_scheduler
    warmup_epochs = args.warmup_epochs
    epochs = args.max_epochs if hasattr(args, 'max_epochs') else args.epochs

    if warmup_epochs > 0:
        warmup_steps = warmup_epochs * len(dataloader)
    else:
        warmup_steps = 0
    if scheduler_name=='constant':
        lr_scheduler = get_constant_schedule_with_warmup(
            optimizer=optimizer,
            num_warmup_steps=warmup_steps
        )
    elif scheduler_name=='cosine':
        lr_scheduler = get_cosine_schedule_with_warmup(
            optimizer=optimizer,
            num_warmup_steps=warmup_steps,
            num_training_steps=len(dataloader) * epochs,
        )
    elif scheduler_name=='linear':
        lr_scheduler = get_linear_schedule_with_warmup(
            optimizer=optimizer,
            num_warmup_steps=warmup_steps,
            num_training_steps=len(dataloader) * epochs,
        )
    return lr_scheduler


def _step(cur, args, loss_fn, model, optimizer, scheduler, train_loader, val_loader, test_loader):
    if bool(getattr(args, "fixed_final_epoch", False)):
        raise ValueError(
            "fixed_final_epoch is retired: the formal clinical protocol trains "
            "all models epoch-wise, selects the best-val checkpoint from "
            "save_best_from_epoch, uses the legacy train+val+test censoring "
            "reference, and does not use the L-BFGS convergence path"
        )
    all_survival = _extract_survival_metadata(train_loader, val_loader, test_loader)
    val_cindex_max = 0
    best_start_epoch = getattr(args, "save_best_from_epoch", 10)

    for epoch in range(args.max_epochs):
        _train_loop_survival(args, epoch, model, args.modality, train_loader, optimizer, scheduler, loss_fn)
        results_dict_val, val_cindex, val_cindex_ipcw, val_BS, val_IBS, val_iauc, val_iauc_list, total_loss, attn_matrix = _summary(
            args, args.dataset_factory, model, args.modality, val_loader, loss_fn, all_survival
        )
        print('Val loss:', total_loss, ', val_c_index:', val_cindex)
        epoch_log_step = getattr(args, "epoch_log_step_base", 0) + epoch
        _wandb_log(args, {
            "epoch": epoch,
            "val/c_index": val_cindex,
            "val/loss": total_loss,
            "val/c_index_ipcw": val_cindex_ipcw,
        })
        _optuna_report_and_prune(args, val_cindex, epoch_log_step)
        if epoch >= best_start_epoch and val_cindex >= val_cindex_max:
            val_cindex_max = val_cindex
            _save_model_checkpoint(
                model,
                os.path.join(args.results_dir, "s_{}_checkpoint.pt".format(cur)),
                args,
            )
            filename = os.path.join(args.results_dir, 'split_{}_results_val.pkl'.format(cur))
            _save_pkl(filename, results_dict_val)
            print('Epoch: {} is the best.'.format(epoch))

    final_df = pd.DataFrame([{
        'val_cindex': val_cindex_max,
        'val_cindex_ipcw': val_cindex_ipcw,
        'val_IBS': val_IBS,
        'val_iauc': val_iauc,
        'val_iauc_list': val_iauc_list,
        "val_loss": total_loss,
        'val_BS': val_BS
    }])
    final_df.to_csv(os.path.join(args.results_dir, 'val_result_fold{}.csv'.format(cur)))

    ckpt_path = os.path.join(args.results_dir, "s_{}_checkpoint.pt".format(cur))
    if not os.path.exists(ckpt_path):
        _save_model_checkpoint(model, ckpt_path, args)
        print('No best checkpoint found; saved last-epoch model to {}'.format(ckpt_path))

    print('Start testing')
    model = _load_model_checkpoint(
        model,
        ckpt_path,
        args,
    )
    train_survival_risks = None
    if args.bag_loss == 'cox_surv':
        print('Collecting train risks for the cox Breslow baseline')
        train_times, train_events, train_risks, train_ids = (
            _collect_train_survival_risks_with_ids(args, model, train_loader, loss_fn)
        )
        train_survival_risks = (train_times, train_events, train_risks)
        nll_train = _build_nll_train_metadata(
            train_loader, patient_ids=train_ids, risks=train_risks
        )
    else:
        nll_train = _build_nll_train_metadata(train_loader)
    results_dict, test_cindex, test_cindex_ipcw, test_BS, test_IBS, test_iauc, test_iauc_list, total_loss, attn_matrix = _summary(
        args, args.dataset_factory, model, args.modality, test_loader, loss_fn, all_survival, train_survival_risks,
        metrics_input_path=os.path.join(args.results_dir, 'fold{}_metrics_input.pkl'.format(cur)),
        nll_train=nll_train,
    )
    print('Final test c-index: {:.4f}'.format(test_cindex))
    return results_dict, (test_cindex, test_cindex_ipcw, test_BS, test_IBS, test_iauc, test_iauc_list, total_loss), attn_matrix


def _train_val_test(datasets, cur, args):
    if args.modality == 'hgcn':
        # HGCN trains one patient graph at a time with its own multi-Cox + MAE
        # loss; it cannot go through the loader-based loop below.
        train_split, val_split, test_split = _get_splits(datasets, cur, args)
        from utils.hgcn_train import hgcn_train_val_test
        return hgcn_train_val_test((train_split, val_split, test_split), cur, args)
    train_split, val_split, test_split = _get_splits(datasets, cur, args)
    loss_fn = _init_loss_function(args)
    model = _init_model(args, current_fold=cur)
    train_loader, val_loader, test_loader = _init_loaders(args, train_split, val_split, test_split)
    try:
        init_wandb_run(args, cur)
        optimizer = _init_optim(args, model)
        lr_scheduler = _get_lr_scheduler(args, optimizer, train_loader)
        results_dict, metrics, attn_matrix = _step(
            cur, args, loss_fn, model, optimizer, lr_scheduler, train_loader, val_loader, test_loader
        )
        return results_dict, metrics, attn_matrix
    finally:
        finish_wandb_run(args)
