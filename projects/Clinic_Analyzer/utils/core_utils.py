from ast import Lambda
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

def _extract_survival_metadata(train_loader, val_loader, test_loader):
    r"""
    Extract censorship and survival times from the train and val loader and combine to get numbers for the fold
    We need to do this for train and val combined because when evaulating survival metrics, the function needs to know the
    distirbution of censorhsip and survival times for the trainig data

    Args:
        - train_loader : Pytorch Dataloader
        - val_loader : Pytorch Dataloader
        - test_loader : Pytorch Dataloader

    Returns:
        - all_survival : np.array

    """

    all_censorships = np.concatenate(
        [train_loader.dataset.metadata[train_loader.dataset.censorship_var].to_numpy(),
        val_loader.dataset.metadata[val_loader.dataset.censorship_var].to_numpy(),
        test_loader.dataset.metadata[test_loader.dataset.censorship_var].to_numpy()],
        axis=0)

    all_event_times = np.concatenate(
        [train_loader.dataset.metadata[train_loader.dataset.label_col].to_numpy(),
        val_loader.dataset.metadata[val_loader.dataset.label_col].to_numpy(),
        test_loader.dataset.metadata[test_loader.dataset.label_col].to_numpy()],
        axis=0)

    all_survival = Surv.from_arrays(event=(1-all_censorships).astype(bool), time=all_event_times)
    return all_survival

def _collect_train_survival_risks(args, model, train_loader, loss_fn):
    r"""
    Run the model over the training fold to collect (times, events, risks),
    used as the Breslow baseline cohort for cox_surv test metrics.
    """
    train_results, _, _, _, _, _, _, _, _ = _summary(
        args, args.dataset_factory, model, args.modality, train_loader, loss_fn, None
    )
    patient_ids = list(train_results)
    times = np.array([train_results[i]['time'] for i in patient_ids], dtype=np.float64)
    censorships = np.array([train_results[i]['censorship'] for i in patient_ids], dtype=np.float64)
    risks = np.array([train_results[i]['risk'] for i in patient_ids], dtype=np.float64)
    return times, (1.0 - censorships) > 0.5, risks

def _unpack_data(modality, device, data):
    if modality in CLINIC_MODALITIES:
        data_WSI = data[0]
        mask = None
        data_clinic = data[1].to(device)
        data_omics = None
        y_disc, event_time, censor, clinical_data_list = data[2], data[3], data[4], data[5]
    elif modality == "survpgc_f":
        data_WSI = data[0].to(device)
        data_omics = data[1].to(device)
        data_clinic = data[2].to(device)
        if data[7][0, 0] == 1:
            mask = None
        else:
            mask = data[7].to(device)
        y_disc, event_time, censor, clinical_data_list = data[3], data[4], data[5], data[6]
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
    elif modality == "survgc_f":
        data_WSI = data[0].to(device)
        data_clinic = data[1].to(device)
        data_omics = data[2].to(device)
        mask = None
        y_disc, event_time, censor, clinical_data_list = data[3], data[4], data[5], data[6]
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
    return data_WSI, mask, y_disc, event_time, censor, data_omics, clinical_data_list, data_clinic


def _process_data_and_forward(args, model, modality, device, data):
    data_WSI, mask, y_disc, event_time, censor, data_omics, clinical_data_list, data_clinic = _unpack_data(modality, device, data)

    if modality == 'survpgc_f' and args.bag_loss == 'nll_surv':
        out = model(
            x_path=data_WSI.to(device),
            x_omic=data_omics.to(device),
            x_clinic=data_clinic.to(device),
            return_attn=False,
            bag_loss=args.bag_loss,
        )
    elif modality == 'survpgc_f' and args.bag_loss == 'nll_diff_surv':
        tensor1, tensor2, out = model(
            x_path=data_WSI.to(device),
            x_omic=data_omics.to(device),
            x_clinic=data_clinic.to(device),
            return_attn=False,
            bag_loss=args.bag_loss,
        )
    elif modality == "survpc_f":
        out = model(
            x_path=data_WSI.to(device),
            x_clinic=data_clinic.to(device),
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
    all_clinical_data.append(clinical_data_list)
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


def _calculate_metrics(args, loader, dataset_factory, survival_train, all_risk_scores, all_censorships, all_event_times, all_risk_by_bin_scores, train_survival_risks=None):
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

    edges = np.asarray(dataset_factory.bins[1:], dtype=np.float64)  # [q1, q2, q3, tmax+eps]

    #---> delete the nans and corresponding elements from other arrays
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
    except ValueError as exc:
        print(f'Warning: c-index unavailable ({exc}); set to 0.')
        c_index = 0.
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
        print(f"Problem converting survival test datatype, so all metrics 0. ({exc})")
        return c_index, c_index_ipcw, BS, IBS, iauc, iauc_list

    # cindex2 (cindex_ipcw)
    try:
        c_index_ipcw = concordance_index_ipcw(survival_train, survival_test, estimate=all_risk_scores)[0]
    except Exception as exc:
        print(f'An error occured while computing c-index ipcw: {exc}')
        c_index_ipcw = 0.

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
        return c_index, c_index_ipcw, BS, IBS, iauc, iauc_list

    test_min = float(all_event_times.min())
    test_max = float(all_event_times.max())

    # brier score / IBS over the monthly grid (only when the fold supports it)
    if test_min <= 1.0 and test_max >= 60.0:
        try:
            _, BS = brier_score(survival_train, survival_test, estimate=estimate_grid, times=IBS_GRID_MONTHS)
            IBS = compute_ibs(survival_train, survival_test, estimate_grid, IBS_GRID_MONTHS)
            if not np.isfinite(IBS):
                IBS = float('nan')
        except Exception as exc:
            print(f'An error occured while computing BS/IBS: {exc}')
            BS = 0.
            IBS = float('nan')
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
        except Exception as exc:
            print(f'An error occured while computing iauc: {exc}')
            iauc = float('nan')
            iauc_list = [float('nan')] * len(AUC_LANDMARK_MONTHS)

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


def _summary(args, dataset_factory, model, modality, loader, loss_fn, survival_train=None, train_survival_risks=None, metrics_input_path=None):
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.eval()

    total_loss = 0.
    all_risk_scores = []
    all_risk_by_bin_scores = []
    all_censorships = []
    all_event_times = []
    all_clinical_data = []
    all_logits = []
    all_slide_ids = []

    slide_ids = loader.dataset.metadata['slide_id']
    count = 0
    with torch.no_grad():
        for data in loader:
            data_WSI, mask, y_disc, event_time, censor, data_omics, clinical_data_list, data_clinic = _unpack_data(modality, device, data)

            if modality == "survpgc_f" and args.bag_loss == 'nll_surv':
                h = model(
                    x_path=data_WSI.to(device),
                    x_omic=data_omics.to(device),
                    x_clinic=data_clinic.to(device),
                    return_attn=args.return_attn,
                    bag_loss=args.bag_loss,
                )
            elif modality == "survpgc_f" and args.bag_loss == 'nll_diff_surv':
                tensor1, tensor2, h = model(
                    x_path=data_WSI.to(device),
                    x_omic=data_omics.to(device),
                    x_clinic=data_clinic.to(device),
                    return_attn=args.return_attn,
                    bag_loss=args.bag_loss,
                )
            elif modality == "survpc_f":
                h = model(
                    x_path=data_WSI.to(device),
                    x_clinic=data_clinic.to(device),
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
                h = model(
                    x_path=data_WSI.to(device),
                    x_clinic=data_clinic.to(device),
                    return_attn=args.return_attn,
                )
            else:
                raise ValueError('Unsupported modality:', modality)

            if len(h.shape) == 1:
                h = h.unsqueeze(0)

            if args.bag_loss == 'nll_surv':
                loss = loss_fn(h=h, y=y_disc, t=event_time, c=censor)
            elif args.bag_loss == 'nll_diff_surv':
                loss = loss_fn(input1=tensor1, input2=tensor2, h=h, y=y_disc, t=event_time, c=censor)
            elif args.bag_loss == 'cox_surv':
                loss = loss_fn(h=h, t=event_time, c=censor)
            else:
                raise ValueError('Unsupported loss function:', args.bag_loss)

            loss_value = loss.item()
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
            all_slide_ids.append(slide_ids.values[count])
            count += 1

    total_loss /= len(loader.dataset)
    all_risk_scores = np.concatenate(all_risk_scores, axis=0)
    all_risk_by_bin_scores = np.concatenate(all_risk_by_bin_scores, axis=0) if len(all_risk_by_bin_scores) > 0 else None
    all_censorships = np.concatenate(all_censorships, axis=0)
    all_event_times = np.concatenate(all_event_times, axis=0)
    all_logits = np.concatenate(all_logits, axis=0)

    patient_results = {}
    for i in range(len(all_slide_ids)):
        slide_id = slide_ids.values[i]
        case_id = slide_id[:12]
        patient_results[case_id] = {}
        patient_results[case_id]["time"] = all_event_times[i]
        patient_results[case_id]["risk"] = all_risk_scores[i]
        patient_results[case_id]["censorship"] = all_censorships[i]
        patient_results[case_id]["clinical"] = all_clinical_data[i]
        patient_results[case_id]["logits"] = all_logits[i]

    c_index, c_index2, BS, IBS, iauc, iauc_list = _calculate_metrics(
        args, loader, dataset_factory, survival_train, all_risk_scores, all_censorships, all_event_times, all_risk_by_bin_scores, train_survival_risks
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
                "slide_ids": [slide_ids.values[i] for i in range(len(all_slide_ids))],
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
        train_survival_risks = _collect_train_survival_risks(args, model, train_loader, loss_fn)
    results_dict, test_cindex, test_cindex_ipcw, test_BS, test_IBS, test_iauc, test_iauc_list, total_loss, attn_matrix = _summary(
        args, args.dataset_factory, model, args.modality, test_loader, loss_fn, all_survival, train_survival_risks,
        metrics_input_path=os.path.join(args.results_dir, 'fold{}_metrics_input.pkl'.format(cur)),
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
