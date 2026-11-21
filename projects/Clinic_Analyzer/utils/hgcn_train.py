"""HGCN dedicated train/val/test loop for Clinic_Analyzer.

Ported from SurvPGC's missing_modality_baselines HGCN adaptation
(models/missing_modality_baselines/third_party/HGCN/HGCN_code/train.py),
minus the SurvPGC-only missing-mask protocol and eval-subset infra.

The existing `_train_loop_survival`/`_summary` framework is batch-loader based
(loss_fn(h, t, c) per loader batch).  HGCN instead:
  - forwards one patient graph at a time (PyG GraphData, variable node counts),
  - accumulates predictions over `batch_size` patients, then computes a Cox
    partial log-likelihood on the accumulated batch,
  - adds per-modality Cox losses (multi format) and an optional MAE
    reconstruction MSE,
  - generates a random modality mask at train time (paper's MAE paradigm).

So HGCN gets its own loop here; only the metric/reporting layer is shared
(_calculate_metrics, patient_results format, checkpoint conventions).
"""
from __future__ import annotations

import copy
import os
import random
import types

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.optim import Adam
from sksurv.metrics import concordance_index_censored
from sksurv.util import Surv

from models.hgcn.mae_model import fusion_model_mae_2
from models.hgcn.mae_utils import generate_mask
from utils.core_utils import (
    _calculate_metrics,
    _load_model_checkpoint,
    _optuna_report_and_prune,
    _save_model_checkpoint,
    _tensor_to_numpy_safe,
    _wandb_log,
)
from utils.file_utils import _save_pkl
from utils.hgcn_data.graph_build import load_hgcn_graphs_from_dirs
from utils.wandb_utils import finish_wandb_run, init_wandb_run

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ---------------------------------------------------------------------------
# helpers ported from HGCN util.py / train.py
# ---------------------------------------------------------------------------

def get_patients_information(patients, sur_and_time):
    patient_sur_type = {}
    for x in patients:
        patient_sur_type[x] = sur_and_time[x][0]

    patient_and_time = {}
    kf_label = []
    for x in patients:
        patient_and_time[x] = sur_and_time[x][-1]
        kf_label.append(patient_sur_type[x])

    return patient_sur_type, patient_and_time, kf_label


def adjust_learning_rate(optimizer, lr, epoch, lr_step=20, lr_gamma=0.5):
    lr = lr * (lr_gamma ** (epoch // lr_step))
    for param_group in optimizer.param_groups:
        param_group['lr'] = lr


def _neg_partial_log(prediction, T, E):
    """Cox partial log-likelihood on the accumulated patient batch (HGCN)."""
    current_batch_len = len(prediction)
    R_matrix_train = np.zeros([current_batch_len, current_batch_len], dtype=int)
    for i in range(current_batch_len):
        for j in range(current_batch_len):
            R_matrix_train[i, j] = T[j] >= T[i]

    train_R = torch.FloatTensor(R_matrix_train).to(device)
    train_ystatus = torch.tensor(np.array(E), dtype=torch.float).to(device)

    theta = prediction.reshape(-1)
    exp_theta = torch.exp(theta)
    loss_nn = -torch.mean((theta - torch.log(torch.sum(exp_theta * train_R, dim=1))) * train_ystatus)

    return loss_nn


def _ci(risk, event_times, events):
    """sksurv c-index, consistent with the rest of Clinic_Analyzer."""
    try:
        return concordance_index_censored(
            np.asarray(events, dtype=bool),
            np.asarray(event_times, dtype=np.float64),
            np.asarray(risk, dtype=np.float64),
            tied_tol=1e-08,
        )[0]
    except ValueError as exc:
        print(f"Warning: c-index unavailable ({exc}); set to 0.")
        return 0.0


def _infer_hgcn_in_feats(all_data, field, default):
    for data in all_data.values():
        x = getattr(data, field, None)
        if x is None:
            continue
        shape = getattr(x, "shape", None)
        if shape is not None and len(shape) >= 2 and int(shape[-1]) > 0:
            return int(shape[-1])
    return int(default)


# ---------------------------------------------------------------------------
# data plumbing
# ---------------------------------------------------------------------------

def _load_hgcn_graphs_cached(args):
    """Assemble the per-patient graphs once per run and reuse across folds."""
    cache = getattr(args, "_hgcn_graphs", None)
    if cache is not None:
        return cache
    patients, sur_and_time, all_data = load_hgcn_graphs_from_dirs(
        args.study,
        data_root_dir=args.data_root_dir,
        gene_dir=args.gene_dir,
        clinic_dir=args.clinic_dir,
        metadata_csv=args.label_file,
    )
    args._hgcn_graphs = (patients, sur_and_time, all_data)
    return args._hgcn_graphs


def _split_case_ids(split, patients, split_name):
    ids = list(dict.fromkeys(str(x) for x in split.metadata["case_id"].tolist()))
    available = set(patients)
    kept = [case_id for case_id in ids if case_id in available]
    missing = [case_id for case_id in ids if case_id not in available]
    if not kept:
        raise ValueError(
            f"{split_name} split has 0 cases after intersecting with assembled HGCN graphs"
        )
    if missing:
        print(
            f"[HGCN] drop {len(missing)} {split_name} ids missing from assembled graphs; kept={len(kept)}",
            flush=True,
        )
    return kept


def _hgcn_survival_train_metadata(args, train_split, val_split, test_split):
    times = np.concatenate(
        [split.metadata[args.label_col].to_numpy() for split in (train_split, val_split, test_split)],
        axis=0,
    )
    censorships = np.concatenate(
        [split.metadata[split.censorship_var].to_numpy() for split in (train_split, val_split, test_split)],
        axis=0,
    )
    return Surv.from_arrays(event=(1 - censorships).astype(bool), time=times)


# ---------------------------------------------------------------------------
# train / predict (ported from SurvPGC HGCN train.py)
# ---------------------------------------------------------------------------

def _train_a_epoch(model, train_ids, all_data, patient_and_time, patient_sur_type,
                   batch_size, optimizer, epoch, args):
    model.train()

    mes_loss_of_mae = nn.MSELoss()

    lbl_pred_each = None
    lbl_pred_img_each = None
    lbl_pred_rna_each = None
    lbl_pred_cli_each = None

    survtime_all = []
    status_all = []
    survtime_img = []
    status_img = []
    survtime_rna = []
    status_rna = []
    survtime_cli = []
    status_cli = []

    iter = 0
    all_loss = 0.0
    mse_loss_of_mae = 0.0
    loss_surv = 0.0
    img_loss_surv = 0.0
    rna_loss_surv = 0.0
    cli_loss_surv = 0.0
    train_pre_time = {}
    train_pre_time_img = {}
    train_pre_time_rna = {}
    train_pre_time_cli = {}

    for i_batch, case_id in enumerate(train_ids):
        iter += 1
        mask = generate_mask(num=len(args.train_use_type))

        if len(args.train_use_type) == 1:
            assert args.format_of_coxloss == 'one' and not args.add_mse_loss_of_mae
            if args.train_use_type[0] in all_data[case_id].data_type:
                graph = all_data[case_id].to(device)
                out_pre, out_fea, out_att, fea_dict = model(
                    graph, args.train_use_type, args.train_use_type, mix=args.hgcn_mix
                )
                lbl_pred = out_pre[0]
                use_type_eopch = args.train_use_type
            else:
                # patient lacks the only training modality: skip accumulation
                lbl_pred = None
                use_type_eopch = args.train_use_type
        else:
            use_type_eopch = args.train_use_type
            graph = all_data[case_id].to(device)
            out_pre, out_fea, out_att, fea_dict = model(
                graph, use_type_eopch, use_type_eopch, mask, mix=args.hgcn_mix
            )
            lbl_pred = out_pre[0]

        if lbl_pred is None:
            continue

        train_pre_time[case_id] = lbl_pred.cpu().detach().numpy()

        if args.add_mse_loss_of_mae and len(args.train_use_type) > 1:
            mask_bool = torch.as_tensor(mask, dtype=torch.bool, device=device).view(-1)
            if bool(mask_bool.any()):
                mse_loss_of_mae += args.mse_loss_of_mae_factor * mes_loss_of_mae(
                    input=fea_dict['mae_out'][mask_bool],
                    target=fea_dict['mae_labels'][mask_bool]
                )

        survtime_all.append(patient_and_time[case_id])
        status_all.append(patient_sur_type[case_id])
        lbl_pred_each = lbl_pred if lbl_pred_each is None else torch.cat([lbl_pred_each, lbl_pred])

        if 'img' in use_type_eopch and len(args.train_use_type) != 1:
            train_pre_time_img[case_id] = out_pre[1][use_type_eopch.index('img')].cpu().detach().numpy()
            survtime_img.append(patient_and_time[case_id])
            status_img.append(patient_sur_type[case_id])
            lbl_pred_img_each = out_pre[1][use_type_eopch.index('img')] if lbl_pred_img_each is None \
                else torch.cat([lbl_pred_img_each, out_pre[1][use_type_eopch.index('img')]])
        if 'rna' in use_type_eopch and len(args.train_use_type) != 1:
            train_pre_time_rna[case_id] = out_pre[1][use_type_eopch.index('rna')].cpu().detach().numpy()
            survtime_rna.append(patient_and_time[case_id])
            status_rna.append(patient_sur_type[case_id])
            lbl_pred_rna_each = out_pre[1][use_type_eopch.index('rna')] if lbl_pred_rna_each is None \
                else torch.cat([lbl_pred_rna_each, out_pre[1][use_type_eopch.index('rna')]])
        if 'cli' in use_type_eopch and len(args.train_use_type) != 1:
            train_pre_time_cli[case_id] = out_pre[1][use_type_eopch.index('cli')].cpu().detach().numpy()
            survtime_cli.append(patient_and_time[case_id])
            status_cli.append(patient_sur_type[case_id])
            lbl_pred_cli_each = out_pre[1][use_type_eopch.index('cli')] if lbl_pred_cli_each is None \
                else torch.cat([lbl_pred_cli_each, out_pre[1][use_type_eopch.index('cli')]])

        if iter % batch_size == 0 or i_batch == len(train_ids) - 1:
            survtime_all_np = np.asarray(survtime_all)
            status_all_np = np.asarray(status_all)

            if np.max(status_all_np) == 0:
                # all-censored batch has no Cox signal; skip (SurvPGC parity)
                lbl_pred_each = lbl_pred_img_each = lbl_pred_rna_each = lbl_pred_cli_each = None
                survtime_all = []
                status_all = []
                survtime_img = []
                status_img = []
                survtime_rna = []
                status_rna = []
                survtime_cli = []
                status_cli = []
                iter = 0
                mse_loss_of_mae = 0.0
                loss_surv = 0.0
                img_loss_surv = rna_loss_surv = cli_loss_surv = 0.0
                continue

            optimizer.zero_grad()

            if args.format_of_coxloss == 'one':
                all_loss_surv = _neg_partial_log(lbl_pred_each, survtime_all_np, status_all_np)
                loss_surv = args.all_cox_loss_factor * all_loss_surv
            elif args.format_of_coxloss == 'multi':
                if lbl_pred_img_each is not None:
                    img_loss_surv = args.img_cox_loss_factor * _neg_partial_log(
                        lbl_pred_img_each, survtime_img, status_img)
                    loss_surv += img_loss_surv
                if lbl_pred_rna_each is not None:
                    rna_loss_surv = args.rna_cox_loss_factor * _neg_partial_log(
                        lbl_pred_rna_each, survtime_rna, status_rna)
                    loss_surv += rna_loss_surv
                if lbl_pred_cli_each is not None:
                    cli_loss_surv = args.cli_cox_loss_factor * _neg_partial_log(
                        lbl_pred_cli_each, survtime_cli, status_cli)
                    loss_surv += cli_loss_surv
            else:
                raise ValueError("Wrong format_of_coxloss")

            loss = loss_surv
            if args.add_mse_loss_of_mae and len(args.train_use_type) > 1:
                mse_loss_of_mae /= iter
                loss += mse_loss_of_mae

            all_loss += loss.item()
            loss.backward()
            if epoch == 0:
                # original HGCN quirk kept for parity: epoch 0 never steps
                print('*', end='')
            else:
                optimizer.step()

            torch.cuda.empty_cache()
            lbl_pred_each = lbl_pred_img_each = lbl_pred_rna_each = lbl_pred_cli_each = None
            survtime_all = []
            status_all = []
            survtime_img = []
            status_img = []
            survtime_rna = []
            status_rna = []
            survtime_cli = []
            status_cli = []
            mse_loss_of_mae = 0.0
            loss_surv = 0.0
            img_loss_surv = rna_loss_surv = cli_loss_surv = 0.0
            iter = 0

    all_loss = all_loss / len(train_ids) * batch_size

    t_train_ci = _ci(
        [train_pre_time[case_id][0] for case_id in train_ids if case_id in train_pre_time],
        [patient_and_time[case_id] for case_id in train_ids if case_id in train_pre_time],
        [patient_sur_type[case_id] for case_id in train_ids if case_id in train_pre_time],
    )
    t_train_ci_img = t_train_ci_rna = t_train_ci_cli = 0.0
    if len(args.train_use_type) != 1:
        if 'img' in args.train_use_type:
            t_train_ci_img = _ci(
                [train_pre_time_img[case_id][0] for case_id in train_ids if case_id in train_pre_time_img],
                [patient_and_time[case_id] for case_id in train_ids if case_id in train_pre_time_img],
                [patient_sur_type[case_id] for case_id in train_ids if case_id in train_pre_time_img],
            )
        if 'rna' in args.train_use_type:
            t_train_ci_rna = _ci(
                [train_pre_time_rna[case_id][0] for case_id in train_ids if case_id in train_pre_time_rna],
                [patient_and_time[case_id] for case_id in train_ids if case_id in train_pre_time_rna],
                [patient_sur_type[case_id] for case_id in train_ids if case_id in train_pre_time_rna],
            )
        if 'cli' in args.train_use_type:
            t_train_ci_cli = _ci(
                [train_pre_time_cli[case_id][0] for case_id in train_ids if case_id in train_pre_time_cli],
                [patient_and_time[case_id] for case_id in train_ids if case_id in train_pre_time_cli],
                [patient_sur_type[case_id] for case_id in train_ids if case_id in train_pre_time_cli],
            )
    return all_loss, t_train_ci, t_train_ci_img, t_train_ci_rna, t_train_ci_cli


def _predict(model, ids, all_data, patient_and_time, patient_sur_type, args):
    """Risk predictions + c-index (fused and per-modality) for one split."""
    model.eval()

    lbl_pred_all = None
    status_all = []
    survtime_all = []
    pre_time = {}
    pre_time_img = {}
    pre_time_rna = {}
    pre_time_cli = {}

    use_type_eopch = args.train_use_type

    with torch.no_grad():
        for case_id in ids:
            graph = all_data[case_id].to(device)
            out_pre, out_fea, out_att, _ = model(
                graph, args.train_use_type, use_type_eopch, [], mix=args.hgcn_mix
            )
            lbl_pred = out_pre[0]

            survtime_all.append(patient_and_time[case_id])
            status_all.append(patient_sur_type[case_id])
            pre_time[case_id] = lbl_pred.cpu().detach().numpy()[0]
            lbl_pred_all = lbl_pred if lbl_pred_all is None else torch.cat([lbl_pred_all, lbl_pred])

            if 'img' in use_type_eopch:
                pre_time_img[case_id] = out_pre[1][use_type_eopch.index('img')].cpu().detach().numpy()
            if 'rna' in use_type_eopch:
                pre_time_rna[case_id] = out_pre[1][use_type_eopch.index('rna')].cpu().detach().numpy()
            if 'cli' in use_type_eopch:
                pre_time_cli[case_id] = out_pre[1][use_type_eopch.index('cli')].cpu().detach().numpy()

    survtime_all = np.asarray(survtime_all)
    status_all = np.asarray(status_all)
    loss_surv = _neg_partial_log(lbl_pred_all, survtime_all, status_all)

    val_ci = _ci([pre_time[case_id] for case_id in ids], survtime_all, status_all)
    val_ci_img = val_ci_rna = val_ci_cli = 0.0
    if 'img' in args.train_use_type:
        val_ci_img = _ci([pre_time_img[case_id][0] for case_id in ids], survtime_all, status_all)
    if 'rna' in args.train_use_type:
        val_ci_rna = _ci([pre_time_rna[case_id][0] for case_id in ids], survtime_all, status_all)
    if 'cli' in args.train_use_type:
        val_ci_cli = _ci([pre_time_cli[case_id][0] for case_id in ids], survtime_all, status_all)
    return loss_surv.item(), val_ci, val_ci_img, val_ci_rna, val_ci_cli, pre_time


# ---------------------------------------------------------------------------
# fold-level driver, mirrors core_utils._step's reporting conventions
# ---------------------------------------------------------------------------

def hgcn_train_val_test(datasets, cur, args):
    train_split, val_split, test_split = datasets
    patients, sur_and_time, all_data = _load_hgcn_graphs_cached(args)
    patient_sur_type, patient_and_time, _ = get_patients_information(patients, sur_and_time)
    n_event = int(sum(int(patient_sur_type[case_id]) == 1 for case_id in patients))
    n_censored = len(patients) - n_event
    print(
        f"[HGCN] event encoding: 1=event, 0=censored; n_event={n_event} n_censored={n_censored} n_graphs={len(patients)}",
        flush=True,
    )

    train_ids = _split_case_ids(train_split, patients, "train")
    val_ids = _split_case_ids(val_split, patients, "val")
    test_ids = _split_case_ids(test_split, patients, "test")
    print(f"[HGCN] fold {cur}: train={len(train_ids)} val={len(val_ids)} test={len(test_ids)}")

    model = fusion_model_mae_2(
        img_in_feats=_infer_hgcn_in_feats(all_data, 'x_img', 1024),
        rna_in_feats=_infer_hgcn_in_feats(all_data, 'x_rna', 1024),
        cli_in_feats=_infer_hgcn_in_feats(all_data, 'x_cli', 1024),
        n_hidden=args.n_hidden,
        out_classes=args.out_classes,
        dropout=args.hgcn_dropout,
        train_type_num=len(args.train_use_type),
    ).to(device)

    optimizer = Adam(model.parameters(), lr=args.lr, weight_decay=args.hgcn_weight_decay)

    best_val_ci = 0.0
    tmp_train_ci = 0.0
    best_val_loss = 0.0
    results_dict_val = {}
    best_start_epoch = getattr(args, "save_best_from_epoch", 10)

    init_wandb_run(args, cur)
    try:
        for epoch in range(args.max_epochs):
            if args.if_adjust_lr:
                adjust_learning_rate(optimizer, args.lr, epoch, lr_step=20, lr_gamma=args.adjust_lr_ratio)

            all_loss, t_train_ci, t_train_ci_img, t_train_ci_rna, t_train_ci_cli = _train_a_epoch(
                model, train_ids, all_data, patient_and_time, patient_sur_type,
                args.batch_size, optimizer, epoch, args,
            )
            v_loss, val_ci, val_img_ci, val_rna_ci, val_cli_ci, val_pre_time = _predict(
                model, val_ids, all_data, patient_and_time, patient_sur_type, args,
            )
            t_loss, test_ci, test_img_ci, test_rna_ci, test_cli_ci, _ = _predict(
                model, test_ids, all_data, patient_and_time, patient_sur_type, args,
            )

            print(
                "epoch:{:2d}, train_loss:{:.4f}, train_ci:{:.4f}, val_loss:{:.4f}, val_ci:{:.4f}, "
                "test_loss:{:.4f}, test_ci:{:.5f}".format(
                    epoch, all_loss, t_train_ci, v_loss, val_ci, t_loss, test_ci)
            )

            epoch_log_step = getattr(args, "epoch_log_step_base", 0) + epoch
            _wandb_log(args, {
                "epoch": epoch,
                "train/c_index": t_train_ci,
                "train/loss": all_loss,
                "val/c_index": val_ci,
                "val/loss": v_loss,
                "test/c_index": test_ci,
            })
            _optuna_report_and_prune(args, val_ci, epoch_log_step)

            if epoch >= best_start_epoch and val_ci >= best_val_ci:
                best_val_ci = val_ci
                best_val_loss = v_loss
                tmp_train_ci = t_train_ci
                _save_model_checkpoint(
                    model,
                    os.path.join(args.results_dir, "s_{}_checkpoint.pt".format(cur)),
                    args,
                )
                results_dict_val = _patient_results_dict(val_ids, val_pre_time, patient_and_time, patient_sur_type)
                _save_pkl(
                    os.path.join(args.results_dir, 'split_{}_results_val.pkl'.format(cur)),
                    results_dict_val,
                )
                print('Epoch: {} is the best.'.format(epoch))

        ckpt_path = os.path.join(args.results_dir, "s_{}_checkpoint.pt".format(cur))
        if not os.path.exists(ckpt_path):
            _save_model_checkpoint(model, ckpt_path, args)
            print('No best checkpoint found; saved last-epoch model to {}'.format(ckpt_path))
        model = _load_model_checkpoint(model, ckpt_path, args)

        print('Start testing')
        _, test_ci, _, _, _, test_pre_time = _predict(
            model, test_ids, all_data, patient_and_time, patient_sur_type, args,
        )

        # training-fold risks for the Breslow baseline (cox-style BS/IBS/iauc)
        _, _, _, _, _, train_pre_time = _predict(
            model, train_ids, all_data, patient_and_time, patient_sur_type, args,
        )
        train_keep = [case_id for case_id in train_ids if case_id in train_pre_time]
        train_survival_risks = (
            np.asarray([patient_and_time[case_id] for case_id in train_keep], dtype=np.float64),
            np.asarray([patient_sur_type[case_id] for case_id in train_keep], dtype=bool),
            np.asarray([train_pre_time[case_id] for case_id in train_keep], dtype=np.float64),
        )

        test_risk = np.asarray(
            [test_pre_time[case_id] for case_id in test_ids if case_id in test_pre_time],
            dtype=np.float64,
        )
        test_times = np.asarray(
            [patient_and_time[case_id] for case_id in test_ids if case_id in test_pre_time],
            dtype=np.float64,
        )
        test_status = np.asarray(
            [patient_sur_type[case_id] for case_id in test_ids if case_id in test_pre_time],
            dtype=np.float64,
        )
        test_censorships = 1.0 - test_status  # HGCN stores 1=event; metrics expect 1=censored

        survival_train = _hgcn_survival_train_metadata(args, train_split, val_split, test_split)
        loader_wrapper = types.SimpleNamespace(dataset=test_split)
        test_cindex, test_cindex_ipcw, test_BS, test_IBS, test_iauc, test_iauc_list = _calculate_metrics(
            args, loader_wrapper, args.dataset_factory, survival_train,
            test_risk, test_censorships, test_times, None, train_survival_risks,
        )
        results_dict = _patient_results_dict(
            test_ids, test_pre_time, patient_and_time, patient_sur_type,
        )
        test_loss = _neg_partial_log(
            torch.tensor(test_risk, dtype=torch.float32, device=device), test_times, test_status
        ).item()
        print('Final test c-index: {:.4f}'.format(test_cindex))

        final_df = pd.DataFrame([{
            'val_cindex': best_val_ci,
            'val_cindex_ipcw': 0.0,
            'val_IBS': 0.0,
            'val_iauc': 0.0,
            'val_iauc_list': 0.0,
            "val_loss": best_val_loss,
            'val_BS': 0.0,
        }])
        final_df.to_csv(os.path.join(args.results_dir, 'val_result_fold{}.csv'.format(cur)))

        return results_dict, (test_cindex, test_cindex_ipcw, test_BS, test_IBS, test_iauc, test_iauc_list, test_loss), []
    finally:
        finish_wandb_run(args)


def _patient_results_dict(ids, pre_time, patient_and_time, patient_sur_type):
    patient_results = {}
    for case_id in ids:
        if case_id not in pre_time:
            continue
        risk = float(pre_time[case_id])
        patient_results[case_id] = {
            "time": float(patient_and_time[case_id]),
            "risk": risk,
            "censorship": float(1.0 - patient_sur_type[case_id]),  # 1=censored
            "clinical": [],
            "logits": _tensor_to_numpy_safe(torch.tensor([risk]), dtype=np.float64),
        }
    return patient_results
