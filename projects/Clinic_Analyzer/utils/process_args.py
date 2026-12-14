import argparse
from pathlib import Path

from dataset_deployment.registry import (
    DEFAULT_CLINIC_EXPERIMENT,
    DEFAULT_GENE_EXPERIMENT,
    DEFAULT_STUDY,
    DEFAULT_WSI_EXPERIMENT,
    ensure_modalities_allowed,
    infer_standard_paths,
    list_enabled_studies,
)

DEFAULT_RESULTS_DIR = str(Path(__file__).resolve().parents[2] / 'results')
CLINIC_ONLY_MODALITIES = {
    'mlp_clinic_mean',
    'mlp_clinic_flatten',
    'snn_clinic_mean',
    'snn_clinic_flatten',
    'clinic_cox',
}
MULTIMODAL_ANALYZER_MODALITIES = {
    'survgc_f',
    'survpc_f',
    'survpgc_f',
    'survpg_f',
    'survp_f',
    'survg_f',
    'hgcn',
}
ANALYZER_MODALITIES = sorted(CLINIC_ONLY_MODALITIES | MULTIMODAL_ANALYZER_MODALITIES)


def _process_args(argv=None):
    parser = argparse.ArgumentParser(description='Clinic Analyzer survival training')

    parser.add_argument('--study', type=str, default=DEFAULT_STUDY, choices=list_enabled_studies(), help='study name')
    parser.add_argument('--task', type=str, default='survival', choices=['survival'])
    parser.add_argument('--n_classes', type=int, default=4, help='number of classes (4 bins for survival)')
    parser.add_argument('--results_dir', default=DEFAULT_RESULTS_DIR, help='base results directory (default: projects/results)')
    parser.add_argument('--exp_group', type=str, default='default',
                        help='experiment group; results are stored under results/{exp_group}/{run_name}/{modality}/')
    parser.add_argument('--run_name', type=str, default='default',
                        help='run name within the experiment group (e.g. tcga_read__L0)')
    parser.add_argument('--type_of_path', type=str, default='combine', choices=['xena', 'hallmarks', 'combine'])
    parser.add_argument('--testing', action='store_true', default=False, help='debugging tool')

    parser.add_argument('--data_root_dir', type=str, default=None, help='WSI feature directory')
    parser.add_argument('--label_file', type=str, default=None, help='Path to csv with labels')
    parser.add_argument('--omics_dir', type=str, default=None, help='Path to dir with omics csv')
    parser.add_argument('--clinic_dir', type=str, default=None, help='Path to dir with clinical embedding')
    parser.add_argument('--allow_management_fields', action='store_true',
                        help='research diagnostic only: allow declared M management fields; O is always rejected')
    parser.add_argument('--legacy_bank', action='store_true',
                        help='explicit legacy bank use for direct main/dataset runs')
    parser.add_argument('--onehot_snapshot', type=str, default=None,
                        help='inventory snapshot for training-side one-hot fitting (per training split)')
    parser.add_argument('--onehot_fields', type=str, default=None,
                        help='JSON list of logical fields for training-side one-hot fitting')
    parser.add_argument('--field_idx_by_fold', type=str, default=None,
                        help='JSON mapping fold -> comma-separated physical row indices')
    parser.add_argument('--onehot_fields_by_fold', type=str, default=None,
                        help='JSON mapping fold -> logical field list for training-side one-hot')
    parser.add_argument('--field_idx', type=str, default=None,
                        help='Comma-separated column indices selecting bank rows (train-time indexing; absent = use all rows)')
    parser.add_argument('--group_fields', type=str, default=None,
                        help='Comma-separated logical group names whose semantic readout columns are appended to the input')
    parser.add_argument('--include_group_readout', action='store_true', default=False,
                        help='Append all non-pending semantic readout group columns declared by the bank')
    parser.add_argument('--gene_dir', type=str, default=None, help='Path to dir with gene foundation model embedding')
    parser.add_argument('--clinical_file', type=str, default=None, help='Path to study clinical CSV')

    parser.add_argument('--num_patches', type=int, default=4096, help='number of patches')
    parser.add_argument('--label_col', type=str, default='survival_months', help='type of survival (OS, DSS, PFI, PFS)')
    parser.add_argument('--wsi_projection_dim', type=int, default=256)
    parser.add_argument('--encoding_layer_1_dim', type=int, default=8)
    parser.add_argument('--encoding_layer_2_dim', type=int, default=16)
    parser.add_argument('--encoder_dropout', type=float, default=0.25)
    parser.add_argument('--single_model_size', type=str, default='small',
                        choices=['small', 'medium', 'big'],
                        help='hidden size preset for single-modality models')

    parser.add_argument('--k', type=int, default=5, help='number of folds (default: 5)')
    parser.add_argument('--k_start', type=int, default=-1, help='start fold (default: -1)')
    parser.add_argument('--k_end', type=int, default=-1, help='end fold (default: -1)')
    parser.add_argument('--split_dir', type=str, default=None, help='manually specify the set of splits to use')
    parser.add_argument('--which_splits', type=str, default='5foldcv', help='where are splits')

    parser.add_argument('--max_epochs', type=int, default=12, help='maximum number of epochs to train (unified 12, 2026-10-09; on-disk only, Clinic_Analyzer not in repo)')
    parser.add_argument('--lr', type=float, default=0.0005, help='learning rate (default: 0.0005)')
    parser.add_argument('--seed', type=int, default=0, help='random seed for reproducible experiment (default: 0, formal clinical protocol)')
    parser.add_argument('--opt', type=str, default='radam', help='Optimizer')
    parser.add_argument('--reg_type', type=str, default='L2', help='regularization type [None, L1, L2]')
    parser.add_argument('--weighted_sample', action='store_true', default=False, help='enable weighted sampling')
    parser.add_argument('--batch_size', type=int, default=1, help='batch_size')
    parser.add_argument('--bag_loss', type=str, choices=['nll_surv', 'nll_diff_surv', 'cox_surv'], default='nll_surv',
                        help='survival loss function')
    parser.add_argument('--alpha_surv', type=float, default=0.5, help='weight given to uncensored patients')
    parser.add_argument('--beta_surv', type=float, default=0.3, help='weight given to diff_loss')
    parser.add_argument('--reg', type=float, default=0.001, help='weight decay / L2 (default: 0.001)')
    parser.add_argument('--lr_scheduler', type=str, default='cosine')
    parser.add_argument('--warmup_epochs', type=int, default=1)
    parser.add_argument('--fusion', type=str, default=None, choices=['concat', 'bilinear'])
    parser.add_argument('--selected_modalities', type=str, default='wsi,gene,clinic')
    parser.add_argument('--wandb_mode', type=str, default='disabled', choices=['disabled', 'offline', 'online'])
    parser.add_argument('--wandb_project', type=str, default='SurvPGC')
    parser.add_argument('--wandb_entity', type=str, default=None)
    parser.add_argument('--modality', type=str, default='mlp_clinic_mean', choices=ANALYZER_MODALITIES)
    parser.add_argument('--return_attn', type=str, default=False, help='Used for heatmap drawing')
    parser.add_argument('--encoding_dim', type=int, default=1024, help='WSI encoding dim, default: 1024')

    # ---- HGCN (Hybrid GCN + online MAE, ported from SurvPGC missing-modality baseline) ----
    parser.add_argument('--n_hidden', type=int, default=512, help='HGCN hidden dim')
    parser.add_argument('--out_classes', type=int, default=512, help='HGCN output dim (C in the paper)')
    parser.add_argument('--hgcn_dropout', type=float, default=0.5, help='HGCN dropout ratio')
    parser.add_argument('--hgcn_weight_decay', type=float, default=5e-4, help='HGCN Adam weight decay')
    parser.add_argument('--hgcn_mix', dest='hgcn_mix', action='store_true', default=True, help='apply MixerBlock after MAE')
    parser.add_argument('--no_hgcn_mix', dest='hgcn_mix', action='store_false', help='disable MixerBlock')
    parser.add_argument('--add_mse_loss_of_mae', dest='add_mse_loss_of_mae', action='store_true', default=True,
                        help='add MAE reconstruction MSE to the loss')
    parser.add_argument('--no_add_mse_loss_of_mae', dest='add_mse_loss_of_mae', action='store_false',
                        help='disable MAE reconstruction MSE')
    parser.add_argument('--mse_loss_of_mae_factor', type=float, default=5.0, help='MAE MSE loss weight')
    parser.add_argument('--format_of_coxloss', type=str, default='multi', choices=['multi', 'one'],
                        help='HGCN cox loss format: multi (all + per-modality) or one')
    parser.add_argument('--all_cox_loss_factor', type=float, default=5.0, help='fused cox loss weight')
    parser.add_argument('--img_cox_loss_factor', type=float, default=5.0, help='img cox loss weight')
    parser.add_argument('--rna_cox_loss_factor', type=float, default=1.0, help='rna cox loss weight')
    parser.add_argument('--cli_cox_loss_factor', type=float, default=5.0, help='cli cox loss weight')
    parser.add_argument('--train_use_type', type=str, default='img,rna,cli',
                        help='HGCN training modalities, comma separated, keep the img,rna,cli order')
    parser.add_argument('--if_adjust_lr', dest='if_adjust_lr', action='store_true', default=True,
                        help='step-decay HGCN lr every 20 epochs')
    parser.add_argument('--no_if_adjust_lr', dest='if_adjust_lr', action='store_false')
    parser.add_argument('--adjust_lr_ratio', type=float, default=0.5, help='HGCN lr decay ratio')
    parser.add_argument('--save_best_from_epoch', type=int, default=10,
                        help='first epoch at which the best val checkpoint may be taken')
    parser.add_argument('--fixed_final_epoch', action='store_true', default=False,
                        help='retired: rejected by the formal clinical entry. The formal protocol '
                             'uses whole-cohort bins, legacy train+val+test censoring reference, '
                             'best-val checkpoint selection and epoch-wise cox_surv')
    parser.add_argument('--cox_max_iter', type=int, default=1000,
                        help='clinic Cox L-BFGS iteration protection (not an epoch count)')
    parser.add_argument('--cox_grad_tol', type=float, default=1e-6,
                        help='clinic Cox L-BFGS gradient tolerance')
    parser.add_argument('--cox_loss_tol', type=float, default=1e-9,
                        help='clinic Cox objective-change tolerance for reporting/restart policy')

    args = parser.parse_args(argv)
    args.train_use_type = [item.strip() for item in args.train_use_type.split(',') if item.strip()]
    if args.fixed_final_epoch:
        raise ValueError(
            "--fixed_final_epoch is retired. The formal clinical protocol uses "
            "whole-cohort bins fitted once and shared by all folds, the legacy "
            "train+val+test censoring reference, best-val checkpoint selection "
            "(save_best_from_epoch=10, max_epochs=12, seed=0), and epoch-wise "
            "cox_surv without L-BFGS. Remove the flag from this entry."
        )
    if args.modality == 'clinic_cox':
        # Cox uses the same epoch-wise training flow as the other clinical
        # models; only the loss differs.
        args.bag_loss = 'cox_surv'

    inferred_paths = infer_standard_paths(
        args.study,
        which_splits=args.which_splits,
        type_of_path=args.type_of_path,
        wsi_experiment=DEFAULT_WSI_EXPERIMENT,
        clinic_experiment=DEFAULT_CLINIC_EXPERIMENT,
        gene_experiment=DEFAULT_GENE_EXPERIMENT,
    )

    if args.label_file is None:
        args.label_file = str(inferred_paths['label_file'])
    if args.split_dir is None:
        args.split_dir = str(inferred_paths['split_dir'])
    if args.clinic_dir is None:
        args.clinic_dir = str(inferred_paths['clinic_dir'])
    if args.clinical_file is None:
        args.clinical_file = str(inferred_paths['clinical_file'])

    clinic_only = args.modality in CLINIC_ONLY_MODALITIES
    if clinic_only:
        # Clinic unimodal eval only needs C, labels, clinical csv, and splits.
        if args.omics_dir is None:
            args.omics_dir = None
        if args.data_root_dir is None:
            args.data_root_dir = None
        if args.gene_dir is None:
            args.gene_dir = None
    else:
        if args.omics_dir is None:
            args.omics_dir = str(inferred_paths['omics_dir'])
        if args.data_root_dir is None:
            args.data_root_dir = str(inferred_paths['data_root_dir'])
        if args.gene_dir is None:
            args.gene_dir = str(inferred_paths['gene_dir'])

    if args.task != 'survival':
        print('Task and folder does not match')
        exit()

    ensure_modalities_allowed(args.study, args.modality)
    return args
