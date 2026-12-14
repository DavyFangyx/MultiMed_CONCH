#----> pytorch imports
import torch

#----> general imports
import json
import pandas as pd
import os
from timeit import default_timer as timer
from datasets.dataset_survival import SurvivalDatasetFactory
from utils.core_utils import _train_val_test
from utils.file_utils import _save_pkl
from utils.general_utils import _get_start_end, _prepare_for_experiment
from utils.wandb_utils import finish_wandb_run
from utils.process_args import _process_args
from dataset_deployment.registry import ensure_modalities_allowed
from warnings import simplefilter

simplefilter(action="ignore", category=FutureWarning)

ANALYZER_MODALITIES = {
    "mlp_clinic_mean",
    "mlp_clinic_flatten",
    "snn_clinic_mean",
    "snn_clinic_flatten",
    "clinic_cox",
    "survgc_f",
    "survpgc_f",
    "survpg_f",
    "survp_f",
    "survg_f",
    "hgcn",
}


def _write_filter_log(args):
    summary = getattr(args.dataset_factory, "wsi_filter_summary", None)
    removed_rows = getattr(args.dataset_factory, "wsi_filter_removed_rows", None)
    gt_summary = getattr(args.dataset_factory, "gt_le_0_summary", None)
    gt_removed = getattr(args.dataset_factory, "gt_le_0_removed_rows", None)
    if not summary and not gt_summary:
        return

    out_path = os.path.join(args.results_dir, "filter.log")
    with open(out_path, "w", encoding="utf-8") as f:
        if summary:
            f.write("WSI filter summary\n")
            f.write(f"study: {args.study}\n")
            f.write(f"modality: {args.modality}\n")
            f.write(f"data_root_dir: {summary.get('data_dir', 'N/A')}\n")
            f.write(f"total_cases_before: {summary.get('total_cases_before', 0)}\n")
            f.write(f"kept_cases: {summary.get('kept_cases', 0)}\n")
            f.write(f"removed_cases: {summary.get('removed_cases', 0)}\n")
            f.write("\n")
            f.write("Removed cases\n")

            if not removed_rows:
                f.write("None\n")
            else:
                for row in removed_rows:
                    missing_slide_ids = ", ".join(row["missing_slide_ids"])
                    oncotree = row["oncotree_code"] if row["oncotree_code"] not in (None, "", "nan") else "N/A"
                    f.write(f"{row['case_id']}\t{oncotree}\tmissing_slides={missing_slide_ids}\n")

        if gt_summary:
            f.write("\ngt<=0 exclusion (global patient filter)\n")
            f.write(f"label_file: {gt_summary.get('label_file', 'N/A')}\n")
            f.write(f"label_col: {gt_summary.get('label_col', 'N/A')}\n")
            f.write(f"total_rows_before: {gt_summary.get('total_rows_before', 0)}\n")
            f.write(f"kept_rows: {gt_summary.get('kept_rows', 0)}\n")
            f.write(f"removed_rows: {gt_summary.get('removed_rows', 0)}\n")
            f.write("\n")
            f.write("Removed cases\n")

            if not gt_removed:
                f.write("None\n")
            else:
                for row in gt_removed:
                    f.write(f"{row}\n")


def _validate_fold_mappings(args, folds):
    """Reject missing/empty per-fold mappings before any dataset is built."""
    maps = {}
    for name in ("field_idx_by_fold", "onehot_fields_by_fold"):
        raw = getattr(args, name, None)
        if not raw:
            maps[name] = None
            continue
        mapping = json.loads(raw)
        if not isinstance(mapping, dict):
            raise ValueError(f"--{name} must be a JSON object")
        missing = [str(fold) for fold in folds if str(fold) not in mapping]
        if missing:
            raise ValueError(f"--{name} missing folds: {missing}")
        for fold, value in mapping.items():
            if value is None:
                raise ValueError(f"--{name} fold {fold} has no field list")
            if name == "field_idx_by_fold":
                rows = value.split(",") if isinstance(value, str) else value
                if not isinstance(rows, list) or not rows:
                    raise ValueError(f"--{name} fold {fold} is empty")
                try:
                    ints = [int(item) for item in rows if str(item).strip()]
                except (TypeError, ValueError) as exc:
                    raise ValueError(f"--{name} fold {fold} has non-integer rows: {value!r}") from exc
                if len(ints) != len(rows) or not ints:
                    raise ValueError(f"--{name} fold {fold} is empty or invalid: {value!r}")
                if len(set(ints)) != len(ints):
                    raise ValueError(f"--{name} fold {fold} has duplicate rows: {value!r}")
            else:
                fields = value if isinstance(value, list) else json.loads(value)
                if not isinstance(fields, list) or not fields:
                    raise ValueError(f"--{name} fold {fold} is empty")
                if any(not str(field).strip() for field in fields):
                    raise ValueError(f"--{name} fold {fold} has an empty field id")
        maps[name] = mapping
    return maps


def main(args):
    folds = _get_start_end(args)
    fold_maps = _validate_fold_mappings(args, folds)

    all_test_cindex = []
    all_test_cindex_ipcw = []
    all_test_BS = []
    all_test_IBS = []
    all_test_iauc = []
    all_test_iauc_list = []
    all_test_loss = []

    for i in folds:
        if fold_maps["field_idx_by_fold"] is not None:
            value = fold_maps["field_idx_by_fold"][str(i)]
            args.field_idx = ",".join(str(item) for item in value) if isinstance(value, list) else value
        if fold_maps["onehot_fields_by_fold"] is not None:
            value = fold_maps["onehot_fields_by_fold"][str(i)]
            args.onehot_fields = json.dumps(value) if isinstance(value, list) else value
        datasets = args.dataset_factory.return_splits(
            args,
            csv_path='{}/splits_{}.csv'.format(args.split_dir, i),
            fold=i
        )

        print("Created train/val/test datasets for fold {}".format(i))

        results, (test_cindex, test_cindex_ipcw, test_BS, test_IBS, test_iauc, test_iauc_list, total_loss), attn_matrix = _train_val_test(datasets, i, args)

        all_test_cindex.append(test_cindex)
        all_test_cindex_ipcw.append(test_cindex_ipcw)
        all_test_BS.append(test_BS)
        all_test_IBS.append(test_IBS)
        all_test_iauc.append(test_iauc)
        all_test_iauc_list.append(test_iauc_list)
        all_test_loss.append(total_loss)

        filename = os.path.join(args.results_dir, 'split_{}_results.pkl'.format(i))
        print("Saving results...")
        _save_pkl(filename, results)

        finish_wandb_run(args)

    final_df = pd.DataFrame({
        'test_cindex': all_test_cindex,
        'test_cindex_ipcw': all_test_cindex_ipcw,
        'test_IBS': all_test_IBS,
        'test_iauc': all_test_iauc,
        'test_iauc_list': all_test_iauc_list,
        "test_loss": all_test_loss,
        'test_BS': all_test_BS,
    })

    if len(folds) != args.k:
        save_name = 'test_result_partial_{}_{}.csv'.format(int(folds[0]), int(folds[-1]) + 1)
    else:
        save_name = 'test_result.csv'

    final_df.to_csv(os.path.join(args.results_dir, save_name))


if __name__ == "__main__":
    start = timer()
    args = _process_args()
    if args.modality not in ANALYZER_MODALITIES:
        raise ValueError(f"Clinic Analyzer only supports {sorted(ANALYZER_MODALITIES)}, got {args.modality}")
    ensure_modalities_allowed(args.study, args.modality)

    args = _prepare_for_experiment(args)
    args.dataset_factory = SurvivalDatasetFactory(
        study=args.study,
        label_file=args.label_file,
        omics_dir=args.omics_dir,
        data_dir=args.data_root_dir,
        clinical_file=args.clinical_file,
        seed=args.seed,
        print_info=True,
        n_bins=args.n_classes,
        label_col=args.label_col,
        eps=1e-6,
        num_patches=args.num_patches,
        type_of_pathway=args.type_of_path,
        modality=args.modality,
        gene_dir=args.gene_dir,
        # Formal clinical protocol: whole-cohort bins fitted once in the
        # factory and shared by all five folds.  Fold-internal bins remain a
        # historical helper only; no standard entry enables them.
        fold_internal_binning=False,
    )
    _write_filter_log(args)
    main(args)

    end = timer()
    print("finished!")
    print("end script")
    print('Script Time: %f seconds' % (end - start))
