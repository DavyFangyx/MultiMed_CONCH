from __future__ import print_function, division
from cProfile import label
import json
import os
import pdb
import re
from pathlib import Path
from unittest import case
import pandas as pd
import pickle
import networkx as nx
import numpy as np
import pandas as pd
import copy
from sklearn.preprocessing import StandardScaler, RobustScaler, MinMaxScaler

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

from dataset_deployment.workspace_features import build_case_feature_index, resolve_case_feature_path
from utils.general_utils import _series_intersection


def _as_clinic_matrix(obj):
    if isinstance(obj, dict):
        if "matrix" in obj:
            tensor = obj["matrix"]
        elif "features" in obj:
            tensor = obj["features"]
        else:
            tensor = next(value for value in obj.values() if hasattr(value, "dim"))
    else:
        tensor = obj
    tensor = tensor.detach().cpu().float() if hasattr(tensor, "detach") else tensor
    if tensor.dim() == 1:
        tensor = tensor.unsqueeze(0)
    if tensor.dim() != 2:
        raise ValueError(f"unsupported clinic tensor shape: {tuple(tensor.shape)}")
    return tensor


_CASE_ID_RE = re.compile(r"^(TCGA-[A-Z0-9]{2}-[A-Z0-9]{4})", re.IGNORECASE)


def split_id_to_case_id(value):
    """Map a slide/split ID (e.g. TCGA-B0-4810.svs) to the 12-char case ID."""
    text = str(value).strip()
    match = _CASE_ID_RE.match(text)
    return match.group(1).upper() if match else text


def _require_fold_internal_onehot(index, args):
    """Inventory one-hot/ordinary banks (R/V and R-only) must be fold-internal."""
    family = str(index.get("encoding_family") or "")
    if family not in {"onehot_rv", "onehot_r3", "ordinary_rv", "ordinary_r3"}:
        return
    if getattr(args, "onehot_snapshot", None):
        return
    raise ValueError(
        f"inventory {family} bank requires --onehot_snapshot for per-fold fitting; "
        "refusing to reuse a fold0 encoder across folds"
    )


ALL_MODALITIES = ['rna_clean.csv']
CLINIC_ONLY_MODALITIES = {
    'mlp_clinic_mean',
    'mlp_clinic_flatten',
    'snn_clinic_mean',
    'snn_clinic_flatten',
    'clinic_cox',
}
MULTIMODAL_MODALITIES = {'survgc_f', 'survpc_f', 'survpgc_f', 'survpg_f', 'survp_f', 'survg_f'}

class SurvivalDatasetFactory:

    def __init__(self,
        study,
        label_file,
        omics_dir,
        seed,
        print_info,
        n_bins,
        label_col,
        data_dir=None,
        eps=1e-6,
        num_patches=4096,
        type_of_pathway="combine",
        clinical_file=None,
        modality=None,
        gene_dir=None,
        fold_internal_binning=False,
        ):
        r"""
        Initialize the factory to store metadata, survival label, and slide_ids for each case id.

        Args:
            - study : String
            - label_file : String
            - omics_dir : String
            - seed : Int
            - print_info : Boolean
            - n_bins : Int
            - label_col: String
            - eps Float
            - num_patches : Int
            - is_mcat : Boolean
            - is_survapth : Boolean
            - type_of_pathway : String

        Returns:
            - None
        """

        #---> self
        self.study = study
        self.label_file = label_file
        self.omics_dir = omics_dir
        self.data_dir = data_dir
        self.clinical_file = clinical_file
        self.modality = modality
        self.gene_dir = gene_dir
        self.fold_internal_binning = bool(fold_internal_binning)
        self.eps = float(eps)
        self.seed = seed
        self.print_info = print_info
        self.train_ids, self.val_ids = (None, None)
        self.label_col = label_col
        self.n_bins = n_bins
        self.num_patches = num_patches
        self.type_of_path = type_of_pathway
        self.wsi_filter_summary = {}
        self.wsi_filter_removed_rows = []
        self.gt_le_0_summary = {}
        self.gt_le_0_removed_rows = []
        self._feature_path_cache = {}

        if self.label_col == "survival_months":
            self.survival_endpoint = "OS"
            self.censorship_var = "censorship"
        elif self.label_col == "survival_months_pfi":
            self.survival_endpoint = "PFI"
            self.censorship_var = "censorship_pfi"
        elif self.label_col == "survival_months_dss":
            self.survival_endpoint = "DSS"
            self.censorship_var = "censorship_dss"
        elif self.label_col == "survival_months_pfs":
            self.survival_endpoint = "PFS"
            self.censorship_var = "censorship_pfs"

        #---> labels, metadata, patient_df
        self._setup_metadata_and_labels(eps)

        #---> prepare for weighted sampling
        self._cls_ids_prep()

        #---> load all clinical data
        self._load_clinical_data()

        #---> summarize
        self._summarize()

        # Omics are optional for clinic-only models; skip missing G tables.
        self._setup_omics_data()
        self._validate_required_modalities()

        self.omic_names = []
        self.omic_sizes = []

    def _load_clinical_data(self):
        r"""
        Load the clinical data for the patient which has grade, stage, etc.

        Args:
            - self

        Returns:
            - None

        """
        path_to_data = getattr(self, "clinical_file", None) or "./datasets_csv/clinical_data/{}_clinical.csv".format(self.study)
        self.clinical_data = pd.read_csv(path_to_data, index_col=0)

    def _validate_required_modalities(self):
        if self.modality in CLINIC_ONLY_MODALITIES:
            return
        if self.modality == 'hgcn':
            # HGCN reads pkl modality dirs (t_img_fea/t_rna_fea/x_cli pkl bundles),
            # not the .pt WSI dirs; omics csv is not used at all.
            if not self.data_dir or not os.path.isdir(self.data_dir):
                raise FileNotFoundError(f"HGCN WSI pkl dir is required for hgcn: {self.data_dir}")
            if not self.gene_dir or not os.path.isdir(self.gene_dir):
                raise FileNotFoundError(f"HGCN gene pkl dir is required for hgcn: {self.gene_dir}")
            return
        if self.modality in MULTIMODAL_MODALITIES:
            if not self.data_dir or not os.path.isdir(self.data_dir):
                raise FileNotFoundError(f"WSI data_dir is required for {self.modality}: {self.data_dir}")
            if not self.omics_dir or not os.path.isdir(self.omics_dir):
                raise FileNotFoundError(f"omics_dir is required for {self.modality}: {self.omics_dir}")
            if not self.gene_dir or not os.path.isdir(self.gene_dir):
                raise FileNotFoundError(f"gene_dir is required for {self.modality}: {self.gene_dir}")
            return
        if self.data_dir and not os.path.isdir(self.data_dir):
            raise FileNotFoundError(f"WSI data_dir does not exist: {self.data_dir}")
        if self.omics_dir and not os.path.isdir(self.omics_dir):
            raise FileNotFoundError(f"omics_dir does not exist: {self.omics_dir}")

    def _setup_omics_data(self):
        r"""
        read the csv with the omics data

        Args:
            - self

        Returns:
            - None

        """
        self.all_modalities = {}
        if self.modality in CLINIC_ONLY_MODALITIES or self.modality == 'hgcn' or not self.omics_dir or not os.path.isdir(self.omics_dir):
            return
        for modality in ALL_MODALITIES:
            self.all_modalities[modality.split('_')[0]] = pd.read_csv(
                os.path.join(self.omics_dir, modality),
                engine='python',
                index_col=0
            )

    def _setup_metadata_and_labels(self, eps):
        r"""
        Process the metadata required to run the experiment. Clean the data. Set up patient dicts to store slide ids per patient.
        Get label dict.

        Args:
            - self
            - eps : Float

        Returns:
            - None

        """

        #---> read labels
        self.label_data = pd.read_csv(self.label_file, low_memory=False)

        #---> global exclusion: patients with non-positive ground-truth time
        # (gt=0 占位坑 / 负末次随访,见 z_notes/time_axis/time_axis.md §2.3)。
        # 对所有臂(landmark_none / landmark_0/365/730)统一生效;NaN 保留。
        self._drop_nonpositive_time_labels()

        if self.data_dir and self.modality not in CLINIC_ONLY_MODALITIES and self.modality != 'hgcn':
            self._filter_label_data_by_available_wsi()

        #---> minor clean-up of the labels
        uncensored_df = self._clean_label_data()

        #---> get patient info, labels, and metada
        self._get_patient_dict()
        if self.fold_internal_binning:
            # New protocol: bins are fitted from this fold's training patients in
            # return_splits(); nothing here may read the whole-cohort outcome
            # distribution.  Placeholders keep the dataset factory usable until
            # the fold is known.
            self.bins = None
            self.label_dict = {}
            self.num_classes = int(self.n_bins) * 2
            self.patients_df['label'] = np.nan
            self.label_data['label'] = np.nan
            self.label_data['disc_label'] = np.nan
            self.patient_data = {
                'case_id': self.patients_df['case_id'].values,
                'label': np.full(len(self.patients_df), np.nan),
            }
        else:
            #---> create discrete labels (legacy: whole-cohort bins)
            self._discretize_survival_months(eps, uncensored_df)
            self._get_label_dict()
            self._get_patient_data()

    def _drop_nonpositive_time_labels(self):
        r"""
        Drop rows whose survival time is finite and <= 0. This is a data-quality
        exclusion (TCGA placeholder rows: days_to_death=0, negative last-follow-up),
        not a modeling choice; NaN times are kept, mirroring the NaN-keeping
        convention in A_pipeline/src/landmark_labels.py.
        """
        time_num = pd.to_numeric(self.label_data[self.label_col], errors="coerce")
        drop_mask = time_num.notna() & (time_num <= 0)

        removed = self.label_data[drop_mask]
        self.gt_le_0_summary = {
            "label_file": self.label_file,
            "label_col": self.label_col,
            "total_rows_before": len(self.label_data),
            "kept_rows": int((~drop_mask).sum()),
            "removed_rows": int(drop_mask.sum()),
        }
        self.gt_le_0_removed_rows = []
        if len(removed):
            rec = removed[[c for c in ("case_id", "slide_id") if c in removed.columns]].copy()
            rec["time"] = removed[self.label_col].tolist()
            if self.censorship_var in removed.columns:
                rec[self.censorship_var] = removed[self.censorship_var].tolist()
            self.gt_le_0_removed_rows = rec.to_dict("records")

        self.label_data = self.label_data[~drop_mask].reset_index(drop=True)

        if self.print_info:
            print(f"[gt<=0 filter] removed {len(removed)} rows with {self.label_col} <= 0 (NaN kept)")

    def _clean_label_data(self):
        r"""
        Clean the metadata. For breast, only consider the IDC subtype.

        Args:
            - self

        Returns:
            - None

        """

        if "oncotree_code" in self.label_data.columns and "IDC" in self.label_data['oncotree_code']:
            self.label_data = self.label_data[self.label_data['oncotree_code'] == 'IDC']

        self.patients_df = self.label_data.drop_duplicates(['case_id']).copy()
        uncensored_df = self.patients_df[self.patients_df[self.censorship_var] < 1]

        return uncensored_df

    def _filter_label_data_by_available_wsi(self):
        r"""
        Filter metadata rows by checking whether every slide_id for a case has a
        corresponding WSI embedding file in self.data_dir.
        """
        if not self.data_dir:
            return

        if not os.path.isdir(self.data_dir):
            raise FileNotFoundError(f"WSI data_dir does not exist: {self.data_dir}")

        grouped = self.label_data.groupby("case_id", sort=False)
        keep_case_ids = []
        removed_rows = []

        for case_id, case_df in grouped:
            missing_slides = []
            slide_ids = case_df["slide_id"].tolist()
            for slide_id in slide_ids:
                slide_stub = slide_id[:-4] if str(slide_id).endswith(".svs") else str(slide_id)
                wsi_path = os.path.join(self.data_dir, f"{slide_stub}.pt")
                if not os.path.exists(wsi_path):
                    missing_slides.append(str(slide_id))

            if missing_slides:
                removed_rows.append({
                    "case_id": case_id,
                    "oncotree_code": str(case_df["oncotree_code"].iloc[0]) if "oncotree_code" in case_df.columns else "N/A",
                    "missing_slide_ids": missing_slides,
                })
            else:
                keep_case_ids.append(case_id)

        removed_case_ids = [row["case_id"] for row in removed_rows]

        self.label_data = self.label_data[self.label_data["case_id"].isin(keep_case_ids)].reset_index(drop=True)
        self.wsi_filter_removed_rows = removed_rows
        self.wsi_filter_summary = {
            "data_dir": self.data_dir,
            "total_cases_before": len(keep_case_ids) + len(removed_case_ids),
            "kept_cases": len(keep_case_ids),
            "removed_cases": len(removed_case_ids),
        }

        if self.print_info:
            print(f"[WSI filter] data_dir={self.data_dir}")
            print(f"[WSI filter] kept cases: {len(keep_case_ids)} | removed cases: {len(removed_case_ids)}")

    def _discretize_survival_months(self, eps, uncensored_df):
        r"""
        This is where we convert the regression survival problem into a classification problem. We bin all survival times into
        quartiles and assign labels to patient based on these bins.

        Args:
            - self
            - eps : Float
            - uncensored_df : pd.DataFrame

        Returns:
            - None

        """
        # cut the data into self.n_bins (4= quantiles)
        disc_labels, q_bins = pd.qcut(uncensored_df[self.label_col], q=self.n_bins, retbins=True, labels=False)
        q_bins[-1] = self.label_data[self.label_col].max() + eps
        q_bins[0] = self.label_data[self.label_col].min() - eps

        # assign patients to different bins according to their months' quantiles (on all data)
        # cut will choose bins so that the values of bins are evenly spaced. Each bin may have different frequncies
        disc_labels, q_bins = pd.cut(self.patients_df[self.label_col], bins=q_bins, retbins=True, labels=False, right=False, include_lowest=True)
        self.patients_df.insert(2, 'label', disc_labels.values.astype(int))
        self.bins = q_bins

    def _fit_fold_bins(self, all_splits, fold, args):
        """Fit time bins on this fold's training patients (new protocol).

        Only ``train`` rows contribute quantile edges.  The first/last edges use
        the training min/max, so validation/test times never define a boundary;
        out-of-support patients keep their survival time and get a missing
        discrete label (reported in ``bin_support_fold*.json``).
        """
        train_ids = sorted(set(
            split_id_to_case_id(pid)
            for pid in all_splits['train'].dropna().astype(str).tolist()
        )) if 'train' in all_splits else []
        if not train_ids:
            raise ValueError("fold-internal binning requires a non-empty train split")

        patients = self.patients_df.copy()
        patients['case_id'] = patients['case_id'].astype(str)
        if patients['case_id'].duplicated().any():
            duplicates = sorted(patients.loc[patients['case_id'].duplicated(), 'case_id'].tolist())
            raise ValueError(f"fold-internal binning has duplicate patient rows: {duplicates[:20]}")
        missing_train = sorted(set(train_ids) - set(patients['case_id']))
        if missing_train:
            raise ValueError(
                f"fold {fold}: train patients absent from label data: {missing_train[:20]}"
            )
        train_patients = patients[patients['case_id'].isin(train_ids)].copy()
        if len(train_patients) != len(train_ids):
            raise ValueError(
                f"fold {fold}: train patient count {len(train_patients)} != unique "
                f"train IDs {len(train_ids)}"
            )
        times = pd.to_numeric(train_patients[self.label_col], errors='coerce')
        bad_times = train_patients.loc[~np.isfinite(times), 'case_id'].tolist()
        if bad_times:
            raise ValueError(
                f"fold {fold}: non-finite training times for {sorted(bad_times)[:20]}"
            )
        censors = pd.to_numeric(train_patients[self.censorship_var], errors='coerce')
        if (not np.isfinite(censors).all()) or (not censors.isin([0, 1]).all()):
            bad = train_patients.loc[
                ~np.isfinite(censors) | ~censors.isin([0, 1]), 'case_id'
            ].tolist()
            raise ValueError(
                f"fold {fold}: invalid training censorship for {sorted(bad)[:20]}"
            )
        train_patients[self.label_col] = times
        if train_patients[self.label_col].nunique() < 2:
            raise ValueError("fold-internal binning requires variation in training times")

        uncensored = train_patients[censors < 1]
        if len(uncensored) < self.n_bins:
            raise ValueError(
                f"fold {fold}: only {len(uncensored)} uncensored training patients "
                f"for n_bins={self.n_bins}"
            )
        _, q_bins = pd.qcut(
            uncensored[self.label_col], q=self.n_bins, retbins=True, labels=False
        )
        q_bins = np.asarray(q_bins, dtype=float)
        q_bins[0] = float(train_patients[self.label_col].min()) - self.eps
        q_bins[-1] = float(train_patients[self.label_col].max()) + self.eps
        if len(np.unique(q_bins)) != len(q_bins):
            raise ValueError(
                f"fold {fold}: training times do not yield {self.n_bins} distinct bins"
            )

        all_patients = self.patients_df.copy()
        all_patients['case_id'] = all_patients['case_id'].astype(str)
        disc = pd.cut(
            pd.to_numeric(all_patients[self.label_col], errors='coerce'),
            bins=q_bins, right=False, include_lowest=True, labels=False,
        )
        all_patients['label'] = disc.astype(float)
        self.patients_df['label'] = all_patients['label'].values
        case_to_bin = dict(zip(all_patients['case_id'], all_patients['label']))
        self.label_data['label'] = (
            self.label_data['case_id'].astype(str).map(case_to_bin).astype(float)
        )
        self.bins = q_bins
        self.label_dict = {
            (i, c): i * 2 + c
            for i in range(self.n_bins) for c in (0, 1)
        }
        self.num_classes = len(self.label_dict)
        self._get_label_dict()
        self._get_patient_data()
        self._cls_ids_prep()

        out_of_support = {}
        for split_key in ('train', 'val', 'test'):
            if split_key not in all_splits:
                continue
            split_cases = sorted(set(
                split_id_to_case_id(pid)
                for pid in all_splits[split_key].dropna().astype(str).tolist()
            ))
            out_of_support[split_key] = sorted(
                case for case in split_cases
                if case in case_to_bin and pd.isna(case_to_bin[case])
            )
        identity = {
            "fold": int(fold),
            "label_file": str(self.label_file),
            "n_bins": int(self.n_bins),
            "eps": float(self.eps),
            "boundary_rule": "train_min-eps/train_max+eps; test max not used",
            "bins": [float(value) for value in q_bins],
            "train_case_ids": train_ids,
            "train_patient_n": len(train_patients),
            "train_uncensored_n": int(len(uncensored)),
            "out_of_support": out_of_support,
            "out_of_support_n": {k: len(v) for k, v in out_of_support.items()},
        }
        result_dir = Path(args.results_dir)
        result_dir.mkdir(parents=True, exist_ok=True)
        (result_dir / f"bin_support_fold{fold}.json").write_text(
            json.dumps(identity, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        args._fold_bin_identity = identity

    def _get_patient_data(self):
        r"""
        Final patient data is just the clinical metadata + label for the patient

        Args:
            - self

        Returns:
            - None

        """
        patients_df = self.label_data[~self.label_data.index.duplicated(keep='first')]
        patient_data = {'case_id': patients_df["case_id"].values, 'label': patients_df['label'].values} # only setting the final data to self
        self.patient_data = patient_data

    def _get_label_dict(self):
        r"""
        For the discretized survival times and censorship, we define labels and store their counts.

        Args:
            - self

        Returns:
            - self

        """

        if 'disc_label' in self.label_data:
            self.label_data['disc_label'] = self.label_data['disc_label'].astype(float)
            self.label_data.loc[self.label_data['disc_label'] < 0, 'disc_label'] = np.nan
        label_dict = {}
        key_count = 0
        for i in range(len(self.bins)-1):
            for c in [0, 1]:
                label_dict.update({(i, c):key_count})
                key_count+=1

        for i in self.label_data.index:
            key = self.label_data.loc[i, 'label']
            if pd.isna(key):
                # Out-of-support patient for this fold (new protocol only):
                # keep the patient and its survival time, but leave the discrete
                # label missing instead of filling it from the test max.
                self.label_data.at[i, 'disc_label'] = np.nan
                self.label_data.at[i, 'label'] = np.nan
                continue
            self.label_data.at[i, 'disc_label'] = int(key)
            censorship = self.label_data.loc[i, self.censorship_var]
            key = (int(key), int(censorship))
            self.label_data.at[i, 'label'] = label_dict[key]

        self.num_classes=len(label_dict)
        self.label_dict = label_dict

    def _get_patient_dict(self):
        r"""
        For every patient store the respective slide ids

        Args:
            - self

        Returns:
            - None
        """

        patient_dict = {}
        temp_label_data = self.label_data.set_index('case_id')
        for patient in self.patients_df['case_id']:
            if 'slide_id' in temp_label_data.columns:
                slide_ids = temp_label_data.loc[patient, 'slide_id']
                if isinstance(slide_ids, str):
                    slide_ids = np.array(slide_ids).reshape(-1)
                else:
                    slide_ids = np.array(slide_ids).reshape(-1)
            else:
                slide_ids = np.array([patient], dtype=object)
            patient_dict.update({patient: slide_ids})
        self.patient_dict = patient_dict
        self.label_data = self.patients_df
        self.label_data.reset_index(drop=True, inplace=True)

    def _cls_ids_prep(self):
        r"""
        Find which patient/slide belongs to which label and store the label-wise indices of patients/ slides

        Args:
            - self

        Returns:
            - None

        """
        self.patient_cls_ids = [[] for i in range(self.num_classes)]
        # Find the index of patients for different labels
        for i in range(self.num_classes):
            self.patient_cls_ids[i] = np.where(self.patient_data['label'] == i)[0]

        # Find the index of slides for different labels
        self.slide_cls_ids = [[] for i in range(self.num_classes)]
        for i in range(self.num_classes):
            self.slide_cls_ids[i] = np.where(self.label_data['label'] == i)[0]

    def _summarize(self):
        r"""
        Summarize which type of survival you are using, number of cases and classes

        Args:
            - self

        Returns:
            - None

        """
        if self.print_info:
            print("label column: {}".format(self.label_col))
            print("number of cases {}".format(len(self.label_data)))
            print("number of classes: {}".format(self.num_classes))

    def _patient_data_prep(self):
        patients = np.unique(np.array(self.label_data['case_id'])) # get unique patients
        patient_labels = []

        for p in patients:
            locations = self.label_data[self.label_data['case_id'] == p].index.tolist()
            assert len(locations) > 0
            label = self.label_data['label'][locations[0]] # get patient label
            patient_labels.append(label)

        self.patient_data = {'case_id': patients, 'label': np.array(patient_labels)}

    @staticmethod
    def df_prep(data, n_bins, ignore, label_col):
        mask = data[label_col].isin(ignore)
        data = data[~mask]
        data.reset_index(drop=True, inplace=True)
        _, bins = pd.cut(data[label_col], bins=n_bins)
        return data, bins

    def _validate_inventory_clinic_input(self, args):
        """Guard direct main/dataset runs that bypass evaluate.py.

        Inventory banks are re-checked against their accepted pool and the
        actual physical rows; non-field roles/O fields are rejected.  Old
        banks without inventory provenance remain explicit legacy inputs.
        """
        clinic_dir = getattr(args, 'clinic_dir', None)
        if not clinic_dir:
            return
        legacy_flag = bool(getattr(args, 'legacy_bank', False))
        evaluate_entry = bool(getattr(args, '_evaluate_entry', False))
        index_path = Path(clinic_dir).parent.parent / "field_index.json"
        if not index_path.is_file():
            if evaluate_entry:
                return
            if not legacy_flag:
                raise FileNotFoundError(
                    f"direct training requires an inventory bank index or explicit "
                    f"--legacy_bank: {index_path}"
                )
            return
        index = json.loads(index_path.read_text(encoding="utf-8"))
        from discovery.candidate_pool import fields_for_physical_rows, validate_inventory_bank
        from common.field_policy import enforce_field_policy

        info = validate_inventory_bank(index)
        if info.get("status") == "inventory_bank":
            _require_fold_internal_onehot(index, args)
        if info.get("status") != "inventory_bank" and not legacy_flag and not evaluate_entry:
            raise ValueError(
                "legacy bank detected; direct training requires explicit --legacy_bank "
                "and still enforces field-use roles/categories"
            )
        allow_management = bool(getattr(args, 'allow_management_fields', False))
        mode = "research_diagnostic" if allow_management else "formal"
        rows = parse_field_idx(getattr(args, 'field_idx', None))
        onehot_fields = getattr(args, 'onehot_fields', None)

        def _enforce_selected(selected):
            readout_meta = index.get("semantic_readout") or {}
            readout_fields = {str(field) for field in (readout_meta.get("columns") or [])}
            scalar_selected = [field for field in selected if field not in readout_fields]
            readout_selected = [field for field in selected if field in readout_fields]
            if scalar_selected:
                enforce_field_policy(scalar_selected, mode=mode, allow_management=allow_management)
            if readout_selected:
                categories = {str(field): str(value)
                              for field, value in (readout_meta.get("categories") or {}).items()}
                allowed = {"D", "P"} if mode == "formal" else {"D", "P", "M"}
                # A readout column absent from this fold's bank is resolved by
                # the full-cohort catalogue in _prepare_onehot_rows; do not
                # reject it merely because the bank index lacks its metadata.
                bad = [field for field in readout_selected
                       if field in categories and categories.get(field) not in allowed]
                if bad:
                    raise ValueError(
                        f"{mode} training rejects readout columns outside {sorted(allowed)}: {bad[:10]}")

        if onehot_fields:
            wanted = [str(field) for field in json.loads(onehot_fields)]
            if not wanted and not (getattr(args, "group_fields", None)
                                   or getattr(args, "include_group_readout", False)):
                raise ValueError("one-hot field list is empty; refusing to recover FULL")
            scalar_wanted = [field for field in wanted if "::" not in field]
            readout_wanted = [field for field in wanted if "::" in field]
            if scalar_wanted:
                enforce_field_policy(scalar_wanted, mode=mode, allow_management=allow_management)
            if readout_wanted:
                meta = index.get("semantic_readout") or {}
                readout_path = Path(str(meta.get("index") or ""))
                if not readout_path.is_absolute():
                    from common.paths import PROJECT_ROOT
                    readout_path = PROJECT_ROOT / readout_path
                readout_index = json.loads(readout_path.read_text(encoding="utf-8"))
                categories = {str(column["id"]): str(column.get("component_category") or "")
                              for column in readout_index.get("columns") or []}
                allowed = {"D", "P"} if mode == "formal" else {"D", "P", "M"}
                bad = [field for field in readout_wanted
                       if field in categories and categories.get(field) not in allowed]
                if bad:
                    raise ValueError(
                        f"{mode} training rejects readout columns outside {sorted(allowed)}: {bad[:10]}"
                    )
        elif rows is None:
            _enforce_selected([str(field) for field in index.get("fields", [])])
        else:
            if len(set(rows)) != len(rows):
                raise ValueError(f"field_idx contains duplicate physical rows: {rows}")
            selected = fields_for_physical_rows(index, rows)
            _enforce_selected(selected)

    def _prepare_onehot_rows(self, args, all_splits, fold):
        """Fit one-hot on this split's training patients and transform all splits.

        This is the fold-internal path for inventory one-hot banks: the encoder
        (vocabulary, rare merge, scaling) never sees validation/test patients.
        """
        snapshot_path = getattr(args, 'onehot_snapshot', None)
        if not snapshot_path:
            return None
        from common.paths import PROJECT_ROOT
        from field_graph.data import load_snapshot
        from field_graph.prediction import assert_field_identity, fit_onehot_encoder
        from discovery.inventory_bank import (
            onehot_r_layout,
            onehot_r_rows_from_encoder,
            onehot_rows_from_encoder,
            onehot_rv_layout,
        )

        snapshot_path = Path(snapshot_path)
        if not snapshot_path.is_absolute():
            snapshot_path = PROJECT_ROOT / snapshot_path
        if not snapshot_path.is_file():
            raise FileNotFoundError(f"one-hot snapshot missing: {snapshot_path}")

        clinic_dir = getattr(args, 'clinic_dir', None)
        if not clinic_dir:
            raise ValueError("training-side one-hot requires --clinic_dir with a bank field_index")
        bank_index_path = Path(clinic_dir).parent.parent / "field_index.json"
        if not bank_index_path.is_file():
            raise FileNotFoundError(f"one-hot bank field_index missing: {bank_index_path}")
        bank_index = json.loads(bank_index_path.read_text(encoding="utf-8"))
        bank_fields = [str(field) for field in bank_index.get("fields", [])]
        if not bank_fields:
            raise ValueError(f"one-hot bank has no fields: {bank_index_path}")
        readout_meta = bank_index.get("semantic_readout") or {}
        readout_columns = []
        readout_ids = []
        if readout_meta:
            readout_index_path = Path(str(readout_meta.get("index") or ""))
            if not readout_index_path.is_absolute():
                readout_index_path = PROJECT_ROOT / readout_index_path
            if not readout_index_path.is_file():
                raise FileNotFoundError(f"semantic readout index missing: {readout_index_path}")
            readout_index = json.loads(readout_index_path.read_text(encoding="utf-8"))
            readout_columns = list(readout_index.get("columns") or [])
            readout_ids = [str(column["id"]) for column in readout_columns]
        known_fields = set(bank_fields) | set(readout_ids)
        family = str(bank_index.get("encoding_family") or "")
        alias = family == "onehot_alias"
        source_family = str(bank_index.get("source_encoding_family") or "")
        ordinary = family in {"ordinary_rv", "ordinary_r3"} or (
            alias and source_family.startswith("ordinary_"))
        r_only = family in {"onehot_r3", "ordinary_r3"} or (
            alias and (bool(bank_index.get("alias_r_only"))
                       or source_family.endswith("_r3")))
        if r_only:
            if str((bank_index.get("column_layout") or {}).get("kind")) != "per_field_r_blocks":
                raise ValueError("R-only bank requires column_layout=per_field_r_blocks")
        elif family not in {"onehot_rv", "ordinary_rv"} and not alias:
            raise ValueError(
                f"unsupported encoding_family: {bank_index.get('encoding_family')!r}"
            )

        snapshot = load_snapshot(snapshot_path)

        raw_fields = getattr(args, 'onehot_fields', None)
        snapshot_fields = set(str(field) for field in snapshot.get('fields', {}))
        field_idx = parse_field_idx(getattr(args, 'field_idx', None))
        selected_readout_ids: list[str] = []
        if raw_fields:
            wanted_list = [str(field).strip() for field in json.loads(raw_fields)
                           if str(field).strip()]
            wanted = set(wanted_list)
            readout_like = {field for field in wanted if "::" in field}
            missing = sorted(wanted - known_fields - readout_like)
            if missing:
                raise ValueError(f"one-hot fields absent from bank: {missing}")
            fields = [field for field in bank_fields if field in wanted]
            selected_readout_ids = [field for field in wanted_list if "::" in field]
        elif field_idx is not None:
            if len(set(field_idx)) != len(field_idx):
                raise ValueError(f"field_idx contains duplicate physical rows: {field_idx}")
            for row in field_idx:
                if row < 0 or row >= len(bank_fields):
                    raise ValueError(f"field_idx row out of range: {row}")
            fields = [bank_fields[row] for row in field_idx]
        else:
            fields = list(bank_fields)
        group_requested = bool(getattr(args, "group_fields", None)) or bool(
            getattr(args, "include_group_readout", False)) or bool(selected_readout_ids)
        if not fields and not group_requested:
            raise ValueError("one-hot field list is empty; refusing to recover FULL")
        missing_snapshot = sorted(set(fields) - snapshot_fields)
        if missing_snapshot:
            raise ValueError(f"one-hot fields absent from snapshot: {missing_snapshot}")
        train_split_ids = [str(pid) for pid in all_splits['train'].dropna().tolist()] if 'train' in all_splits else []
        if not train_split_ids:
            raise ValueError("one-hot fitting requires a non-empty train column in the split file")
        split_split_ids = []
        for column in ('train', 'val', 'test'):
            if column in all_splits:
                split_split_ids.extend(str(pid) for pid in all_splits[column].dropna().tolist())
        train_ids = list(dict.fromkeys(split_id_to_case_id(pid) for pid in train_split_ids))
        split_ids = list(dict.fromkeys(split_id_to_case_id(pid) for pid in split_split_ids))
        unknown = sorted((set(train_ids) | set(split_ids)) - set(snapshot.get('patients', [])))
        if unknown:
            raise ValueError(f"split patients absent from one-hot snapshot: {unknown[:20]}")
        if ordinary and "rare_threshold" not in bank_index:
            raise ValueError("ordinary bank lacks rare_threshold metadata (default 1 is explicit)")
        rare_threshold = int(bank_index.get("rare_threshold", 1 if ordinary else 5))
        if ordinary:
            from field_graph.ordinary_encoding import (
                fit_ordinary_encoder, ordinary_layout, ordinary_rows_from_encoder,
            )
            encoder = fit_ordinary_encoder(
                snapshot, train_ids, schema_ids=list(snapshot.get("patients", [])),
                fields=fields, rare_threshold=rare_threshold,
                r_only=r_only,
            )
            layout = ordinary_layout(encoder)
            rows = ordinary_rows_from_encoder(encoder, layout, snapshot, split_ids)
        else:
            encoder = fit_onehot_encoder(
                snapshot, train_ids, fields=fields, rare_threshold=rare_threshold,
                r_only=r_only, r_projection="three_state" if r_only else None,
            )
            assert_field_identity(snapshot, encoder, fields=fields)
            layout = onehot_r_layout(encoder) if r_only else onehot_rv_layout(encoder)
            rows, _gates = (
                onehot_r_rows_from_encoder(encoder, layout, snapshot, split_ids)
                if r_only else onehot_rows_from_encoder(encoder, layout, snapshot, split_ids)
            )
        encoder_order = [str(block["field"]) for block in encoder["fields"]]
        if encoder_order != list(fields):
            # the fitter follows snapshot order; a declared field_idx
            # order must be reflected in the actual matrix rows and identities.
            reorder = [encoder_order.index(field) for field in fields]
            rows = rows[:, reorder, :]
        readout_identity = None
        if (ordinary or alias) and (readout_meta or selected_readout_ids
                                    or getattr(args, "group_fields", None)
                                    or getattr(args, "include_group_readout", False)):
            from field_graph.patient_readout import (
                DEFAULT_GROUPS, fit_semantic_readout, semantic_readout_rows,
            )
            available_groups = list(dict.fromkeys(
                [str(value) for value in readout_meta.get("groups") or []]
                + list(DEFAULT_GROUPS)
            ))
            allowed_categories = ("D", "P", "M") if getattr(args, "allow_management_fields", False) else ("D", "P")
            # Full-cohort catalogue: column identity and categorical/member
            # vocabulary scan snapshot.patients; numeric stats still train-only.
            catalog_encoder = fit_semantic_readout(
                snapshot, train_ids, schema_ids=list(snapshot.get("patients", [])),
                groups=available_groups, categories=allowed_categories,
            )
            selected_groups = None
            selected_columns: list[str] = []
            if selected_readout_ids:
                selected_columns = list(selected_readout_ids)
            elif getattr(args, "group_fields", None):
                selected_groups = [value.strip() for value in str(args.group_fields).split(",") if value.strip()]
                unknown_groups = sorted(set(selected_groups) - set(available_groups))
                if unknown_groups:
                    raise ValueError(f"group fields absent from full readout catalogue: {unknown_groups}")
            elif getattr(args, "include_group_readout", False) or raw_fields is None:
                selected_groups = list(available_groups)
            catalog_columns = [str(column["id"]) for column in catalog_encoder["columns"]]
            catalog_by_id = {str(column["id"]): column for column in catalog_encoder["columns"]}
            if selected_columns:
                missing_columns = sorted(set(selected_columns) - set(catalog_by_id))
                if missing_columns:
                    raise ValueError(f"readout columns absent from full catalogue: {missing_columns}")
                keep_indices = [catalog_columns.index(column_id) for column_id in selected_columns]
            elif selected_groups:
                keep_indices = [index for index, column in enumerate(catalog_encoder["columns"])
                                if str(column["group"]) in set(selected_groups)]
            else:
                keep_indices = []
            if keep_indices:
                readout_encoder = {
                    **catalog_encoder,
                    "columns": [catalog_encoder["columns"][index] for index in keep_indices],
                    "n_columns": len(keep_indices),
                    "groups": sorted({str(catalog_encoder["columns"][index]["group"])
                                      for index in keep_indices}),
                }
                readout_out = semantic_readout_rows(
                    readout_encoder, snapshot, split_ids, r_only=r_only,
                )
                readout_rows = readout_out["rows"]
                if rows.shape[2] < readout_out["width"]:
                    pad = np.zeros((rows.shape[0], rows.shape[1], readout_out["width"] - rows.shape[2]),
                                   dtype=np.float32)
                    rows = np.concatenate([rows, pad], axis=2)
                elif readout_out["width"] < rows.shape[2]:
                    pad = np.zeros((readout_rows.shape[0], readout_rows.shape[1], rows.shape[2] - readout_out["width"]),
                                   dtype=np.float32)
                    readout_rows = np.concatenate([readout_rows, pad], axis=2)
                rows = np.concatenate([rows, readout_rows], axis=1)
                readout_identity = {
                    "groups": list(readout_encoder["groups"]),
                    "n_columns": int(readout_encoder["n_columns"]),
                    "width": int(readout_out["width"]),
                    "columns": [str(column["id"]) for column in readout_encoder["columns"]],
                    "categories": list(allowed_categories),
                    "fit_patient_n": len(train_ids),
                    "vocab_scope": readout_encoder.get("vocab_scope", "train_only"),
                    "n_train_patients": int(readout_encoder.get("n_train_patients", len(train_ids))),
                    "n_schema_patients": int(readout_encoder.get("n_schema_patients", len(snapshot.get("patients", [])))),
                    "schema_patient_n": int(readout_encoder.get("n_schema_patients", len(snapshot.get("patients", [])))),
                }
        args._onehot_feat_dim = int(rows.shape[2])
        args._onehot_num_tokens = int(rows.shape[1])
        args._onehot_actual_fields = list(fields)
        args._onehot_encoding_family = family
        args._onehot_has_v = not r_only
        args._onehot_readout = readout_identity

        train_case_ids = sorted(set(split_id_to_case_id(pid) for pid in train_split_ids))
        identity = {
            "fold": int(fold),
            "onehot_snapshot": str(snapshot_path),
            "encoding_family": family,
            "encoding": "type_wise" if ordinary else "onehot",
            "r_width": 1 if ordinary else 3,
            "r_states": (["observed", "no_valid_value"] if ordinary
                         else ["observed", "placeholder", "missing"]),
            "r_projection": ("binary_validity" if ordinary else "three_state") if r_only else "",
            "has_v_block": not r_only,
            "fields": list(fields),
            "n_fields": len(fields),
            "rare_threshold": int(rare_threshold),
            "fit_patient_ids": sorted(train_ids),
            "fit_patient_n": len(train_ids),
            "vocab_scope": (encoder.get("vocab_scope", "train_only") if ordinary else "train_only"),
            "n_train_patients": (int(encoder.get("n_train_patients", len(train_ids))) if ordinary else len(train_ids)),
            "n_schema_patients": (int(encoder.get("n_schema_patients", len(snapshot.get("patients", [])))) if ordinary else len(train_ids)),
            "schema_patient_n": (int(encoder.get("n_schema_patients", len(snapshot.get("patients", [])))) if ordinary else len(train_ids)),
            "train_split_n": len(train_split_ids),
            "train_case_ids": train_case_ids,
            "fit_equals_train_case_set": set(train_ids) == set(train_case_ids),
            "semantic_readout": readout_identity,
            "model_rows": int(rows.shape[1]),
            "model_width": int(rows.shape[2]),
        }
        identity_path = Path(args.results_dir) / "onehot_fit_fold{}.json".format(fold)
        identity_path.parent.mkdir(parents=True, exist_ok=True)
        identity_path.write_text(
            json.dumps(identity, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        args._onehot_fit_identity = identity
        if not identity["fit_equals_train_case_set"]:
            raise ValueError(
                "one-hot fit patient set must equal this fold's train case set; "
                f"see {identity_path}"
            )
        return {
            pid: rows[index]
            for index, pid in enumerate(split_ids)
        }

    def return_splits(self, args, csv_path, fold):
        r"""
        Create the train and val splits for the fold

        Args:
            - self
            - args : argspace.Namespace
            - csv_path : String
            - fold : Int

        Return:
            - datasets : tuple

        """

        assert csv_path
        self._validate_inventory_clinic_input(args)
        all_splits = pd.read_csv(csv_path)
        if self.fold_internal_binning:
            self._fit_fold_bins(all_splits, fold, args)
        onehot_rows = self._prepare_onehot_rows(args, all_splits, fold)
        if onehot_rows is not None:
            args._onehot_clinic_rows = onehot_rows
        else:
            args._onehot_clinic_rows = None
        print("Defining datasets...")
        train_split, scaler = self._get_split_from_df(args, all_splits=all_splits, split_key='train', fold=fold, scaler=None)
        val_split = self._get_split_from_df(args, all_splits=all_splits, split_key='val', fold=fold, scaler=scaler)
        test_split = self._get_split_from_df(args, all_splits=all_splits, split_key='test', fold=fold, scaler=scaler)

        args.omic_sizes = args.dataset_factory.omic_sizes
        datasets = (train_split, val_split, test_split)

        return datasets

    def _get_scaler(self, data):
        r"""
        Define the scaler for training dataset. Use the same scaler for validation set

        Args:
            - self
            - data : np.array

        Returns:
            - scaler : MinMaxScaler

        """
        scaler = MinMaxScaler(feature_range=(-1, 1)).fit(data)
        return scaler

    def _apply_scaler(self, data, scaler):
        r"""
        Given the datatype and a predefined scaler, apply it to the data

        Args:
            - self
            - data : np.array
            - scaler : MinMaxScaler

        Returns:
            - data : np.array """

        # find out which values are missing
        zero_mask = data == 0

        # transform data
        transformed = scaler.transform(data)
        data = transformed

        # rna -> put back in the zeros
        data[zero_mask] = 0.

        return data

    def _get_split_from_df(self, args, all_splits, split_key: str='train', fold = None, scaler=None, valid_cols=None):
        r"""
        Initialize SurvivalDataset object for the correct split and after normalizing the RNAseq data

        Args:
            - self
            - args: argspace.Namespace
            - all_splits: pd.DataFrame
            - split_key : String
            - fold : Int
            - scaler : MinMaxScaler
            - valid_cols : List

        Returns:
            - SurvivalDataset
            - Optional: scaler (MinMaxScaler)

        """

        if not scaler:
            scaler = {}
        split = all_splits[split_key]
        split = split.dropna().reset_index(drop=True)

        mask = self.label_data['case_id'].isin(split.tolist())
        df_metadata_slide = args.dataset_factory.label_data.loc[mask, :].reset_index(drop=True)

        omics_data_for_split = {}
        requires_rna = bool(args.dataset_factory.all_modalities)
        modality_keys = list(args.dataset_factory.all_modalities.keys()) or [None]
        clinical_data_for_split = None
        for key in modality_keys:

            if requires_rna:
                raw_data_df = args.dataset_factory.all_modalities[key]
                mask = raw_data_df.index.isin(split.tolist())
                filtered_df = raw_data_df[mask]
                filtered_df = filtered_df[~filtered_df.index.duplicated()] # drop duplicate case_ids
                filtered_df["temp_index"] = filtered_df.index
                filtered_df.reset_index(inplace=True, drop=True)
            else:
                filtered_df = pd.DataFrame()

            clinical_data_mask = self.clinical_data.case_id.isin(split.tolist())
            clinical_data_for_split = self.clinical_data[clinical_data_mask]
            clinical_data_for_split = clinical_data_for_split.set_index("case_id")
            clinical_data_for_split = clinical_data_for_split.replace(np.nan, "N/A")

            if requires_rna:
                # from metadata drop any cases that are not in filtered_df
                mask = [True if item in list(filtered_df["temp_index"]) else False for item in df_metadata_slide.case_id]
                df_metadata_slide = df_metadata_slide[mask]
                df_metadata_slide.reset_index(inplace=True, drop=True)

                mask = [True if item in list(filtered_df["temp_index"]) else False for item in clinical_data_for_split.index]
                clinical_data_for_split = clinical_data_for_split[mask]
                clinical_data_for_split = clinical_data_for_split[~clinical_data_for_split.index.duplicated(keep='first')]
            else:
                clinical_data_for_split = clinical_data_for_split[~clinical_data_for_split.index.duplicated(keep='first')]


            # normalize your df
            filtered_normed_df = None
            if not requires_rna:
                filtered_normed_df = filtered_df
            elif split_key in ["val", "test"]:

                # store the case_ids -> create a new df without case_ids
                case_ids = filtered_df["temp_index"]
                df_for_norm = filtered_df.drop(labels="temp_index", axis=1)

                # store original num_patients and num_feats
                num_patients = df_for_norm.shape[0]
                num_feats = df_for_norm.shape[1]
                columns = {}
                for i in range(num_feats):
                    columns[i] = df_for_norm.columns[i]

                # flatten the df into 1D array (make it a column vector)
                flat_df = np.expand_dims(df_for_norm.values.flatten(), 1)

                # get scaler
                scaler_for_data = scaler[key]

                # normalize
                normed_flat_df = self._apply_scaler(data = flat_df, scaler = scaler_for_data)

                # change 1D to 2D
                filtered_normed_df = pd.DataFrame(normed_flat_df.reshape([num_patients, num_feats]))

                # add in case_ids
                filtered_normed_df["temp_index"] = case_ids
                filtered_normed_df.rename(columns=columns, inplace=True)

            elif split_key == "train":

                # store the case_ids -> create a new df without case_ids

                case_ids = filtered_df["temp_index"]
                df_for_norm = filtered_df.drop(labels="temp_index", axis=1)

                # store original num_patients and num_feats
                num_patients = df_for_norm.shape[0]
                num_feats = df_for_norm.shape[1]
                columns = {}
                for i in range(num_feats):
                    columns[i] = df_for_norm.columns[i]

                # flatten the df into 1D array (make it a column vector)
                flat_df = df_for_norm.values.flatten().reshape(-1, 1)

                # get scaler
                scaler_for_data = self._get_scaler(flat_df)

                # normalize
                normed_flat_df = self._apply_scaler(data=flat_df, scaler= scaler_for_data)

                # change 1D to 2D
                filtered_normed_df = pd.DataFrame(normed_flat_df.reshape([num_patients, num_feats]))

                # add in case_ids
                filtered_normed_df["temp_index"] = case_ids
                filtered_normed_df.rename(columns=columns, inplace=True)

                # store scaler
                scaler[key] = scaler_for_data

            if key is not None:
                omics_data_for_split[key] = filtered_normed_df

        if clinical_data_for_split is None:
            clinical_data_for_split = self.clinical_data.iloc[0:0].set_index("case_id")

        if split_key == "train":
            sample=True
        elif split_key == "val":
            sample=False
        elif split_key == "test":
            sample=False

        split_dataset = SurvivalDataset(
            split_key=split_key,
            fold=fold,
            study_name=args.study,
            modality=args.modality,
            patient_dict=args.dataset_factory.patient_dict,
            metadata=df_metadata_slide,
            omics_data_dict=omics_data_for_split,
            data_dir=args.data_root_dir,  # os.path.join(args.data_root_dir, "{}_20x_features".format(args.combined_study)),
            clinic_dir=args.clinic_dir,
            gene_dir=args.gene_dir,
            num_classes=self.num_classes,
            label_col=self.label_col,
            censorship_var=self.censorship_var,
            valid_cols=valid_cols,
            is_training=split_key=='train',
            clinical_data=clinical_data_for_split,
            num_patches=self.num_patches,
            omic_names=self.omic_names,
            sample=sample,
            field_idx=parse_field_idx(getattr(args, 'field_idx', None)),
            clinic_rows=getattr(args, '_onehot_clinic_rows', None),
            )

        if split_key == "train":
            return split_dataset, scaler
        else:
            return split_dataset

    def __len__(self):
        return len(self.label_data)


def parse_field_idx(raw):
    """--field_idx '0,4,3' -> [0, 4, 3]；空/None -> None（用全行）。"""
    if raw in (None, ''):
        return None
    try:
        idx = [int(x) for x in str(raw).split(',') if x.strip()]
    except ValueError as exc:
        raise ValueError(f'field_idx must be comma-separated ints, got: {raw!r}') from exc
    return idx


class SurvivalDataset(Dataset):

    def __init__(self,
        split_key,
        fold,
        study_name,
        modality,
        patient_dict,
        metadata,
        omics_data_dict,
        data_dir,
        clinic_dir,
        gene_dir,
        num_classes,
        label_col="survival_months_DSS",
        censorship_var = "censorship_DSS",
        valid_cols=None,
        is_training=True,
        clinical_data=-1,
        num_patches=4000,
        omic_names=None,
        sample=True,
        field_idx=None,
        clinic_rows=None,
        ):

        super(SurvivalDataset, self).__init__()

        #---> self
        self.split_key = split_key
        self.fold = fold
        self.study_name = study_name
        self.modality = modality
        self.patient_dict = patient_dict
        self.metadata = metadata
        self.omics_data_dict = omics_data_dict
        self.data_dir = data_dir
        self.clinic_dir = clinic_dir
        self.gene_dir = gene_dir
        self.num_classes = num_classes
        self.label_col = label_col
        self.censorship_var = censorship_var
        self.valid_cols = valid_cols
        self.is_training = is_training
        self.clinical_data = clinical_data
        self.num_patches = num_patches
        self.omic_names = omic_names
        self.num_pathways = len(omic_names)
        self.field_idx = field_idx
        self.clinic_rows = clinic_rows
        self._feature_path_cache = {}
        self.sample = sample

        # for weighted sampling
        self.slide_cls_id_prep()

    def _get_valid_cols(self):
        r"""
        Getter method for the variable self.valid_cols
        """
        return self.valid_cols

    def slide_cls_id_prep(self):
        r"""
        For each class, find out how many slides do you have

        Args:
            - self

        Returns:
            - None

        """
        self.slide_cls_ids = [[] for _ in range(self.num_classes)]
        for i in range(self.num_classes):
            self.slide_cls_ids[i] = np.where(self.metadata['label'] == i)[0]


    def __getitem__(self, idx):
        label, event_time, c, slide_ids, clinical_data, case_id = self.get_data_to_return(idx)

        if self.modality == "survpgc_f":
            patch_features, mask = self._load_wsi_embs_from_path(self.data_dir, slide_ids)
            clinic_features, clinic_mask = self._load_clinic_embs_from_prompt(self.clinic_dir, slide_ids)
            gene_features = self._load_gene_embs_from_path(self.gene_dir, slide_ids)
            return (patch_features, gene_features, clinic_features, label, event_time, c, clinical_data, mask, clinic_mask)

        if self.modality == "survpc_f":
            patch_features, mask = self._load_wsi_embs_from_path(self.data_dir, slide_ids)
            clinic_features, clinic_mask = self._load_clinic_embs_from_prompt(self.clinic_dir, slide_ids)
            return (patch_features, clinic_features, label, event_time, c, clinical_data, mask, clinic_mask)

        if self.modality == "survpg_f":
            patch_features, mask = self._load_wsi_embs_from_path(self.data_dir, slide_ids)
            gene_features = self._load_gene_embs_from_path(self.gene_dir, slide_ids)
            return (patch_features, gene_features, label, event_time, c, clinical_data, mask)

        if self.modality == "survgc_f":
            clinic_features, clinic_mask = self._load_clinic_embs_from_prompt(self.clinic_dir, slide_ids)
            gene_features = self._load_gene_embs_from_path(self.gene_dir, slide_ids)
            return (torch.zeros((1, 1)), clinic_features, gene_features, label, event_time, c, clinical_data, clinic_mask)

        if self.modality == "survp_f":
            patch_features, mask = self._load_wsi_embs_from_path(self.data_dir, slide_ids)
            return (patch_features, mask, label, event_time, c, clinical_data)

        if self.modality == "survg_f":
            gene_features = self._load_gene_embs_from_path(self.gene_dir, slide_ids)
            return (gene_features, label, event_time, c, clinical_data)

        if self.modality in CLINIC_ONLY_MODALITIES:
            clinic_features, clinic_mask = self._load_clinic_embs_from_prompt(self.clinic_dir, slide_ids, case_id=case_id)
            return (torch.zeros((1,1)), clinic_features, label, event_time, c, clinical_data, clinic_mask)

        raise NotImplementedError('Model Type [%s] not implemented.' % self.modality)

    def get_data_to_return(self, idx):
        r"""
        Collect all metadata and slide data to return for this case ID

        Args:
            - idx : Int

        Returns:
            - label : torch.Tensor
            - event_time : torch.Tensor
            - c : torch.Tensor
            - slide_ids : List
            - clinical_data : tuple
            - case_id : String

        """
        case_id = self.metadata['case_id'][idx]
        label = torch.Tensor([self.metadata['disc_label'][idx]]) # disc
        event_time = torch.Tensor([self.metadata[self.label_col][idx]])
        c = torch.Tensor([self.metadata[self.censorship_var][idx]])
        slide_ids = self.patient_dict[case_id]
        clinical_data = self.get_clinical_data(case_id)

        return label, event_time, c, slide_ids, clinical_data, case_id

    def _load_wsi_embs_from_path(self, data_dir, slide_ids):
        """
        Load all the patch embeddings from a list a slide IDs.

        Args:
            - self
            - data_dir : String
            - slide_ids : List

        Returns:
            - patch_features : torch.Tensor
            - mask : torch.Tensor

        """
        if not data_dir:
            raise FileNotFoundError("data_dir is required for WSI-using modalities")
        patch_features = []
        # load all slide_ids corresponding for the patient
        for slide_id in slide_ids:
            wsi_path = os.path.join(data_dir, '{}.pt'.format(slide_id.rstrip('.svs')))
            wsi_bag = torch.load(wsi_path)
            patch_features.append(wsi_bag)
        patch_features = torch.cat(patch_features, dim=0)

        if self.sample:
            max_patches = self.num_patches

            n_samples = min(patch_features.shape[0], max_patches)
            idx = np.sort(np.random.choice(patch_features.shape[0], n_samples, replace=False))
            idx = torch.as_tensor(idx, dtype=torch.long)
            patch_features = patch_features[idx, :]

            # make a mask
            if n_samples == max_patches:
                # sampled the max num patches, so keep all of them
                mask = torch.zeros([max_patches])
            else:
                # sampled fewer than max, so zero pad and add mask
                original = patch_features.shape[0]
                how_many_to_add = max_patches - original
                zeros = torch.zeros([how_many_to_add, patch_features.shape[1]])
                patch_features = torch.concat([patch_features, zeros], dim=0)
                mask = torch.concat([torch.zeros([original]), torch.ones([how_many_to_add])])

        else:
            mask = torch.ones([1])

        return patch_features, mask


    def _load_gene_embs_from_path(self, gene_dir, slide_ids):
        if not gene_dir:
            raise FileNotFoundError("gene_dir is required for gene-using modalities")
        case_id = slide_ids[0][0:12]
        feature_path = self._resolve_case_feature_path(gene_dir, case_id)
        gene_features = torch.load(feature_path)

        return gene_features


    def _load_clinic_embs_from_prompt(self, clinic_dir, slide_ids, case_id=None):
        """
        Load all the clinical prompt embeddings from a list a slide IDs.

        Args:
            - self
            - clinic_dir : String
            - slide_ids : List

        Returns:
            - clinic_features : torch.Tensor

        """
        if case_id is None:
            case_id = slide_ids[0][0:12]
        if self.clinic_rows is not None:
            if case_id not in self.clinic_rows:
                raise KeyError(f"training-side one-hot rows lack patient {case_id}")
            matrix = torch.as_tensor(self.clinic_rows[case_id], dtype=torch.float32)
            clinic_mask = torch.ones(matrix.shape[0], dtype=torch.bool)
            return matrix, clinic_mask
        feature_path = self._resolve_case_feature_path(clinic_dir, case_id)
        payload = torch.load(feature_path, map_location="cpu")
        clinic_features = _as_clinic_matrix(payload)
        clinic_mask = None
        if isinstance(payload, dict):
            clinic_mask = payload.get("mask")
        if clinic_mask is None:
            # One-hot inventory banks keep the R block present on every row;
            # missing V is an in-row gate, not a missing clinic token.
            clinic_mask = torch.ones(clinic_features.shape[0], dtype=torch.bool)
        else:
            clinic_mask = torch.as_tensor(clinic_mask).bool().reshape(-1)
            if clinic_mask.numel() != clinic_features.shape[0]:
                raise ValueError(
                    f"clinic mask length {clinic_mask.numel()} != matrix rows "
                    f"{clinic_features.shape[0]}: {feature_path}"
                )
        if self.field_idx is not None:
            # 训练时索引(2026-10-13 拍板):bank 行按位号选列,不物化切片文件。
            rows = list(self.field_idx)
            clinic_features = clinic_features[rows]
            clinic_mask = clinic_mask[rows]

        return clinic_features, clinic_mask

    def _resolve_case_feature_path(self, feature_dir, case_id):
        cache_key = str(feature_dir)
        if cache_key not in self._feature_path_cache:
            self._feature_path_cache[cache_key] = build_case_feature_index(feature_dir)

        feature_path = resolve_case_feature_path(
            feature_dir,
            case_id,
            case_index=self._feature_path_cache[cache_key],
        )
        if feature_path is None:
            raise FileNotFoundError(
                f"No case feature file found for case_id '{case_id}' under '{feature_dir}'. "
                "Expected either '<case_id>.pt' or a filename containing the TCGA case id."
            )
        return str(feature_path)

    def get_clinical_data(self, case_id):
        """
        Load all the patch embeddings from a list a slide IDs.

        Args:
            - data_dir : String
            - slide_ids : List

        Returns:
            - patch_features : torch.Tensor
            - mask : torch.Tensor

        """
        try:
            stage = self.clinical_data.loc[case_id, "stage"]
        except:
            stage = "N/A"

        try:
            grade = self.clinical_data.loc[case_id, "grade"]
        except:
            grade = "N/A"

        try:
            subtype = self.clinical_data.loc[case_id, "subtype"]
        except:
            subtype = "N/A"

        clinical_data = (stage, grade, subtype)
        return clinical_data

    def getlabel(self, idx):
        r"""
        Use the metadata for this dataset to return the survival label for the case

        Args:
            - idx : Int

        Returns:
            - label : Int

        """
        label = self.metadata['label'][idx]
        return label

    def __len__(self):
        return len(self.metadata)
