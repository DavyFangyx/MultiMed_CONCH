from __future__ import print_function, division
from cProfile import label
import os
import pdb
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

        #---> create discrete labels
        self._discretize_survival_months(eps, uncensored_df)

        #---> get patient info, labels, and metada
        self._get_patient_dict()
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

        label_dict = {}
        key_count = 0
        for i in range(len(self.bins)-1):
            for c in [0, 1]:
                label_dict.update({(i, c):key_count})
                key_count+=1

        for i in self.label_data.index:
            key = self.label_data.loc[i, 'label']
            self.label_data.at[i, 'disc_label'] = key
            censorship = self.label_data.loc[i, self.censorship_var]
            key = (key, int(censorship))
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
        all_splits = pd.read_csv(csv_path)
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
            clinic_features = self._load_clinic_embs_from_prompt(self.clinic_dir, slide_ids)
            gene_features = self._load_gene_embs_from_path(self.gene_dir, slide_ids)
            return (patch_features, gene_features, clinic_features, label, event_time, c, clinical_data, mask)

        if self.modality == "survpc_f":
            patch_features, mask = self._load_wsi_embs_from_path(self.data_dir, slide_ids)
            clinic_features = self._load_clinic_embs_from_prompt(self.clinic_dir, slide_ids)
            return (patch_features, clinic_features, label, event_time, c, clinical_data, mask)

        if self.modality == "survpg_f":
            patch_features, mask = self._load_wsi_embs_from_path(self.data_dir, slide_ids)
            gene_features = self._load_gene_embs_from_path(self.gene_dir, slide_ids)
            return (patch_features, gene_features, label, event_time, c, clinical_data, mask)

        if self.modality == "survgc_f":
            clinic_features = self._load_clinic_embs_from_prompt(self.clinic_dir, slide_ids)
            gene_features = self._load_gene_embs_from_path(self.gene_dir, slide_ids)
            return (torch.zeros((1, 1)), clinic_features, gene_features, label, event_time, c, clinical_data)

        if self.modality == "survp_f":
            patch_features, mask = self._load_wsi_embs_from_path(self.data_dir, slide_ids)
            return (patch_features, mask, label, event_time, c, clinical_data)

        if self.modality == "survg_f":
            gene_features = self._load_gene_embs_from_path(self.gene_dir, slide_ids)
            return (gene_features, label, event_time, c, clinical_data)

        if self.modality in CLINIC_ONLY_MODALITIES:
            clinic_features = self._load_clinic_embs_from_prompt(self.clinic_dir, slide_ids, case_id=case_id)
            return (torch.zeros((1,1)), clinic_features, label, event_time, c, clinical_data)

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
        feature_path = self._resolve_case_feature_path(clinic_dir, case_id)
        clinic_features = _as_clinic_matrix(torch.load(feature_path, map_location="cpu"))
        if self.field_idx is not None:
            # 训练时索引(2026-10-13 拍板):bank 行按位号选列,不物化切片文件。
            clinic_features = clinic_features[list(self.field_idx)]

        return clinic_features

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
