#!/bin/bash
# run.sh — 唯一执行入口（单跑 / 批量都走这里）
# 实际训练走 evaluate.py：clinic_dir 解析 study/scheme，config 快照负责其余参数。
set -euo pipefail

# 原生数学线程池封顶（2026-10-17，同 SurvPGC bg.sh 口径）：不设限时 OpenBLAS/torch
# 默认按全机逻辑核数开线程（本机 96 核 → 单 conf 实测 ~190 线程 / ~1500% CPU，
# 小矩阵 GEMM 空转抖动，批量并发时挤爆整机）。小模型 conf 用 2 线程足够。
export OMP_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export BLIS_NUM_THREADS=1

if [ "$#" -lt 1 ]; then
    echo "usage: bash run.sh <config.conf>"
    exit 2
fi

CONFIG_INPUT="$1"

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR"

if [ ! -f "$CONFIG_INPUT" ]; then
    echo "[run.sh] config not found: $CONFIG_INPUT"
    exit 2
fi

CONFIG_ABS="$(cd "$(dirname "$CONFIG_INPUT")" && pwd)/$(basename "$CONFIG_INPUT")"

# shellcheck disable=SC1091
source "$SCRIPT_DIR/configs/defaults.conf"
# shellcheck disable=SC1090
source "$CONFIG_ABS"
# shellcheck disable=SC1091
source "$SCRIPT_DIR/configs/presets.sh"
: "${EXP_GROUP:?EXP_GROUP is required in config}"
: "${RUN_NAME:?RUN_NAME is required in config}"
: "${PRESET:?PRESET is required in config}"
activate_conda_if_needed() {
    if [ -z "${CONDA_ENV_NAME:-}" ] || [ "${CONDA_ENV_NAME}" = "无" ] || [ "${CONDA_ENV_NAME}" = "none" ]; then
        return 0
    fi

    if ! command -v conda >/dev/null 2>&1; then
        echo "[run.sh] conda not found, but CONDA_ENV_NAME=$CONDA_ENV_NAME was requested" >&2
        exit 2
    fi

    # shellcheck disable=SC1090
    eval "$(conda shell.bash hook)"
    conda activate "$CONDA_ENV_NAME"
}

require_command() {
    local exe_name="$1"
    if ! command -v "$exe_name" >/dev/null 2>&1; then
        echo "[run.sh] executable not found in PATH: $exe_name" >&2
        exit 2
    fi
}

resolve_path_or_default() {
    local current_value="$1"
    local default_value="$2"
    if [ -n "$current_value" ]; then
        printf '%s
' "$current_value"
    else
        printf '%s
' "$default_value"
    fi
}

require_path() {
    local target_path="$1"
    local description="$2"
    if [ ! -e "$target_path" ]; then
        echo "[run.sh] missing ${description}: $target_path" >&2
        exit 2
    fi
}

infer_wsi_encoding_dim() {
    local data_root_dir="$1"
    local python_bin="$2"
    "$python_bin" -c '
import glob
import os
import sys
import torch

data_root_dir = sys.argv[1]
pt_files = sorted(glob.glob(os.path.join(data_root_dir, "*.pt")))
if not pt_files:
    raise FileNotFoundError(f"No .pt files found under {data_root_dir}")

sample = torch.load(pt_files[0], map_location="cpu")
if sample.ndim < 2:
    raise ValueError(f"Expected WSI embedding tensor with ndim >= 2, got shape {tuple(sample.shape)} from {pt_files[0]}")

print(int(sample.shape[-1]))
' "$data_root_dir"
}
write_effective_config() {
    local out_file="$1"
    local key
    local tracked_keys=(
        CONDA_ENV_NAME
        PYTHON_BIN
        EXP_GROUP
        RUN_NAME
        PRESET
        MODEL
        RESULTS_SUBDIR
        RESULTS_BASE
        STUDY
        TASK
        N_CLASSES
        TESTING
        WHICH_SPLITS
        WSI_EXPERIMENT
        GENE_EXPERIMENT
        CLINIC_EXPERIMENT
        TYPE_OF_PATH
        SURVPGC_ROOT
        CLINIC_OUTPUT_ROOT
        LABEL_FILE_PATH
        OMICS_DIR_PATH
        DATA_ROOT_DIR_PATH
        CLINIC_DIR_PATH
        GENE_DIR_PATH
        SPLIT_DIR_PATH
        CLINICAL_FILE
        CLINICAL_FILE_PATH
        FIELD_TEMPLATE
        FIELD_GREEDY
        FIELD_FULL
        FIELD_JOINT
        BANK_FP
        ONEHOT_SNAPSHOT
        ONEHOT_FIELDS
        FIXED_FINAL_EPOCH
        TASK_ID
        POOL_ID
        STRATEGY_ID
        NUM_PATCHES
        LABEL_COL
        WSI_PROJECTION_DIM
        ENCODING_LAYER_1_DIM
        ENCODING_LAYER_2_DIM
        ENCODER_DROPOUT
        SINGLE_MODEL_SIZE
        ENCODING_DIM
        K
        K_START
        K_END
        MAX_EPOCHS
        LR
        SEED
        OPT
        REG_TYPE
        WEIGHTED_SAMPLE
        BATCH_SIZE
        BAG_LOSS
        ALPHA_SURV
        BETA_SURV
        REG
        LR_SCHEDULER
        WARMUP_EPOCHS
        WANDB_MODE
        WANDB_PROJECT
        WANDB_ENTITY
        RETURN_ATTN
        HGCN_CLINIC_SCHEME
        HGCN_MAX_EPOCHS
        HGCN_LR
        HGCN_BATCH_SIZE
        HGCN_OPT
        HGCN_REG
        LABEL_FILE
        OMICS_DIR
        DATA_ROOT_DIR
        CLINIC_DIR
        GENE_DIR
        SPLIT_DIR
        CUDA_VISIBLE_DEVICES
    )

    {
        echo "# merged from configs/defaults.conf + $CONFIG_ABS + configs/presets.sh"
        for key in "${tracked_keys[@]}"; do
            if [ "${!key+x}" = x ]; then
                printf '%s=%q
' "$key" "${!key}"
            fi
        done

        printf 'EXTRA_ARGS=('
        if [ "${#EXTRA_ARGS[@]}" -gt 0 ]; then
            local arg
            for arg in "${EXTRA_ARGS[@]}"; do
                printf ' %q' "$arg"
            done
            printf ' '
        fi
        printf ')
'
    } > "$out_file"
}

append_bool_flag() {
    local var_name="$1"
    local flag_name="$2"
    if [ "${!var_name}" = "true" ]; then
        cmd+=("$flag_name")
    fi
}
activate_conda_if_needed
require_command "$PYTHON_BIN"

STUDY_SUBTYPE="${STUDY#tcga_}"
SURVPGC_ROOT="${SURVPGC_ROOT:-../../../../SurvPGC_github_init}"
CLINIC_OUTPUT_ROOT="${CLINIC_OUTPUT_ROOT:-$(cd "$SCRIPT_DIR/.." && pwd)/outputs}"
ANALYZER_DATA_ROOT="${ANALYZER_DATA_ROOT:-$SCRIPT_DIR/data}"
CLINIC_DISPLAY_NAME="$("$PYTHON_BIN" -c 'from dataset_deployment.registry import get_dataset_config; import sys; print(get_dataset_config(sys.argv[1]).display_name)' "$STUDY")"
if [ -z "${CLINIC_DISPLAY_NAME}" ]; then
    echo "[run.sh] failed to resolve display_name for study=$STUDY" >&2
    exit 2
fi
# label / clinical / splits 仅本地（2026-10-06 解耦：PGC 回退已删，缺失即报错）
DEFAULT_LABEL_FILE="$ANALYZER_DATA_ROOT/datasets_csv/metadata/${STUDY}.csv"
DEFAULT_CLINICAL_FILE="$ANALYZER_DATA_ROOT/datasets_csv/clinical_data/${STUDY}_clinical.csv"
DEFAULT_SPLIT_DIR="$ANALYZER_DATA_ROOT/splits/${WHICH_SPLITS}/${STUDY}"
LABEL_FILE="$(resolve_path_or_default "${LABEL_FILE_PATH}" "$DEFAULT_LABEL_FILE")"
OMICS_DIR="$(resolve_path_or_default "${OMICS_DIR_PATH}" "$SURVPGC_ROOT/datasets_csv/raw_rna_data/${TYPE_OF_PATH}/${STUDY_SUBTYPE}")"
DATA_ROOT_DIR="$(resolve_path_or_default "${DATA_ROOT_DIR_PATH}" "$SURVPGC_ROOT/SurvPGC_Workspace/${STUDY}/P/${WSI_EXPERIMENT}")"
CLINIC_DIR="$(resolve_path_or_default "${CLINIC_DIR_PATH}" "$CLINIC_OUTPUT_ROOT/${CLINIC_DISPLAY_NAME}/field_bank/${CLINIC_EXPERIMENT}/embeddings/pt")"
GENE_DIR="$(resolve_path_or_default "${GENE_DIR_PATH}" "$SURVPGC_ROOT/SurvPGC_Workspace/${STUDY}/G/${GENE_EXPERIMENT}")"
CLINICAL_FILE="$(resolve_path_or_default "${CLINICAL_FILE_PATH}" "$DEFAULT_CLINICAL_FILE")"
SPLIT_DIR="$(resolve_path_or_default "${SPLIT_DIR_PATH}" "$DEFAULT_SPLIT_DIR")"
EXTRA_ARGS=()
apply_preset "$PRESET"

: "${MODEL:?preset did not set MODEL}"
: "${RESULTS_SUBDIR:?preset did not set RESULTS_SUBDIR}"

if [ -z "${RESULTS_BASE}" ] || [ "${RESULTS_BASE}" = "./results" ]; then
    RESULTS_BASE="$(cd "$SCRIPT_DIR/.." && pwd)/results"
fi
OUT_DIR="${RESULTS_BASE}/${EXP_GROUP}/${RUN_NAME}/${RESULTS_SUBDIR}"
mkdir -p "$OUT_DIR"

if [ -f "$OUT_DIR/.done" ]; then
    echo "[SKIP] already done: $OUT_DIR"
    exit 0
fi

CLINIC_ONLY=0
case "$MODEL" in
    mlp_clinic_mean|mlp_clinic_flatten|snn_clinic_mean|snn_clinic_flatten|clinic_cox)
        CLINIC_ONLY=1
        ;;
esac

# HGCN reads pkl modality dirs (kimianet WSI / msigdb gene / HGCN_clinic bundle);
# it needs no omics csv and no WSI dim inference.
HGCN_MODEL=0
if [ "$MODEL" = "hgcn" ]; then
    HGCN_MODEL=1
    DATA_ROOT_DIR="$(resolve_path_or_default "${DATA_ROOT_DIR_PATH}" "$SURVPGC_ROOT/SurvPGC_Workspace/hgcn data/${STUDY}/P/kimianet")"
    GENE_DIR="$(resolve_path_or_default "${GENE_DIR_PATH}" "$SURVPGC_ROOT/SurvPGC_Workspace/hgcn data/${STUDY}/G/msigdb_gsea_families")"
    CLINIC_DIR="$(resolve_path_or_default "${CLINIC_DIR_PATH}" "$CLINIC_OUTPUT_ROOT/${CLINIC_DISPLAY_NAME}/A_manual/HGCN_clinic/${HGCN_CLINIC_SCHEME:-L0}")"
fi

require_path "$SPLIT_DIR" "split_dir"
require_path "$LABEL_FILE" "label_file"
require_path "$CLINICAL_FILE" "clinical_file"
require_path "$CLINIC_DIR" "clinic_dir"
if [ "$CLINIC_ONLY" -eq 0 ]; then
    require_path "$DATA_ROOT_DIR" "data_root_dir"
    require_path "$GENE_DIR" "gene_dir"
    if [ "$HGCN_MODEL" -eq 0 ]; then
        require_path "$OMICS_DIR" "omics_dir"
        INFERRED_WSI_DIM="$(infer_wsi_encoding_dim "$DATA_ROOT_DIR" "$PYTHON_BIN")"
        if [ -z "${ENCODING_DIM:-}" ] || [ "$ENCODING_DIM" = "auto" ]; then
            ENCODING_DIM="$INFERRED_WSI_DIM"
        elif [ "$ENCODING_DIM" != "$INFERRED_WSI_DIM" ]; then
            echo "[run.sh] override ENCODING_DIM from $ENCODING_DIM to inferred $INFERRED_WSI_DIM for $DATA_ROOT_DIR"
            ENCODING_DIM="$INFERRED_WSI_DIM"
        fi
    fi
else
    OMICS_DIR=""
    DATA_ROOT_DIR=""
    GENE_DIR=""
fi
cp "$CONFIG_ABS" "$OUT_DIR/config.snapshot"
git -C "$SCRIPT_DIR" rev-parse HEAD > "$OUT_DIR/git.sha" 2>/dev/null || echo "n/a" > "$OUT_DIR/git.sha"
date +'%F %T %z' > "$OUT_DIR/started_at"
write_effective_config "$OUT_DIR/effective_config.txt"

cmd=(
    "$PYTHON_BIN" -u evaluate.py
    --clinic_dir "$CLINIC_DIR"
    --modality "$MODEL"
    --exp_group "$EXP_GROUP"
    --run_name "$RUN_NAME"
    --study "$STUDY"
    --task "$TASK"
    --n_classes "$N_CLASSES"
    --results_dir "$RESULTS_BASE"
    --type_of_path "$TYPE_OF_PATH"
    --label_file "$LABEL_FILE"
    --clinical_file "$CLINICAL_FILE"
    --num_patches "$NUM_PATCHES"
    --label_col "$LABEL_COL"
    --wsi_projection_dim "$WSI_PROJECTION_DIM"
    --encoding_layer_1_dim "$ENCODING_LAYER_1_DIM"
    --encoding_layer_2_dim "$ENCODING_LAYER_2_DIM"
    --encoder_dropout "$ENCODER_DROPOUT"
    --single_model_size "$SINGLE_MODEL_SIZE"
    --k "$K"
    --k_start "$K_START"
    --k_end "$K_END"
    --split_dir "$SPLIT_DIR"
    --which_splits "$WHICH_SPLITS"
    --max_epochs "$MAX_EPOCHS"
    --lr "$LR"
    --seed "$SEED"
    --opt "$OPT"
    --reg_type "$REG_TYPE"
    --batch_size "$BATCH_SIZE"
    --bag_loss "$BAG_LOSS"
    --alpha_surv "$ALPHA_SURV"
    --beta_surv "$BETA_SURV"
    --reg "$REG"
    --lr_scheduler "$LR_SCHEDULER"
    --warmup_epochs "$WARMUP_EPOCHS"
    --wandb_mode "$WANDB_MODE"
    --wandb_project "$WANDB_PROJECT"
    --encoding_dim "$ENCODING_DIM"
    "${EXTRA_ARGS[@]}"
)

if [ -n "${DATA_ROOT_DIR}" ]; then
    cmd+=(--data_root_dir "$DATA_ROOT_DIR")
fi
if [ -n "${OMICS_DIR}" ]; then
    cmd+=(--omics_dir "$OMICS_DIR")
fi
if [ -n "${GENE_DIR}" ]; then
    cmd+=(--gene_dir "$GENE_DIR")
fi
if [ -n "${WANDB_ENTITY}" ]; then
    cmd+=(--wandb_entity "$WANDB_ENTITY")
fi
if [ -n "${FIELD_TEMPLATE}" ]; then
    cmd+=(--field_template "$FIELD_TEMPLATE")
fi
if [ -n "${FIELD_GREEDY}" ]; then
    cmd+=(--field_greedy "$FIELD_GREEDY")
fi
if [ -n "${FIELD_FULL}" ]; then
    cmd+=(--field_full)
fi
if [ -n "${FIELD_JOINT}" ]; then
    cmd+=(--field_joint)
fi
if [ -n "${BANK_FP}" ]; then
    cmd+=(--bank_fp "$BANK_FP")
fi
if [ -n "${ONEHOT_SNAPSHOT:-}" ]; then
    cmd+=(--onehot_snapshot "$ONEHOT_SNAPSHOT")
fi
if [ -n "${ONEHOT_FIELDS:-}" ]; then
    cmd+=(--onehot_fields "$ONEHOT_FIELDS")
fi
if [ "${FIXED_FINAL_EPOCH:-0}" = "1" ]; then
    cmd+=(--fixed_final_epoch)
fi

append_bool_flag TESTING --testing
append_bool_flag WEIGHTED_SAMPLE --weighted_sample

if [ "${RETURN_ATTN}" = "true" ]; then
    cmd+=(--return_attn True)
fi

CMD_LINE="$(printf '%q ' "${cmd[@]}")"
CMD_LINE="${CMD_LINE% }"

{
    echo "[CMD] $CMD_LINE"
    if [ "$CLINIC_ONLY" -eq 0 ]; then
        echo "[WSI] data_root_dir=$DATA_ROOT_DIR encoding_dim=$ENCODING_DIM"
    else
        echo "[CLINIC-ONLY] label_file=$LABEL_FILE split_dir=$SPLIT_DIR"
    fi
    echo "[CLINIC] clinic_dir=$CLINIC_DIR"
    echo "============================================================"
    "${cmd[@]}"
} 2>&1 | tee "$OUT_DIR/run.log"
status=${PIPESTATUS[0]}

date +'%F %T %z' > "$OUT_DIR/ended_at"

if [ "$status" -eq 0 ]; then
    touch "$OUT_DIR/.done"
    echo "[DONE] ${EXP_GROUP}/${RUN_NAME}/${RESULTS_SUBDIR}"
    exit 0
fi

echo "[FAIL] ${EXP_GROUP}/${RUN_NAME}/${RESULTS_SUBDIR} exit=$status"
exit "$status"
