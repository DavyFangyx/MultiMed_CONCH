# configs/presets.sh
# 定义 apply_preset <preset_name>：
#   - 设置 MODEL（传给 evaluate.py 的 --modality）
#   - 设置 RESULTS_SUBDIR（结果目录最后一段，必须 == 模态名，与 cindex.py 的
#     out_dir = RESULTS_BASE/EXP_GROUP/RUN_NAME/{modality} 对齐）
#   - 设置 EXTRA_ARGS 数组（追加到命令末尾）
# 只收录 Clinic_Analyzer/evaluate.py::ANALYZER_MODALITIES 的全部模态(2026-10-15 补 survpc_f)；
# 2026-10-13 重构期间误删后重建（决策依据：run.sh 无条件 source 且 apply_preset 为必需函数）。

apply_preset() {
    local preset="$1"

    EXTRA_ARGS=()
    RESULTS_SUBDIR=""

    case "$preset" in
        # ========== 单模态 C ==========
        mlp_clinic_mean)
            MODEL="mlp_clinic_mean"
            RESULTS_SUBDIR="$MODEL"
            ;;
        mlp_clinic_flatten)
            MODEL="mlp_clinic_flatten"
            RESULTS_SUBDIR="$MODEL"
            ;;
        snn_clinic_mean)
            MODEL="snn_clinic_mean"
            RESULTS_SUBDIR="$MODEL"
            ;;
        snn_clinic_flatten)
            MODEL="snn_clinic_flatten"
            RESULTS_SUBDIR="$MODEL"
            ;;
        clinic_cox)
            MODEL="clinic_cox"
            BAG_LOSS="cox_surv"
            RESULTS_SUBDIR="$MODEL"
            ;;

        # ========== 多模态（Test_5 5M_2b 的 survgc_f / survpc_f / survpgc_f）==========
        survpgc_f)
            MODEL="survpgc_f"
            RESULTS_SUBDIR="$MODEL"
            ;;
        survpg_f)
            MODEL="survpg_f"
            RESULTS_SUBDIR="$MODEL"
            ;;
        survpc_f)
            MODEL="survpc_f"
            RESULTS_SUBDIR="$MODEL"
            ;;
        survgc_f)
            MODEL="survgc_f"
            RESULTS_SUBDIR="$MODEL"
            ;;
        survp_f)
            MODEL="survp_f"
            RESULTS_SUBDIR="$MODEL"
            ;;
        survg_f)
            MODEL="survg_f"
            RESULTS_SUBDIR="$MODEL"
            ;;

        # ========== HGCN（图节点 pkl 模态，BATCH_SIZE 固定 32）==========
        hgcn)
            MODEL="hgcn"
            RESULTS_SUBDIR="$MODEL"
            BATCH_SIZE=32
            ;;

        *)
            echo "[presets.sh] Unknown preset: $preset" >&2
            exit 2
            ;;
    esac
}
