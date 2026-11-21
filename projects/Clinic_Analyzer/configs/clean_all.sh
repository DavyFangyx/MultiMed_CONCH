#!/bin/bash
# clean_all.sh — 一键清理 configs 下所有实验的状态目录内容
# 覆盖范围:
#   1. configs 顶层 (旧 encode_eval 实验) 的 done/failed/queue/running
#   2. 各个实验组下的 done/failed/queue/running:
#      univariate / greedy / A_manual / E2_selection
# 说明:
#   - 只清空状态目录里的文件 (.conf / .err 等)，目录本身保留
#   - 不碰 defaults.conf、presets.sh、z_exp_gen
# 用法:
#   bash Clinic_Analyzer/configs/clean_all.sh            # 直接清理
#   bash Clinic_Analyzer/configs/clean_all.sh --dry-run  # 只预览不删除
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"

# 实验组：空字符串代表 configs 顶层
EXPERIMENTS=("" "univariate" "greedy" "A_manual" "E2_selection")
STATUS_DIRS=("done" "failed" "queue" "running")

DRY_RUN=0
if [ "$#" -gt 0 ] && [ "$1" = "--dry-run" ]; then
    DRY_RUN=1
    echo "== DRY RUN：只预览，不删除 =="
fi

TOTAL_FILES=0
TOTAL_DIRS=0

for exp in "${EXPERIMENTS[@]}"; do
    for status in "${STATUS_DIRS[@]}"; do
        dir="$SCRIPT_DIR/${exp:+$exp/}$status"
        [ -d "$dir" ] || continue
        count=$(find "$dir" -maxdepth 1 -type f | wc -l)
        if [ "$count" -gt 0 ]; then
            echo "清理: ${exp:-<顶层>}/$status ($count 个文件)"
            if [ "$DRY_RUN" -eq 0 ]; then
                find "$dir" -maxdepth 1 -type f -delete
            fi
            TOTAL_FILES=$((TOTAL_FILES + count))
            TOTAL_DIRS=$((TOTAL_DIRS + 1))
        fi
    done
done

if [ "$DRY_RUN" -eq 1 ]; then
    echo "== 预览结束：共 $TOTAL_FILES 个文件待删除，分布在 $TOTAL_DIRS 个状态目录 =="
elif [ "$TOTAL_FILES" -eq 0 ]; then
    echo "已全部清理干净，无需删除任何文件"
else
    echo "== 清理完成：共删除 $TOTAL_FILES 个文件（$TOTAL_DIRS 个状态目录）=="
fi
