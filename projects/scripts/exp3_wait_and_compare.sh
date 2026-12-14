#!/bin/bash
# exp3 固定臂训练完成后自动执行正式 compare(2000 次 bootstrap)并写完成标记。
set -euo pipefail
cd /data/fangyuxuan/projects/medical_dl/trident_project/CONCH-main/projects
QUEUE_ROOT=Clinic_Analyzer/configs/exp3_fixed
PY=/data/fangyuxuan/miniconda3/envs/SurvPGC/bin/python

echo "[watcher] start $(date +'%F %T')"
while :; do
  q=$(ls "$QUEUE_ROOT/queue/" 2>/dev/null | wc -l)
  r=$(ls "$QUEUE_ROOT/running/" 2>/dev/null | wc -l)
  d=$(ls "$QUEUE_ROOT/done/" 2>/dev/null | wc -l)
  f=$(ls "$QUEUE_ROOT/failed/" 2>/dev/null | wc -l)
  echo "[watcher] $(date +'%F %T') queue=$q running=$r done=$d failed=$f"
  if [ "$q" -eq 0 ] && [ "$r" -eq 0 ]; then
    echo "[watcher] queue drained: done=$d failed=$f"
    break
  fi
  sleep 120
done

echo "[watcher] running final compare..."
PYTHONPATH=src:scripts "$PY" scripts/exp3_compare.py \
  --n-bootstrap 2000 --out results/exp3_compare_20261204 \
  > results/exp3_compare_20261204/compare.stdout.log 2>&1 || {
    echo "[watcher] compare failed; see log"
    echo "FAILED $(date +'%F %T')" > results/exp3_compare_20261204/COMPARE_FAILED
    exit 1
  }
echo "[watcher] compare complete $(date +'%F %T')"
echo "DONE $(date +'%F %T')" > results/exp3_compare_20261204/COMPARE_DONE
"$PY" - <<'PY'
import json
summary = json.load(open('results/exp3_compare_20261204/summary.json'))
print(json.dumps({
    "n_rows": summary["n_rows"],
    "n_stored_c_mismatch": summary["n_stored_c_mismatch"],
    "verdict_counts": summary["verdict_counts"],
}, ensure_ascii=False, indent=2))
PY
