#!/bin/bash
# Remaining stitching pipeline; detached so it survives an editor disconnect.
cd /workspace/nndl-xai
export HF_HOME=/workspace/.cache/huggingface HF_HUB_OFFLINE=1
log() { echo "$(date -u +%FT%TZ) $*" >> results/logs/run_rest.log; }
log "waiting for answer-position collection"
until grep -q "^done" results/logs/stitch_generic_answer.log; do
  if grep -q -E "Traceback" results/logs/stitch_generic_answer.log; then log "collection FAILED"; exit 1; fi
  sleep 20
done
log "collection done"
for i in $(seq 0 7); do python3 scripts/stitch.py translate --worker $i --workers 8 > results/logs/stitch_translate_w$i.log 2>&1 & done
wait
python3 scripts/stitch.py translate > results/logs/stitch_translate_check.log 2>&1 || { log "translate FAILED"; exit 1; }
python3 scripts/stitch.py merge-translate > results/logs/stitch_merge_translate.log 2>&1 || { log "merge-translate FAILED"; exit 1; }
log "translate merged"
# analysis (CPU-heavy) runs alongside the grid (GPU)
python3 scripts/stitch.py analyze > results/logs/stitch_analyze.log 2>&1 &
ANALYZE=$!
for i in $(seq 0 7); do python3 scripts/stitch.py grid --worker $i --workers 8 > results/logs/stitch_grid_w$i.log 2>&1 & done
for p in $(jobs -p); do [ "$p" != "$ANALYZE" ] && wait $p; done
python3 scripts/stitch.py grid > results/logs/stitch_grid_check.log 2>&1 && python3 scripts/stitch.py merge-grid > results/logs/stitch_merge_grid.log 2>&1 && log "grid merged" || log "grid FAILED"
wait $ANALYZE && log "analyze done" || { log "analyze FAILED"; exit 1; }
python3 scripts/stitch_report.py > results/logs/stitch_report.log 2>&1 && log "report done" || log "report FAILED"
log "ALL DONE"
