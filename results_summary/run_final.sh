#!/bin/bash
cd "$(dirname "$0")/.."
log(){ echo "$(date -u +%FT%TZ) $*" >> results/logs/run_rest.log; }
python3 scripts/stitch.py analyze > results/logs/stitch_analyze.log 2>&1 && log "analyze done" || { log "analyze FAILED"; exit 1; }
python3 scripts/stitch_report.py > results/logs/stitch_report.log 2>&1 && log "ALL DONE" || log "report FAILED"
