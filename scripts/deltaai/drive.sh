#!/bin/bash
# Seed-3 loop on DeltaAI (A2/D56): [submit the first job if the slot has none] then repeat:
# wait for the current job to end -> check -> submit next (cycle.sh) -> sync that job's results (sync.sh).
# Exits with cycle.sh's code: 10 DONE / 11 HANDED OFF / 20 STOP / 30 SSH; 40 after 3 failed syncs in a row.
# A single failed sync is logged and the loop goes on (the next sync copies everything anyway).
SLOT=gh; export SLOT
# D = folder holding these scripts and the loop state (default: this script's folder; README.md)
D=${SEED3_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}; export SEED3_DIR="$D"
: "${CCB_FP4_WORKTREE:?set CCB_FP4_WORKTREE to your local fp4 worktree (sync.sh commits results there)}"
log(){ echo "$(date '+%m-%d %H:%M') [$SLOT] $*" | tee -a "$D/loop.log"; }
if [ "$(cut -d' ' -f1 "$D/state.$SLOT")" = - ]; then
  "$D/cycle.sh" first; rc=$?; [ $rc -eq 143 ] && exit 30; [ $rc -ne 0 ] && exit $rc
fi
sf=0
while :; do
  read JOB _ < "$D/state.$SLOT"
  "$D/cycle.sh" cycle; rc=$?
  [ $rc -eq 143 ] && { log "loop ended: SSH problem"; exit 30; }
  s=$("$D/sync.sh" "$JOB" 2>&1); src=$?
  log "sync: $(echo "$s" | grep -vE '^remote:|^$' | tail -1)"
  if [ $src -ne 0 ]; then sf=$((sf+1)); log "SYNC FAILED for job $JOB ($sf in a row)"; [ $sf -ge 3 ] && exit 40; else sf=0; fi
  [ $rc -ne 0 ] && exit $rc
done
