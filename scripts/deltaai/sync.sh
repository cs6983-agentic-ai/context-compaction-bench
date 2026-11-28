#!/bin/bash
# Copy the core sweep results from Delta into the fp4 worktree, commit and push fp4.
# Usage: sync.sh JOBID   (JOBID = the job that just ended, for its .out and the commit message)
set -e
JOB=$1
# one sync at a time (pid inside; broken if that pid is gone)
D=${SEED3_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}
L="$D/sync.lockdir"
got=""
for i in $(seq 1 120); do
  if mkdir "$L" 2>/dev/null; then echo $$ > "$L/pid"; got=1; break; fi
  p=$(cat "$L/pid" 2>/dev/null || true); [ -n "$p" ] && ! kill -0 "$p" 2>/dev/null && rm -rf "$L"
  sleep 15
done
[ -n "$got" ] || { echo "sync lock busy for 30 min"; exit 1; }
trap 'rm -rf "$L"' EXIT
# local checkout of branch fp4 that receives the results (must be on fp4; this script commits and pushes it)
R=${CCB_FP4_WORKTREE:?set CCB_FP4_WORKTREE to your local fp4 worktree}
DST=results/2026-11-26-core-qwen3.5-9b-seed3-dtai
cd "$R"
[ "$(git rev-parse --abbrev-ref HEAD)" = fp4 ] || { echo "not on fp4"; exit 1; }
mkdir -p "$DST"
rsync -a -e "ssh -o BatchMode=yes" --exclude 'locks/' --exclude '*.partial' --exclude '*.partial.*' \
  deltaai:ccb-results/sweep/core-qwen3.5-9b-seed3-dtai/ "$DST/"
rsync -a -e "ssh -o BatchMode=yes" "deltaai:ccb/slurm-fp4-core-s3-${JOB}_0.out" "$DST/" 2>/dev/null || echo "no .out for $JOB"
git add "$DST"
git add -f "$DST"/slurm-*.out 2>/dev/null || true
n=$(ls "$DST"/episodes/*.trace.jsonl.gz 2>/dev/null | wc -l | tr -d ' ')
if git diff --cached --quiet -- "$DST"; then echo "nothing new to commit"; exit 0; fi
# commit only the results folder, never anything else that happens to be staged
git commit -q -m "Core sweep seed 3 (DeltaAI, A2/D56): results after job $JOB ($n episodes)

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" -- "$DST"
git push -q origin fp4
echo "synced job $JOB: $n episode traces; $(git log --oneline -1)"
