#!/bin/bash
#SBATCH --job-name=fp4-sweep
#SBATCH --account=bjff-delta-gpu
#SBATCH --partition=gpuA100x4,gpuA40x4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64g
#SBATCH --gpus-per-node=1
#SBATCH --time=02:00:00
#SBATCH --array=0-9
#SBATCH --output=slurm-%x-%A_%a.out
# Spec §6.8/§6.9 sweep. One array task = one shard (contiguous task blocks) of ONE seed, on
# its own 1-GPU vLLM server, N_WORKERS episodes at a time. Episodes with a complete trace
# are skipped, so resubmitting the same command continues where the last job stopped.
# Writes $RESULTS_DIR/sweep/$RUN_NAME/ (default ~/ccb-results/sweep/<manifest name>/); the
# Mac rsyncs it into results/sweep/ and commits it (docs/setup/delta.md step 9).
# Submit from the repo root, one seed per submission (gate G3 sits between seeds, spec §11),
# pinning the commit the job must run (EXPECT_SHA guard below):
#   sbatch --export=ALL,EXPECT_SHA=$(git rev-parse HEAD),MANIFEST=manifests/core-qwen3-8b.json,SEEDS=1 slurm/sweep.sbatch
# Half price, may be preempted (runs resume):
#   sbatch --partition=gpuA100x4-preempt,gpuA40x4-preempt --export=ALL,... slurm/sweep.sbatch
# Re-run some shards only (keep N_SHARDS at 10):
#   sbatch --array=3,7 --export=ALL,... slurm/sweep.sbatch
set -euo pipefail
JOB_START=$(date +%s)
cd "$SLURM_SUBMIT_DIR"
# EXPECT_SHA guard: Slurm copied this file at submit time, but slurm/*.sh and all Python are
# read from the checkout now. Submit with --export=ALL,EXPECT_SHA=$(git rev-parse HEAD),...
# and the job stops here, before vLLM starts, if the checkout moved or has local changes.
if [ -n "${EXPECT_SHA:-}" ]; then
  HEAD_SHA=$(git rev-parse HEAD)
  DIRTY=$(git status --porcelain --untracked-files=no)
  if [ ${#EXPECT_SHA} -lt 7 ] || [[ "$HEAD_SHA" != "$EXPECT_SHA"* ]] || [ -n "$DIRTY" ]; then
    echo "EXPECT_SHA guard: submitted for $EXPECT_SHA, but $(pwd) is at $HEAD_SHA" \
         "${DIRTY:+with modified tracked files: $(echo $DIRTY | tr '\n' ' ')}" >&2
    echo "EXPECT_SHA guard: vLLM was not started; git pull / git checkout, then resubmit." >&2
    exit 3
  fi
  echo "EXPECT_SHA guard: checkout at $HEAD_SHA, as submitted"
fi
source slurm/common.sh
source slurm/serve_vllm.sh
trap stop_vllm EXIT
: "${MANIFEST:?pass --export=ALL,MANIFEST=manifests/<name>.json,SEEDS=<seed>}"
: "${SEEDS:?pass SEEDS=1 or SEEDS=2: one seed per submission (spec §11 G3)}"
N_SHARDS="${N_SHARDS:-10}"   # must equal the size of the full --array range (0-9)
SHARD="${SLURM_ARRAY_TASK_ID:?submit as an array job}"
RUN_NAME="${RUN_NAME:-$(basename "$MANIFEST" .json)}"
OUT="$RESULTS_DIR/sweep/$RUN_NAME"
LOGS="$OUT/logs/${SLURM_ARRAY_JOB_ID}_${SHARD}"
mkdir -p "$LOGS"
git rev-parse HEAD > "$LOGS/git.txt"
git status --porcelain --untracked-files=no >> "$LOGS/git.txt"   # modified tracked files

PROFILE=$("$HARNESS_PY" -m harness.sweep profile --manifest "$MANIFEST")
start_vllm "$PROFILE" "$LOGS/vllm.log"
wait_vllm 900 > "$LOGS/startup_s.txt"
server_info "$LOGS/server.json"
# N_WORKERS (default 8) is capped at 10 by the sweep: τ²'s LiteLLM connection pool size.
# STOP_AFTER: start no episode later than this many seconds after the job started. Keep it
# at --time minus the 20-minute orchestrator timeout and a margin (7200 - 1200 - 300).
"$HARNESS_PY" -m harness.sweep run --manifest "$MANIFEST" --out "$OUT" --seeds "$SEEDS" \
  --shard "$SHARD/$N_SHARDS" --workers "${N_WORKERS:-8}" --api-base "$API_BASE" \
  --server-info "$LOGS/server.json" --billed-since "$JOB_START" \
  --stop-after "${STOP_AFTER:-5700}" --label "seed$SEEDS"
# Exit 0: all done, or cleanly stopped at STOP_AFTER with episodes left (resubmit to
# continue). Exit 1 (set -e ends the job here): an episode failed or the server stopped
# answering.
echo "SWEEP SHARD OK (finished or stopped at STOP_AFTER): $OUT shard $SHARD/$N_SHARDS"
