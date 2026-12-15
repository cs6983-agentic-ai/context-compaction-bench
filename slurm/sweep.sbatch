#!/bin/bash
#SBATCH --job-name=fp4-sweep
#SBATCH --account=bjff-delta-gpu
#SBATCH --partition=gpuA100x4,gpuA40x4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=60g
#SBATCH --gpus-per-node=1
#SBATCH --time=06:00:00
#SBATCH --array=0-9
#SBATCH --output=slurm-%x-%A_%a.out
# Spec §6.8/§6.9 sweep. One array task = one shard (contiguous task blocks) of ONE seed, on
# its own 1-GPU vLLM server, N_WORKERS episodes at a time. Episodes with a complete trace
# are skipped, so resubmitting the same command continues where the last job stopped.
# Writes $RESULTS_DIR/sweep/$RUN_NAME/ (default ~/ccb-results/sweep/<manifest name>/); the
# Mac rsyncs it into results/sweep/ and commits it (docs/setup/delta.md step 9).
# Submit from the repo root, one or more seeds per submission (SEEDS="4 5 6"), seeds in any
# order (spec §11 gate G3 was waived by PREREG A2, 2026-11-26; seed 3 was added later),
# pinning the commit the job must run (EXPECT_SHA guard below):
#   sbatch --export=ALL,EXPECT_SHA=$(git rev-parse HEAD),MANIFEST=manifests/core-qwen3.5-9b.json,SEEDS=1 slurm/sweep.sbatch
# Half price, may be preempted (runs resume):
#   sbatch --partition=gpuA100x4-preempt,gpuA40x4-preempt --export=ALL,... slurm/sweep.sbatch
# Re-run some shards only (keep N_SHARDS at 10):
#   sbatch --array=3,7 --export=ALL,... slurm/sweep.sbatch
# Pilot (one shard; `make pilot MODEL=...` prints the command): N_SHARDS=1, --array=0,
# CANARY=1 also runs one task block (13 conditions) of manifests/core-<profile>.json seed 1
# into $OUT/canary/, a scratch dir never used for results (gate G2 reads it).
# Optional: STOP_AFTER (default: the job's time left from squeue - 2400 s), N_WORKERS (8),
# RUN_NAME, CANARY_MANIFEST.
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
export PYTHONUNBUFFERED=1    # progress lines reach the .out as they happen
: "${MANIFEST:?pass --export=ALL,MANIFEST=manifests/<name>.json,SEEDS=<seed>}"
: "${SEEDS:?pass SEEDS=<seed> or SEEDS=\"4 5 6\" (space-separated)}"
N_SHARDS="${N_SHARDS:-10}"   # must equal the size of the full --array range (0-9)
SHARD="${SLURM_ARRAY_TASK_ID:?submit as an array job}"
# A partial --array (re-running some shards) is fine; anything else means the shards do not
# cover the seed as intended (or overlap a previous split): keep N_SHARDS the same on every
# resubmission of a seed.
if [ -n "${SLURM_ARRAY_TASK_COUNT:-}" ] && [ "$SLURM_ARRAY_TASK_COUNT" != "$N_SHARDS" ]; then
  echo "warning: this array has $SLURM_ARRAY_TASK_COUNT tasks but N_SHARDS=$N_SHARDS:" \
       "fine when re-running some shards, wrong otherwise" >&2
fi
if [ "$SHARD" -ge "$N_SHARDS" ]; then
  echo "array index $SHARD is outside N_SHARDS=$N_SHARDS: nothing to run" >&2
  exit 2
fi
RUN_NAME="${RUN_NAME:-$(basename "$MANIFEST" .json)}"
OUT="$RESULTS_DIR/sweep/$RUN_NAME"
LOGS="$OUT/logs/${SLURM_ARRAY_JOB_ID}_${SHARD}"
mkdir -p "$LOGS"
git rev-parse HEAD > "$LOGS/git.txt"
git status --porcelain --untracked-files=no >> "$LOGS/git.txt"   # modified tracked files

PROFILE=$("$HARNESS_PY" -m harness.sweep profile --manifest "$MANIFEST")
CANARY_MANIFEST="${CANARY_MANIFEST:-manifests/core-$PROFILE.json}"
CANARY_OUT="$OUT/canary"     # scratch: the core sweep's resume reads only its own dir
# Manifest, budgets and preflight guard on the CPU, before vLLM starts (fp4-1ey.9 #8).
"$HARNESS_PY" -m harness.sweep check --manifest "$MANIFEST" --seeds $SEEDS \
  --shard "$SHARD/$N_SHARDS"
if [ "${CANARY:-0}" = 1 ]; then
  "$HARNESS_PY" -m harness.sweep check --manifest "$CANARY_MANIFEST" --seeds 1 --limit 13
fi
# STOP_AFTER: start no episode later than this many seconds after the job started. Default:
# the job's own time limit (squeue %L, read now) minus 2400 s for the 1200 s orchestrator
# timeout, a retry and teardown.
if [ -z "${STOP_AFTER:-}" ]; then
  TIME_LEFT=$(squeue -h -j "$SLURM_JOB_ID" -o %L 2>/dev/null || true)
  STOP_AFTER=$("$HARNESS_PY" -m harness.sweep stop-after --time-left "$TIME_LEFT" \
               --elapsed $(( $(date +%s) - JOB_START )))
fi
echo "STOP_AFTER=$STOP_AFTER s after job start (time left at start: ${TIME_LEFT:-set explicitly})"

start_vllm "$PROFILE" "$LOGS/vllm.log"
wait_vllm 900 > "$LOGS/startup_s.txt"
server_info "$LOGS/server.json"
# N_WORKERS (default 8) is capped at 10 by the sweep: τ²'s LiteLLM connection pool size.
RC=0
# $SEEDS unquoted on purpose: "4 5 6" must reach --seeds as three numbers.
"$HARNESS_PY" -m harness.sweep run --manifest "$MANIFEST" --out "$OUT" --seeds $SEEDS \
  --shard "$SHARD/$N_SHARDS" --workers "${N_WORKERS:-8}" --api-base "$API_BASE" \
  --server-info "$LOGS/server.json" --billed-since "$JOB_START" \
  --stop-after "$STOP_AFTER" --label "seed${SEEDS// /+}" || RC=$?
# Exit 0: all done, or cleanly stopped at STOP_AFTER with episodes left (resubmit to
# continue). Exit 1: an episode failed or the server stopped answering.

if [ "${CANARY:-0}" = 1 ]; then
  # One task block (13 conditions) of the core manifest's seed 1, against the same server,
  # into $CANARY_OUT: never $RESULTS_DIR/sweep/core-*, so the sweep never counts these
  # episodes as done. Billed from now, so the pilot's run.json SU excludes it; the same
  # STOP_AFTER deadline from the job's start.
  NOW=$(date +%s)
  LEFT=$(( STOP_AFTER - (NOW - JOB_START) ))
  CRC=0
  "$HARNESS_PY" -m harness.sweep run --manifest "$CANARY_MANIFEST" --out "$CANARY_OUT" \
    --seeds 1 --limit 13 --workers "${N_WORKERS:-8}" --api-base "$API_BASE" \
    --server-info "$LOGS/server.json" --billed-since "$NOW" \
    --stop-after $(( LEFT > 1 ? LEFT : 1 )) --label canary || CRC=$?
  echo "CANARY exit $CRC: $CANARY_OUT (gate G2 reads it; scratch, not results)"
fi
if [ "$RC" -ne 0 ]; then
  echo "SWEEP SHARD FAILED (exit $RC): $OUT shard $SHARD/$N_SHARDS" >&2
  exit "$RC"
fi
echo "SWEEP SHARD OK (finished or stopped at STOP_AFTER): $OUT shard $SHARD/$N_SHARDS"
