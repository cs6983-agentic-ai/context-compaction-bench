#!/usr/bin/env bash
# Run the Delta job scripts (slurm/*.sbatch) unchanged on a rented GPU machine, in the
# background so an SSH disconnect does not stop them (docs/setup/cloud.md). From the repo root:
#   cloud/run.sh serve-check PROFILE          slurm/serve_check.sbatch on GPU 0
#   cloud/run.sh smoke                        slurm/smoke.sbatch on GPU 0 (both models in turn)
#   cloud/run.sh pilot PROFILE                pilot + canary on GPU 0 (like `make pilot`)
#   cloud/run.sh sweep MANIFEST SEED [GPUS]   one shard per GPU (default: every GPU)
#     Several machines: give each the same SHARDS_TOTAL and its own SHARD_BASE, e.g. two
#     2-GPU machines: SHARDS_TOTAL=4 SHARD_BASE=0 on one, SHARDS_TOTAL=4 SHARD_BASE=2 on the other.
#   cloud/run.sh status                       what is running, and the end of each log
# Options (environment): HOURS (stop starting episodes after this many hours; default 20),
#   N_WORKERS (default 10), PRICE_PER_GPU_H (only recorded, for the cost write-up).
# Every job pins the commit it was started at (EXPECT_SHA), like a Delta submission.
set -euo pipefail
cd "$(dirname "$0")/.."
source cloud/env.sh
LOGDIR="$FP4_HOME/logs"
mkdir -p "$LOGDIR" "$RESULTS_DIR"
SHA=$(git rev-parse HEAD)
STAMP=$(date +%Y%m%d-%H%M%S)
HOURS="${HOURS:-20}"
# Seconds after start to stop starting episodes. At least 1: --stop-after 0 means no deadline.
STOP_AFTER=$(awk -v h="$HOURS" 'BEGIN { s = int(h * 3600); print (s < 1 ? 1 : s) }')

# launch NAME GPU SCRIPT [VAR=VALUE...]: run SCRIPT detached with Slurm's variables faked.
launch() {
  local name="$1" gpu="$2" script="$3"; shift 3
  local log="$LOGDIR/$name-$STAMP.out"
  local detach=(nohup)
  command -v setsid >/dev/null && detach=(setsid nohup)   # own session: survives SSH logout
  env SLURM_SUBMIT_DIR="$PWD" SLURM_JOB_ID="$name-$STAMP" CUDA_VISIBLE_DEVICES="$gpu" \
      EXPECT_SHA="$SHA" "$@" "${detach[@]}" bash "$script" >"$log" 2>&1 </dev/null &
  echo "$!" > "$LOGDIR/$name-$STAMP.pid"
  {
    echo "started=$(date -u +%Y-%m-%dT%H:%M:%SZ) name=$name gpu=$gpu script=$script sha=$SHA $*"
    echo "gpu_model=$(nvidia-smi -i "$gpu" --query-gpu=name --format=csv,noheader)"
    echo "price_per_gpu_h=${PRICE_PER_GPU_H:-unrecorded}"
  } >> "$RESULTS_DIR/cloud-jobs.log"
  echo "started $name on GPU $gpu (pid $!): tail -f $log"
}

require_clean() {
  if [ -n "$(git status --porcelain --untracked-files=no)" ]; then
    echo "modified tracked files: commit or discard them first (EXPECT_SHA guard)" >&2
    exit 3
  fi
}

case "${1:-}" in
  serve-check)
    require_clean
    launch "serve-check-${2:?profile}" 0 slurm/serve_check.sbatch PROFILE="$2" ;;
  smoke)
    require_clean
    launch smoke 0 slurm/smoke.sbatch ;;
  pilot)
    require_clean
    : "${2:?profile, e.g. qwen3.5-9b}"
    launch "pilot-$2" 0 slurm/sweep.sbatch MANIFEST="manifests/pilot-$2.json" SEEDS=0 \
      N_SHARDS=1 SLURM_ARRAY_TASK_ID=0 SLURM_ARRAY_JOB_ID="pilot-$STAMP" \
      N_WORKERS="${N_WORKERS:-10}" CANARY=1 STOP_AFTER="$STOP_AFTER" ;;
  sweep)
    require_clean
    MANIFEST="${2:?manifest, e.g. manifests/core-qwen3.5-9b.json}"
    SEED="${3:?seed: 1, 2 or 3 (any order; G3 waived by PREREG A2)}"
    NGPU=$(nvidia-smi --query-gpu=index --format=csv,noheader | wc -l | tr -d ' ')
    G="${4:-$NGPU}"
    [ "$G" -le "$NGPU" ] || { echo "asked for $G GPUs, machine has $NGPU" >&2; exit 2; }
    TOTAL="${SHARDS_TOTAL:-$G}"; BASE="${SHARD_BASE:-0}"
    [ $((BASE + G)) -le "$TOTAL" ] || { echo "shards $BASE..$((BASE + G - 1)) exceed SHARDS_TOTAL=$TOTAL" >&2; exit 2; }
    # One shard per GPU, each with its own vLLM server and fixed port. Finished episodes are
    # skipped, so a re-run (or a new split, once every shard of the old one has stopped)
    # continues where the last run stopped; every shard of the split must run to cover the seed.
    for i in $(seq 0 $((G - 1))); do
      launch "sweep-s$SEED-shard$((BASE + i))" "$i" slurm/sweep.sbatch MANIFEST="$MANIFEST" \
        SEEDS="$SEED" N_SHARDS="$TOTAL" SLURM_ARRAY_TASK_ID="$((BASE + i))" \
        SLURM_ARRAY_TASK_COUNT="$TOTAL" \
        SLURM_ARRAY_JOB_ID="sweep-s$SEED-$STAMP" VLLM_PORT=$((8100 + i)) \
        N_WORKERS="${N_WORKERS:-10}" STOP_AFTER="$STOP_AFTER"
      sleep 20   # stagger startups: each server measures free GPU memory as it starts
    done ;;
  status)
    nvidia-smi --query-gpu=index,name,memory.used,utilization.gpu --format=csv
    for p in "$LOGDIR"/*.pid; do
      [ -e "$p" ] || continue
      if kill -0 "$(cat "$p")" 2>/dev/null; then st=RUNNING; else st=finished; fi
      echo; echo "== $(basename "$p" .pid): $st"
      grep -E " finished \(| PASSED|SHARD|SMOKE DONE|FAILED|EXPECT_SHA guard:" "${p%.pid}.out" | tail -n 2 || true
      tail -n 1 "${p%.pid}.out"
    done ;;
  *)
    sed -n '2,12p' "$0"; exit 2 ;;
esac
