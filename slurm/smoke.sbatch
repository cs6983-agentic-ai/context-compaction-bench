#!/bin/bash
#SBATCH --job-name=fp4-smoke
#SBATCH --account=bjff-delta-gpu
#SBATCH --partition=gpuA40x4,gpuA100x4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64g
#SBATCH --gpus-per-node=1
#SBATCH --time=01:45:00
#SBATCH --output=slurm-%x-%j.out
# Spec §10 smoke test: each model in turn on 1 GPU, 10 retail tasks x {L0, L2@0.5}, seed 0,
# the same model as agent and simulator. Writes $RESULTS_DIR/smoke/<job id>/<profile>/
# (default ~/ccb-results; the Mac rsyncs it into results/smoke/ and commits it).
# Submit from the repo root:  sbatch --export=ALL,EXPECT_SHA=$(git rev-parse HEAD) slurm/smoke.sbatch
set -euo pipefail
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

OUT="$RESULTS_DIR/smoke/$SLURM_JOB_ID"
mkdir -p "$OUT"
squeue -j "$SLURM_JOB_ID" -h -o "submit=%V start=%S partition=%P node=%N" > "$OUT/queue.txt"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv > "$OUT/gpu.csv"
git rev-parse HEAD > "$OUT/git.txt"
git status --porcelain --untracked-files=no >> "$OUT/git.txt"   # modified tracked files
uv pip freeze --python "$VLLM_VENV/bin/python" > "$OUT/vllm-freeze.txt"
GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
case "$GPU_NAME" in
  *A40*) CHARGE=0.5 ;;
  *) CHARGE=1.0 ;;
esac

for PROFILE in ${PROFILES:-qwen3.5-9b qwen3-8b}; do
  POUT="$OUT/$PROFILE"
  mkdir -p "$POUT"
  start_vllm "$PROFILE" "$POUT/vllm.log"
  if secs=$(wait_vllm 1500); then
    echo "startup_s=$secs repo=$HF_REPO revision=$(model_revision)" > "$POUT/server.txt"
    timeout 35m "$HARNESS_PY" -m harness.smoke \
      --model "hosted_vllm/$SERVED_NAME" --api-base "$API_BASE" \
      --charge-factor "$CHARGE" --out "$POUT" \
      || echo "smoke run failed or timed out" >> "$POUT/server.txt"
  else
    echo "server failed to start" > "$POUT/server.txt"
  fi
  stop_vllm
done
echo "SMOKE DONE: $OUT"
