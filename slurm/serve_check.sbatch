#!/bin/bash
#SBATCH --job-name=fp4-serve-check
#SBATCH --account=bjff-delta-gpu
#SBATCH --partition=gpuA40x4,gpuA100x4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48g
#SBATCH --gpus-per-node=1
#SBATCH --time=00:35:00
#SBATCH --output=slurm-%x-%j.out
# Prove one model serves and parses a tool call before spending SU on the smoke test.
# Submit from the repo root:
#   sbatch --export=ALL,EXPECT_SHA=$(git rev-parse HEAD) slurm/serve_check.sbatch                   (Qwen3.5-9B)
#   sbatch --export=ALL,EXPECT_SHA=$(git rev-parse HEAD),PROFILE=qwen3-8b slurm/serve_check.sbatch  (Qwen3-8B)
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
PROFILE="${PROFILE:-qwen3.5-9b}"
trap stop_vllm EXIT

nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
start_vllm "$PROFILE" "vllm-$PROFILE-$SLURM_JOB_ID.log"
secs=$(wait_vllm 1500)   # first start compiles kernels + captures CUDA graphs
echo "healthy after ${secs}s; $HF_REPO revision $(model_revision)"
curl -s "$API_BASE/models"
echo
"$HARNESS_PY" -m harness.smoke --ping --model "hosted_vllm/$SERVED_NAME" --api-base "$API_BASE"
echo "SERVE CHECK PASSED: $PROFILE"
