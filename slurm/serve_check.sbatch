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
#   sbatch slurm/serve_check.sbatch                               (Qwen3.5-9B)
#   sbatch --export=ALL,PROFILE=qwen3-8b slurm/serve_check.sbatch  (Qwen3-8B)
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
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
