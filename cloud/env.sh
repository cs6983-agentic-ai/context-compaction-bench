# Sourced by cloud/setup.sh and cloud/run.sh on a rented GPU machine (docs/setup/cloud.md).
# It sets, before slurm/common.sh runs, every variable common.sh would otherwise point at
# Delta's /work/hdd and /work/nvme. The Delta job scripts (slurm/*.sbatch) then run unchanged,
# so a rented GPU executes exactly the code path Delta does.
FP4_HOME="${FP4_HOME:-$HOME/fp4}"            # venv, weights, caches, results: one big disk
export FP4_HOME
export FP4_STORE="$FP4_HOME"                  # common.sh requires it
export PATH="$HOME/.local/bin:$PATH"
export HF_HOME="$FP4_HOME/hf"
export UV_CACHE_DIR="$FP4_HOME/uv-cache"
export VLLM_VENV="${VLLM_VENV:-$FP4_HOME/vllm-venv}"
export VLLM_CACHE_ROOT="${VLLM_CACHE_ROOT:-$FP4_HOME/cache/vllm}"
export TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-$FP4_HOME/cache/inductor}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-$FP4_HOME/cache/triton}"
export RESULTS_DIR="${RESULTS_DIR:-$FP4_HOME/results}"
CLOUD_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export CLOUD_DIR
# slurm/smoke.sbatch records `squeue` output; there is no Slurm here, so a stub answers.
export PATH="$CLOUD_DIR/bin:$PATH"

# Pinned model revisions (docs/setup/delta.md step 5): profile -> repo and commit.
fp4_model_repo() {
  case "$1" in
    qwen3.5-9b) echo "Qwen/Qwen3.5-9B c202236235762e1c871ad0ccb60c8ee5ba337b9a" ;;
    qwen3-8b) echo "Qwen/Qwen3-8B b968826d9c46dd6066d109eabc6255188de91218" ;;
    *) echo "unknown profile $1" >&2; return 1 ;;
  esac
}
