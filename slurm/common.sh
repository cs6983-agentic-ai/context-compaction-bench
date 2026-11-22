# Sourced by every Delta script (from the repo root). FP4_STORE is the per-user storage
# root on a project filesystem; it is set once in ~/.bashrc (docs/setup/delta.md step 1).
: "${FP4_STORE:?Set FP4_STORE in ~/.bashrc first (docs/setup/delta.md step 1)}"
export PATH="$HOME/.local/bin:$PATH"          # uv
export HF_HOME="$FP4_STORE/hf"                # model weights
export UV_CACHE_DIR="$FP4_STORE/uv-cache"
# vLLM lives on the NVMe project filesystem once it is installed there with precompiled
# bytecode (.ready marker): from /work/hdd, importing vLLM's ~6,000 uncompiled modules took
# over 15 min and the server check timed out (job 24298426). Fallback: the /work/hdd venv.
NVME_STORE="/work/nvme/${FP4_STORE#/work/hdd/}"     # /work/hdd/bjff/u -> /work/nvme/bjff/u
NVME_VLLM_VENV="$NVME_STORE/vllm-venv"
if [ -z "${VLLM_VENV:-}" ]; then
  if [ -f "$NVME_VLLM_VENV/.ready" ]; then VLLM_VENV="$NVME_VLLM_VENV"; else VLLM_VENV="$FP4_STORE/vllm-venv"; fi
fi
export VLLM_VENV
# Compile caches on persistent fast storage, so only the first job pays for kernel compilation
# (torch inductor otherwise caches under node-local /tmp, which is lost after every job).
CACHE_ROOT="$NVME_STORE/cache"
export VLLM_CACHE_ROOT="${VLLM_CACHE_ROOT:-$CACHE_ROOT/vllm}"
export TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-$CACHE_ROOT/inductor}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-$CACHE_ROOT/triton}"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export REPO_ROOT
export HARNESS_PY="$REPO_ROOT/.venv/bin/python"
# Job outputs go outside the checkout, so `git pull` on Delta never collides with results
# that were rsynced to the Mac and committed there (docs/setup/delta.md step 8).
export RESULTS_DIR="${RESULTS_DIR:-$HOME/ccb-results}"
# GPU nodes are shared between users' jobs, so a fixed port (8000) could reach someone else's
# server. Inside a job, take a free port from the OS unless VLLM_PORT is set.
if [ -z "${VLLM_PORT:-}" ] && [ -n "${SLURM_JOB_ID:-}" ]; then
  _free_port='import socket; s=socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])'
  VLLM_PORT=$("$VLLM_VENV/bin/python" -c "$_free_port" 2>/dev/null || python3 -c "$_free_port")
fi
export VLLM_PORT="${VLLM_PORT:-8000}"
export API_BASE="http://127.0.0.1:$VLLM_PORT/v1"
# LiteLLM fetches its model cost map from GitHub at import unless told not to; compute
# nodes have no internet, so every python start would wait for that request to time out.
# Local runs: export LITELLM_LOCAL_MODEL_COST_MAP=True too (harness/run.py docstring).
export LITELLM_LOCAL_MODEL_COST_MAP=True
# Triton builds its small C launchers with $CC. Delta's default modules set CC=cc (the Cray
# wrapper, which links MPI/GTL CUDA libraries into them); plain gcc is the tested path.
export CC=gcc CXX=g++
