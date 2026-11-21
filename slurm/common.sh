# Sourced by every Delta script (from the repo root). FP4_STORE is the per-user storage
# root on a project filesystem; it is set once in ~/.bashrc (docs/setup/delta.md step 1).
: "${FP4_STORE:?Set FP4_STORE in ~/.bashrc first (docs/setup/delta.md step 1)}"
export PATH="$HOME/.local/bin:$PATH"          # uv
export HF_HOME="$FP4_STORE/hf"                # model weights
export UV_CACHE_DIR="$FP4_STORE/uv-cache"
export VLLM_VENV="$FP4_STORE/vllm-venv"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export REPO_ROOT
export HARNESS_PY="$REPO_ROOT/.venv/bin/python"
# Job outputs go outside the checkout, so `git pull` on Delta never collides with results
# that were rsynced to the Mac and committed there (docs/setup/delta.md step 8).
export RESULTS_DIR="${RESULTS_DIR:-$HOME/ccb-results}"
export VLLM_PORT="${VLLM_PORT:-8000}"
export API_BASE="http://127.0.0.1:$VLLM_PORT/v1"
# LiteLLM fetches its model cost map from GitHub at import unless told not to; compute
# nodes have no internet, so every python start would wait for that request to time out.
# Local runs: export LITELLM_LOCAL_MODEL_COST_MAP=True too (harness/run.py docstring).
export LITELLM_LOCAL_MODEL_COST_MAP=True
