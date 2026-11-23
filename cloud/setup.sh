#!/usr/bin/env bash
# One-time setup of a rented GPU machine (docs/setup/cloud.md). Run from the repo root:
#   cloud/setup.sh            preflight, harness env, vLLM env, both models, version check
#   cloud/setup.sh --check    preflight only (driver, GPU memory, disk, tools): no installs
# Safe to re-run: every step skips work that is already done.
set -euo pipefail
cd "$(dirname "$0")/.."
source cloud/env.sh

fail() { echo "SETUP FAILED: $*" >&2; exit 1; }
step() { echo; echo "== $* =="; }

# --------------------------------------------------------------------------- preflight
step "preflight"
command -v nvidia-smi >/dev/null || fail "nvidia-smi not found: this machine has no NVIDIA driver"
nvidia-smi --query-gpu=index,name,driver_version,memory.total --format=csv
DRIVER=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1)
# cloud/vllm-lock.txt pins CUDA 13 wheels (torch 2.14.0, nvidia-cuda-runtime 13.0), which
# need a driver that supports CUDA 13: 580 or newer. Delta ran 595.71.05.
[ "${DRIVER%%.*}" -ge 580 ] || fail "driver $DRIVER is too old for CUDA 13 wheels (need >= 580); pick another image or provider"
MEM_MIB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | sort -n | head -1)
# vLLM takes 90% of the GPU; Qwen3.5-9B alone is ~19 GB of weights plus KV cache.
[ "$MEM_MIB" -ge 39000 ] || fail "smallest GPU has ${MEM_MIB} MiB; need >= 40 GB per GPU"
for t in git curl gcc g++ rsync; do command -v "$t" >/dev/null || fail "$t missing: sudo apt-get install -y git curl build-essential rsync"; done
mkdir -p "$FP4_HOME"
FREE_GB=$(df -Pk "$FP4_HOME" | awk 'NR==2 {print int($4/1048576)}')
# vLLM env ~10 GB, weights 35 GB, caches and results a few GB.
[ "$FREE_GB" -ge 70 ] || fail "only ${FREE_GB} GB free under $FP4_HOME; need >= 70 GB (set FP4_HOME to a bigger disk)"
echo "driver $DRIVER, smallest GPU ${MEM_MIB} MiB, ${FREE_GB} GB free under $FP4_HOME"
curl -sf --max-time 20 -o /dev/null https://huggingface.co || fail "no internet access to huggingface.co"
[ "${1:-}" = "--check" ] && { echo "PREFLIGHT OK"; exit 0; }

# --------------------------------------------------------------------------- harness env
step "harness environment (uv, tau2-bench, .venv)"
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
uv --version
scripts/setup_tau2.sh
uv sync --locked
.venv/bin/python --version | grep -q "3\.12" || fail ".venv is not Python 3.12 (tau2 needs audioop)"

# --------------------------------------------------------------------------- vLLM env
step "vLLM environment (exact Delta versions from cloud/vllm-lock.txt)"
if [ ! -f "$VLLM_VENV/.ready" ]; then
  uv venv "$VLLM_VENV" --python 3.12 --allow-existing
  uv pip install --python "$VLLM_VENV/bin/python" --compile-bytecode -r cloud/vllm-lock.txt
  touch "$VLLM_VENV/.ready"
fi
mkdir -p "$RESULTS_DIR/env"
uv pip freeze --python "$VLLM_VENV/bin/python" > "$RESULTS_DIR/env/cloud-vllm.txt"
if ! diff <(grep -v '^#' cloud/vllm-lock.txt | sort) <(sort "$RESULTS_DIR/env/cloud-vllm.txt"); then
  fail "installed packages differ from cloud/vllm-lock.txt (diff above)"
fi
"$VLLM_VENV/bin/python" -c "import vllm, torch; print('vllm', vllm.__version__, 'torch', torch.__version__, 'cuda ok', torch.cuda.is_available())"

# --------------------------------------------------------------------------- weights
step "model weights at the pinned revisions"
for PROFILE in ${PROFILES:-qwen3.5-9b qwen3-8b}; do
  read -r REPO REV <<<"$(fp4_model_repo "$PROFILE")"
  uvx --from huggingface_hub hf download "$REPO" --revision "$REV" >/dev/null
  # Jobs serve the repo name offline (HF_HUB_OFFLINE=1), which resolves refs/main, and
  # model_revision() reads refs/main. A download by commit writes no ref, so point main at
  # the pinned commit: the server then loads exactly that snapshot, as on Delta.
  REF="$HF_HOME/hub/models--${REPO//\//--}/refs/main"
  mkdir -p "$(dirname "$REF")"
  printf '%s' "$REV" > "$REF"
  SNAP="$HF_HOME/hub/models--${REPO//\//--}/snapshots/$REV"
  [ -d "$SNAP" ] || fail "$REPO snapshot $REV missing after download"
  echo "$PROFILE: $REPO @ $REV ($(du -shL "$SNAP" | cut -f1))"
done

step "done"
echo "SETUP OK. Next: cloud/run.sh serve-check qwen3.5-9b (docs/setup/cloud.md)"
