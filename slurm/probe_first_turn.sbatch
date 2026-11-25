#!/bin/bash
#SBATCH --job-name=probe-first-turn
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=60g
#SBATCH --gpus-per-node=1
#SBATCH --time=00:30:00
#SBATCH --output=probe-first-turn-%j.out
# First-simulator-turn probe (scripts/probe_first_turn.py) on one GPU, with the sweep's
# vLLM profile and flags (slurm/serve_vllm.sh). It runs from a copy OUTSIDE the checkout
# and writes nothing into it: the checkout ($CCB, default ~/ccb) only provides the venv,
# harness/, slurm/common.sh and slurm/serve_vllm.sh. Account and partition come from the
# command line. Submit from the directory holding the copied probe (the .out lands there):
#   mkdir -p ~/probe && cp scripts/probe_first_turn.py slurm/probe_first_turn.sbatch ~/probe/
#   cd ~/probe && sbatch --account=bjff-dtai-gh --partition=ghx4-interactive probe_first_turn.sbatch
#   cd ~/probe && sbatch --account=bjff-delta-gpu --partition=gpuA40x4-preempt probe_first_turn.sbatch
# Optional env: PROBE_ARGS (default below), PROBE_OUT (default ~/probe/out/<job id>).
set -uo pipefail
CCB="${CCB:-$HOME/ccb}"
PROBE_PY="${PROBE_PY:-$SLURM_SUBMIT_DIR/probe_first_turn.py}"
OUT="${PROBE_OUT:-$HOME/probe/out/$SLURM_JOB_ID}"
PROBE_ARGS="${PROBE_ARGS:---design seq,batch,replay --reps 3 --seeds 2,1,0 --workers 10}"
mkdir -p "$OUT"
case "$OUT" in "$CCB"|"$CCB"/*) echo "PROBE_OUT must be outside $CCB" >&2; exit 2;; esac

cd "$CCB"
{ echo "checkout $CCB"; git --no-optional-locks rev-parse HEAD
  git --no-optional-locks status --porcelain --untracked-files=no; } > "$OUT/git.txt"
cat "$OUT/git.txt"
source slurm/common.sh
source slurm/serve_vllm.sh
trap stop_vllm EXIT
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 CCB_REPO="$CCB"
PROFILE=$("$HARNESS_PY" -m harness.sweep profile --manifest manifests/core-qwen3.5-9b.json)
start_vllm "$PROFILE" "$OUT/vllm.log"
wait_vllm 900 > "$OUT/startup_s.txt" || { echo "vLLM did not start" >&2; exit 1; }
server_info "$OUT/server.json"
echo "vLLM up after $(cat "$OUT/startup_s.txt") s on $(hostname): $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
# shellcheck disable=SC2086
"$HARNESS_PY" "$PROBE_PY" run --api-base "$API_BASE" --out "$OUT/probe.jsonl" $PROBE_ARGS
RC=$?
echo "probe exit $RC; JSONL: $OUT/probe.jsonl"
exit "$RC"
