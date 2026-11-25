#!/bin/bash
#SBATCH --job-name=fp4-core-s1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=60g
#SBATCH --gpus-per-node=1
#SBATCH --output=slurm-fp4-core-s1-%A_%a.out
# Seed-1 sweep job on DeltaAI with the first-simulator-turn probe in front of it. One job,
# two steps on one GPU:
#   1. (<= PROBE_CAP_S, default 720 s from job start) start vLLM with the sweep's profile and
#      flags, run scripts/probe_first_turn.py on the FIRST simulator turn of the 101 seed-2
#      conversations that answered ###OUT-OF-SCOPE### (mode A: one at a time; mode B: each
#      task's affected conditions at once), then seeds 1 and 0 of the 8 tasks (sequential,
#      2 reps). JSONL to $PROBE_DIR/out/<job id>/, never into the checkout. Stop vLLM, wait
#      until the GPU is free. A failure here is logged and step 2 runs anyway.
#   2. `bash slurm/sweep.sbatch` from the checkout, exactly as a normal sweep job, with
#      STOP_AFTER chosen so no episode starts later than SWEEP_STOP_S (6600) s after THIS
#      job's start (sweep.sbatch counts STOP_AFTER and --billed-since from its own start).
# This file lives outside the checkout (~/probe/); submit FROM ~/ccb so the .out lands there:
#   cd ~/ccb && sbatch --array=0 --account=bjff-dtai-gh --partition=ghx4-interactive \
#     --time=02:00:00 ~/probe/seed1_first_probe.sbatch
set -uo pipefail
JOB_T0=$(date +%s)
CCB="${CCB:-$HOME/ccb}"
PROBE_DIR="${PROBE_DIR:-$HOME/probe}"
PROBE_PY="$PROBE_DIR/probe_first_turn.py"
PROBE_OUT="$PROBE_DIR/out/${SLURM_JOB_ID:?run under sbatch}"
PROBE_CAP_S="${PROBE_CAP_S:-720}"
SWEEP_STOP_S="${SWEEP_STOP_S:-6600}"
SWEEP_EXPECT_SHA="${SWEEP_EXPECT_SHA:-5792e68}"
AFFECTED_TASKS="5,18,21,22,53,55,63,111"
mkdir -p "$PROBE_OUT"
cd "$CCB" || exit 2
echo "seed1_first_probe: job $SLURM_JOB_ID on $(hostname), start $(date -u +%FT%TZ) ($JOB_T0);" \
     "probe phase cap ${PROBE_CAP_S}s, sweep start cutoff ${SWEEP_STOP_S}s after job start"

gpu_mem_used() {
  nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -1
}

# Step 1 in a subshell: common.sh's exports (VLLM_PORT, API_BASE, ...) and the EXIT trap
# stay inside it, so sweep.sbatch below picks its own free port from a clean environment.
probe_phase() (
  set -u
  { echo "checkout $CCB"; git --no-optional-locks rev-parse HEAD
    git --no-optional-locks status --porcelain --untracked-files=no; } > "$PROBE_OUT/git.txt"
  source slurm/common.sh || exit 10
  source slurm/serve_vllm.sh || exit 10
  trap stop_vllm EXIT
  left() { echo $(( PROBE_CAP_S - ($(date +%s) - JOB_T0) )); }
  PROFILE=$("$HARNESS_PY" -m harness.sweep profile --manifest manifests/core-qwen3.5-9b.json) \
    || exit 11
  echo "$VLLM_PORT" > "$PROBE_OUT/port.txt"
  start_vllm "$PROFILE" "$PROBE_OUT/vllm.log"
  WAIT=$(( $(left) - 120 ))       # leave >= 2 min of requests, else skip
  if [ "$WAIT" -lt 60 ] || ! wait_vllm "$WAIT" > "$PROBE_OUT/startup_s.txt"; then
    echo "probe: vLLM not up within ${WAIT}s: probe skipped" >&2
    exit 12
  fi
  server_info "$PROBE_OUT/server.json"
  echo "probe: vLLM up after $(cat "$PROBE_OUT/startup_s.txt")s on port $VLLM_PORT;" \
       "$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1); $(left)s left"
  # Requests stop at --deadline; `timeout` is the hard backstop for a hung request.
  L=$(left)
  PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 CCB_REPO="$CCB" \
    timeout --kill-after=15 $(( L - 10 )) "$HARNESS_PY" "$PROBE_PY" run \
      --api-base "$API_BASE" --out "$PROBE_OUT/probe.jsonl" \
      --design affected-seq,affected-batch,seq --tasks "$AFFECTED_TASKS" --seeds 1,0 --reps 2 \
      --deadline $(( L - 40 ))
  RC=$?
  echo "probe: exit $RC; $(wc -l 2>/dev/null < "$PROBE_OUT/probe.jsonl" || echo 0) rows in" \
       "$PROBE_OUT/probe.jsonl"
  exit "$RC"
)

probe_phase
PROBE_RC=$?
[ "$PROBE_RC" -ne 0 ] && echo "PROBE PHASE FAILED (exit $PROBE_RC): logged; the sweep runs anyway" >&2

# The GPU must be free before the sweep's vLLM starts (it needs 90% of GPU memory).
for _ in $(seq 1 24); do
  [ "$(gpu_mem_used)" -lt 1024 ] 2>/dev/null && break
  sleep 5
done
if ! [ "$(gpu_mem_used)" -lt 1024 ] 2>/dev/null; then
  echo "GPU still holds $(gpu_mem_used) MiB after the probe; killing leftover vLLM processes" >&2
  nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv >&2 || true
  pkill -u "$USER" -f "vllm serve" || true
  pkill -u "$USER" -f "EngineCore" || true
  for _ in $(seq 1 12); do
    [ "$(gpu_mem_used)" -lt 1024 ] 2>/dev/null && break
    sleep 5
  done
fi
PROBE_END=$(date +%s)
USED=$(( PROBE_END - JOB_T0 ))
printf '{"job": "%s", "job_start": %s, "probe_end": %s, "probe_s": %s, "probe_rc": %s, "gpu_mem_used_mib_after": "%s"}\n' \
  "$SLURM_JOB_ID" "$JOB_T0" "$PROBE_END" "$USED" "$PROBE_RC" "$(gpu_mem_used)" > "$PROBE_OUT/phase1.json"
echo "probe phase took ${USED}s (GPU memory used now: $(gpu_mem_used) MiB); $PROBE_OUT/phase1.json"

# Step 2: the normal sweep. sweep.sbatch sets JOB_START when it starts and passes it as
# --billed-since, and its STOP_AFTER counts from there, so subtract what step 1 used (and
# 1 s for the gap until sweep.sbatch reads the clock).
STOP_AFTER=$(( SWEEP_STOP_S - USED - 1 ))
echo "sweep: STOP_AFTER=${STOP_AFTER}s from its own start = ${SWEEP_STOP_S}s from job start"
env EXPECT_SHA="$SWEEP_EXPECT_SHA" MANIFEST=manifests/core-qwen3.5-9b.json SEEDS=1 \
    N_SHARDS=1 N_WORKERS=10 RUN_NAME=core-qwen3.5-9b-seed1-dtai STOP_AFTER="$STOP_AFTER" \
    SLURM_SUBMIT_DIR="$CCB" bash slurm/sweep.sbatch
RC=$?
echo "seed1_first_probe: sweep exit $RC; probe exit $PROBE_RC; $(date -u +%FT%TZ)"
exit "$RC"
