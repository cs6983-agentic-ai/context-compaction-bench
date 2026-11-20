# Sourced after slurm/common.sh. Every vLLM flag the study uses lives here (spec §6.9).
#   start_vllm PROFILE LOGFILE   start the server in the background (sets VLLM_PID)
#   wait_vllm SECONDS            block until /v1/models answers; prints seconds waited
#   stop_vllm                    stop the server
#   model_revision               commit SHA of the cached snapshot of $HF_REPO

start_vllm() {
  local profile="$1" log="$2"
  # shellcheck disable=SC1090
  source "$REPO_ROOT/slurm/models/$profile.env"
  export HF_REPO SERVED_NAME
  # EXTRA_FLAGS is intentionally unquoted so it can hold several flags.
  # shellcheck disable=SC2086
  HF_HUB_OFFLINE=1 "$VLLM_VENV/bin/vllm" serve "$HF_REPO" \
    --served-model-name "$SERVED_NAME" \
    --host 127.0.0.1 --port "$VLLM_PORT" \
    --max-model-len 40960 \
    --enable-auto-tool-choice --tool-call-parser "$TOOL_PARSER" \
    --default-chat-template-kwargs '{"enable_thinking": false}' \
    --enable-prefix-caching \
    --gpu-memory-utilization 0.90 \
    --seed 0 \
    $EXTRA_FLAGS >"$log" 2>&1 &
  VLLM_PID=$!
}

wait_vllm() {
  local limit="$1" waited=0
  until curl -sf "http://127.0.0.1:$VLLM_PORT/v1/models" >/dev/null; do
    if ! kill -0 "$VLLM_PID" 2>/dev/null; then
      echo "vLLM exited during startup" >&2
      return 1
    fi
    sleep 5
    waited=$((waited + 5))
    if [ "$waited" -ge "$limit" ]; then
      echo "vLLM not healthy after ${limit}s" >&2
      return 1
    fi
  done
  echo "$waited"
}

stop_vllm() {
  if [ -n "${VLLM_PID:-}" ]; then
    kill "$VLLM_PID" 2>/dev/null || true
    wait "$VLLM_PID" 2>/dev/null || true
    VLLM_PID=""
  fi
}

model_revision() {
  cat "$HF_HOME/hub/models--${HF_REPO//\//--}/refs/main"
}
