# Sourced after slurm/common.sh. Every vLLM flag the study uses lives here (spec §6.9).
#   start_vllm PROFILE LOGFILE   start the server in the background (sets VLLM_PID, VLLM_CMD),
#                                at the cached snapshot's revision (--revision, D66)
#   wait_vllm SECONDS            block until /v1/models answers; prints seconds waited
#   stop_vllm                    stop the server
#   model_revision               commit SHA of the cached snapshot of $HF_REPO
#   server_info OUT.json         what is being served, for run.json (spec §6.8): profile,
#                                repo, revision, the exact command, versions, GPU, template hashes,
#                                and the engine settings vLLM resolved at start-up (fp4-35k.33:
#                                batch size, CUDA-graph sizes, KV cache; they depend on the GPU),
#                                parsed from start_vllm's log by harness/vllm_log.py, plus VLLM_* env

start_vllm() {
  local profile="$1" log="$2"
  # shellcheck disable=SC1090
  source "$REPO_ROOT/slurm/models/$profile.env"
  export HF_REPO SERVED_NAME
  export VLLM_PROFILE="$profile"
  VLLM_LOG="$log"   # server_info parses vLLM's resolved engine settings from it
  # fp4-35k.45 (D66): serve the cached snapshot by its commit SHA, the revision server_info
  # records and harness.sweep.check_revision compares with the manifest. Before this, vLLM
  # was started without --revision and the snapshot was only checked afterwards.
  local revision
  revision=$(model_revision)
  # EXTRA_FLAGS is intentionally unquoted so it can hold several flags.
  # shellcheck disable=SC2206
  VLLM_CMD=("$VLLM_VENV/bin/vllm" serve "$HF_REPO"
    --revision "$revision" --tokenizer-revision "$revision"
    --served-model-name "$SERVED_NAME"
    --host 127.0.0.1 --port "$VLLM_PORT"
    --max-model-len 40960
    --enable-auto-tool-choice --tool-call-parser "$TOOL_PARSER"
    --default-chat-template-kwargs '{"enable_thinking": false}'
    --enable-prefix-caching
    --gpu-memory-utilization 0.90
    --seed 0
    --generation-config vllm   # vLLM's neutral sampling defaults for every model (D40)
    $EXTRA_FLAGS)
  HF_HUB_OFFLINE=1 "${VLLM_CMD[@]}" >"$log" 2>&1 &
  VLLM_PID=$!
}

wait_vllm() {
  local limit="$1" waited=0
  until curl -sf --max-time 10 "http://127.0.0.1:$VLLM_PORT/v1/models" >/dev/null; do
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
    local kids
    kids=$(pgrep -P "$VLLM_PID" 2>/dev/null || true)   # vLLM's engine-core process(es)
    kill "$VLLM_PID" 2>/dev/null || true
    wait "$VLLM_PID" 2>/dev/null || true
    # shellcheck disable=SC2086
    [ -n "$kids" ] && kill $kids 2>/dev/null || true
    VLLM_PID=""
    # The next server (smoke's second model) refuses to start unless 90% of GPU memory is
    # free, so wait (up to 90 s) until the engine core has released it.
    local i used
    for i in $(seq 1 18); do
      used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -1 || echo 0)
      [ "${used:-0}" -lt 1024 ] && break
      sleep 5
    done
  fi
}

model_revision() {
  cat "$HF_HOME/hub/models--${HF_REPO//\//--}/refs/main"
}

server_info() {
  local out="$1" snap gpu driver
  snap="$HF_HOME/hub/models--${HF_REPO//\//--}/snapshots/$(model_revision)"
  gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1 || true)
  driver=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -1 || true)
  "$VLLM_VENV/bin/python" - "$out" "$snap" "$gpu" "$driver" "${VLLM_LOG:-}" "${VLLM_CMD[@]}" <<'PY'
import hashlib, importlib.metadata as md, json, os, pathlib, sys

out, snap, gpu, driver, log, *cmd = sys.argv[1:]


def version(dist):
    try:
        return md.version(dist)
    except md.PackageNotFoundError:
        return None


def sha(name):
    p = pathlib.Path(snap, name)
    return hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else None


try:
    import torch
    cuda = torch.version.cuda
except ImportError:
    cuda = None
info = {
    "profile": os.environ.get("VLLM_PROFILE"), "hf_repo": os.environ["HF_REPO"],
    "served_name": os.environ["SERVED_NAME"], "revision": pathlib.Path(snap).name,
    "serve_cmd": cmd, "vllm": version("vllm"), "torch": version("torch"),
    "transformers": version("transformers"), "cuda": cuda, "cuda_driver": driver or None,
    "gpu": gpu or None, "chat_template_sha256": sha("chat_template.jinja"),
    "tokenizer_config_sha256": sha("tokenizer_config.json"),
}
# fp4-35k.33: what vLLM resolved from the GPU (max_num_batched_tokens, CUDA-graph capture sizes,
# KV cache tokens, ...). Batching changes the numerics, so a seed fixes the sampled reply only
# for the same engine settings. Called after wait_vllm, so the start-up lines are in the log.
sys.path.insert(0, os.environ["REPO_ROOT"])
from harness import vllm_log  # noqa: E402

info["engine"] = vllm_log.from_file(log) if log and os.path.exists(log) else None
info["vllm_env"] = {k: v for k, v in sorted(os.environ.items()) if k.startswith("VLLM_")
                    and k not in ("VLLM_VENV", "VLLM_PORT", "VLLM_PROFILE")}
pathlib.Path(out).write_text(json.dumps(info, indent=1) + "\n")
PY
}
