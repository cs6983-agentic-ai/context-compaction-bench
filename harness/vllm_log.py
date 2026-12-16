"""vLLM's resolved engine settings, parsed from its start-up log (fp4-35k.33).

The serve command (server.json "serve_cmd") pins only the flags we pass. vLLM resolves the rest
at start-up from the GPU: on an A40 (48 GB) it batches at most 2,048 tokens per step and captures
CUDA graphs for decode batches of up to 256 requests; on a GH200 (96 GB) 8,192 tokens and 512
requests, and its KV cache holds about three times as many tokens. Batch composition changes the
floating-point reduction order, so the same request with the same seed can sample a different
reply (review R5-4, R6-7). This module reads those resolved settings back out of vllm.log so that
server.json (slurm/serve_vllm.sh server_info) records them for future runs and
analysis/study/simulator_noise.py (T27) can tabulate them for runs that predate that.

Standard library only: server_info runs it with the vLLM venv's Python.

    python harness/vllm_log.py <vllm.log>    # prints the settings as JSON
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

# The engine's config dump (vllm/v1/engine/core.py), one line.
_ENGINE = re.compile(
    r"Initializing a V1 LLM engine \(v(?P<version>[^)]+)\) with config: (?P<cfg>.*)$"
)
_PATTERNS = {
    # "Chunked prefill is enabled with max_num_batched_tokens=8192." (not logged on every GPU)
    "max_num_batched_tokens": (re.compile(r"max_num_batched_tokens=(\d+)"), int),
    "kv_cache_tokens": (
        re.compile(r"GPU KV cache size: ([\d,]+) tokens"),
        lambda s: int(s.replace(",", "")),
    ),
    "max_concurrency": (
        re.compile(
            r"Maximum concurrency for [\d,]+ tokens per request: "
            r"([\d.]+)x"
        ),
        float,
    ),
    "kv_cache_memory_gib": (re.compile(r"Available KV cache memory: ([\d.]+) GiB"), float),
    "attention_backend": (re.compile(r"Using (\w+) attention backend"), str),
    "kv_cache_blocks": (re.compile(r"Extended KV cache to (\d+) blocks"), int),
}
# key=value fields of the engine config line
_CFG_SCALARS = (
    "dtype",
    "max_seq_len",
    "seed",
    "enable_prefix_caching",
    "enable_chunked_prefill",
    "kv_cache_dtype",
    "tensor_parallel_size",
    "quantization",
)
# 'key': value fields of its compilation_config dict
_CFG_COMPILE = (
    "compile_ranges_endpoints",
    "max_cudagraph_capture_size",
    "max_decode_cudagraph_capture_requests",
    "max_prefill_cudagraph_capture_tokens",
)
_LISTS = ("cudagraph_capture_sizes", "decode_cudagraph_capture_request_sizes")

KEYS = (
    "vllm_version",
    *_PATTERNS,
    "max_num_batched_tokens_from",
    *_CFG_SCALARS,
    *_CFG_COMPILE,
    "cudagraph_mode",
    *_LISTS,
)


def _value(s: str):
    s = s.strip().rstrip(")")
    if s in ("True", "False"):
        return s == "True"
    if s == "None":
        return None
    try:
        return int(s)
    except ValueError:
        pass
    try:
        return float(s)
    except ValueError:
        return s.strip("'")


def _int_list(s: str) -> list[int]:
    return [int(x) for x in re.findall(r"\d+", s)]


def engine_config(line: str) -> dict:
    """Settings from vLLM's 'Initializing a V1 LLM engine ... with config:' line."""
    m = _ENGINE.search(line)
    if not m:
        return {}
    cfg, out = m["cfg"], {"vllm_version": m["version"]}
    for k in _CFG_SCALARS:
        v = re.search(rf"(?:^|, ){k}=([^,]+)", cfg)
        if v:
            out[k] = _value(v[1])
    for k in _CFG_COMPILE:
        v = re.search(rf"'{k}': (\[[^\]]*\]|[^,}}]+)", cfg)
        if v:
            out[k] = _int_list(v[1]) if v[1].startswith("[") else _value(v[1])
    v = re.search(r"'cudagraph_mode': <CUDAGraphMode\.(\w+)", cfg)
    if v:
        out["cudagraph_mode"] = v[1]
    for k in _LISTS:
        v = re.search(rf"'{k}': \[([^\]]*)\]", cfg)
        if v:
            out[k] = _int_list(v[1])
    return out


def engine_settings(text: str) -> dict:
    """Every key of KEYS (None when the log does not show it), from the log's first engine
    start; lines after its 'init engine' line (request logs) are not read.
    max_num_batched_tokens_from says where max_num_batched_tokens came from ("scheduler" or
    "compile_ranges_endpoints")."""
    out: dict = dict.fromkeys(KEYS)
    for line in text.splitlines():
        if "Initializing a V1 LLM engine" in line and out["vllm_version"] is None:
            out.update(engine_config(line))
        for k, (pat, conv) in _PATTERNS.items():
            if out[k] is None:
                m = pat.search(line)
                if m:
                    out[k] = conv(m[1])
        if "init engine (profile, create kv cache" in line:
            break
    # The scheduler logs max_num_batched_tokens only on some GPUs (not on the A40). The compile
    # range then ends at it: vLLM's default compile_ranges_endpoints is [max_num_batched_tokens].
    if out["max_num_batched_tokens"] is not None:
        out["max_num_batched_tokens_from"] = "scheduler"
    elif out["compile_ranges_endpoints"]:
        out["max_num_batched_tokens"] = out["compile_ranges_endpoints"][-1]
        out["max_num_batched_tokens_from"] = "compile_ranges_endpoints"
    return out


def from_file(path) -> dict:
    """engine_settings of a vllm.log file (decoded leniently: logs may hold partial UTF-8)."""
    return engine_settings(Path(path).read_text(encoding="utf-8", errors="replace"))


if __name__ == "__main__":
    print(json.dumps(from_file(sys.argv[1]), indent=1))
