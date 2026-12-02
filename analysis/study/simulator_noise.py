"""Simulator non-determinism and vLLM's resolved engine settings (fp4-35k.33; review R5-4, R6-7): T27.

Descriptive only: no verdict, no outcome read. A seed fixes the user simulator only up to vLLM's
numerics. Every condition of a (domain, task, seed) block sends the simulator the same input
for its first message (the task's instructions and the fixed agent greeting, harness.episode
GREETING) with the same seed. But vLLM batches concurrent requests, and the batch composition
changes the floating-point reduction order and so the logits. The sampled reply therefore
depends on which other episodes were in flight. How vLLM batches depends on engine settings it
resolves from the GPU at start-up (max_num_batched_tokens, CUDA-graph capture sizes, KV cache
size). The serve command does not pin these and run.json did not record them (server.json does
from fp4-35k.33 on).

Block shares (tables/T27_simulator_noise): for each analysed seed, the (domain, task, seed)
  blocks that have a complete episode in every study condition, and the share of them whose
  first user-simulator message (its reply to the greeting, analysis.study.first_turn) is not the
  same in all conditions. Messages are compared on their text and tool calls. Every block
  counts, including blocks that rule A2 or another exclusion drops: the input to that message
  does not depend on the condition, so its spread measures serving noise, whatever is analysed
  later. Both analysis variants give the same counts.
Cross-GPU check: CROSS_CHECKS lists folders that re-ran some episode ids of an analysed seed on
  other hardware and are not analysed (D54: the first 113 seed-1 episodes on a Delta A40). Their
  first user messages are compared episode by episode with the analysed run's.
Engine settings (tables/T27_engine_settings): harness.vllm_log parsed from every
  <run>/logs/<job>/vllm.log of the analysed and cross-check folders, with the GPU from the
  server.json beside it.

Reads only <run>/episodes/<id>.sim.json.gz (messages up to the first user message) and
<id>.trace.jsonl.gz (meta record) of complete episodes, and <run>/logs/*/{vllm.log,server.json}.
Writes <out>/simulator_noise.json, tables T27_simulator_noise and T27_engine_settings
(.csv, .tex, .md) and numbers.tex macros (macros(); \\NA when skipped or a seed is absent).
"""

from __future__ import annotations

import gzip
import hashlib
import json
from collections.abc import Sequence
from pathlib import Path

import pandas as pd

from analysis.study import numbers as nb

TABLE = "T27_simulator_noise"
ENGINE_TABLE = "T27_engine_settings"
JSON = "simulator_noise.json"
SECTION = "Simulator non-determinism (fp4-35k.33, descriptive)"
SEED_NAMES = {1: "SeedOne", 2: "SeedTwo", 3: "SeedThree"}
# Folders that re-ran episode ids of an analysed seed on other hardware and are not analysed.
CROSS_CHECKS = ("results/2026-11-24-core-qwen3.5-9b",)  # seed 1, first 113 episodes, A40 (D54)
ENGINE_COLUMNS = (
    "max_num_batched_tokens",
    "max_decode_cudagraph_capture_requests",
    "max_cudagraph_capture_size",
    "kv_cache_tokens",
    "max_concurrency",
    "kv_cache_memory_gib",
    "attention_backend",
    "enable_prefix_caching",
    "enable_chunked_prefill",
    "max_seq_len",
    "vllm_version",
)


def _root() -> Path:
    from analysis.study import exclusions as ex

    return ex.ROOT


def _shown(run) -> str:
    try:
        return str(Path(run).resolve().relative_to(_root()))
    except ValueError:
        return str(run)


# --- first user messages -------------------------------------------------------------------------


def message_key(message: dict | None) -> str | None:
    """sha256 of a message's text and tool calls (None: the simulator never spoke)."""
    if message is None:
        return None
    body = json.dumps([message.get("content"), message.get("tool_calls")], sort_keys=True)
    return hashlib.sha256(body.encode()).hexdigest()


def first_messages(run) -> list[dict]:
    """One row per complete episode of `run`: episode_id, domain, task, seed, cond, key."""
    from analysis.study.first_turn import _meta, first_user_message
    from harness.evaluation.run_eval import complete_episodes

    rows = []
    for sim_path, trace_path in complete_episodes(str(run)):
        meta = _meta(trace_path)
        cfg = meta["config"]
        with gzip.open(sim_path, "rt", encoding="utf-8") as f:
            messages = json.load(f)["messages"]
        msg = first_user_message(messages, meta.get("preload_msgs"))
        cond = "L0" if cfg["policy"] == "L0" else f"{cfg['policy']} r={float(cfg['r'])}"
        rows.append(
            {
                "episode_id": meta["episode_id"],
                "domain": cfg["domain"],
                "task": str(cfg["task_id"]),
                "seed": int(cfg["seed"]),
                "cond": cond,
                "key": message_key(msg),
            }
        )
    return rows


def block_counts(rows: list[dict], seed: int, n_conds: int | None, tasks=None) -> dict:
    """Blocks of `seed` with an episode in all n_conds conditions (n_conds None: the most
    conditions any block has), and how many of them hold more than one first message."""
    by_block: dict = {}
    for r in rows:
        if r["seed"] == seed and (tasks is None or (r["domain"], r["task"]) in tasks):
            by_block.setdefault((r["domain"], r["task"]), {})[r["cond"]] = r["key"]
    if not by_block:
        return {
            "seed": seed,
            "blocks": 0,
            "differ": 0,
            "share": None,
            "incomplete_blocks": 0,
            "distinct_messages": {},
            "by_domain": {},
        }
    need = n_conds or max(len(b) for b in by_block.values())
    full = {k: b for k, b in by_block.items() if len(b) == need}
    distinct = {k: len(set(b.values())) for k, b in full.items()}
    differ = sum(n > 1 for n in distinct.values())
    by_domain = {}
    for dom in sorted({d for d, _ in full}):
        ns = [n for (d, _), n in distinct.items() if d == dom]
        by_domain[dom] = {"blocks": len(ns), "differ": sum(n > 1 for n in ns)}
    hist: dict = {}
    for n in distinct.values():
        hist[str(n)] = hist.get(str(n), 0) + 1
    return {
        "seed": seed,
        "blocks": len(full),
        "differ": differ,
        "share": differ / len(full) if full else None,
        "incomplete_blocks": len(by_block) - len(full),
        "distinct_messages": dict(sorted(hist.items(), key=lambda kv: int(kv[0]))),
        "by_domain": by_domain,
    }


def cross_check(reference: list[dict], other: list[dict]) -> dict:
    """Episode-by-episode agreement of first messages for the episode ids both folders hold."""
    ref = {r["episode_id"]: r["key"] for r in reference}
    common = [r for r in other if r["episode_id"] in ref]
    same = sum(r["key"] == ref[r["episode_id"]] for r in common)
    return {
        "episodes": len(common),
        "same": same,
        "share_same": same / len(common) if common else None,
        "seeds": sorted({r["seed"] for r in common}),
    }


# --- engine settings -----------------------------------------------------------------------------


def engine_rows(run, role: str) -> list[dict]:
    """One row per <run>/logs/<job>/vllm.log: GPU (server.json) and the resolved settings."""
    from harness import vllm_log

    rows = []
    for log in sorted(Path(run).glob("logs/*/vllm.log")):
        sj = log.parent / "server.json"
        server = json.loads(sj.read_text()) if sj.exists() else {}
        settings = server.get("engine") or vllm_log.from_file(log)
        rows.append(
            {
                "run": _shown(run),
                "role": role,
                "job": log.parent.name,
                "gpu": server.get("gpu"),
                **{k: settings.get(k) for k in ENGINE_COLUMNS},
                "max_num_batched_tokens_from": settings.get("max_num_batched_tokens_from"),
            }
        )
    return rows


# --- document ------------------------------------------------------------------------------------


def run(
    runs: Sequence[Path],
    seeds: Sequence[int],
    n_conds: int | None = None,
    tasks=None,
    cross_checks: Sequence[str] = CROSS_CHECKS,
    log=print,
) -> dict | None:
    """The T27 document, or None (printed reason) when the episode files cannot be read."""
    try:
        by_run = [(r, first_messages(r)) for r in runs]
    except (OSError, ImportError, ValueError, KeyError) as e:
        log(f"skip T27 (simulator noise): {type(e).__name__}: {e}")
        return None
    rows = [x for _, rs in by_run for x in rs]
    if not rows:
        log("skip T27 (simulator noise): no complete episode files in the run folders")
        return None
    blocks = [block_counts(rows, int(s), n_conds, tasks) for s in sorted(seeds)]
    engine = [x for r in runs for x in engine_rows(r, "analysed")]
    checks = []
    for folder in cross_checks:
        path = _root() / folder
        if not (path / "episodes").is_dir():
            continue
        other = first_messages(path)
        engine += engine_rows(path, "cross-check")
        for r, rs in by_run:
            c = cross_check(rs, other)
            if c["episodes"]:
                checks.append({"reference": _shown(r), "other": folder, **c})
    for b in blocks:
        log(
            f"simulator noise: seed {b['seed']}: first user message differs between conditions "
            f"in {b['differ']} of {b['blocks']} blocks"
        )
    for c in checks:
        log(
            f"simulator noise: {c['other']} vs {c['reference']}: same first message in "
            f"{c['same']} of {c['episodes']} episodes"
        )
    return {
        "description": "Descriptive (fp4-35k.33), no verdict: blocks whose first "
        "user-simulator message differs between conditions despite the same "
        "input and seed, a cross-GPU check, and vLLM's resolved engine "
        "settings. See analysis/study/simulator_noise.py.",
        "n_conditions": n_conds,
        "blocks": blocks,
        "cross_checks": checks,
        "engine": engine,
    }


# --- outputs -------------------------------------------------------------------------------------


def _pct(x) -> str:
    return "" if x is None else f"{100 * x:.1f}"


def tables(doc: dict) -> dict:
    """{name: (raw, shown)} for T27_simulator_noise and T27_engine_settings."""
    raw = pd.DataFrame(
        [
            {
                "comparison": "conditions of a block",
                "seed": b["seed"],
                "units": "blocks",
                "n": b["blocks"],
                "differ": b["differ"],
                "share_differ": b["share"],
                "incomplete_blocks": b["incomplete_blocks"],
            }
            for b in doc["blocks"]
        ]
        + [
            {
                "comparison": f"{c['other']} vs {c['reference']}",
                "seed": ",".join(map(str, c["seeds"])),
                "units": "episodes",
                "n": c["episodes"],
                "differ": c["episodes"] - c["same"],
                "share_differ": 1 - c["share_same"],
                "incomplete_blocks": None,
            }
            for c in doc["cross_checks"]
        ]
    )
    shown = (
        pd.DataFrame(
            {
                "Comparison": raw["comparison"],
                "Seed": raw["seed"],
                "Units": raw["units"],
                "N": raw["n"],
                "Differ": raw["differ"],
                "Differ %": [_pct(x) for x in raw["share_differ"]],
            }
        )
        if len(raw)
        else raw
    )
    eng = pd.DataFrame(doc["engine"])
    eshown = eng
    if len(eng):
        eshown = pd.DataFrame(
            {
                "Run": eng["run"].str.replace("results/", "", regex=False),
                "Job": eng["job"],
                "GPU": eng["gpu"],
                "Batched tokens": [
                    f"{v}" + ("*" if f == "compile_ranges_endpoints" else "")
                    if v is not None
                    else ""
                    for v, f in zip(
                        eng["max_num_batched_tokens"], eng["max_num_batched_tokens_from"]
                    )
                ],
                "Decode graphs up to": eng["max_decode_cudagraph_capture_requests"],
                "KV cache tokens": eng["kv_cache_tokens"],
                "Concurrency": eng["max_concurrency"],
            }
        )
    return {TABLE: (raw, shown), ENGINE_TABLE: (eng, eshown)}


def write(doc: dict | None, out, tabs) -> list[Path]:
    """<out>/simulator_noise.json and the two T27 tables; nothing when doc is None."""
    if doc is None:
        return []
    from analysis.study import figures as fg

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / JSON
    path.write_text(json.dumps(doc, indent=2, allow_nan=False) + "\n")
    t = tables(doc)
    cap = (
        "Simulator non-determinism (descriptive; no verdict). Blocks (domain, task, seed) "
        "with a complete episode in every condition whose first user-simulator message "
        "(reply to the fixed greeting, same input and seed in every condition) is not the "
        "same in all conditions; every block counts, A2 blocks included. Cross-check rows: "
        "the same episode ids re-run on another GPU, compared episode by episode. The "
        "differences come from vLLM batching (see T27_engine_settings)."
    )
    ecap = (
        "vLLM engine settings resolved at start-up, per job, from vllm.log (not set by the "
        "serve command). Batched tokens: max_num_batched_tokens (* inferred from the "
        "compile range, which vLLM sets to it; the A40 log has no scheduler line). Decode "
        "graphs up to: largest decode batch (requests) with a captured CUDA graph. "
        "Concurrency: requests of the full context length the KV cache holds."
    )
    files = [path]
    files += fg.write_table(t[TABLE][0], tabs, TABLE, caption=cap, display=t[TABLE][1])
    files += fg.write_table(
        t[ENGINE_TABLE][0], tabs, ENGINE_TABLE, caption=ecap, display=t[ENGINE_TABLE][1]
    )
    return files


def macros(doc: dict | None, prefix: str = "") -> dict:
    """numbers.tex macros; the same names whatever the data, \\NA when absent.

    FirstUserMsgDiffers<Seed>       blocks whose first user message differs between conditions
    FirstUserMsgBlocks<Seed>        blocks with every condition complete (the denominator)
    FirstUserMsgDiffersShare<Seed>  the share, %
      for Seed in SeedOne, SeedTwo, SeedThree (\\NA until that seed is analysed);
    FirstUserMsgCrossGPUSame / FirstUserMsgCrossGPUEpisodes  episodes of the cross-check
      folder (A40) with the same first message as the analysed run (GH200) / compared;
    EngineBatchedTokens, EngineDecodeGraphMax, EngineKVCacheTokens  the analysed runs'
      resolved settings (\\NA unless every analysed job agrees), and CrossGPUBatchedTokens,
      CrossGPUDecodeGraphMax, CrossGPUKVCacheTokens for the cross-check folder's jobs.
    """
    out: dict = {}

    def add(name, value, what):
        nb._add(out, prefix + name, value, what, SECTION)

    by_seed = {} if doc is None else {b["seed"]: b for b in doc["blocks"]}
    for s, S in SEED_NAMES.items():
        b = by_seed.get(s) or {}
        add(
            f"FirstUserMsgDiffers{S}",
            nb.count(b.get("differ")) if b.get("blocks") else nb.NA,
            f"seed {s}: blocks whose first user-simulator message differs between conditions",
        )
        add(
            f"FirstUserMsgBlocks{S}",
            nb.count(b.get("blocks")) if b.get("blocks") else nb.NA,
            f"seed {s}: blocks with a complete episode in every condition",
        )
        add(
            f"FirstUserMsgDiffersShare{S}",
            nb.pct(b.get("share")),
            f"seed {s}: share of blocks whose first user message differs, %",
        )
    checks = [] if doc is None else doc["cross_checks"]
    same = sum(c["same"] for c in checks) if checks else None
    eps = sum(c["episodes"] for c in checks) if checks else None
    add(
        "FirstUserMsgCrossGPUSame",
        nb.count(same),
        "cross-check episodes (other GPU) with the same first user message as the analysed run",
    )
    add("FirstUserMsgCrossGPUEpisodes", nb.count(eps), "cross-check episodes compared")
    engine = [] if doc is None else doc["engine"]
    for role, head in (("analysed", "Engine"), ("cross-check", "CrossGPU")):
        rows = [r for r in engine if r["role"] == role]
        for col, name, what in (
            ("max_num_batched_tokens", "BatchedTokens", "max_num_batched_tokens"),
            (
                "max_decode_cudagraph_capture_requests",
                "DecodeGraphMax",
                "largest decode batch with a captured CUDA graph",
            ),
            ("kv_cache_tokens", "KVCacheTokens", "KV cache size, tokens"),
        ):
            vals = {r[col] for r in rows}
            add(
                head + name,
                nb.count(vals.pop()) if len(vals) == 1 else nb.NA,
                f"vLLM resolved {what} ({role} jobs; \\NA unless they agree)",
            )
    return out


def status(doc: dict | None):
    if doc is None:
        return "skipped"
    return {
        "blocks": [{k: b[k] for k in ("seed", "blocks", "differ")} for b in doc["blocks"]],
        "cross_checks": [
            {k: c[k] for k in ("other", "episodes", "same")} for c in doc["cross_checks"]
        ],
        "engine_jobs": len(doc["engine"]),
    }
