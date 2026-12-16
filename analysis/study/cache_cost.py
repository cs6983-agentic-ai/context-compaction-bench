"""Cache-aware cost: tokens per success when prefix-cache hits are discounted (fp4-35k.34).

Descriptive sensitivity only: no verdict, no Holm family. The registered cost metric (PREREG §3,
"Agent tokens" [U16]) counts every prompt token and does not discount prefix-cache hits; this
module asks how the tokens-per-success (TPS) comparison changes if they were discounted.

Why it matters. Full history (L0) grows its prompt append-only, so each call's prompt starts
with the previous call's prompt and a prefix cache (vLLM automatic prefix caching, provider
prompt caching) serves that part again. Compaction rewrites the middle of the prompt: a
truncation (L1) drops the oldest messages, masking (L2) replaces old tool outputs in place,
and a summary (L3, L4) is appended to the pinned system message, so the shared prefix ends
where the rewrite starts.

Method (reads the committed traces; no GPU, no LLM).
  Prompt  Each agent model call's prompt is rebuilt exactly as the agent sent it: the pinned
          system message (τ²'s system prompt; under L3/L4 + SUMMARY_SEP + the summary block,
          harness/agent.py), the view (harness.evaluation.measures.reconstruct_view, checked
          there against the trace's view_sha256) and the tool schemas, rendered by the agent
          model's own chat template (chat_template.jinja of the pinned revision, with
          add_generation_prompt and the server's enable_thinking=false, as vLLM renders it,
          slurm/serve_vllm.sh) and tokenized with the study tokenizer
          (harness.tokens.PINNED, qwen3.5-9b). Each summarizer call's prompt is its system
          prompt (harness.summarizer.system_prompt at the logged limit) + the logged input.
          The rendered length is checked against vLLM's logged prompt_tokens (validation:
          offset = rendered - logged per call; it is 0 on every call of the core runs).
  Hit     A call's cached tokens are the longest common token prefix of its prompt with the
          previous call's prompt in the same stream of the same episode (agent calls vs the
          previous agent call; summarizer calls vs the previous summarizer call). The other
          prompt tokens are new: new = logged prompt_tokens - cached, so new + cached is the
          logged count and the PREREG total is preserved exactly. An empty reply that was
          re-asked (retry_usage) sends the same prompt again: every attempt after the first is
          fully cached. Completion tokens are never discounted.
  Price   cost_w = agent tokens - (1 - w) * cached prompt tokens, with the cached-token weight
          w = 0.5 and w = 0.1 (assumptions: common provider prompt-cache discounts, e.g. 50%
          and 90% off cached input). w = 1 is the PREREG metric. TPS_w = Σ cost_w / Σ successes
          (ratio of sums), per condition (L0; L1–L4 r-pooled) and domain, with the registered
          bootstrap W (stats.py: task-clustered, domain-stratified, seed 20261207, 2000
          replicates) for levels and the paired L1–L4 minus L0 differences.
  Idealised  token-exact hits (vLLM caches whole 16-token blocks: slightly fewer hits for
          every policy), an unbounded cache, no sharing across episodes (a real server would
          also serve call 1's ~5k-token pinned prompt from other episodes: about the same saving
          per episode for every policy), and no reuse of the previous reply's KV (the reply
          re-enters the next prompt only under append-only growth, so counting it would favour
          L0 further).

Writes  <out>/cache_cost.json (per-condition estimates, validation, runtime),
        <out>/tables/T22_cache_cost.{csv,tex,md}, <out>/cache/cache_cost_episodes.csv (the
        per-episode prefix counts, reused while the trace file's sha256 and CACHE_VERSION are
        unchanged), and numbers.tex macros (macros below; \\NA when skipped).
Skipped (macros \\NA) with python -m analysis.study --no-cache-cost, when the traces were
tokenized with a non-HF tokenizer (cl100k test runs: no chat template), or when the tokenizer or
chat template is not in the Hugging Face cache (make setup fetches the tokenizer).
"""

from __future__ import annotations

import gzip
import hashlib
import json
import math
import os
import re
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from analysis.study import numbers as nb
from analysis.study import stats
from harness.runlog import sha256_file

SUMMARY_SEP = "\n\n"  # harness.context_manager.SUMMARY_SEP (pinned prompt | summary block)
WEIGHTS = {"Half": 0.5, "Tenth": 0.1}  # cached-token price relative to an uncached token
PREREG = "prereg"
POLICIES = ("L1", "L2", "L3", "L4")
ALL = ("L0",) + POLICIES
SCOPES = ("all", "airline", "retail")
TABLE = "T22_cache_cost"
JSON = "cache_cost.json"
CACHE_FILE = "cache_cost_episodes.csv"
CACHE_VERSION = 1
SECTION = "Cache-aware cost (fp4-35k.34; descriptive sensitivity, no verdict)"
# The study's vLLM server renders every request with these (slurm/serve_vllm.sh,
# --default-chat-template-kwargs).
SERVER_TEMPLATE_KWARGS = {"enable_thinking": False}
SPECIALS = re.compile(r"(<\|im_start\|>|<\|im_end\|>)")
COUNT_COLUMNS = (
    "agent_prompt_tokens",
    "agent_prompt_cached",
    "agent_completion_tokens",
    "summarizer_prompt_tokens",
    "summarizer_prompt_cached",
    "summarizer_completion_tokens",
)


def cost_column(name: str) -> str:
    return f"cache_cost_{name.lower()}"


# --- prefix overlap ------------------------------------------------------------------------------


def common_prefix(a: Sequence[int], b: Sequence[int]) -> int:
    """Length of the longest common prefix of two token sequences."""
    n = min(len(a), len(b))
    i = 0
    while i < n and a[i] == b[i]:
        i += 1
    return i


def split_specials(text: str) -> list[str]:
    """Text cut at the chat specials (kept as their own pieces). The tokenizer never merges
    across an added special token, so encoding the pieces one by one and concatenating gives
    the ids of the whole text, and repeated pieces are encoded once."""
    return [p for p in SPECIALS.split(text) if p]


def chunk_prefix(a: Sequence[tuple], b: Sequence[tuple]) -> int:
    """common_prefix of the flattened chunk lists, comparing whole equal chunks first."""
    i = n = 0
    while i < len(a) and i < len(b) and a[i] == b[i]:
        n += len(a[i])
        i += 1
    if i == len(a) or i == len(b):
        return n
    rest_a = [t for c in a[i:] for t in c]
    rest_b = [t for c in b[i:] for t in c]
    return n + common_prefix(rest_a, rest_b)


class ChatRenderer:
    """A chat template (transformers' Jinja conventions) + an encoder, with a chunk cache."""

    def __init__(
        self, template: str, encode: Callable[[str], list[int]], template_kwargs: dict | None = None
    ):
        import jinja2
        from jinja2.sandbox import ImmutableSandboxedEnvironment

        def tojson(x, ensure_ascii=False, indent=None, separators=None, sort_keys=False):
            return json.dumps(
                x,
                ensure_ascii=ensure_ascii,
                indent=indent,
                separators=separators,
                sort_keys=sort_keys,
            )

        def raise_exception(msg):
            raise jinja2.exceptions.TemplateError(msg)

        env = ImmutableSandboxedEnvironment(
            trim_blocks=True, lstrip_blocks=True, extensions=["jinja2.ext.loopcontrols"]
        )
        env.filters["tojson"] = tojson
        env.globals["raise_exception"] = raise_exception
        self.template = env.from_string(template)
        self.encode = encode
        self.kwargs = dict(template_kwargs or {})
        self._cache: dict[str, tuple] = {}

    def render(self, messages: list[dict], tools) -> str:
        return self.template.render(
            messages=messages, tools=tools or None, add_generation_prompt=True, **self.kwargs
        )

    def chunks(self, messages: list[dict], tools) -> list[tuple]:
        out = []
        for piece in split_specials(self.render(messages, tools)):
            ids = self._cache.get(piece)
            if ids is None:
                ids = self._cache[piece] = tuple(self.encode(piece))
                if len(self._cache) > 50_000:
                    self._cache.clear()
            out.append(ids)
        return out


# --- calls of one episode ------------------------------------------------------------------------


@dataclass
class Call:
    stream: str  # "agent" or "summarizer"
    messages: list[dict]
    tools: list | None
    attempts: list[int]  # logged prompt_tokens of each attempt, in order
    completion: int  # completion tokens over all attempts
    call: int = 0
    extra: dict = field(default_factory=dict)


def price_call(lcp: int, attempts: Sequence[int]) -> tuple[int, int]:
    """(new, cached) prompt tokens of one call: the first attempt is priced against the
    previous prompt (at most its own length cached); repeats of the same prompt are cached."""
    if not attempts:
        return 0, 0
    first = int(attempts[0])
    hit = max(0, min(int(lcp), first))
    return first - hit, hit + int(sum(attempts[1:]))


def _chat_message(d: dict) -> dict:
    """A bridge dict (tau2_adapter.to_dicts) as the OpenAI message vLLM templates: tool-call
    arguments parsed from their JSON string (vLLM does this before templating)."""
    role = d.get("role")
    if role == "assistant":
        m = {"role": "assistant", "content": d.get("content")}
        if d.get("tool_calls"):
            calls = []
            for tc in d["tool_calls"]:
                fn = tc.get("function", tc)
                args = fn.get("arguments")
                if isinstance(args, str):
                    try:
                        args = json.loads(args) if args.strip() else {}
                    except json.JSONDecodeError:
                        pass
                calls.append(
                    {
                        "id": tc.get("id"),
                        "type": "function",
                        "function": {"name": fn.get("name", ""), "arguments": args},
                    }
                )
            m["tool_calls"] = calls
        return m
    if role == "tool":
        return {"role": "tool", "content": d.get("content"), "tool_call_id": d.get("tool_call_id")}
    return {"role": role, "content": d.get("content")}


def episode_calls(
    records: list[dict],
    history: list[dict],
    system: str,
    tools: list,
    summarizer_system: Callable[[str, int], str],
) -> list[Call]:
    """Every priced call of an episode, in order: agent model calls (attempts = the discarded
    empty replies, then the logged reply) and summarizer calls with logged usage. A call with
    no logged usage (an error before any reply) costs nothing in the PREREG metric and is
    skipped here too."""
    from harness.evaluation.measures import reconstruct_view

    out = []
    for r in records:
        kind = r.get("kind")
        if kind == "model_call":
            attempts = [int(u.get("prompt_tokens") or 0) for u in r.get("retry_usage") or []]
            comp = sum(int(u.get("completion_tokens") or 0) for u in r.get("retry_usage") or [])
            if r.get("prompt_tokens") is not None:
                attempts.append(int(r["prompt_tokens"]))
                comp += int(r.get("completion_tokens") or 0)
            if not attempts:
                continue
            view = reconstruct_view(records, history, r["call"])
            sys_text = system
            if view and view[0].get("_summary"):
                sys_text = system + SUMMARY_SEP + view[0]["content"]
                view = view[1:]
            msgs = [{"role": "system", "content": sys_text}] + [_chat_message(d) for d in view]
            out.append(Call("agent", msgs, tools, attempts, comp, r["call"]))
        elif kind == "summarizer_call":
            u = r.get("usage") or {}
            if u.get("prompt_tokens") is None:
                continue
            msgs = [
                {"role": "system", "content": summarizer_system(r["policy"], r["limit"])},
                {"role": "user", "content": r.get("input") or ""},
            ]
            out.append(
                Call(
                    "summarizer",
                    msgs,
                    None,
                    [int(u["prompt_tokens"])],
                    int(u.get("completion_tokens") or 0),
                    r.get("call", 0),
                )
            )
    return out


def price_episode(calls: list[Call], renderer: ChatRenderer) -> dict:
    """Per-episode prompt (logged), cached and completion tokens per stream, and the
    rendered-minus-logged offset of every first attempt (validation)."""
    row = dict.fromkeys(COUNT_COLUMNS, 0)
    prev: dict = {}
    offsets = {"agent": [], "summarizer": []}
    n_agent = 0
    for c in calls:
        chunks = renderer.chunks(c.messages, c.tools)
        lcp = chunk_prefix(prev[c.stream], chunks) if c.stream in prev else 0
        prev[c.stream] = chunks
        new, cached = price_call(lcp, c.attempts)
        row[f"{c.stream}_prompt_tokens"] += new + cached
        row[f"{c.stream}_prompt_cached"] += cached
        row[f"{c.stream}_completion_tokens"] += c.completion
        offsets[c.stream].append(sum(len(x) for x in chunks) - c.attempts[0])
        n_agent += c.stream == "agent"
    row["n_priced_calls"] = n_agent
    for s, key in (("agent", "offset"), ("summarizer", "summarizer_offset")):
        row[f"{key}_min"] = min(offsets[s]) if offsets[s] else None
        row[f"{key}_max"] = max(offsets[s]) if offsets[s] else None
    return row


# --- traces on disk ------------------------------------------------------------------------------


class Context:
    """The study tokenizer and chat template, and the pinned prompts per domain (τ²)."""

    def __init__(self, spec: str, renderer: ChatRenderer):
        self.spec = spec
        self.renderer = renderer
        self._pinned: dict = {}

    @classmethod
    def load(cls, spec: str) -> Context:
        from tokenizers import Tokenizer

        from harness import tokens

        spec = tokens.PINNED.get(spec, spec)
        path = tokens._hf_tokenizer_path(spec)
        template = Path(path).with_name("chat_template.jinja")
        if not template.is_file():
            from huggingface_hub import hf_hub_download

            repo, _, rev = spec[len("hf:") :].partition("@")
            template = Path(
                hf_hub_download(repo_id=repo, filename="chat_template.jinja", revision=rev)
            )
        tok = Tokenizer.from_file(path)
        return cls(
            spec,
            ChatRenderer(
                template.read_text(encoding="utf-8"),
                lambda s: tok.encode(s, add_special_tokens=False).ids,
                SERVER_TEMPLATE_KWARGS,
            ),
        )

    def pinned(self, domain: str) -> tuple[str, list, str, str]:
        """(system prompt, tool schemas, sha256 of each as the trace meta records them)."""
        if domain not in self._pinned:
            from tau2.agent.llm_agent import AGENT_INSTRUCTION, SYSTEM_PROMPT

            from harness.tau2_adapter import fresh_environment

            env = fresh_environment(domain)
            system = SYSTEM_PROMPT.format(
                domain_policy=env.get_policy(), agent_instruction=AGENT_INSTRUCTION
            )
            tools = [t.openai_schema for t in env.get_tools()]
            sha = lambda s: hashlib.sha256(s.encode("utf-8")).hexdigest()  # noqa: E731
            self._pinned[domain] = (system, tools, sha(system), sha(json.dumps(tools)))
        return self._pinned[domain]

    def calls(self, trace_path: str, records: list[dict]) -> list[Call]:
        from harness import summarizer as sm
        from harness.evaluation.measures import history_dicts
        from harness.tau2_adapter import load_simulation

        meta = records[0]
        if meta.get("tokenizer") not in (None, self.spec):
            raise ValueError(f"{trace_path}: tokenizer {meta.get('tokenizer')} != {self.spec}")
        system, tools, sys_sha, tools_sha = self.pinned(meta["config"]["domain"])
        want = meta.get("prompt_sha256") or {}
        if want.get("agent_system") not in (None, sys_sha) or want.get("tools") not in (
            None,
            tools_sha,
        ):
            raise ValueError(f"{trace_path}: the pinned prompt differs from the run's")
        if want.get("summarizer") is not None and want["summarizer"] != sm.prompt_sha256(
            meta["config"]["policy"]
        ):
            raise ValueError(f"{trace_path}: the summarizer prompt differs from the run's")
        sim = load_simulation(trace_path.replace(".trace.jsonl.gz", ".sim.json.gz"))
        return episode_calls(records, history_dicts(sim), system, tools, sm.system_prompt)


def episode_row(trace_path: str, ctx: Context) -> dict:
    from harness.trace import read_trace

    records = read_trace(trace_path)
    row = price_episode(ctx.calls(trace_path, records), ctx.renderer)
    return {"episode_id": records[0]["episode_id"], **row}


_CTX: Context | None = None


def _init_worker(spec: str) -> None:
    global _CTX
    from harness.config import quiet_logs

    quiet_logs("ERROR")
    _CTX = Context.load(spec)


def _work(job: tuple[str, str]) -> dict:
    path, sha = job
    return {**episode_row(path, _CTX), "trace_sha256": sha, "cache_version": CACHE_VERSION}


def trace_paths(runs: Sequence[Path], episode_ids) -> dict[str, str]:
    """{episode id: trace path} over the run folders (each id in exactly one)."""
    out = {}
    for run in runs:
        for eid in episode_ids:
            p = Path(run) / "episodes" / f"{eid}.trace.jsonl.gz"
            if p.is_file():
                out[eid] = str(p)
    missing = sorted(set(episode_ids) - set(out))
    if missing:
        raise FileNotFoundError(
            f"{len(missing)} episodes have no trace in the run folders (e.g. {missing[0]})"
        )
    return out


def tokenizer_spec(path: str) -> str:
    """The tokenizer a trace's meta record names (every episode is checked against it)."""
    with gzip.open(path, "rt", encoding="utf-8") as f:
        spec = json.loads(f.readline()).get("tokenizer")
    if not spec:
        raise ValueError(f"{path}: the trace meta names no tokenizer")
    return spec


def compute(
    runs: Sequence[Path],
    episode_ids,
    cache_dir: Path | None = None,
    workers: int | None = None,
    log=print,
) -> pd.DataFrame:
    """Per-episode prefix counts for every episode id, reusing <cache_dir>/CACHE_FILE rows
    whose trace sha256 and CACHE_VERSION match."""
    paths = trace_paths(runs, list(episode_ids))
    shas = {eid: sha256_file(p) for eid, p in paths.items()}
    cached = pd.DataFrame()
    cache_path = None if cache_dir is None else Path(cache_dir) / CACHE_FILE
    if cache_path is not None and cache_path.exists():
        old = pd.read_csv(cache_path)
        ok = old["episode_id"].map(shas).eq(old["trace_sha256"]) & old["cache_version"].eq(
            CACHE_VERSION
        )
        cached = old[ok].drop_duplicates("episode_id")
    todo = [(paths[e], shas[e]) for e in paths if e not in set(cached.get("episode_id", []))]
    rows = []
    if todo:
        spec = tokenizer_spec(todo[0][0])
        from harness import tokens

        if not tokens.PINNED.get(spec, spec).startswith("hf:"):
            # e.g. cl100k test runs: no model chat template to rebuild the prompts with
            raise FileNotFoundError(f"tokenizer {spec!r} has no Hugging Face chat template")
        n = workers or max(1, min(8, (os.cpu_count() or 2) - 1))
        log(
            f"cache-aware cost: tokenizing the prompts of {len(todo)} episodes "
            f"({len(paths) - len(todo)} cached) with {n} workers"
        )
        if n == 1:
            _init_worker(spec)
            rows = [_work(j) for j in todo]
        else:
            with ProcessPoolExecutor(n, initializer=_init_worker, initargs=(spec,)) as pool:
                rows = list(pool.map(_work, todo, chunksize=8))
    table = pd.concat([cached, pd.DataFrame(rows)], ignore_index=True)
    if cache_path is not None and rows:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        table.to_csv(cache_path, index=False)
    return table.set_index("episode_id").loc[list(paths)].reset_index()


# --- estimates -----------------------------------------------------------------------------------


def attach(df: pd.DataFrame, counts: pd.DataFrame) -> pd.DataFrame:
    """df with the per-episode counts as cache_<column> columns (a copy)."""
    cols = ["episode_id", *COUNT_COLUMNS]
    c = counts[cols].rename(columns={k: f"cache_{k}" for k in COUNT_COLUMNS})
    out = df.merge(c, on="episode_id", how="left", validate="one_to_one")
    if out[[f"cache_{k}" for k in COUNT_COLUMNS]].isna().any().any():
        raise ValueError("cache-aware cost: an analysed episode has no prefix counts")
    return out


def add_costs(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    cached = d["cache_agent_prompt_cached"] + d["cache_summarizer_prompt_cached"]
    for name, w in WEIGHTS.items():
        d[cost_column(name)] = d["agent_tokens"] - (1.0 - w) * cached
    return d


def _num(x):
    return None if x is None or not np.isfinite(x) else float(x)


def estimates(df: pd.DataFrame, W: stats.BootWeights) -> dict:
    """Levels and paired differences vs L0 of TPS under each weighting, per scope."""
    from analysis.study import figures as fg

    d = fg.figure_frame(df, W.excluded, W.expected)
    rs = fg.r_values(d)
    cols = {PREREG: "agent_tokens", **{k: cost_column(k) for k in WEIGHTS}}
    rows = []
    for scope in SCOPES:
        sub, Ws = (d, W) if scope == "all" else (d[d["domain"] == scope], W.subset([scope]))
        l0 = stats.Cond("L0")
        for wname, col in cols.items():
            for p in ALL:
                cond = l0 if p == "L0" else stats.Cond(p, rs)
                lvl = stats.boot_ratio(sub, col, "success", cond, Ws)
                lo, hi = lvl.ci()
                row = {
                    "scope": scope,
                    "policy": p,
                    "weighting": wname,
                    "cached_weight": 1.0 if wname == PREREG else WEIGHTS[wname],
                    "tps": _num(lvl.point),
                    "tps_lo": _num(lo),
                    "tps_hi": _num(hi),
                    "diff": None,
                    "diff_lo": None,
                    "diff_hi": None,
                    "p": None,
                }
                if p != "L0":
                    dif = stats.contrast(sub, col, cond, l0, Ws, den="success")
                    dlo, dhi = dif.ci()
                    row.update(
                        diff=_num(dif.point),
                        diff_lo=_num(dlo),
                        diff_hi=_num(dhi),
                        p=_num(dif.p_two_sided()),
                    )
                mask = (sub["policy"] == p).to_numpy().copy()
                if p != "L0":
                    mask &= np.isin(sub["r"].round(9).to_numpy(), [round(r, 9) for r in rs])
                part = sub[mask]
                prompt = (
                    part["cache_agent_prompt_tokens"] + part["cache_summarizer_prompt_tokens"]
                ).sum()
                hit = (
                    part["cache_agent_prompt_cached"] + part["cache_summarizer_prompt_cached"]
                ).sum()
                row["hit_share"] = float(hit / prompt) if prompt else None
                row["n_episodes"] = int(len(part))
                rows.append(row)
    return {"rows": rows, "rs": list(rs), "seeds": sorted(int(s) for s in d["seed"].unique())}


def validation(counts: pd.DataFrame, df: pd.DataFrame) -> dict:
    """How well the rebuilt prompts match vLLM's counts, and that the per-episode token sums
    equal the evaluator's agent_tokens (episodes.csv)."""
    m = df[["episode_id", "agent_tokens"]].merge(counts, on="episode_id")
    total = (
        m[list(COUNT_COLUMNS)]
        .drop(columns=["agent_prompt_cached", "summarizer_prompt_cached"])
        .sum(axis=1)
    )
    off = counts[["offset_min", "offset_max"]].dropna()
    soff = counts[["summarizer_offset_min", "summarizer_offset_max"]].dropna()
    return {
        "n_episodes": int(len(counts)),
        "n_agent_calls": int(counts["n_priced_calls"].sum()),
        "offset_min": _int(off["offset_min"].min()),
        "offset_max": _int(off["offset_max"].max()),
        "summarizer_offset_min": _int(soff["summarizer_offset_min"].min()),
        "summarizer_offset_max": _int(soff["summarizer_offset_max"].max()),
        "token_mismatch_episodes": int((total != m["agent_tokens"]).sum()),
    }


def _int(x):
    return None if x is None or (isinstance(x, float) and math.isnan(x)) else int(x)


def run(
    df: pd.DataFrame,
    runs: Sequence[Path],
    W: stats.BootWeights,
    cache_dir: Path | None,
    workers: int | None = None,
    log=print,
) -> dict | None:
    """The cache-aware cost document, or None (printed reason) when it cannot be computed."""
    t0 = time.perf_counter()
    try:
        counts = compute(runs, df["episode_id"].tolist(), cache_dir, workers, log)
    except (OSError, ImportError) as e:
        log(f"skip T22 (cache-aware cost): {type(e).__name__}: {e}")
        return None
    d = add_costs(attach(df, counts))
    doc = {
        "description": "Descriptive sensitivity (fp4-35k.34), not a verdict: tokens per "
        "success when prefix-cache hits are discounted. See "
        "analysis/study/cache_cost.py for the method.",
        "cache_hit": "longest common token prefix with the previous call's prompt of the "
        "same stream (agent / summarizer) in the same episode; prompts rebuilt "
        "with the model's chat template and the study tokenizer",
        "weights": dict(WEIGHTS),
        "validation": validation(counts, df),
        "estimates": estimates(d, W),
        "bootstrap": {"n_boot": W.n_boot, "seed": W.seed},
    }
    doc["runtime_s"] = round(time.perf_counter() - t0, 1)
    v = doc["validation"]
    log(
        f"cache-aware cost: {v['n_episodes']} episodes, {v['n_agent_calls']} agent calls; "
        f"rendered - logged prompt tokens in [{v['offset_min']}, {v['offset_max']}] (agent), "
        f"[{v['summarizer_offset_min']}, {v['summarizer_offset_max']}] (summarizer); "
        f"{v['token_mismatch_episodes']} episodes whose token sum differs from agent_tokens; "
        f"{doc['runtime_s']} s"
    )
    return doc


# --- outputs -------------------------------------------------------------------------------------


def _k(x) -> str:
    """Thousands of tokens, 1 decimal, e.g. 212.6k (as the paper writes TPS)."""
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return nb.NA
    return nb._signed(float(x), lambda v: f"{v / 1e3:.1f}k")


def table(doc: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    raw = pd.DataFrame(doc["estimates"]["rows"])
    label = {PREREG: "PREREG (w=1)", **{k: f"cached x{w:g}" for k, w in WEIGHTS.items()}}
    shown = pd.DataFrame(
        {
            "scope": raw["scope"],
            "policy": raw["policy"],
            "weighting": raw["weighting"].map(label),
            "TPS": [_k(x).replace(nb.MINUS, "-") for x in raw["tps"]],
            "TPS 95% CI": [
                f"[{_k(a)}, {_k(b)}]".replace(nb.MINUS, "-")
                for a, b in zip(raw["tps_lo"], raw["tps_hi"])
            ],
            "vs L0": [
                "" if x is None or pd.isna(x) else _k(x).replace(nb.MINUS, "-") for x in raw["diff"]
            ],
            "vs L0 95% CI": [
                "" if a is None or pd.isna(a) else f"[{_k(a)}, {_k(b)}]".replace(nb.MINUS, "-")
                for a, b in zip(raw["diff_lo"], raw["diff_hi"])
            ],
            "cache hits": [
                f"{100 * x:.1f}%" if x is not None and not pd.isna(x) else ""
                for x in raw["hit_share"]
            ],
        }
    )
    return raw, shown


def write(doc: dict | None, out, tabs) -> list[Path]:
    """<out>/cache_cost.json and tables/T22_cache_cost; nothing when doc is None."""
    if doc is None:
        return []
    from analysis.study import figures as fg

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / JSON
    path.write_text(json.dumps(doc, indent=2, allow_nan=False) + "\n")
    raw, shown = table(doc)
    ws = " and ".join(f"{w:g}" for w in WEIGHTS.values())
    cap = (
        f"Cache-aware tokens per success (descriptive sensitivity, no verdict). PREREG: every "
        f"prompt token counted (w=1). Cached x w: prompt tokens that repeat the previous "
        f"call's exact token prefix in the same episode are priced at w = {ws} of an "
        f"uncached token (assumed provider discounts); completion tokens at 1. L1-L4 "
        f"r-pooled; vs L0 = paired difference; 95% CIs from the task-clustered bootstrap "
        f"(seed {doc['bootstrap']['seed']}, {doc['bootstrap']['n_boot']} replicates). Cache "
        f"hits = cached share of all prompt tokens."
    )
    return [path, *fg.write_table(raw, tabs, TABLE, caption=cap, display=shown)]


def _pol(p: str) -> str:
    return nb.macro_name(p)


def _scope_suffix(scope: str) -> str:
    return "" if scope == "all" else nb.macro_name(scope)


def macros(doc: dict | None, prefix: str = "") -> dict:
    """numbers.tex macros; the same names whatever the data, \\NA without a document.

    PREREG metric (quoted in paper/fp4/main.tex): TPS<Pol> (all), TPSLZeroAirline,
      TPSLZeroRetail, TPSDiff<Pol>CI (policy - L0, r-pooled).
    Cache-aware, w in {Half: 0.5, Tenth: 0.1}: TPSCache<W><Pol>[<Domain>],
      TPSCache<W>Diff<Pol>[<Domain>] and ...CI, CacheHitShare<Pol> (percent of prompt tokens
      cached, all domains), CacheWeight<W>.
    """
    out: dict = {}
    rows = (
        {}
        if doc is None
        else {(r["scope"], r["policy"], r["weighting"]): r for r in doc["estimates"]["rows"]}
    )

    def add(name, value, what):
        nb._add(out, prefix + name, value, what, SECTION)

    def get(scope, p, w):
        return rows.get((scope, p, w)) or {}

    for wname, w in WEIGHTS.items():
        add(
            f"CacheWeight{wname}",
            nb.NA if doc is None else f"{w:g}",
            f"assumed price of a cached prompt token relative to an uncached one ({wname})",
        )
    for p in ALL:
        add(
            f"TPS{_pol(p)}",
            _k(get("all", p, PREREG).get("tps")),
            f"TPS {p}, PREREG metric (agent tokens / successes), r-pooled",
        )
    for scope in ("airline", "retail"):
        add(
            f"TPSLZero{_scope_suffix(scope)}",
            _k(get(scope, "L0", PREREG).get("tps")),
            f"TPS L0, PREREG metric, {scope}",
        )
    for p in POLICIES:
        r = get("all", p, PREREG)
        add(
            f"TPSDiff{_pol(p)}CI",
            nb.ci(r.get("diff_lo"), r.get("diff_hi"), _k),
            f"TPS({p}) - TPS(L0), PREREG metric, r-pooled, 95% CI",
        )
    for wname in WEIGHTS:
        for scope in SCOPES:
            sfx = _scope_suffix(scope)
            for p in ALL:
                add(
                    f"TPSCache{wname}{_pol(p)}{sfx}",
                    _k(get(scope, p, wname).get("tps")),
                    f"cache-aware TPS ({wname}), {p}, {scope}",
                )
            for p in POLICIES:
                r = get(scope, p, wname)
                add(
                    f"TPSCache{wname}Diff{_pol(p)}{sfx}",
                    _k(r.get("diff")),
                    f"cache-aware TPS ({wname}) {p} - L0, {scope}",
                )
                add(
                    f"TPSCache{wname}Diff{_pol(p)}{sfx}CI",
                    nb.ci(r.get("diff_lo"), r.get("diff_hi"), _k),
                    f"cache-aware TPS ({wname}) {p} - L0, {scope}, 95% CI",
                )
    for p in ALL:
        add(
            f"CacheHitShare{_pol(p)}",
            nb.pct(get("all", p, PREREG).get("hit_share")),
            f"share of {p}'s prompt tokens that are prefix-cache hits, percent",
        )
    return out
