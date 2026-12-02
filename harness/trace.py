"""Per-episode trace: gzipped JSONL, schema FROZEN at SCHEMA_VERSION (spec §6.7).

Files, per episode, under `<out_dir>/episodes/` (`episode_paths`):
  <id>.sim.json.gz      τ²'s SimulationRun dump: the canonical trajectory (written by run_one)
  <id>.trace.jsonl.gz   this module's records, one JSON object per line
Both are written as `<path>.partial` and renamed when the episode ends. An episode is
complete iff its trace has an `end` record that is not `retryable` (`is_complete`);
run_one renames the sim first, so a complete trace implies a complete sim.

Records (every record has "kind"; field table: the P2 plan, "Trace schema v1 (FROZEN)"):
  meta             first record: schema, episode id, config, budgets, seeds, models, hashes
  compaction       {call, event, snapshot}: one per round, before that call's model_call
  summarizer_call  {call, ...}: one per summarizer request (L3/L4), before its compaction;
                   a failed one has ok false, error, error_class and infra (D39: an
                   endpoint failure is logged here, never ends the episode)
  model_call       {call, history_len, view_len, view_tokens, prompt_tokens, ...,
                   retry_usage: [{prompt_tokens, completion_tokens}] of discarded empty replies}
  early_end        the agent or an endpoint ended the episode with an exception
  end              last record (exactly one meta and one end: `structure_problems`, checked
                   by `harness.sweep collect`): outcome and counts (rounds = compacting rounds only;
                   noop_rounds, cut_rounds: see harness/context_manager.py; summarizer_usage
                   counts failures and infra_failures); agent_usage =
                   agent-call tokens summed over model_call records, retry_usage included

`call` is the 1-based number of the agent model call a record belongs to: model_call
records number themselves; compaction and summarizer_call records carry the number of the
model call they precede.

Canonical view (`view_sha256`): the view is the list of bridge dicts the manager returns
(tau2_adapter.to_dicts format, after the pinned system prompt), with the summary block, if
any, prepended as {"role": "system", "content": <block>} (`model_view`). Keys starting
with "_" are bookkeeping (_idx, _stub, _summary) and are dropped (`canonical_view`); the
rest is serialized with sorted keys, compact separators and UTF-8 (`canonical_json`).
The agent and measures.reconstruct_view hash with these same functions.
"""

import gzip
import hashlib
import json
import os
import zlib

SCHEMA_VERSION = 1


# --------------------------------------------------------------------------- #
# Canonical view and its hash
# --------------------------------------------------------------------------- #
def model_view(view: list[dict], summary: str | None) -> list[dict]:
    """The view as the model sees it after the pinned prompt: summary block first, if any."""
    if summary is None:
        return list(view)
    return [{"role": "system", "content": summary, "_summary": True}, *view]


def canonical_view(view: list[dict]) -> list[dict]:
    """The view without bookkeeping keys (any key starting with "_")."""
    return [{k: v for k, v in m.items() if not k.startswith("_")} for m in view]


def canonical_json(obj) -> str:
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def view_sha256(view: list[dict]) -> str:
    """sha256 of the canonical view (pass `model_view(view, summary)` for L3/L4)."""
    return hashlib.sha256(canonical_json(canonical_view(view)).encode("utf-8")).hexdigest()


# --------------------------------------------------------------------------- #
# Paths and reading
# --------------------------------------------------------------------------- #
def episode_paths(out_dir: str, episode_id: str) -> tuple[str, str]:
    """(sim_path, trace_path) of one episode under <out_dir>/episodes/."""
    d = os.path.join(out_dir, "episodes")
    return (
        os.path.join(d, episode_id + ".sim.json.gz"),
        os.path.join(d, episode_id + ".trace.jsonl.gz"),
    )


def _open_text(path: str):
    with open(path, "rb") as f:
        gz = f.read(2) == b"\x1f\x8b"
    return gzip.open(path, "rt", encoding="utf-8") if gz else open(path, encoding="utf-8")


def read_trace(path: str) -> list[dict]:
    """All records of a trace (gzipped or plain JSONL, final or .partial)."""
    with _open_text(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def record_kinds(trace_path: str) -> list:
    """The `kind` of every record of a trace, in order. Raises like `read_trace` on a file
    that does not read cleanly."""
    return [r.get("kind") for r in read_trace(trace_path)]


def structure_problems(kinds: list) -> list[str]:
    """What is wrong with a trace's record sequence (D52): it must hold exactly one `meta`
    record, first, and exactly one `end` record, last. [] when it is well formed."""
    problems = []
    n_meta, n_end = kinds.count("meta"), kinds.count("end")
    if n_meta != 1:
        problems.append(f"{n_meta} meta records (expected 1)")
    elif kinds[0] != "meta":
        problems.append("meta is not the first record")
    if n_end != 1:
        problems.append(f"{n_end} end records (expected 1)")
    elif kinds[-1] != "end":
        problems.append("end is not the last record")
    return problems


def is_complete(trace_path: str) -> bool:
    """True iff the (final, renamed) trace exists, reads cleanly and ends with an `end`
    record that is not `retryable`. An infrastructure ending is written as a full trace
    before the sweep sets its files aside (episodes/infra/); if the process dies in between,
    the episode must still be re-run, never counted as done (fp4-1ey.8 #5)."""
    try:
        records = read_trace(trace_path)
    except (OSError, EOFError, ValueError, zlib.error):
        return False
    return bool(records) and records[-1].get("kind") == "end" and not records[-1].get("retryable")


def write_gz_atomic(path: str, text: str) -> None:
    """Write `text` gzipped to `<path>.partial`, then rename it to `path`."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with gzip.open(path + ".partial", "wt", encoding="utf-8") as f:
        f.write(text)
    os.replace(path + ".partial", path)


# --------------------------------------------------------------------------- #
# Writer
# --------------------------------------------------------------------------- #
class TraceWriter:
    """Writes one episode's trace to `<path>.partial`; `close()` renames it to `path` if
    `end` was written, else leaves the .partial (an incomplete episode)."""

    def __init__(self, path: str):
        self.path = path
        self.partial = path + ".partial"
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        self._f = gzip.open(self.partial, "wt", encoding="utf-8")
        self._calls = 0
        self._started = False
        self._ended = False
        self._end_fields: list = []
        self._usage = dict.fromkeys(
            (
                "prompt_tokens",
                "completion_tokens",
                "retry_prompt_tokens",
                "retry_completion_tokens",
            ),
            0,
        )

    def _write(self, kind: str, fields: dict) -> None:
        if self._f is None or self._ended:
            raise RuntimeError(f"trace {self.path}: {kind} after end/close")
        if kind != "meta" and not self._started:
            raise RuntimeError(f"trace {self.path}: {kind} before meta")
        self._f.write(json.dumps({"kind": kind, **fields}, ensure_ascii=False) + "\n")

    def meta(self, fields: dict) -> None:
        if self._started:
            raise RuntimeError(f"trace {self.path}: meta written twice")
        self._started = True
        self._write("meta", {"schema": SCHEMA_VERSION, **fields})

    def model_call(self, **fields) -> None:
        self._calls += 1
        for k in ("prompt_tokens", "completion_tokens"):
            retried = sum(u.get(k) or 0 for u in fields.get("retry_usage") or [])
            self._usage[k] += (fields.get(k) or 0) + retried
            self._usage["retry_" + k] += retried
        self._write("model_call", {"call": self._calls, **fields})

    def compaction(self, event: dict, snapshot: dict) -> None:
        self._write("compaction", {"call": self._calls + 1, "event": event, "snapshot": snapshot})

    def summarizer_call(self, **fields) -> None:
        self._write("summarizer_call", {"call": self._calls + 1, **fields})

    def early_end(self, **fields) -> None:
        self._write("early_end", fields)

    def add_end_fields(self, provider) -> None:
        """Register `provider() -> dict`, called when `end` is written; its fields go into
        the record (the caller's own `end` fields win). The agent registers its manager's
        round counts (rounds, noop_rounds, cut_rounds)."""
        self._end_fields.append(provider)

    def end(self, **fields) -> None:
        extra: dict = {}
        for provider in self._end_fields:
            extra.update(provider())
        self._write(
            "end", {"model_calls": self._calls, "agent_usage": dict(self._usage), **extra, **fields}
        )
        self._ended = True

    def close(self) -> None:
        if self._f is None:
            return
        self._f.close()
        self._f = None
        if self._ended:
            os.replace(self.partial, self.path)
