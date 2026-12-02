"""How much agent text L4 folds with tool-call units (D20 correction, fp4-35k.23).

    uv run python -m analysis.checks.count_fold --run results/<run> [--run ...]
                                                [--json OUT] [--examples OUT]

For every L4 trace (episodes/*_L4_*.trace.jsonl.gz; infra/ attempts excluded) of each run folder:
  history    harness.evaluation.measures.history_dicts(load_simulation(<id>.sim.json.gz))
  tool-call  an assistant message with tool calls whose ids are not all preload ("pre_<n>")
  text       its content is non-empty after strip
  folded     its index is in some compaction event's `summarized` list (successful folds only)
  dropped    its index is in some event's `dropped` list and never folded (truncation, or a
             failed summarizer call, D39)
  tokens     harness.tokens.count_text on the content, with the tokenizer pinned in each
             trace's meta (`tokenizer`, checked against `tokenizer_sha256`)
Rounds: compaction records (fired rounds), compacted ones, and those whose `summarized` list
holds at least one text-carrying live tool-call message.

Prints one JSON line per run folder and one for all folders pooled. --json writes the same
numbers; --examples writes one JSON line per folded text (episode, index, tokens, first 200
characters). BLINDING: no reward, success or evaluation output is read.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
import statistics
import sys

COUNTS = (
    "episodes",
    "calls",
    "text",
    "folded",
    "dropped_text",
    "fired",
    "compacted",
    "rounds_fold_text",
    "folded_digit",
)


def is_live_call(m: dict) -> bool:
    tcs = m.get("tool_calls") or []
    return bool(
        m.get("role") == "assistant"
        and tcs
        and not all(str(tc.get("id", "")).startswith("pre_") for tc in tcs)
    )


def has_text(m: dict) -> bool:
    c = m.get("content")
    return isinstance(c, str) and bool(c.strip())


def empty() -> dict:
    return {**{k: 0 for k in COUNTS}, "folded_tokens": [], "examples": []}


def scan_episode(
    history: list[dict], records: list[dict], count, eid: str = "", into: dict | None = None
) -> dict:
    """Add one L4 episode's counts to `into` (a new `empty()` if None) and return it.
    `history` are bridge dicts, `records` the trace records, `count(str) -> int` tokens."""
    s = empty() if into is None else into
    s["episodes"] += 1
    text_calls = set()
    for i, m in enumerate(history):
        if is_live_call(m):
            s["calls"] += 1
            if has_text(m):
                text_calls.add(i)
    s["text"] += len(text_calls)
    folded, dropped = set(), set()
    for r in records:
        if r.get("kind") != "compaction":
            continue
        ev = r["event"]
        summ = set(ev.get("summarized") or [])
        s["fired"] += 1
        s["compacted"] += bool(ev.get("compacted"))
        s["rounds_fold_text"] += bool(summ & text_calls)
        folded |= summ
        dropped |= set(ev.get("dropped") or [])
    for i in sorted(text_calls & folded):
        c = history[i]["content"]
        n = count(c)
        s["folded"] += 1
        s["folded_tokens"].append(n)
        s["folded_digit"] += bool(re.search(r"\d", c))
        s["examples"].append([eid, i, n, c[:200]])
    s["dropped_text"] += len(text_calls & (dropped - folded))
    return s


def scan_run(run: str, into: dict | None = None) -> dict:
    """Counts over every L4 trace in `run`/episodes (needs τ² and the pinned tokenizer)."""
    from harness import tokens
    from harness.evaluation.measures import history_dicts
    from harness.tau2_adapter import load_simulation
    from harness.trace import read_trace

    s = empty() if into is None else into
    paths = sorted(glob.glob(os.path.join(run, "episodes", "*_L4_*.trace.jsonl.gz")))
    if not paths:
        raise SystemExit(f"no L4 traces in {run}/episodes")
    for tp in paths:
        eid = os.path.basename(tp)[: -len(".trace.jsonl.gz")]
        records = read_trace(tp)
        meta = records[0]
        if not meta.get("tokenizer"):
            raise ValueError(f"{tp}: trace meta has no tokenizer")
        tokens.configure(meta["tokenizer"])  # no-op when unchanged
        if meta.get("tokenizer_sha256") not in (None, tokens.tokenizer_sha256()):
            raise ValueError(f"{tp}: tokenizer sha256 differs from the run's")
        sim = load_simulation(tp[: -len(".trace.jsonl.gz")] + ".sim.json.gz")
        scan_episode(history_dicts(sim), records, tokens.count_text, eid, s)
    return s


def summarize(s: dict) -> dict:
    t = s["folded_tokens"]
    out = {k: s[k] for k in COUNTS}
    out.update(
        text_share=round(s["text"] / s["calls"], 4) if s["calls"] else None,
        folded_share_of_text=round(s["folded"] / s["text"], 4) if s["text"] else None,
        tok_median=statistics.median(t) if t else None,
        tok_max=max(t) if t else None,
        tok_sum=sum(t),
    )
    return out


def pool(parts: list[dict]) -> dict:
    s = empty()
    for p in parts:
        for k in s:
            s[k] += p[k]
    return s


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", action="append", required=True, help="results/<run> folder")
    ap.add_argument("--json", help="write the per-run and pooled numbers here")
    ap.add_argument("--examples", help="write one JSON line per folded text here")
    a = ap.parse_args(argv)
    per = {os.path.basename(os.path.normpath(r)): scan_run(r) for r in a.run}
    pooled = pool(list(per.values()))
    out = {k: summarize(v) for k, v in per.items()}
    out["pooled"] = summarize(pooled)
    for k, v in out.items():
        print(k, json.dumps(v))
    if a.json:
        with open(a.json, "w") as f:
            json.dump(out, f, indent=1)
    if a.examples:
        with open(a.examples, "w") as f:
            f.writelines(json.dumps(e) + "\n" for e in pooled["examples"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
