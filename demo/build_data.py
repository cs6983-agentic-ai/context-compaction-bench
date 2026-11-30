#!/usr/bin/env python3
"""Build demo/data.js from recorded sweep episodes (stage 1: replay-only demo).

    W=.claude/worktrees/fp4
    $W/.venv/bin/python demo/build_data.py --repo $W \
      --run "$W/results/2026-11-25-core-qwen3.5-9b-seed1-dtai=DeltaAI GH200 · seed 1 · analysed" \
      --run "$W/results/2026-11-25-core-qwen3.5-9b-seed2=DeltaAI GH200 · seed 2 · analysed" \
      --run "$W/results/2026-11-24-core-qwen3.5-9b=Delta A40 · seed 1 · cross-check, not pooled" \
      --domain airline --task 7

The first --run is the page's default (the preface excerpt and legend come from it).

`--repo` is the checkout whose harness wrote the traces (today: the fp4 worktree). The
episodes are read through that checkout's own evaluation code, so the demo shows exactly
what the study measures:
  * the view of every model call is rebuilt with `measures.reconstruct_view` and must hash
    to the trace's logged `view_sha256` (the build fails otherwise);
  * a repeated read follows `measures.relookups` (D33): same read tool and arguments as an
    earlier *successful* read, preload included, compared with the newest such read; the
    per-call flags must sum to `relookups()`'s counts (the build fails otherwise);
  * what happened to each history message (dropped / masked / summarized) comes from the
    compaction events' own index lists, applied in order.
  * the outcome is `measures.task_success`: `db_reward` (τ²'s database match, which must equal
    the result file's reward), `communicate_reward` (τ²'s COMMUNICATE string check) and the
    study's `success` (db × communicate for airline, db for retail; PREREG §3).
Nothing here calls a model. The output is a plain <script> file so index.html works from
file:// (browsers block fetch() of local files).
"""
import argparse
import json
import re
import sys
from pathlib import Path

CLIP = 900  # characters of a message kept for display


def clip(s):
    s = s if isinstance(s, str) else ("" if s is None else json.dumps(s))
    return s if len(s) <= CLIP else s[:CLIP] + f" … [{len(s) - CLIP} more chars]"


def _scalar(v):
    return v is not None and not isinstance(v, (dict, list))


def brief(content) -> str | None:
    """A one-line reading of a JSON tool output, made from its own values (nothing invented):
    top-level scalars, then each list of records as its elements' scalars. None if not JSON."""
    try:
        obj = json.loads(content) if isinstance(content, str) else None
    except (TypeError, ValueError):
        return None
    if obj is None or _scalar(obj):
        return None

    def rec(d):
        return " ".join(str(v) for v in d.values() if _scalar(v))

    if isinstance(obj, list):
        items = [rec(x) if isinstance(x, dict) else str(x) for x in obj]
        return f"{len(obj)} results: " + " · ".join(items[:4]) + (" · …" if len(items) > 4 else "")
    parts = []
    for k, v in obj.items():
        if _scalar(v):
            parts.append(f"{k} {v}")
        elif isinstance(v, list) and v and all(isinstance(x, dict) for x in v):
            parts.append(f"{k}: " + "; ".join(rec(x) for x in v))
        elif isinstance(v, list):
            parts.append(f"{k}: " + ", ".join(str(x) for x in v))
        elif isinstance(v, dict):
            parts.append(f"{k}: " + "; ".join(f"{kk} {rec(vv) if isinstance(vv, dict) else vv}"
                                               for kk, vv in v.items()))
    return " · ".join(parts)


class Repo:
    """The harness modules of the checkout that wrote the traces."""

    def __init__(self, root: Path):
        sys.path.insert(0, str(root))
        from harness import tokens
        from harness.evaluation import measures
        from harness.tau2_adapter import WRITE_TOOLS, load_simulation
        from harness.trace import is_complete, read_trace, view_sha256

        from harness.evaluation import provenance
        from harness.evaluation.run_eval import task_context

        self.provenance, self.task_context = provenance, task_context
        self.tokens, self.measures = tokens, measures
        self.WRITE_TOOLS, self.load_simulation = WRITE_TOOLS, load_simulation
        self.is_complete, self.read_trace, self.view_sha256 = is_complete, read_trace, view_sha256


def message_states(rounds, upto_call):
    """history index -> 'dropped' | 'masked' | 'summarized', from rounds at calls <= upto_call.
    Later rounds overwrite earlier ones (a masked result can later be dropped or summarized)."""
    st = {}
    for r in rounds:
        if r["call"] > upto_call:
            break
        ev = r["event"]
        for key, label in (("masked", "masked"), ("summarized", "summarized"), ("dropped", "dropped")):
            for i in ev.get(key) or []:
                st[int(i)] = label
    return st


def task_facts(repo: Repo, domain: str, task: str):
    """The high-information values the task's gold writes depend on (the study's own
    instruction-level provenance labels), and the customer's scenario text."""
    ctx = repo.task_context(domain, task)
    facts, seen = [], set()
    for row in sorted(ctx.instruction.values(), key=lambda r: (r["gold_index"], r["leaf_index"])):
        if row["low_info"] or json.dumps(row["value"]) in seen:
            continue
        seen.add(json.dumps(row["value"]))
        facts.append({
            "value": row["value"], "arg": row["arg"], "tool": row["tool"],
            # "user": the customer's instructions contain it; "tool": only database records do
            "source": row["label"],
        })
    gold = [{"name": g["name"], "args": g.get("arguments", g.get("kwargs"))} for g in ctx.gold]
    return facts, gold, repo.provenance.instructions_text(ctx.task), ctx.task


def _leaves(obj, path=""):
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from _leaves(v, f"{path}.{k}" if path else k)
    elif isinstance(obj, list):
        for v in obj:
            yield from _leaves(v, f"{path}[]")
    else:
        yield path, obj


def unsupported_values(repo: Repo, args, earlier: list) -> list:
    """Write arguments whose value occurs nowhere in the conversation before the write (no
    earlier message's text, tool output or tool-call argument contains it). Low-information
    values (enums, booleans, small integers; provenance.is_low_info) and numbers that could be
    computed are skipped, so what remains is a value the model could not have copied."""
    text = "\n".join(json.dumps(h.get("content"), ensure_ascii=False) + json.dumps(h.get("tool_calls") or [], ensure_ascii=False)
                     for h in earlier)
    out = []
    for arg, v in _leaves(args or {}):
        if v is None or isinstance(v, (bool, int, float)) or repo.provenance.is_low_info(arg, v):
            continue
        if str(v) not in text:
            out.append({"arg": arg, "value": v})
    return out


def load_episode(repo: Repo, trace_path: Path, run_label: str, facts: list, task) -> dict:
    m = repo.measures
    recs = repo.read_trace(str(trace_path))
    meta = recs[0]
    cfg = meta["config"]
    repo.tokens.configure(meta.get("tokenizer"))
    sim = repo.load_simulation(str(trace_path).replace(".trace.jsonl.gz", ".sim.json.gz"))
    result = json.loads(Path(str(trace_path).replace(".trace.jsonl.gz", ".result.json")).read_text())
    em = m.EpisodeMeasures(recs, sim)
    hist = em.history
    write_tools = repo.WRITE_TOOLS[cfg["domain"]]
    rounds = [r for r in recs if r.get("kind") == "compaction"]
    calls = [r for r in recs if r.get("kind") == "model_call"]
    preload = int(meta["preload_msgs"])
    greeting = preload - 1
    if not (hist[greeting]["role"] == "assistant" and not hist[greeting].get("tool_calls")):
        raise SystemExit(f"{meta['episode_id']}: message {greeting} is not the greeting")

    # --- per model call: the exact view, checked against the logged hash -------------
    summaries, call_views = [], []
    for c in calls:
        k = c["call"]
        view = m.reconstruct_view(recs, hist, k)
        if repo.view_sha256(view) != c["view_sha256"]:
            raise SystemExit(f"{meta['episode_id']} call {k}: rebuilt view does not match the trace")
        items, summary_id = [], None
        for v in view:
            if v.get("_summary"):
                if not summaries or summaries[-1] != v["content"]:
                    summaries.append(v["content"])
                summary_id = len(summaries) - 1
            elif v.get("_stub"):
                items.append({"stub": v["content"]})
            else:
                it = {"i": v["_idx"]}
                if v.get("content") != hist[v["_idx"]].get("content"):
                    it["shown"] = clip(v.get("content"))  # masking placeholder
                items.append(it)
        rnd = next((r for r in rounds if r["call"] == k and r["event"].get("compacted")), None)
        call_views.append({
            "call": k, "at": c["history_len"], "view": items, "summary": summary_id,
            # which task facts occur in the view sent at this call (summary and placeholders
            # count), by the harness's own value matcher
            "facts": [int(b) for b in em.in_context(k, [f["value"] for f in facts])],
            "view_tokens": c.get("view_tokens"), "summary_tokens": c.get("summary_tokens"),
            "lost": message_states(rounds, k),
            "compaction": None if rnd is None else {
                "rule": rnd["event"]["rule"], "before": rnd["event"]["tokens_before"],
                "after": rnd["event"]["tokens_after"],
                "dropped": len(rnd["event"].get("dropped") or []),
                "masked": len(rnd["event"].get("masked") or []),
                "summarized": len(rnd["event"].get("summarized") or []),
            },
        })

    # --- messages, with repeated reads flagged as measures.relookups counts them ------
    results = {h.get("tool_call_id"): (i, not h.get("_error", False))
               for i, h in enumerate(hist) if h.get("role") == "tool"}
    seen, writes, msgs = {}, [], []
    n = n_after = n_hidden = 0
    for i, h in enumerate(hist):
        e = {"role": h["role"], "text": clip(h.get("content"))}
        if h.get("role") == "tool":
            e["error"] = bool(h.get("_error"))
            b = brief(h.get("content"))
            if b:
                e["brief"] = b[:700]
        calls_out = []
        for tc in h.get("tool_calls") or []:
            fn = tc.get("function", tc)
            name, args = fn["name"], fn.get("arguments")
            args_obj = json.loads(args) if isinstance(args, str) else args
            cid = tc.get("id")
            res = results.get(cid)
            rec = {"name": name, "args": args_obj, "write": name in write_tools}
            if res:
                rec["result"] = res[0]
            if name in write_tools:
                if res and res[1]:
                    writes.append(res[0])
                if i >= preload:
                    bad = unsupported_values(repo, args_obj, hist[:i])
                    if bad:
                        rec["unsupported"] = bad
                        # the task's own values for the same arguments, and whether each was
                        # out of the model's view at the call that wrote this (checked, so the
                        # page may say "the real values were out of view" only when true)
                        dc = em.decision_call(i)
                        args_bad = {b["arg"] for b in bad}
                        same = [f["value"] for f in facts if f["arg"] in args_bad]
                        if dc and same:
                            seen_now = em.in_context(dc, same)
                            rec["truth"] = [{"value": v, "in_view": bool(s)} for v, s in zip(same, seen_now)]
            else:
                key = (name, json.dumps(args_obj, sort_keys=True))
                if key in seen and not str(cid).startswith("pre_"):
                    prev = seen[key]
                    n += 1
                    after = any(prev < w < i for w in writes)
                    n_after += after
                    dc = em.decision_call(i)
                    state = message_states(rounds, dc).get(prev) if dc else None
                    n_hidden += state is not None
                    rec.update(repeat=True, prev=prev, prev_state=state, after_write=after)
                if res and res[1]:
                    seen[key] = res[0]
            calls_out.append(rec)
        if calls_out:
            e["calls"] = calls_out
        msgs.append(e)
    official = m.relookups(em, write_tools)
    if (n, n_after, n_hidden) != (official["n_relookups"], official["n_relookups_after_write"],
                                  official["n_relookups_prev_hidden"]):
        raise SystemExit(f"{meta['episode_id']}: repeat flags {n, n_after, n_hidden} disagree "
                         f"with measures.relookups {official}")

    end = next((r for r in recs if r.get("kind") == "end"), {})
    # the study's success measure (PREREG §3), from the harness, not from the result file alone
    ts = m.task_success(cfg["domain"], task, sim)
    reward = result.get("reward", end.get("reward"))
    if float(ts["db_reward"]) != float(reward or 0):
        raise SystemExit(f"{meta['episode_id']}: task_success db_reward {ts['db_reward']} "
                         f"disagrees with the result reward {reward}")
    return {
        "id": meta["episode_id"], "run": run_label, "seed": int(cfg["seed"]),
        "domain": cfg["domain"], "task": str(cfg["task_id"]), "policy": cfg["policy"],
        "r": None if cfg["policy"] == "L0" else float(cfg["r"]),
        "B": meta["B"], "target": meta["target"], "preload": preload, "greeting": greeting,
        "preload_lookups": sum(len(h.get("tool_calls") or []) for h in hist[:preload]),
        "reward": reward,   # τ²'s reward = the database match only
        "communicate": int(ts["communicate_reward"] == 1.0), "success": ts["success"],
        "termination": result.get("termination", end.get("termination")),
        "labels": result.get("labels", []), "agent_calls": len(calls),
        "extra_writes": (result.get("writes") or {}).get("n_extra_writes", 0),
        "error_writes": (result.get("writes") or {}).get("n_error_writes", 0),
        "repeats": n, "repeats_hidden": n_hidden,
        "invented": sum(len(t.get("unsupported", [])) for x in msgs for t in x.get("calls", [])),
        "messages": msgs, "calls": call_views, "summaries": summaries,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", required=True, type=Path, help="checkout whose harness wrote the traces")
    ap.add_argument("--run", action="append", required=True,
                    help="run directory, optionally =label; repeatable (first = default in the page)")
    ap.add_argument("--domain", default="airline")
    ap.add_argument("--task", default="7")
    ap.add_argument("--out", type=Path, default=Path(__file__).with_name("data.js"))
    a = ap.parse_args()
    repo = Repo(a.repo.resolve())
    try:  # τ²'s environment logs every tool response at DEBUG; keep the build output readable
        from loguru import logger
        logger.remove()
    except ImportError:
        pass
    facts, gold, scenario, task = task_facts(repo, a.domain, a.task)
    pat = re.compile(rf"^{re.escape(a.domain)}_{re.escape(a.task)}_L\d_r[\d.]+_s\d+\.trace\.jsonl\.gz$")
    eps, runs = [], []
    for spec in a.run:
        path, _, label = spec.partition("=")
        path = Path(path)
        found = skipped = 0
        for tp in sorted((path / "episodes").glob("*.trace.jsonl.gz")):
            if not pat.match(tp.name):
                continue
            if not repo.is_complete(str(tp)):
                skipped += 1
                continue
            eps.append(load_episode(repo, tp, label, facts, task))
            found += 1
        if found and not label:  # default label: the run's own seed, from its trace config
            label = f"seed {eps[-1]['seed']}"
            for e in eps[-found:]:
                e["run"] = label
        label = label or path.name
        runs.append(label)
        print(f"{label}: {found} episodes" + (f", {skipped} incomplete skipped" if skipped else ""))
    if not eps:
        raise SystemExit("no episodes matched")
    crit = getattr(task, "evaluation_criteria", None)
    data = {"runs": runs, "domain": a.domain, "task": a.task, "facts": facts, "gold": gold,
            "scenario": scenario, "communicate_info": [str(v) for v in (getattr(crit, "communicate_info", None) or [])],
            "episodes": eps}
    a.out.write_text("window.DEMO_DATA = " + json.dumps(data, ensure_ascii=False, separators=(",", ":")) + ";\n")
    print(f"{len(eps)} episodes -> {a.out} ({a.out.stat().st_size // 1024} KB); "
          "every view hash, repeat count and database-match reward checked against the harness")


if __name__ == "__main__":
    main()
