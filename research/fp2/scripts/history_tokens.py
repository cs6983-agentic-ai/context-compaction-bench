"""Q4: history-length distribution for single-task and chained sessions.

Measures the reference trajectories shipped in data/tau2/results/final/*_{airline,retail}_*.json
(4 trials x all tasks per agent model; user simulator gpt-4.1). History tokens = all
non-system messages (user + assistant text + assistant tool-call JSON + tool outputs)
+ a per-message chat-template overhead (PER_MSG, assumption). Pinned prefix =
system prompt (agent instruction + domain policy) + tool schemas JSON.

Tokenizers: tiktoken cl100k_base (proxy) and the real Qwen3-8B tokenizer.json if given.

Usage (repo venv, neutral cwd):
  <repo>/.venv/bin/python history_tokens.py <repo_dir> <out_dir> [qwen_tokenizer.json]
"""
import json
import random
import statistics
import sys
from collections import defaultdict
from pathlib import Path

import tiktoken
from loguru import logger

logger.remove()

PER_MSG = 4  # chat-template overhead tokens per message (assumption)


def pct(xs, q):
    xs = sorted(xs)
    if not xs:
        return None
    k = (len(xs) - 1) * q
    f = int(k)
    c = min(f + 1, len(xs) - 1)
    return xs[f] + (xs[c] - xs[f]) * (k - f)


def summ(xs):
    return {"n": len(xs), "p25": round(pct(xs, .25)), "median": round(pct(xs, .5)),
            "p75": round(pct(xs, .75)), "p90": round(pct(xs, .9)), "max": max(xs), "mean": round(statistics.mean(xs))}


def msg_text(m):
    parts = []
    if m.get("content"):
        parts.append(str(m["content"]))
    for tc in m.get("tool_calls") or []:
        parts.append(json.dumps({"name": tc["name"], "arguments": tc["arguments"]}))
    return "\n".join(parts)


def main(repo, out, qwen_path=None):
    repo, out = Path(repo), Path(out)
    enc = tiktoken.get_encoding("cl100k_base")
    qtok = None
    if qwen_path:
        from tokenizers import Tokenizer
        qtok = Tokenizer.from_file(qwen_path)

    def ntok(s):
        return len(enc.encode(s, disallowed_special=()))

    def nq(s):
        return len(qtok.encode(s).ids) if qtok else None

    # ---- pinned prefix
    from tau2.agent.llm_agent import AGENT_INSTRUCTION, SYSTEM_PROMPT
    from tau2.domains.airline.environment import get_environment as ga
    from tau2.domains.retail.environment import get_environment as gr
    prefix = {}
    for d, g in (("airline", ga), ("retail", gr)):
        env = g()
        sp = SYSTEM_PROMPT.format(agent_instruction=AGENT_INSTRUCTION, domain_policy=env.get_policy())
        tools = json.dumps([t.openai_schema for t in env.get_tools()])
        prefix[d] = {"system_prompt_cl100k": ntok(sp), "tool_schemas_cl100k": ntok(tools),
                     "system_prompt_qwen3": nq(sp), "tool_schemas_qwen3": nq(tools)}

    res_dir = repo / "data" / "tau2" / "results" / "final"
    report = {"prefix": prefix, "per_file": {}, "chains": {}}
    per_task = {}  # (domain, model) -> task_id -> list of (hist_cl100k, hist_qwen, ...)
    for f in sorted(res_dir.glob("*.json")):
        name = f.name
        dom = "airline" if "_airline_" in name else "retail" if "_retail_" in name else None
        if not dom:
            continue
        model = name.split("_" + dom)[0]
        r = json.loads(f.read_text())
        rows = []
        for s in r["simulations"]:
            msgs = [m for m in s["messages"] if m["role"] != "system"]
            hist_c = sum(ntok(msg_text(m)) + PER_MSG for m in msgs)
            hist_q = sum(nq(msg_text(m)) + PER_MSG for m in msgs) if qtok else None
            tool_c = sum(ntok(msg_text(m)) + PER_MSG for m in msgs if m["role"] == "tool")
            peaks = [(m.get("usage") or {}).get("prompt_tokens") for m in msgs if m["role"] == "assistant"]
            peaks = [p for p in peaks if p]
            rows.append({"task_id": s["task_id"], "trial": s.get("trial"), "hist_cl100k": hist_c, "hist_qwen3": hist_q,
                         "tool_cl100k": tool_c, "n_msgs": len(msgs),
                         "n_tool_calls": sum(len(m.get("tool_calls") or []) for m in msgs),
                         "n_user_turns": sum(1 for m in msgs if m["role"] == "user"),
                         "api_peak_prompt_tokens": max(peaks) if peaks else None,
                         "reward": (s.get("reward_info") or {}).get("reward")})
            per_task.setdefault((dom, model), defaultdict(list))[s["task_id"]].append(rows[-1])
        stats = {k: summ([x[k] for x in rows if x[k] is not None]) for k in
                 ("hist_cl100k", "hist_qwen3", "tool_cl100k", "n_msgs", "n_tool_calls", "n_user_turns", "api_peak_prompt_tokens")
                 if any(x[k] is not None for x in rows)}
        stats["tool_share_of_history"] = round(sum(x["tool_cl100k"] for x in rows) / sum(x["hist_cl100k"] for x in rows), 3)
        stats["mean_reward"] = round(statistics.mean([x["reward"] or 0 for x in rows]), 3)
        report["per_file"][name] = {"domain": dom, "model": model, "n_sims": len(rows), **stats}
        print(f"{dom:7s} {model:32s} n={len(rows)} hist_cl100k {stats['hist_cl100k']} | qwen3 med {stats.get('hist_qwen3', {}).get('median')}"
              f" | tool share {stats['tool_share_of_history']} | msgs med {stats['n_msgs']['median']} | api peak med {stats.get('api_peak_prompt_tokens', {}).get('median')}")

    # ---- chains: sum per-task histories (same model, same trial index) + transition overhead
    ci = json.loads((out / "chain_independence.json").read_text())
    ch = json.loads((out / "chains.json").read_text())
    rng = random.Random(2)
    TRANSITION = 60  # tokens: closing + greeting of next request (assumption)
    for (dom, model), tmap in per_task.items():
        users = ch[dom]["task_user"]
        ids = [t for t in tmap if t in users]
        out_m = {}
        for L in (1, 2, 3):
            vals_c, vals_q, maxseg_frac = [], [], []
            for _ in range(500):
                if L == 1:
                    c = [rng.choice(ids)]
                else:
                    c = rng.sample(ids, L)
                    if len({users[x] for x in c}) < L:
                        continue
                trial = rng.randrange(4)
                segs = [tmap[t][trial % len(tmap[t])] for t in c]
                vals_c.append(sum(s["hist_cl100k"] for s in segs) + TRANSITION * (L - 1))
                if segs[0]["hist_qwen3"] is not None:
                    vals_q.append(sum(s["hist_qwen3"] for s in segs) + TRANSITION * (L - 1))
                maxseg_frac.append(max(s["hist_cl100k"] for s in segs) / vals_c[-1])
            out_m[f"len{L}"] = {"cl100k": summ(vals_c), "qwen3": summ(vals_q) if vals_q else None,
                                "largest_segment_share": summ([round(x * 1000) for x in maxseg_frac])}
        # strict same-user chains
        su = []
        for c in ci[dom]["chainable_pairs"] + ci[dom]["chainable_triples"]:
            if all(t in tmap for t in c):
                for trial in range(4):
                    su.append(sum(tmap[t][trial % len(tmap[t])]["hist_cl100k"] for t in c) + TRANSITION * (len(c) - 1))
        out_m["same_user_strict_cl100k"] = summ(su) if su else None
        report["chains"][f"{dom}|{model}"] = out_m
    (out / "history_tokens.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(prefix, indent=1))
    for k, v in report["chains"].items():
        print(k, {L: (v[L]["cl100k"]["median"], v[L]["cl100k"]["p25"], v[L]["cl100k"]["p75"], v[L]["cl100k"]["max"],
                      v[L]["qwen3"]["median"] if v[L]["qwen3"] else None,
                      v[L]["largest_segment_share"]["median"]) for L in ("len1", "len2", "len3")},
              "same-user", v["same_user_strict_cl100k"] and v["same_user_strict_cl100k"]["median"])


if __name__ == "__main__":
    main(*sys.argv[1:4])
