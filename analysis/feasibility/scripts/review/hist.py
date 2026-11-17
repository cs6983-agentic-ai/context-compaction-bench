"""Per-simulation AGENT-VISIBLE history tokens for every reference results file.

Agent-visible = assistant msgs (text + tool-call JSON) + user msgs that are not tool calls
+ tool results with requestor == assistant. User-side tool calls/results (telecom) are
excluded (the orchestrator routes them USER<->ENV only). +4 tok/msg overhead (same
assumption as analysis/feasibility/scripts/history_tokens.py). Tokenizer: tiktoken cl100k_base.

Usage: python -I hist.py <repo> <out_json>
"""
import ast
import json
import sys
from pathlib import Path

import tiktoken

PER_MSG = 4
enc = tiktoken.get_encoding("cl100k_base")


def ntok(s):
    return len(enc.encode(s, disallowed_special=()))


def as_list(x):
    if x is None:
        return []
    if isinstance(x, str):
        try:
            return ast.literal_eval(x)
        except Exception:
            return []
    return x


def text(m):
    parts = []
    if m.get("content"):
        parts.append(str(m["content"]))
    for tc in as_list(m.get("tool_calls")):
        parts.append(json.dumps({"name": tc["name"], "arguments": tc["arguments"]}))
    return "\n".join(parts)


def main(repo, outp):
    rows = []
    for f in sorted((Path(repo) / "data/tau2/results/final").glob("*.json")):
        name = f.name
        model, dom, variant = name.split("_")[0], name.split("_")[1], name.split("_")[2]
        r = json.loads(f.read_text())
        for s in r["simulations"]:
            h = tool = 0
            agent_calls, user_calls, user_turns, agent_turns = [], 0, 0, 0
            seq = []  # per agent-visible message: (role, tokens, tool_name or None)
            for m in s["messages"]:
                role = m["role"]
                tcs = as_list(m.get("tool_calls"))
                if role == "system":
                    continue
                if role == "user" and tcs:
                    user_calls += len(tcs)
                    continue
                if role == "tool" and m.get("requestor") == "user":
                    continue
                t = ntok(text(m)) + PER_MSG
                h += t
                if role == "tool":
                    tool += t
                if role == "assistant":
                    agent_calls += [tc["name"] for tc in tcs]
                    if m.get("content"):
                        agent_turns += 1
                if role == "user":
                    user_turns += 1
                seq.append([role[0], t])
            rows.append({"file": name, "model": model, "domain": dom, "variant": variant,
                         "task_id": s["task_id"], "trial": s.get("trial"), "hist": h, "tool": tool,
                         "n_agent_calls": len(agent_calls), "agent_calls": agent_calls,
                         "n_user_calls": user_calls, "n_user_turns": user_turns,
                         "reward": (s.get("reward_info") or {}).get("reward"),
                         "term": s.get("termination_reason"), "seq": seq})
        print(name, len(r["simulations"]), flush=True)
    Path(outp).write_text(json.dumps(rows))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
