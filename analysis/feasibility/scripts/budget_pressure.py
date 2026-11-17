"""Q4 add-on: what do B = 30/50/70% of the full-history peak mean at write-decision points?

For each reference trajectory (one agent model), locate every successful write tool call
and the history tokens accumulated before it. For single tasks and random cross-user
k-chains (segments concatenated), at each write in segment k report:
  active   = history_before_write > B*peak        (compaction is in effect)
  in_seg   = current-segment tokens before write > B*peak  (even the *current* customer's
             context cannot fit -> truncation must drop current-task info)
Usage: <repo>/.venv/bin/python budget_pressure.py <repo_dir> <out_dir> <results_file_substring>
"""
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

import tiktoken

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import write_tools  # noqa: E402
from history_tokens import PER_MSG, msg_text  # noqa: E402

TRANSITION = 60


def main(repo, out, sub):
    repo, out = Path(repo), Path(out)
    enc = tiktoken.get_encoding("cl100k_base")
    ch = json.loads((out / "chains.json").read_text())
    res = {}
    for dom in ("airline", "retail"):
        ws = write_tools(repo, dom)
        f = next(p for p in (repo / "data/tau2/results/final").glob(f"*{sub}*_{dom}_*.json"))
        r = json.loads(f.read_text())
        segs = defaultdict(list)
        for s in r["simulations"]:
            msgs = [m for m in s["messages"] if m["role"] != "system"]
            cum, writes = 0, []
            for m in msgs:
                if m["role"] == "assistant" and any(tc["name"] in ws for tc in (m.get("tool_calls") or [])):
                    writes.append(cum)
                cum += len(enc.encode(msg_text(m), disallowed_special=())) + PER_MSG
            segs[s["task_id"]].append({"total": cum, "writes": writes})
        users = ch[dom]["task_user"]
        ids = [t for t in segs if t in users]
        rng = random.Random(3)
        out_d = {}
        for L in (1, 2, 3):
            cnt = defaultdict(int)
            n_w = 0
            n_chain = 0
            while n_chain < 1000:
                c = rng.sample(ids, L)
                if len({users[x] for x in c}) < L:
                    continue
                n_chain += 1
                trial = rng.randrange(4)
                sg = [segs[t][trial % len(segs[t])] for t in c]
                peak = sum(x["total"] for x in sg) + TRANSITION * (L - 1)
                off = 0
                for x in sg:
                    for w in x["writes"]:
                        n_w += 1
                        for B in (0.3, 0.5, 0.7):
                            if off + w > B * peak:
                                cnt[f"active@{B}"] += 1
                            if w > B * peak:
                                cnt[f"in_seg@{B}"] += 1
                    off += x["total"] + TRANSITION
            out_d[f"len{L}"] = {"n_writes": n_w, **{k: round(v / n_w, 3) for k, v in sorted(cnt.items())}}
        res[dom] = out_d
        print(dom, f.name)
        for L, v in out_d.items():
            print("  ", L, v)
    (out / f"budget_pressure_{sub}.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:4])
