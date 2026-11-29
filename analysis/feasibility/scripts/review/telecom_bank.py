"""Q1/Q6 extras: telecom fault-count vs history; agent-write args; banking_knowledge sizes.
Usage: python -I telecom_bank.py <repo> <hist_rows.json>
hist_rows.json is not committed: build it first with `python -I hist.py <repo> <hist_rows.json>`."""
import json, re, sys, statistics as st
from collections import Counter, defaultdict
from pathlib import Path
import tiktoken
enc = tiktoken.get_encoding("cl100k_base")
repo = Path(sys.argv[1]); rows = json.loads(Path(sys.argv[2]).read_text())
td = repo / "data/tau2/domains/telecom"
tasks = json.loads((td / "tasks.json").read_text())
split = json.loads((td / "split_tasks.json").read_text())
def nf(tid):
    m = re.match(r"\[(\w+)\](.*)\[PERSONA:(\w+)\]", tid)
    return len(m.group(2).split("|")) if m else None, m.group(1) if m else None, m.group(3) if m else None
full = Counter(nf(t["id"])[0] for t in tasks)
base = set(split["base"])
print("faults/task full:", sorted(full.items()))
print("faults/task base:", sorted(Counter(nf(t)[0] for t in base).items()))
print("issue types full:", Counter(nf(t["id"])[1] for t in tasks), "persona:", Counter(nf(t["id"])[2] for t in tasks))
# agent write args in base
args = Counter()
for t in tasks:
    if t["id"] in base:
        for a in t["evaluation_criteria"]["actions"] or []:
            if a.get("requestor", "assistant") == "assistant":
                args[(a["name"], tuple(sorted(a["arguments"])))] += 1
print("agent gold actions(base):", args)
# history vs fault count, gpt-4.1 & mini default/base
for model in ("gpt-4.1-2025", "gpt-4.1-mini"):
    by = defaultdict(list)
    for r in rows:
        if r["domain"] == "telecom" and r["model"].startswith(model) and r["variant"] in ("default", "base"):
            by[nf(r["task_id"])[0]].append(r["hist"])
    print(model, {k: (len(v), round(st.median(v))) for k, v in sorted(by.items())})
# banking_knowledge
bd = repo / "data/tau2/domains/banking_knowledge"
docs = list((bd / "documents").glob("*"))
sz = []
for d in docs:
    try:
        sz.append(len(enc.encode(d.read_text(errors="ignore"), disallowed_special=())))
    except IsADirectoryError:
        pass
print("banking docs:", len(sz), "tok med", st.median(sz), "total", sum(sz))
bt = json.loads((bd / "tasks.json").read_text())
rd = [len(t.get("required_documents") or []) for t in bt]
print("banking tasks", len(bt), "required_docs med", st.median(rd), "max", max(rd))
