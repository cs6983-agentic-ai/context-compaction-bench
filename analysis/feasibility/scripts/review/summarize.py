"""Q1 (telecom/other domains), Q2 (long tail), Q4 (multi-request), Q5 (verbosity).

Usage: python -I summarize.py <repo> <hist_rows.json> <out_json>
hist_rows.json is not committed: build it first with `python -I hist.py <repo> <hist_rows.json>`.
"""
import json
import re
import statistics as st
import sys
from collections import Counter, defaultdict
from pathlib import Path

import tiktoken

enc = tiktoken.get_encoding("cl100k_base")


def ntok(s):
    return len(enc.encode(s, disallowed_special=()))


def pct(xs, q):
    xs = sorted(xs)
    k = (len(xs) - 1) * q
    f = int(k)
    c = min(f + 1, len(xs) - 1)
    return xs[f] + (xs[c] - xs[f]) * (k - f)


def summ(xs):
    return {"n": len(xs), "p25": round(pct(xs, .25)), "med": round(pct(xs, .5)), "p75": round(pct(xs, .75)),
            "p90": round(pct(xs, .9)), "max": max(xs)}


def tool_types(repo, dom, fname="tools.py"):
    p = Path(repo) / "src/tau2/domains" / dom / fname
    if not p.exists():
        return {}
    src = p.read_text()
    out = {}
    for m in re.finditer(r"@is_tool\(ToolType\.(\w+)[^)]*\)\s*\n\s*def (\w+)\(", src):
        out[m.group(2)] = m.group(1)
    return out


def instr_text(t):
    us = t.get("user_scenario") or {}
    ins = us.get("instructions")
    if isinstance(ins, str):
        return ins
    return "\n".join(str(ins.get(k)) for k in ["reason_for_call", "known_info", "unknown_info", "task_instructions"]
                     if ins and ins.get(k))


def main(repo, rows_p, outp):
    repo = Path(repo)
    rows = json.loads(Path(rows_p).read_text())
    rep = {}

    # ---------- Q1 inventory per domain
    inv = {}
    for dom, files in [("airline", ["tasks.json"]), ("retail", ["tasks.json"]),
                       ("telecom", ["tasks.json", "tasks_small.json"]), ("banking_knowledge", ["tasks.json"])]:
        agent_t = tool_types(repo, dom)
        user_t = tool_types(repo, dom, "user_tools.py")
        for fn in files:
            tasks = json.loads((repo / "data/tau2/domains" / dom / fn).read_text())
            sel = tasks
            if dom == "telecom" and fn == "tasks.json":
                split = json.loads((repo / "data/tau2/domains/telecom/split_tasks.json").read_text())
                base = set(split["base"])
                sel = [t for t in tasks if t["id"] in base]
            c = Counter()
            per_task_w = Counter()
            names = Counter()
            for t in sel:
                acts = (t.get("evaluation_criteria") or {}).get("actions") or []
                nw = 0
                for a in acts:
                    req = a.get("requestor", "assistant")
                    typ = (user_t if req == "user" else agent_t).get(a["name"], "?")
                    c[(req, typ)] += 1
                    if typ == "WRITE":
                        names[(req, a["name"])] += 1
                        if req != "user":
                            nw += 1
                per_task_w[nw] += 1
            inv[f"{dom}/{fn}"] = {"n_tasks_total": len(tasks), "n_selected": len(sel),
                                  "gold_by_requestor_type": {f"{k[0]}:{k[1]}": v for k, v in sorted(c.items())},
                                  "agent_writes_per_task": dict(sorted(per_task_w.items())),
                                  "write_names": {f"{k[0]}:{k[1]}": v for k, v in names.most_common()},
                                  "n_agent_write_tools": sum(1 for v in agent_t.values() if v == "WRITE"),
                                  "n_user_write_tools": sum(1 for v in user_t.values() if v == "WRITE")}
    rep["inventory"] = inv

    # telecom pinned prefix
    tdir = repo / "data/tau2/domains/telecom"
    rep["telecom_policy_tokens"] = {"main_policy": ntok((tdir / "main_policy.md").read_text()),
                                    "tech_support_manual": ntok((tdir / "tech_support_manual.md").read_text()),
                                    "tech_support_workflow": ntok((tdir / "tech_support_workflow.md").read_text())}

    # ---------- history stats per file
    by_file = defaultdict(list)
    for r in rows:
        by_file[r["file"]].append(r)
    rep["per_file"] = {}
    for f, rs in by_file.items():
        rep["per_file"][f] = {"hist": summ([r["hist"] for r in rs]),
                              "tool_share": round(sum(r["tool"] for r in rs) / sum(r["hist"] for r in rs), 2),
                              "agent_calls_med": st.median(r["n_agent_calls"] for r in rs),
                              "user_calls_med": st.median(r["n_user_calls"] for r in rs),
                              "user_turns_med": st.median(r["n_user_turns"] for r in rs),
                              "reward_mean": round(st.mean((r["reward"] or 0) for r in rs), 3),
                              "frac_ge6k": round(sum(r["hist"] >= 6000 for r in rs) / len(rs), 3),
                              "frac_ge8k": round(sum(r["hist"] >= 8000 for r in rs) / len(rs), 3)}

    # ---------- Q2 long tail per task (median over 4 trials), per domain x model
    tasks_by_dom = {d: {str(t["id"]): t for t in json.loads((repo / f"data/tau2/domains/{d}/tasks.json").read_text())}
                    for d in ("airline", "retail")}
    q2 = {}
    for f, rs in by_file.items():
        dom = rs[0]["domain"]
        per_task = defaultdict(list)
        for r in rs:
            per_task[str(r["task_id"])].append(r)
        meds = {t: st.median(x["hist"] for x in v) for t, v in per_task.items()}
        entry = {"n_tasks": len(meds),
                 "n_med_ge5k": sum(v >= 5000 for v in meds.values()),
                 "n_med_ge6k": sum(v >= 6000 for v in meds.values()),
                 "n_med_ge8k": sum(v >= 8000 for v in meds.values()),
                 "task_median_dist": summ(list(meds.values()))}
        if dom in ("airline", "retail") and rs[0]["model"].startswith("gpt-4.1-2025"):
            longt = sorted(((v, t) for t, v in meds.items() if v >= 5000), reverse=True)
            det = []
            for v, t in longt:
                xs = per_task[t]
                calls = Counter(c for x in xs for c in x["agent_calls"])
                task = tasks_by_dom[dom].get(t, {})
                acts = (task.get("evaluation_criteria") or {}).get("actions") or []
                det.append({"task": t, "med_hist": round(v), "med_tool_share": round(st.median(x["tool"] / x["hist"] for x in xs), 2),
                            "med_user_turns": st.median(x["n_user_turns"] for x in xs),
                            "calls_per_trial": {k: round(c / len(xs), 1) for k, c in calls.most_common(5)},
                            "gold_n_actions": len(acts),
                            "reason": instr_text(task)[:140].replace("\n", " ")})
            entry["long_tasks"] = det
        q2[f] = entry
    rep["q2"] = q2

    # ---------- Q5 verbosity: paired per (domain, task) median ratio vs gpt-4.1
    q5 = {}
    for dom, var in [("airline", "default"), ("retail", "default"), ("telecom", "default")]:
        base_f = [f for f in by_file if f.startswith("gpt-4.1-2025") and f"_{dom}_{var}_" in f][0]
        bmed = {}
        for r in by_file[base_f]:
            bmed.setdefault(str(r["task_id"]), []).append(r["hist"])
        bmed = {k: st.median(v) for k, v in bmed.items()}
        for f, rs in by_file.items():
            if f == base_f or f"_{dom}_" not in f or not any(f"_{dom}_{v}_" in f for v in ("default", "base")):
                continue
            m = defaultdict(list)
            for r in rs:
                m[str(r["task_id"])].append(r)
            ratios, diffs = [], []
            for t, v in m.items():
                if t in bmed:
                    mm = st.median(x["hist"] for x in v)
                    ratios.append(mm / bmed[t])
                    diffs.append(mm - bmed[t])
            allh = [r["hist"] for r in rs]
            q5[f] = {"paired_ratio": {"p25": round(pct(ratios, .25), 2), "med": round(pct(ratios, .5), 2),
                                      "p75": round(pct(ratios, .75), 2), "p90": round(pct(ratios, .9), 2)},
                     "mean_ratio_of_means": round(st.mean(allh) / st.mean([r["hist"] for r in by_file[base_f]]), 2),
                     "frac_tasks_ratio_ge1.5": round(sum(x >= 1.5 for x in ratios) / len(ratios), 2),
                     "trial_p99": round(pct(allh, .99)), "max": max(allh),
                     "reward_mean": round(st.mean((r["reward"] or 0) for r in rs), 3),
                     "base_reward": round(st.mean((r["reward"] or 0) for r in by_file[base_f]), 3),
                     "terminations": dict(Counter(r["term"] for r in rs))}
            # long outlier inspection
            q5[f]["top3"] = sorted(((r["hist"], str(r["task_id"]), r["n_agent_calls"], r["term"],
                                     Counter(r["agent_calls"]).most_common(2)) for r in rs), reverse=True)[:3]
            # failing vs passing length
            fail = [r["hist"] for r in rs if (r["reward"] or 0) < 1]
            ok = [r["hist"] for r in rs if (r["reward"] or 0) >= 1]
            q5[f]["med_hist_fail_vs_pass"] = [round(st.median(fail)) if fail else None, round(st.median(ok)) if ok else None]
    rep["q5"] = q5

    # ---------- Q4: tasks with >=3 gold agent writes, and their lengths (gpt-4.1)
    q4 = {}
    for dom in ("airline", "retail"):
        wt = {k for k, v in tool_types(repo, dom).items() if v == "WRITE"}
        f = [f for f in by_file if f.startswith("gpt-4.1-2025") and f"_{dom}_default" in f][0]
        meds = defaultdict(list)
        for r in by_file[f]:
            meds[str(r["task_id"])].append(r["hist"])
        lst = []
        for tid, t in tasks_by_dom[dom].items():
            acts = [a for a in (t.get("evaluation_criteria") or {}).get("actions") or [] if a["name"] in wt]
            if len(acts) >= 3:
                recs = set()
                for a in acts:
                    args = a["arguments"]
                    recs.add(args.get("reservation_id") or args.get("order_id") or a["name"])
                lst.append({"task": tid, "n_writes": len(acts), "write_names": [a["name"] for a in acts],
                            "distinct_records": len(recs),
                            "med_hist": round(st.median(meds[tid])) if tid in meds else None})
        q4[dom] = {"n_tasks_ge3_writes": len(lst),
                   "n_with_ge3_distinct_records": sum(x["distinct_records"] >= 3 for x in lst),
                   "n_with_ge2_distinct_records": sum(x["distinct_records"] >= 2 for x in lst),
                   "hist_dist": summ([x["med_hist"] for x in lst if x["med_hist"]]),
                   "tasks": lst}
        # also >=2 writes on >=2 distinct records
        n2 = 0
        h2 = []
        for tid, t in tasks_by_dom[dom].items():
            acts = [a for a in (t.get("evaluation_criteria") or {}).get("actions") or [] if a["name"] in wt]
            recs = {a["arguments"].get("reservation_id") or a["arguments"].get("order_id") or a["name"] for a in acts}
            if len(recs) >= 2:
                n2 += 1
                if tid in meds:
                    h2.append(st.median(meds[tid]))
        q4[dom]["n_tasks_ge2_distinct_write_records"] = n2
        q4[dom]["hist_ge2_distinct"] = summ(h2) if h2 else None
    rep["q4"] = q4
    Path(outp).write_text(json.dumps(rep, indent=1, default=str))


if __name__ == "__main__":
    main(*sys.argv[1:4])
