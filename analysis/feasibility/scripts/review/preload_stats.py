"""Single-customer PRELOAD episodes: sizes, budgets, relevance, provenance (items 1-4, 6).

Episode = one unmodified tau2 task with the customer's account preloaded at session start as
scripted agent tool calls + outputs:
  airline: get_user_details(user) + get_reservation_details(r) for every reservation of the user
  retail : get_user_details(user) + get_order_details(o) for every order of the user
           + get_product_details(p) for every distinct product in those orders
Preload message tokens = cl100k(tool-call JSON) + cl100k(json.dumps(DB record)) + 2*PER_MSG.
No narration / no extra user request (the preload is scripted, unlike prelude.py's NARR/USER_REQ).

Reference history = gpt-4.1 default trajectories (4 trials/task), agent-visible, +PER_MSG/msg.
  upper: preload + full reference history (agent still re-fetches records as in the reference run)
  lower: preload + reference history with re-fetches of preloaded records removed
         (record tool output dropped, the call JSON subtracted from its assistant message,
          an assistant message left empty is dropped)
L0 peak per task = median over trials of total history (excludes the pinned ~4.7k prefix).

Qwen3 token estimate per text = cl100k + sum over digit runs (len - ceil(len/3)) [Qwen splits
digits singly; cl100k groups 1-3]. Validated against the measured Qwen3/cl100k ratio on the
same reference trajectories (history_tokens.json), and reported next to the plain ratio.

Leaves: gold write-arg leaves from provenance.json rows (labels user/tool/both/derived,
low_info flag). Failing gold writes are excluded: retail 64 exchange_delivered_order_items,
retail 105 (all). tool_src for tool/both leaves: preload if the normalized value is a leaf/key
of a preloaded record, else agent_fetched.

Usage: python -I preload_stats.py <tau2_repo> <fp2_out_dir> <out_json> <episodes_json>
  fp2_out_dir must contain provenance.json and history_tokens.json.
"""
import ast
import json
import math
import random
import re
import statistics as st
import sys
from collections import Counter, defaultdict
from pathlib import Path

import tiktoken

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # scripts/common.py
from common import gold_actions, task_user_id, write_tools  # noqa: E402

enc = tiktoken.get_encoding("cl100k_base")
PER_MSG = 4
REC_TOOLS = {"get_user_details", "get_reservation_details", "get_order_details", "get_product_details"}
BAD_WRITES = {("retail", "64", "exchange_delivered_order_items"), ("retail", "105", "*")}
PREFIX_CL = {"airline": 1702 + 2978, "retail": 1481 + 3186}
PREFIX_QW = {"airline": 1715 + 3032, "retail": 1487 + 3306}  # measured Qwen3 tokenizer (history_tokens.json)
N_RETAIL = 74
N_CONTROL = 30
SEED = 0
CTX = 32768
DIG = re.compile(r"\d+")


def tok(s):
    cl = len(enc.encode(s, disallowed_special=()))
    extra = sum(len(m) - math.ceil(len(m) / 3) for m in DIG.findall(s))
    return cl, cl + extra


def norm(v):
    s = str(v).strip().lower().lstrip("#")
    try:
        f = float(s.replace(",", ""))
        return "num:" + ("%.2f" % f).rstrip("0").rstrip(".")
    except ValueError:
        return s


def leaves(obj, out):
    if isinstance(obj, dict):
        for k, v in obj.items():
            out.add(norm(k))
            leaves(v, out)
    elif isinstance(obj, list):
        for v in obj:
            leaves(v, out)
    elif obj is not None and not isinstance(obj, bool):
        out.add(norm(obj))
    return out


def as_list(x):
    if isinstance(x, str):
        try:
            return ast.literal_eval(x)
        except Exception:
            return []
    return x or []


def pct(xs, q):
    xs = sorted(xs)
    k = (len(xs) - 1) * q
    f = int(k)
    c = min(f + 1, len(xs) - 1)
    return xs[f] + (xs[c] - xs[f]) * (k - f)


def summ(xs, thr=(4000, 8000)):
    if not xs:
        return {"n": 0}
    d = {"n": len(xs), "p25": round(pct(xs, .25)), "med": round(pct(xs, .5)), "p75": round(pct(xs, .75)),
         "max": round(max(xs)), "mean": round(st.mean(xs))}
    for t in thr:
        d[f"n_ge{t}"] = sum(x >= t for x in xs)
    return d


def preload_records(dom, uid, db):
    user = db["users"][uid]
    recs = [("user", uid, user, "get_user_details", {"user_id": uid})]
    if dom == "airline":
        for rid in user.get("reservations", []):
            if rid in db["reservations"]:
                recs.append(("res", rid, db["reservations"][rid], "get_reservation_details", {"reservation_id": rid}))
    else:
        seen = []
        for oid in user.get("orders", []):
            if oid in db["orders"]:
                recs.append(("order", oid.lstrip("#"), db["orders"][oid], "get_order_details", {"order_id": oid}))
                for it in db["orders"][oid]["items"]:
                    if it["product_id"] not in seen:
                        seen.append(it["product_id"])
        for pid in seen:
            recs.append(("prod", pid, db["products"][pid], "get_product_details", {"product_id": pid}))
    out = []
    for kind, key, rec, tool, args in recs:
        call = json.dumps({"name": tool, "arguments": args})
        body = json.dumps(rec)
        c1, q1 = tok(call)
        c2, q2 = tok(body)
        out.append({"kind": kind, "key": str(key), "cl": c1 + c2 + 2 * PER_MSG, "qw": q1 + q2 + 2 * PER_MSG,
                    "call_cl": c1 + PER_MSG, "call_qw": q1 + PER_MSG, "text": (call + "\n" + body).lower(),
                    "leaves": leaves(rec, set())})
    return out


def trial_seqs(sim, pkeys, wset):
    """Return upper & lower message lists: dict(role, cl, qw, text, writes=[tool names])."""
    upper, lower = [], []
    pending = {}
    for m in sim["messages"]:
        role = m["role"]
        if role == "system":
            continue
        tcs = as_list(m.get("tool_calls"))
        content = str(m["content"]) if m.get("content") else ""
        calls = [json.dumps({"name": t["name"], "arguments": t["arguments"]}) for t in tcs]
        text = content + "".join(calls)
        cl, qw = tok(text)
        cl += PER_MSG
        qw += PER_MSG
        writes = [t["name"] for t in tcs if t["name"] in wset]
        msg = {"role": role[0], "cl": cl, "qw": qw, "text": text.lower(), "writes": writes}
        upper.append(msg)
        refetch_ids = set()
        for t in tcs:
            a = t.get("arguments") or {}
            key = str(next(iter(a.values()), "")).lstrip("#") if a else ""
            is_ref = t["name"] in REC_TOOLS and key in pkeys
            pending[t.get("id")] = is_ref
            if is_ref:
                refetch_ids.add(t.get("id"))
        if role == "tool" and pending.get(m.get("id")):
            continue  # re-fetched record output: dropped in lower
        if refetch_ids:
            keep = [c for t, c in zip(tcs, calls) if t.get("id") not in refetch_ids]
            if not content and not keep:
                continue
            c2, q2 = tok(content + "".join(keep))
            msg = dict(msg, cl=c2 + PER_MSG, qw=q2 + PER_MSG, text=(content + "".join(keep)).lower())
        lower.append(msg)
    return upper, lower


def dist_to_write(pre, seq, tool, value_sv, value_norm, rec_idx):
    """Token distance to the first message calling `tool`. Returns (d_preload_record, d_nearest_any)."""
    widx = next((i for i, m in enumerate(seq) if tool in m["writes"]), None)
    if widx is None:
        return None, None
    before = sum(m["cl"] for m in seq[:widx])
    d_rec = None
    if rec_idx is not None:
        d_rec = sum(r["cl"] for r in pre[rec_idx + 1:]) + before
    # nearest occurrence of the literal value anywhere in preload + history before the write
    d_any = None
    acc = 0
    for m in reversed(seq[:widx]):
        if value_sv and value_sv in m["text"]:
            d_any = acc
            break
        acc += m["cl"]
    if d_any is None:
        for i in range(len(pre) - 1, -1, -1):
            if value_sv and value_sv in pre[i]["text"]:
                d_any = acc
                break
            acc += pre[i]["cl"]
    return d_rec, d_any


def main(repo, fp2out, outp, epp):
    repo, fp2out = Path(repo), Path(fp2out)
    prov = json.loads((fp2out / "provenance.json").read_text())
    ht = json.loads((fp2out / "history_tokens.json").read_text())
    rng = random.Random(SEED)
    report, episodes = {}, {}
    for dom in ("airline", "retail"):
        ddir = repo / "data/tau2/domains" / dom
        db = json.loads((ddir / "db.json").read_text())
        tasks = {str(t["id"]): t for t in json.loads((ddir / "tasks.json").read_text())}
        wset = write_tools(repo, dom)
        f = next((repo / "data/tau2/results/final").glob(f"gpt-4.1-2025-04-14_{dom}_default_*.json"))
        sims = defaultdict(list)
        for s in json.loads(f.read_text())["simulations"]:
            sims[str(s["task_id"])].append(s)
        rows_by_task = defaultdict(list)
        for r in prov[dom]["rows"]:
            if (dom, r["task"], r["tool"]) in BAD_WRITES or (dom, r["task"], "*") in BAD_WRITES:
                continue
            rows_by_task[r["task"]].append(r)
        # eligibility: >=1 effective gold write
        per = {}
        ratio_cl = ratio_qw = 0
        for tid, t in tasks.items():
            eff = [a["name"] for a in gold_actions(t) if a["name"] in wset
                   and (dom, tid, a["name"]) not in BAD_WRITES and (dom, tid, "*") not in BAD_WRITES]
            uid, how = task_user_id(t, db, dom)
            # trajectory token totals for ratio validation (all tasks)
            for s in sims.get(tid, []):
                for m in s["messages"]:
                    if m["role"] == "system":
                        continue
                    txt = (str(m["content"]) if m.get("content") else "") + "".join(
                        json.dumps({"name": x["name"], "arguments": x["arguments"]}) for x in as_list(m.get("tool_calls")))
                    c, q = tok(txt)
                    ratio_cl += c + PER_MSG
                    ratio_qw += q + PER_MSG
            if not eff or not uid:
                if eff and not uid:
                    print(f"WARN {dom} {tid}: write task without resolvable user", file=sys.stderr)
                continue
            pre = preload_records(dom, uid, db)
            pkeys = {r["key"] for r in pre}
            P_cl, P_qw = sum(r["cl"] for r in pre), sum(r["qw"] for r in pre)
            trials = []
            for s in sims.get(tid, []):
                up, lo = trial_seqs(s, pkeys, wset)
                trials.append({"upper": up, "lower": lo,
                               "ref_cl": sum(m["cl"] for m in up), "ref_lower_cl": sum(m["cl"] for m in lo),
                               "ref_qw": sum(m["qw"] for m in up), "ref_lower_qw": sum(m["qw"] for m in lo)})
            if not trials:
                print(f"WARN {dom} {tid}: no reference trials", file=sys.stderr)
                continue
            # leaves
            lv = []
            for r in rows_by_task.get(tid, []):
                nv = norm(r["value"])
                sv = str(r["value"]).lower().lstrip("#")
                idxs = [i for i, rec in enumerate(pre) if nv in rec["leaves"]]
                rec_idx = idxs[-1] if idxs else None  # nearest (last) preloaded copy
                d_rec_lo, d_any_lo, d_any_up = [], [], []
                for tr in trials:
                    a, b = dist_to_write(pre, tr["lower"], r["tool"], sv if len(sv) >= 3 else "", nv, rec_idx)
                    _, c = dist_to_write(pre, tr["upper"], r["tool"], sv if len(sv) >= 3 else "", nv, rec_idx)
                    if a is not None:
                        d_rec_lo.append(a)
                    if b is not None:
                        d_any_lo.append(b)
                    if c is not None:
                        d_any_up.append(c)
                lab = r["label"]
                lv.append({"tool": r["tool"], "arg": r["arg"], "value": r["value"], "label": lab,
                           "high_info": not r["low_info"], "in_preload": rec_idx is not None,
                           "rec_idxs": idxs,
                           "tool_src": (("preload" if rec_idx is not None else "agent_fetched")
                                        if lab in ("tool", "both") else None),
                           "d_rec_lower": st.median(d_rec_lo) if d_rec_lo else None,
                           "d_any_lower": st.median(d_any_lo) if d_any_lo else None,
                           "d_any_upper": st.median(d_any_up) if d_any_up else None})
            rel = [False] * len(pre)
            for x in lv:
                if x["high_info"]:
                    for i in x["rec_idxs"]:
                        rel[i] = True
            per[tid] = {
                "task": tid, "uid": uid, "uid_method": how, "eff_writes": eff, "strat": eff[0],
                "n_records": len(pre), "n_products": sum(r["kind"] == "prod" for r in pre),
                "preload_cl": P_cl, "preload_qw": P_qw,
                "ref_cl": st.median(t_["ref_cl"] for t_ in trials),
                "hist_upper_cl": st.median(P_cl + t_["ref_cl"] for t_ in trials),
                "hist_lower_cl": st.median(P_cl + t_["ref_lower_cl"] for t_ in trials),
                "hist_upper_qw": st.median(P_qw + t_["ref_qw"] for t_ in trials),
                "hist_lower_qw": st.median(P_qw + t_["ref_lower_qw"] for t_ in trials),
                "rel_tok": sum(r["cl"] for r, f_ in zip(pre, rel) if f_),
                "rel_tok_excl_user": sum(r["cl"] for r, f_ in zip(pre, rel) if f_ and r["kind"] != "user"),
                "leaves": lv,
            }
            episodes.setdefault(dom, {})[tid] = {
                "preload": [[r["kind"], r["cl"], r["qw"]] for r in pre],
                "trials": [{"upper": [[m["role"], m["cl"], m["qw"]] for m in t_["upper"]],
                            "lower": [[m["role"], m["cl"], m["qw"]] for m in t_["lower"]]} for t_ in trials]}
        pool = sorted(per, key=int)
        samples = {"pool": pool}
        if dom == "retail":
            # A: stratified random by first effective write tool, proportional allocation (largest remainder)
            strata = defaultdict(list)
            for tid in pool:
                strata[per[tid]["strat"]].append(tid)
            quota = {k: N_RETAIL * len(v) / len(pool) for k, v in strata.items()}
            alloc = {k: int(q) for k, q in quota.items()}
            for k in sorted(quota, key=lambda k: quota[k] - alloc[k], reverse=True)[:N_RETAIL - sum(alloc.values())]:
                alloc[k] += 1
            strat = []
            for k in sorted(strata):
                strat += rng.sample(sorted(strata[k], key=int), alloc[k])
            samples["stratified74"] = sorted(strat, key=int)
            samples["top74_by_lower_hist"] = sorted(sorted(pool, key=lambda x: -per[x]["hist_lower_cl"])[:N_RETAIL], key=int)
            # no-preload control: 30 of the stratified 74, stratified the same way
            s2 = defaultdict(list)
            for tid in samples["stratified74"]:
                s2[per[tid]["strat"]].append(tid)
            q2 = {k: N_CONTROL * len(v) / N_RETAIL for k, v in s2.items()}
            a2 = {k: int(q) for k, q in q2.items()}
            for k in sorted(q2, key=lambda k: q2[k] - a2[k], reverse=True)[:N_CONTROL - sum(a2.values())]:
                a2[k] += 1
            ctrl = []
            for k in sorted(s2):
                ctrl += rng.sample(sorted(s2[k], key=int), a2[k])
            samples["control30"] = sorted(ctrl, key=int)
            report.setdefault("strata", {})[dom] = {k: {"pool": len(v), "alloc74": alloc[k]} for k, v in strata.items()}
        else:
            samples["all26"] = pool
        dr = {"n_pool": len(pool), "samples": samples,
              "qwen_ratio_check_on_gpt41_trajectories": {
                  "digit_adjusted_est": round(ratio_qw / ratio_cl, 3),
                  "measured_qwen3_tokenizer_mean_ratio": round(
                      next(v["hist_qwen3"]["mean"] / v["hist_cl100k"]["mean"] for k, v in ht["per_file"].items()
                           if k.startswith(f"gpt-4.1-2025-04-14_{dom}_default")), 3)},
              "by_sample": {}}
        for sname, ids in samples.items():
            rows = [per[t] for t in ids]
            lv = [x for r in rows for x in r["leaves"] if x["high_info"]]
            inpre = [x for x in lv if x["in_preload"]]
            tool_only_pre = [x for x in inpre if x["label"] in ("tool", "derived")]
            d_all = [x["d_rec_lower"] for x in inpre if x["d_rec_lower"] is not None]
            d_tool = [x["d_rec_lower"] for x in tool_only_pre if x["d_rec_lower"] is not None]
            d_any_lo = [x["d_any_lower"] for x in inpre if x["d_any_lower"] is not None]
            d_any_up = [x["d_any_upper"] for x in inpre if x["d_any_upper"] is not None]
            P = sum(r["preload_cl"] for r in rows)
            lab = Counter(x["label"] for x in lv)
            src = Counter((x["label"], x["tool_src"]) for x in lv if x["tool_src"])
            unpre = Counter((x["tool"], x["arg"]) for x in lv if x["tool_src"] == "agent_fetched")
            ctx_up = [r["hist_upper_cl"] + PREFIX_CL[dom] for r in rows]
            ctx_up_qw = [r["hist_upper_qw"] + PREFIX_QW[dom] for r in rows]
            ratio_up = st.median(r["hist_upper_qw"] / r["hist_upper_cl"] for r in rows)
            dr["by_sample"][sname] = {
                "n_tasks": len(rows),
                "n_records": summ([r["n_records"] for r in rows], ()),
                "n_products": summ([r["n_products"] for r in rows], ()),
                "preload_cl": summ([r["preload_cl"] for r in rows]),
                "preload_qw_est": summ([r["preload_qw"] for r in rows]),
                "ref_history_cl": summ([r["ref_cl"] for r in rows]),
                "hist_upper_cl": summ([r["hist_upper_cl"] for r in rows]),
                "hist_lower_cl": summ([r["hist_lower_cl"] for r in rows]),
                "hist_upper_qw_est": summ([r["hist_upper_qw"] for r in rows]),
                "hist_lower_qw_est": summ([r["hist_lower_qw"] for r in rows]),
                "median_qwen_over_cl_ratio_digit_est": round(ratio_up, 3),
                "budgets_median_episode": {
                    v: {f"p{p}": {"cl": round(p * pct([r[f"hist_{v}_cl"] for r in rows], .5)),
                                  "qw_digit_est": round(p * pct([r[f"hist_{v}_qw"] for r in rows], .5))}
                        for p in (0.3, 0.5, 0.7)} for v in ("upper", "lower")},
                "relevance_high_info": {
                    "n_leaves": len(lv), "n_in_preload": len(inpre),
                    "share_in_preload": round(len(inpre) / len(lv), 3) if lv else None,
                    "dist_preload_record_to_write_lower_all": summ(d_all, (4000,)),
                    "share_gt4k_all": round(sum(x > 4000 for x in d_all) / len(d_all), 3) if d_all else None,
                    "dist_preload_record_to_write_lower_tool_or_derived_only": summ(d_tool, (4000,)),
                    "share_gt4k_tool_only": round(sum(x > 4000 for x in d_tool) / len(d_tool), 3) if d_tool else None,
                    "dist_nearest_any_occurrence_lower": summ(d_any_lo, (4000,)),
                    "dist_nearest_any_occurrence_upper": summ(d_any_up, (4000,)),
                    "share_gt4k_nearest_upper": round(sum(x > 4000 for x in d_any_up) / len(d_any_up), 3) if d_any_up else None,
                    "preload_token_share_in_relevant_records_pooled": round(sum(r["rel_tok"] for r in rows) / P, 3),
                    "preload_token_share_in_relevant_records_median_task": round(st.median(r["rel_tok"] / r["preload_cl"] for r in rows), 3),
                    "same_excl_user_record_pooled": round(sum(r["rel_tok_excl_user"] for r in rows) / P, 3),
                },
                "provenance_high_info": {
                    "n": len(lv), **{k: lab.get(k, 0) for k in ("user", "tool", "both", "derived")},
                    "pct": {k: round(100 * lab.get(k, 0) / len(lv), 1) for k in ("user", "tool", "both", "derived")} if lv else {},
                    "user_stated_user_or_both": lab.get("user", 0) + lab.get("both", 0),
                    "tool_src": {f"{a}|{b}": c for (a, b), c in sorted(src.items())},
                    "agent_fetched_by_arg": {f"{a}|{b}": c for (a, b), c in unpre.most_common()},
                },
                "provenance_all_leaves_user_stated": sum(x["label"] in ("user", "both") for r in rows for x in r["leaves"]),
                "context_check": {"max_hist_upper_plus_prefix_cl": max(ctx_up),
                                  "max_hist_upper_plus_prefix_qw_est": round(max(ctx_up_qw)),
                                  "n_over_32k_qw_est": sum(x > CTX for x in ctx_up_qw),
                                  "max_preload_plus_prefix_qw_est": round(max(r["preload_qw"] for r in rows) + PREFIX_QW[dom]),
                                  "max_with_1.5x_on_ref_part_qw_est": round(max(r["preload_qw"] + 1.5 * (r["hist_upper_qw"] - r["preload_qw"]) for r in rows) + PREFIX_QW[dom])},
            }
        if dom == "retail":
            # no-preload control: does the trigger fire at the absolute budget 0.5 x preload L0 peak?
            ctl = {}
            for v in ("upper", "lower"):
                fires = []
                for tid in samples["control30"]:
                    B = 0.5 * per[tid][f"hist_{v}_cl"]
                    # no-preload episode = unmodified reference trajectory (normal fetching)
                    ref_peaks = [sum(m[1] for m in tr["upper"]) for tr in episodes[dom][tid]["trials"]]
                    fires.append(sum(x > B for x in ref_peaks) / len(ref_peaks))
                ctl[v] = {"mean_share_of_trials_triggering": round(st.mean(fires), 3),
                          "n_tasks_any_trial_triggers": sum(f_ > 0 for f_ in fires),
                          "median_B_abs_cl": round(st.median(0.5 * per[t][f"hist_{v}_cl"] for t in samples["control30"])),
                          "median_nopreload_peak_cl": round(st.median(per[t]["ref_cl"] for t in samples["control30"]))}
            dr["nopreload_control30_trigger"] = ctl
        dr["per_task"] = {t: {k: v for k, v in per[t].items() if k != "leaves"} for t in pool}
        report[dom] = dr
    Path(outp).write_text(json.dumps(report, indent=1))
    Path(epp).write_text(json.dumps({"samples": {d: report[d]["samples"] for d in report if d != "strata"},
                                     "episodes": episodes, "prefix_cl": PREFIX_CL}))
    for dom in ("airline", "retail"):
        print(dom, json.dumps({k: v for k, v in report[dom].items() if k != "per_task"}, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:5])
