"""Q3: read-prelude augmentation, estimated from the real DB + gpt-4.1 reference trajectories.

Prelude = get_user_details(uid) + get_reservation_details for all user reservations (airline)
          / get_order_details for all user orders (retail) [+ get_product_details for every
          distinct product in those orders = variant "+prod"].
Record tokens = cl100k(json.dumps(DB record)) + cl100k(tool-call JSON) + 2*4 template overhead.
Agent narration per record NARR tokens and one user request turn USER_REQ tokens [assumptions].

Long-range dependence: each leaf of each effective gold write arg is labelled
  in_prelude (leaf/key of a prelude record), user (exact match in instructions text),
  refetched (the record containing it was fetched by gpt-4.1 in >=50% of reference trials).
Distance (no-refetch assumption) = prelude tokens after the record + original pre-write
history excluding outputs of get_user/reservation/order/product_details.

Usage: python -I prelude.py <repo> <out_json>
"""
import ast
import json
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

import tiktoken

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # scripts/common.py
from common import instructions_text, task_user_id, write_tools  # noqa: E402

enc = tiktoken.get_encoding("cl100k_base")
NARR, USER_REQ, PER_MSG = 50, 30, 4
LOW_INFO_ARGS = {"cabin", "flight_type", "insurance", "reason"}
BAD_GOLD = {("retail", "64"), ("retail", "105")}
REC_TOOLS = {"get_user_details", "get_reservation_details", "get_order_details", "get_product_details"}


def ntok(s):
    return len(enc.encode(s, disallowed_special=()))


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


def flat(args, prefix=""):
    for k, v in args.items():
        key = prefix + k
        if isinstance(v, dict):
            yield from flat(v, key + ".")
        elif isinstance(v, list):
            for x in v:
                if isinstance(x, dict):
                    yield from flat(x, key + "[].")
                else:
                    yield key + "[]", x
        else:
            yield key, v


def low_info(key, v):
    leaf = key.split(".")[-1].replace("[]", "")
    if isinstance(v, bool) or leaf in LOW_INFO_ARGS or v in ("", None):
        return True
    return isinstance(v, (int, float)) and abs(v) <= 10


def pct(xs, q):
    xs = sorted(xs)
    k = (len(xs) - 1) * q
    f = int(k)
    c = min(f + 1, len(xs) - 1)
    return xs[f] + (xs[c] - xs[f]) * (k - f)


def summ(xs):
    return {"n": len(xs), "p25": round(pct(xs, .25)), "med": round(pct(xs, .5)), "p75": round(pct(xs, .75)),
            "p90": round(pct(xs, .9)), "max": round(max(xs))}


def as_list(x):
    if isinstance(x, str):
        try:
            return ast.literal_eval(x)
        except Exception:
            return []
    return x or []


def traj_info(repo, dom, wset):
    """Per task: list over trials of (hist, prewrite_tokens_excl_record_reads, fetched record keys)."""
    f = next((Path(repo) / "data/tau2/results/final").glob(f"gpt-4.1-2025-04-14_{dom}_default_*.json"))
    r = json.loads(f.read_text())
    out = defaultdict(list)
    for s in r["simulations"]:
        hist = pre = 0
        wrote = False
        fetched = set()
        pending = {}
        for m in s["messages"]:
            if m["role"] == "system":
                continue
            tcs = as_list(m.get("tool_calls"))
            txt = (str(m["content"]) if m.get("content") else "") + "".join(
                json.dumps({"name": t["name"], "arguments": t["arguments"]}) for t in tcs)
            t = ntok(txt) + PER_MSG
            hist += t
            is_rec_out = m["role"] == "tool" and pending.get(m.get("id")) in REC_TOOLS
            for tc in tcs:
                pending[tc.get("id")] = tc["name"]
                if tc["name"] in REC_TOOLS:
                    a = tc["arguments"]
                    fetched.add(str(next(iter(a.values()), "")).lstrip("#") if a else "")
                if tc["name"] in wset:
                    wrote = True
            if not wrote and not is_rec_out:
                pre += t
        out[str(s["task_id"])].append({"hist": hist, "pre": pre if wrote else None, "fetched": fetched})
    return out


def main(repo, outp):
    repo = Path(repo)
    rep = {}
    for dom in ("airline", "retail"):
        ddir = repo / "data/tau2/domains" / dom
        db = json.loads((ddir / "db.json").read_text())
        tasks = json.loads((ddir / "tasks.json").read_text())
        wset = write_tools(repo, dom)
        traj = traj_info(repo, dom, wset)
        variants = ["recs", "recs+prod"] if dom == "retail" else ["recs"]
        res = {v: {"prelude": [], "hist_upper": [], "hist_lower": [], "n_records": []} for v in variants}
        lab = defaultdict(lambda: defaultdict(int))
        dists = defaultdict(list)
        per_task = []
        for t in tasks:
            tid = str(t["id"])
            uid, _ = task_user_id(t, db, dom)
            if not uid:
                continue
            user = db["users"][uid]
            recs = [("user", uid, user, "get_user_details", {"user_id": uid})]
            if dom == "airline":
                for rid in user.get("reservations", []):
                    if rid in db["reservations"]:
                        recs.append(("res", rid, db["reservations"][rid], "get_reservation_details", {"reservation_id": rid}))
            else:
                for oid in user.get("orders", []):
                    if oid in db["orders"]:
                        recs.append(("order", oid.lstrip("#"), db["orders"][oid], "get_order_details", {"order_id": oid}))
            prods = []
            if dom == "retail":
                seen = set()
                for kind, _, rec, _, _ in recs:
                    if kind == "order":
                        for it in rec["items"]:
                            if it["product_id"] not in seen:
                                seen.add(it["product_id"])
                                prods.append(("prod", it["product_id"], db["products"][it["product_id"]],
                                              "get_product_details", {"product_id": it["product_id"]}))
            tr = traj.get(tid, [])
            orig = st.median(x["hist"] for x in tr) if tr else None
            pres = [x["pre"] for x in tr if x["pre"] is not None]
            pre_orig = st.median(pres) if pres else None
            fetched_frac = defaultdict(float)
            for x in tr:
                for k in x["fetched"]:
                    fetched_frac[k] += 1 / len(tr)
            for v in variants:
                rl = recs + (prods if v == "recs+prod" else [])
                sizes = [ntok(json.dumps(rec)) + ntok(json.dumps({"name": tool, "arguments": a})) + 2 * PER_MSG + NARR
                         for _, _, rec, tool, a in rl]
                P = sum(sizes) + USER_REQ
                overlap = sum(sz for (k, key, *_), sz in zip(rl, sizes) if fetched_frac.get(str(key), 0) >= .5)
                res[v]["prelude"].append(P)
                res[v]["n_records"].append(len(rl))
                if orig is not None:
                    res[v]["hist_upper"].append(orig + P)
                    res[v]["hist_lower"].append(orig + P - overlap)
                # provenance on the largest variant
                after = []
                acc = sum(sizes)
                for sz in sizes:
                    acc -= sz
                    after.append(acc)
                rec_leaves = [(key, leaves(rec, set())) for _, key, rec, _, _ in rl]
                utext = instructions_text(t).lower()
                if (dom, tid) in BAD_GOLD:
                    continue
                relevant = [False] * len(rl)
                for a in (t.get("evaluation_criteria") or {}).get("actions") or []:
                    if a["name"] not in wset:
                        continue
                    for key, val in flat(a.get("arguments", {})):
                        li = low_info(key, val)
                        nv = norm(val)
                        idx = next((i for i, (_, lv) in enumerate(rec_leaves) if nv in lv), None)
                        sv = str(val).lower().lstrip("#")
                        in_user = bool(sv) and sv in utext
                        cat = ("prelude" if idx is not None else "not_prelude") + ("+user" if in_user else "")
                        for scope in (["all"] + ([] if li else ["high_info"])):
                            lab[v + "|" + scope][cat] += 1
                            lab[v + "|" + scope]["n"] += 1
                        if not li:
                            for i, (_, lv) in enumerate(rec_leaves):
                                if nv in lv and i > 0:
                                    relevant[i] = True
                        if idx is not None and not in_user and not li:
                            rk = str(rec_leaves[idx][0])
                            ref = fetched_frac.get(rk, 0) >= .5
                            lab[v + "|high_info"]["prelude_only_refetched_by_gpt41"] += ref
                            if pre_orig is not None:
                                dists[v].append(after[idx] + pre_orig)
                rel_tok = sum(sz for sz, r in zip(sizes, relevant) if r)
                res[v].setdefault("relevant_token_share", []).append(rel_tok / sum(sizes))
            per_task.append({"task": tid, "uid": uid, "n_records": len(recs), "n_products": len(prods), "orig_med": orig})
        out = {}
        for v, d in res.items():
            out[v] = {k: summ(x) for k, x in d.items() if x and k != "relevant_token_share"}
            rs = d.get("relevant_token_share", [])
            if rs:
                out[v]["relevant_token_share"] = {"mean": round(st.mean(rs), 2), "med": round(st.median(rs), 2)}
            for thr in (6000, 8000, 10000):
                out[v][f"n_tasks_upper_ge{thr}"] = sum(x >= thr for x in d["hist_upper"])
                out[v][f"n_tasks_lower_ge{thr}"] = sum(x >= thr for x in d["hist_lower"])
        out["labels"] = {k: dict(v) for k, v in lab.items()}
        for v, dd in dists.items():
            out["distance|" + v] = summ(dd)
            for b in (1500, 2500, 4000, 6000):
                out["distance|" + v][f"frac_gt_{b}"] = round(sum(x > b for x in dd) / len(dd), 2)
        out["records_per_user"] = summ([p["n_records"] - 1 for p in per_task])
        if dom == "retail":
            out["products_per_user"] = summ([p["n_products"] for p in per_task])
        out["n_tasks"] = len(per_task)
        rep[dom] = out
    Path(outp).write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
