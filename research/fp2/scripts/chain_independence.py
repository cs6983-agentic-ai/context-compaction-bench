"""Q2 (strict): which same-user task pairs/triples are *semantically* chainable?

A pair (A,B) of same-user tasks is considered chainable iff
  (1) no write-record conflict: records written by A are not referenced (read OR
      written, in gold actions or in the instruction text) by B and vice versa;
      "all my reservations/orders" scope in the instructions references all of the
      user's records; gift-card / certificate balances count as records;
  (2) not near-duplicate scenario variants: Jaccard(word set of reason_for_call) < 0.5.
Then counts conflict-free 2-/3-chains (with task reuse allowed, and greedy disjoint).

Usage: python -I chain_independence.py <repo_dir> <out_dir>
"""
import itertools
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (DOMAINS, gold_actions, instructions_text, load_db,  # noqa: E402
                    load_tasks, task_user_id, write_tools)

ALL_SCOPE = re.compile(r"\b(all|every|each|any)\b[^.\n]{0,60}\b(reservations?|orders?|flights?|items?|trips?)\b", re.I)
ID_KEYS = ("reservation_id", "order_id")


def records(task, domain, ws, db, uid):
    """returns (written_records, referenced_records)."""
    w, r = set(), set()
    text = instructions_text(task)
    owner_recs = set()
    if uid:
        u = db["users"][uid]
        if domain == "airline":
            owner_recs = {("rec", x) for x in u.get("reservations", [])}
        else:
            owner_recs = {("rec", x) for x in u.get("orders", [])}
    for a in gold_actions(task):
        args = a.get("arguments", {})
        recs = set()
        for k in ID_KEYS:
            if args.get(k):
                recs.add(("rec", args[k]))
        for k in ("payment_method_id", "payment_id"):
            v = args.get(k)
            if v and (v.startswith("gift_card") or v.startswith("certificate")):
                recs.add(("pay", v))
        for p in args.get("payment_methods", []) or []:
            v = p.get("payment_id", "")
            if v.startswith("gift_card") or v.startswith("certificate"):
                recs.add(("pay", v))
        if a["name"] in ("modify_user_address",):
            recs.add(("user_addr", uid))
        if a["name"] == "send_certificate":
            recs.add(("user_certs", uid))
        if a["name"] in ws:
            w |= recs
        r |= recs
    # ids mentioned in instructions
    if domain == "airline":
        for tok in re.findall(r"\b[A-Z0-9]{6}\b", text):
            if tok in db["reservations"]:
                r.add(("rec", tok))
    else:
        for tok in re.findall(r"#?(W\d{7})", text):
            r.add(("rec", "#" + tok))
    if ALL_SCOPE.search(text):
        r |= owner_recs
    # retail refunds to original payment: writes on an order touch its gift-card payment
    if domain == "retail":
        for a in gold_actions(task):
            if a["name"] in ws and a["arguments"].get("order_id") in db["orders"]:
                for ph in db["orders"][a["arguments"]["order_id"]]["payment_history"]:
                    if ph["payment_method_id"].startswith("gift_card"):
                        w.add(("pay", ph["payment_method_id"]))
    return w, r | w


def jacc(a, b):
    A = set(re.findall(r"[a-z0-9]+", a.lower()))
    B = set(re.findall(r"[a-z0-9]+", b.lower()))
    return len(A & B) / max(1, len(A | B))


def main(repo, out):
    repo, out = Path(repo), Path(out)
    res = {}
    for d in DOMAINS:
        tasks = load_tasks(repo, d)
        db = load_db(repo, d)
        ws = write_tools(repo, d)
        tmap = {t["id"]: t for t in tasks}
        uid = {t["id"]: task_user_id(t, db, d)[0] for t in tasks}
        W, R = {}, {}
        for t in tasks:
            W[t["id"]], R[t["id"]] = records(t, d, ws, db, uid[t["id"]])
        rfc = {t["id"]: (t["user_scenario"]["instructions"].get("reason_for_call") or "") for t in tasks}

        def pair_ok(a, b):
            if (W[a] & R[b]) or (W[b] & R[a]):
                return False, "state_overlap"
            if jacc(rfc[a], rfc[b]) >= 0.5:
                return False, "near_duplicate"
            return True, "ok"

        by_user = defaultdict(list)
        for t, u in uid.items():
            if u:
                by_user[u].append(t)
        reasons = defaultdict(int)
        ok_pairs = []
        for u, ts in by_user.items():
            for a, b in itertools.combinations(sorted(ts, key=int), 2):
                ok, why = pair_ok(a, b)
                reasons[why] += 1
                if ok:
                    ok_pairs.append([a, b])
        ok_set = {tuple(p) for p in ok_pairs}
        ok_triples = []
        for u, ts in by_user.items():
            for c in itertools.combinations(sorted(ts, key=int), 3):
                if all(tuple(p) in ok_set for p in itertools.combinations(c, 2)):
                    ok_triples.append(list(c))
        # greedy disjoint packing
        used, g3, g2 = set(), [], []
        for c in ok_triples:
            if not used & set(c):
                g3.append(c); used |= set(c)
        for p in ok_pairs:
            if not used & set(p):
                g2.append(p); used |= set(p)
        # cross-user pairs: state overlap is impossible unless shared records; count near-dups
        cross_total = cross_ok = 0
        for a, b in itertools.combinations(list(tmap), 2):
            if uid[a] == uid[b]:
                continue
            cross_total += 1
            if pair_ok(a, b)[0]:
                cross_ok += 1
        writes_any = {t for t in tmap if W[t]}
        res[d] = {
            "same_user_pairs_by_reason": dict(reasons),
            "chainable_pairs": ok_pairs,
            "chainable_triples": ok_triples,
            "greedy_disjoint_3": g3,
            "greedy_disjoint_2": g2,
            "chainable_pairs_with_both_writing": sum(1 for a, b in ok_pairs if a in writes_any and b in writes_any),
            "cross_user_pairs_total": cross_total,
            "cross_user_pairs_ok": cross_ok,
        }
        print(f"== {d}: same-user pairs {dict(reasons)}; chainable pairs={len(ok_pairs)} "
              f"(both tasks write: {res[d]['chainable_pairs_with_both_writing']}), triples={len(ok_triples)}; "
              f"greedy disjoint 3={len(g3)} 2={len(g2)}; cross-user ok {cross_ok}/{cross_total}")
        print("   pairs:", ok_pairs)
        print("   triples:", ok_triples)
    (out / "chain_independence.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
