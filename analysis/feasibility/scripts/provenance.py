"""Q5: provenance auto-labels for every gold write-action argument value.

Labels:  user  - value appears in the user-scenario instructions (normalized match)
         tool  - value appears as a leaf/key in outputs of read tools the agent would
                 call (gold-trajectory reads + records reachable from the user:
                 user details, all of the user's reservations/orders, products of those
                 orders, flight searches on the gold legs' routes/dates)
         both  - user and tool
         derived - neither (computed amounts, paraphrased enums, ...)
Sub-flags: user_fuzzy (only matches after paraphrase expansion: dates written as
"May 26", enum "one_way"->"one way", "#W123"->"W123"), low_info (bool/enum/small int<=10,
which match spuriously), id_like.

Also records the token size of each read-tool output (cl100k) for Q4.

Usage (repo venv, neutral cwd): <repo>/.venv/bin/python provenance.py <repo_dir> <out_dir>
"""
import copy
import itertools
import json
import re
import sys
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path

import tiktoken
from loguru import logger

logger.remove()

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import instructions_text, task_user_id, write_tools  # noqa: E402

from tau2.data_model.message import ToolCall  # noqa: E402
from tau2.domains.airline import environment as air_env  # noqa: E402
from tau2.domains.retail import environment as ret_env  # noqa: E402

ENVS = {"airline": air_env, "retail": ret_env}
ENUM_ARGS = {"cabin", "flight_type", "insurance", "reason"}
MONTHS = ["january", "february", "march", "april", "may", "june", "july", "august",
          "september", "october", "november", "december"]


def norm_str(s):
    s = str(s).strip().lower()
    s = re.sub(r"\s+", " ", s)
    return s


def norm_num(x):
    try:
        f = float(str(x).replace(",", "").replace("$", ""))
    except ValueError:
        return None
    return ("%.2f" % f).rstrip("0").rstrip(".")


def leaf_values(obj, out):
    if isinstance(obj, dict):
        for k, v in obj.items():
            out.add(norm_str(k).lstrip("#"))
            leaf_values(v, out)
    elif isinstance(obj, list):
        for v in obj:
            leaf_values(v, out)
    elif obj is not None:
        out.add(norm_str(obj).lstrip("#"))
        n = norm_num(obj) if not isinstance(obj, bool) else None
        if n is not None:
            out.add("num:" + n)
    return out


def flatten_args(args, prefix=""):
    for k, v in args.items():
        key = prefix + k
        if isinstance(v, dict):
            yield from flatten_args(v, key + ".")
        elif isinstance(v, list):
            for x in v:
                if isinstance(x, dict):
                    yield from flatten_args(x, key + "[].")
                else:
                    yield key + "[]", x
        else:
            yield key, v


def text_index(text):
    t = norm_str(text)
    nums = {norm_num(m) for m in re.findall(r"\$?\d[\d,]*(?:\.\d+)?", t)}
    nums.discard(None)
    return t, nums


def in_text(val, t, nums, fuzzy=False):
    if isinstance(val, bool):
        return False
    s = norm_str(val).lstrip("#")
    if not s:
        return False
    if re.fullmatch(r"-?\d+(\.\d+)?", s):
        return norm_num(s) in nums
    pat = r"(?<![a-z0-9])#?" + re.escape(s) + r"(?![a-z0-9])"
    if re.search(pat, t):
        return True
    if not fuzzy:
        return False
    variants = {s.replace("_", " "), s.replace("_", "-"), s.replace("_", "")}
    m = re.fullmatch(r"(\d{4})-(\d{2})-(\d{2})", s)
    if m:
        y, mo, d = int(m.group(1)), int(m.group(2)), int(m.group(3))
        mn = MONTHS[mo - 1]
        variants |= {f"{mn} {d}", f"{mn} {d}th", f"{mn} {d}st", f"{mn} {d}nd", f"{mn} {d}rd", f"{d} {mn}", f"{mo}/{d}"}
        if (date(y, mo, d) - date(2024, 5, 15)).days == 1:
            variants.add("tomorrow")
    return any(re.search(r"(?<![a-z0-9])" + re.escape(v) + r"(?![a-z0-9])", t) for v in variants if v)


def call(env, name, **kw):
    tm = env.get_response(ToolCall(id="x", name=name, arguments=kw, requestor="assistant"))
    if tm.error:
        return None, tm.content
    try:
        return json.loads(tm.content), tm.content
    except json.JSONDecodeError:
        return tm.content, tm.content


def main(repo, out):
    repo, out = Path(repo), Path(out)
    enc = tiktoken.get_encoding("cl100k_base")
    tool_sizes = defaultdict(list)
    report = {}
    for d, mod in ENVS.items():
        db0 = copy.deepcopy(mod.get_environment().tools.db)
        rawdb = json.loads((repo / "data/tau2/domains" / d / "db.json").read_text())
        ws = write_tools(repo, d)
        rows = []
        for t in mod.get_tasks("base"):
            td = t.model_dump()
            uid, _ = task_user_id(json.loads(t.model_dump_json()), rawdb, d)
            text = instructions_text(json.loads(t.model_dump_json()))
            tidx, nums = text_index(text)
            env = mod.get_environment(db=copy.deepcopy(db0))
            gold_leaves, reach_leaves = set(), set()

            def rec(name, leaves, **kw):
                o, raw = call(env, name, **kw)
                if o is not None:
                    tool_sizes[(d, name)].append(len(enc.encode(raw)))
                    leaf_values(o, leaves)
                return o
            # gold-trajectory reads, executed in order interleaved with writes (state-accurate)
            for a in t.evaluation_criteria.actions or []:
                if a.name in ws:
                    env.get_response(ToolCall(id="w", name=a.name, arguments=a.arguments, requestor="assistant"))
                elif a.name not in ("calculate", "transfer_to_human_agents"):
                    rec(a.name, gold_leaves, **a.arguments)
            # reachable records on a fresh env (state before any writes)
            env = mod.get_environment(db=copy.deepcopy(db0))
            if uid:
                u = rec("get_user_details", reach_leaves, user_id=uid)
                if d == "airline":
                    for rid in u.get("reservations", []):
                        rec("get_reservation_details", reach_leaves, reservation_id=rid)
                else:
                    pids = set()
                    for oid in u.get("orders", []):
                        o = rec("get_order_details", reach_leaves, order_id=oid)
                        for it in (o or {}).get("items", []):
                            pids.add(it["product_id"])
                    for pid in pids:
                        rec("get_product_details", reach_leaves, product_id=pid)
            if d == "airline":
                for a in t.evaluation_criteria.actions or []:
                    if a.name not in ("book_reservation", "update_reservation_flights"):
                        continue
                    legs = a.arguments.get("flights", [])
                    airports, dates = set(), set()
                    for lg in legs:
                        fl = rawdb["flights"].get(lg["flight_number"])
                        if fl:
                            airports |= {fl["origin"], fl["destination"]}
                        dates.add(lg["date"])
                    if a.name == "book_reservation":
                        od = (a.arguments["origin"], a.arguments["destination"])
                    else:
                        r = rawdb["reservations"][a.arguments["reservation_id"]]
                        od = (r["origin"], r["destination"])
                    airports |= set(od)
                    for dt in dates:
                        for o_, d_ in itertools.permutations(sorted(airports), 2):
                            rec("search_direct_flight", reach_leaves, origin=o_, destination=d_, date=dt)
                        for o_, d_ in (od, od[::-1]):
                            rec("search_onestop_flight", reach_leaves, origin=o_, destination=d_, date=dt)
            tool_all = gold_leaves | reach_leaves
            for a in t.evaluation_criteria.actions or []:
                if a.name not in ws:
                    continue
                for key, v in flatten_args(a.arguments):
                    leafkey = key.split(".")[-1].rstrip("[]")
                    sv = norm_str(v).lstrip("#")
                    is_num = (not isinstance(v, bool)) and norm_num(v) is not None and re.fullmatch(r"-?\d+(\.\d+)?", sv)
                    in_tool = (("num:" + norm_num(v)) in tool_all) if is_num else (sv in tool_all)
                    in_tool_gold = (("num:" + norm_num(v)) in gold_leaves) if is_num else (sv in gold_leaves)
                    u_exact = in_text(v, tidx, nums)
                    u_fuzzy = (not u_exact) and in_text(v, tidx, nums, fuzzy=True)
                    in_user = u_exact or u_fuzzy
                    label = "both" if in_user and in_tool else "user" if in_user else "tool" if in_tool else "derived"
                    low_info = isinstance(v, bool) or leafkey in ENUM_ARGS or (is_num and float(sv).is_integer() and abs(float(sv)) <= 10 and leafkey not in ("amount",))
                    rows.append({"task": t.id, "tool": a.name, "arg": key, "value": v, "label": label,
                                 "user_exact": u_exact, "user_fuzzy": u_fuzzy, "in_tool_gold_reads": in_tool_gold,
                                 "in_tool": in_tool, "low_info": bool(low_info)})
        # ---- summarise
        def counts(rs):
            c = Counter(r["label"] for r in rs)
            n = len(rs)
            return {"n": n, **{k: c.get(k, 0) for k in ("user", "tool", "both", "derived")},
                    "pct_any_user": round(100 * sum(r["label"] in ("user", "both") for r in rs) / max(n, 1), 1),
                    "pct_user_exact": round(100 * sum(r["user_exact"] for r in rs) / max(n, 1), 1),
                    "user_fuzzy_only": sum(r["user_fuzzy"] for r in rs)}
        by_arg = defaultdict(list)
        for r in rows:
            by_arg[r["arg"]].append(r)
        report[d] = {
            "all": counts(rows),
            "high_info_only": counts([r for r in rows if not r["low_info"]]),
            "by_arg": {k: counts(v) for k, v in sorted(by_arg.items())},
            "examples": {lab: [{k: r[k] for k in ("task", "tool", "arg", "value", "user_fuzzy")} for r in rows if r["label"] == lab][:12]
                         for lab in ("user", "tool", "both", "derived")},
            "fuzzy_examples": [{k: r[k] for k in ("task", "tool", "arg", "value", "label")} for r in rows if r["user_fuzzy"]][:15],
            "rows": rows,
        }
        print(f"== {d}: all {report[d]['all']}")
        print(f"   high-info only {report[d]['high_info_only']}")
        for k, v in report[d]["by_arg"].items():
            print(f"   {k:32s} {v}")
    report["tool_output_tokens_cl100k"] = {
        f"{d}|{n}": {"n": len(v), "median": sorted(v)[len(v) // 2], "max": max(v), "mean": round(sum(v) / len(v))}
        for (d, n), v in sorted(tool_sizes.items())}
    for k, v in report["tool_output_tokens_cl100k"].items():
        print("  size", k, v)
    (out / "provenance.json").write_text(json.dumps(report, indent=1, default=str))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
