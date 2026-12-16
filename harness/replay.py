"""Offline firing replay: does compaction fire, and after the customer's request? (FP2 §2.7; spec §6.2)

No GPU and no LLM. Each reference trial is replayed as an episode would see it: the task's
preload, then the trial's live dialogue appended message by message. Before every assistant
message (one agent LLM call) the history so far goes through make_manager("L1", B, r).compact,
exactly as CompactingAgent calls it. Per episode we record whether it fired, and at the
first firing how many customer turns had been said and whether a request had been stated.

The first firing depends only on B (every policy shares the trigger), so firing rate and
request-before-first-fire are the same for every r; r changes only the later rounds.

"Request stated" (PREREG item): some customer turn before the first firing matches the
request lexicon of a state-changing action.
  request_any   any WRITE action of the domain (primary)
  request_gold  one of this task's gold WRITE actions (stricter: misses customers who ask
                for a change the policy turns into another write)
Both are regexes over the customer's text, so the CSV of first firings is checked by hand.

Run traces (`--traces results/<run>`; PREREG §9.3). Every complete L0
episode of a run (trace schema v1 + its sim dump) is replayed the same way on the
trajectory as it happened (re-fetches included): the history at each logged model call
(`model_call.history_len`) goes through a fresh L1 manager with the episode's B, and the
request lexicon reads the customer turns after the preload (`meta.preload_msgs`). B is the
trace meta's (the frozen budgets file the run used) unless `--budgets` names another file,
e.g. one rebuilt with a new factor; its preload hashes must match the
traces'. Non-L0 and incomplete episodes are counted and skipped. Writes
<out>.json (results under "traces") and <out>.first_fire.csv (one row per firing episode,
for the hand check), default <run>/replay/l0.

CLI:  python -m harness.replay --budgets budgets/qwen3.5-9b.json [--out results/replay/qwen3.5-9b]
      python -m harness.replay --traces results/<run> [--budgets B.json] [--out STEM]
"""

import argparse
import csv
import json
import re
import statistics
from pathlib import Path

from harness import budgets, tokens, trace
from harness import tau2_adapter as t
from harness.context_manager import make_manager

FIRING_THRESHOLD = 0.70  # FP2 §2.7
VARIANTS = ("no_refetch", "raw")  # primary: no_refetch, the dialogue B was built from
CSV_FIELDS = [
    "variant",
    "domain",
    "task",
    "trial",
    "B",
    "live_msgs",
    "user_turns",
    "history_tokens",
    "request_any",
    "request_gold",
    "user_text",
]
TRACE_CSV_FIELDS = [
    "episode_id",
    "domain",
    "task",
    "B",
    "call",
    "live_msgs",
    "user_turns",
    "history_tokens",
    "request_any",
    "request_gold",
    "user_text",
]
TRACE_VARIANT = "traces"

REQUEST_TERMS = {
    # retail
    "cancel_pending_order": r"\bcancel",
    "exchange_delivered_order_items": r"\b(exchang|swap|switch|replac|trade)",
    "return_delivered_order_items": r"\b(return|refund|send (it|them) back)",
    "modify_pending_order_address": r"(?<!email )\baddress|\bship(ping)? (it )?to\b",
    "modify_user_address": r"(?<!email )\baddress|\bmoved\b",
    "modify_pending_order_items": r"\b(chang|modif|swap|switch|exchang|instead|upgrad"
    r"|different (size|colou?r|option|version|model))",
    "modify_pending_order_payment": r"\b(payment|pay (with|using|by)|paypal|gift card|credit card)",
    # airline
    "book_reservation": r"\b(book|new (flight|reservation|trip))",
    "cancel_reservation": r"\b(cancel|refund)",
    "update_reservation_flights": r"\b(chang|modif|switch|reschedul|rebook|upgrad|downgrad"
    r"|mov(e|ing)|cabin|class|later flight|earlier flight)",
    "update_reservation_baggages": r"\b(bag|baggage|luggage|suitcase)",
    "update_reservation_passengers": r"\b(passenger|travell?er|name)",
    "send_certificate": r"\b(compensat|certificate|voucher|refund|reimburs|delay|cancell?ed)",
}


def request_match(user_turns: list[str], write_tools) -> str | None:
    """The first lexicon hit for any of `write_tools` in the customer's turns, else None."""
    for text in user_turns:
        for w in write_tools:
            m = re.search(REQUEST_TERMS[w], text or "", re.I)
            if m:
                return m.group(0)
    return None


def first_fire(
    hist: list[dict], n_pre: int, call_lens, B: int, r: float, domain_writes, gold_writes
) -> dict:
    """Send hist[:n] for every n in call_lens (one agent model call each) through a fresh
    L1 manager, as CompactingAgent does; report the first firing and the rounds.
    hist[:n_pre] is the preload; customer turns are counted after it. `call` is the
    1-based model call that fired first (None if none did)."""
    mgr = make_manager("L1", B, r)
    first, call = None, None
    for k, n in enumerate(call_lens, start=1):
        h = hist[:n]
        _view, event = mgr.compact([dict(m, _idx=i) for i, m in enumerate(h)])
        if event is not None and first is None:
            users = [m.get("content") or "" for m in h[n_pre:] if m["role"] == "user"]
            call = k
            first = {
                "live_msgs": n - n_pre,
                "user_turns": len(users),
                "history_tokens": tokens.count_tokens(h),
                "request_any": request_match(users, domain_writes),
                "request_gold": request_match(users, gold_writes),
                "user_text": " || ".join(u.replace("\n", " ") for u in users),
            }
    return {"fired": first is not None, "first": first, "rounds": mgr.rounds, "call": call}


def replay_trial(
    pre: list[dict], live: list[dict], B: int, r: float, domain_writes, gold_writes
) -> dict:
    """Replay one trial through a fresh L1 manager; report the first firing and the rounds.
    The agent is called before every assistant message of the live dialogue."""
    hist = list(pre) + list(live)
    calls = [len(pre) + j for j, d in enumerate(live) if d["role"] == "assistant"]
    e = first_fire(hist, len(pre), calls, B, r, domain_writes, gold_writes)
    return {k: e[k] for k in ("fired", "first", "rounds")}


def _summary(eps: list[dict]) -> dict:
    fired = [e for e in eps if e["fired"]]
    n, k = len(eps), len(fired)
    share = lambda key: round(sum(e["first"][key] is not None for e in fired) / k, 4) if k else None
    return {
        "episodes": n,
        "fired": k,
        "firing_rate": round(k / n, 4) if n else None,
        "firing_gate_pass": (k / n >= FIRING_THRESHOLD) if n else None,
        "request_any_before_first_fire": share("request_any"),
        "request_gold_before_first_fire": share("request_gold"),
        "user_turns_before_first_fire_median": statistics.median(
            e["first"]["user_turns"] for e in fired
        )
        if k
        else None,
        "rounds_mean": round(statistics.mean(e["rounds"] for e in eps), 3) if n else None,
    }


def replay_all(b: dict, rs=budgets.RS) -> tuple[dict, list[dict]]:
    """Replay every task in budgets file `b`; returns (report, first-firing rows)."""
    eps: dict = {}
    rows = []
    for domain, tasks in b["tasks"].items():
        dom_writes = sorted(t.WRITE_TOOLS[domain])
        for tid, row in tasks.items():
            task = t.load_task(domain, tid)
            preload = budgets._build_preload(domain, tid)
            if budgets.preload_sha256(preload) != row["preload_sha256"]:
                raise budgets.BudgetMismatch(
                    f"{domain} {tid}: preload differs from the budgets file"
                )
            pre = budgets.strip_idx(t.to_dicts(preload))
            calls = budgets.preload_calls(pre)
            gold = sorted({w["name"] for w in t.gold_writes(task, domain)})
            for k, trial in enumerate(budgets.reference_trials(domain)[tid]):
                for variant in VARIANTS:
                    live = budgets.live_dialogue(trial, calls, drop_refetch=variant == "no_refetch")
                    for r in rs:
                        e = replay_trial(pre, live, row["B"], r, dom_writes, gold)
                        eps.setdefault((variant, r), {}).setdefault(domain, []).append(e)
                        if r == rs[0] and e["fired"]:
                            rows.append(
                                {
                                    "variant": variant,
                                    "domain": domain,
                                    "task": tid,
                                    "trial": k,
                                    "B": row["B"],
                                    **e["first"],
                                }
                            )
    report = {
        "header": {
            k: b["header"][k]
            for k in ("model_slug", "tokenizer", "tokenizer_sha256", "factor", "git_sha")
        },
        "firing_threshold": FIRING_THRESHOLD,
        "results": {},
    }
    for (variant, r), by_dom in eps.items():
        res = {d: _summary(v) for d, v in by_dom.items()}
        res["pooled"] = _summary([e for v in by_dom.values() for e in v])
        report["results"].setdefault(variant, {})[str(r)] = res
    return report, rows


# --------------------------------------------------------------------------- #
# Real runs: replay the L0 traces of a run
# --------------------------------------------------------------------------- #
def _bridge(m: dict) -> dict:
    """A history dict as the agent's manager gets it (no bookkeeping keys)."""
    return {k: v for k, v in m.items() if not k.startswith("_")}


def run_episodes(run, policy: str = "L0") -> tuple[list[tuple[list, str]], dict]:
    """[(trace records, sim path)] of the run's complete `policy` episodes, sorted by id,
    and counts of the trace files skipped (not_l0, incomplete). episodes/infra/ is not read."""
    found, ignored = [], {"not_l0": 0, "incomplete": 0}
    for tp in sorted(Path(run, "episodes").glob("*.trace.jsonl.gz")):
        sim = str(tp)[: -len(".trace.jsonl.gz")] + ".sim.json.gz"
        if not trace.is_complete(str(tp)) or not Path(sim).exists():
            ignored["incomplete"] += 1
            continue
        records = trace.read_trace(str(tp))
        if records[0]["config"]["policy"] != policy:
            ignored["not_l0"] += 1
            continue
        found.append((records, sim))
    return found, ignored


def replay_traces(run, budgets_file=None, rs=budgets.RS, load_sim=None) -> tuple[dict, list[dict]]:
    """Replay every complete L0 episode of results/<run>; returns (report, first-firing rows).
    B: the trace meta's, or `budgets_file`'s (same tokenizer and preload required)."""
    from harness.evaluation.measures import history_dicts

    if load_sim is None:
        from harness.tau2_adapter import load_simulation as load_sim
    eps_found, ignored = run_episodes(run)
    if not eps_found:
        raise SystemExit(f"{run}: no complete L0 episode under episodes/")
    meta0 = eps_found[0][0][0]
    tokens.configure(meta0["tokenizer"])
    sha = tokens.tokenizer_sha256()
    b = budgets.load_budgets(budgets_file) if budgets_file else None
    if b is not None and b["header"]["tokenizer_sha256"] != sha:
        raise budgets.BudgetMismatch(
            f"{budgets_file} was built with {b['header']['tokenizer']}, "
            f"the traces with {meta0['tokenizer']}"
        )
    eps: dict = {}
    rows = []
    for records, sim_path in eps_found:
        meta = records[0]
        if meta.get("tokenizer_sha256") not in (None, sha):
            raise budgets.BudgetMismatch(
                f"{meta['episode_id']}: tokenizer differs from {meta0['episode_id']}'s"
            )
        domain, tid = meta["config"]["domain"], str(meta["config"]["task_id"])
        B = meta["B"]
        if b is not None:
            row = b["tasks"].get(domain, {}).get(tid)
            if row is None:
                raise budgets.BudgetMismatch(f"{domain} {tid}: not in {budgets_file}")
            if row["preload_sha256"] != meta["preload_sha256"]:
                raise budgets.BudgetMismatch(
                    f"{domain} {tid}: the trace's preload differs from {budgets_file}"
                )
            B = row["B"]
        hist = [_bridge(m) for m in history_dicts(load_sim(sim_path))]
        calls = [r["history_len"] for r in records if r.get("kind") == "model_call"]
        if calls and max(calls) > len(hist):
            raise ValueError(
                f"{meta['episode_id']}: a model call saw {max(calls)} messages, "
                f"the sim has {len(hist)}"
            )
        dom_writes = sorted(t.WRITE_TOOLS[domain])
        gold = sorted({w["name"] for w in t.gold_writes(t.load_task(domain, tid), domain)})
        for r in rs:
            e = first_fire(hist, meta["preload_msgs"], calls, B, r, dom_writes, gold)
            eps.setdefault(str(r), {}).setdefault(domain, []).append(e)
            if r == rs[0] and e["fired"]:
                rows.append(
                    {
                        "episode_id": meta["episode_id"],
                        "domain": domain,
                        "task": tid,
                        "B": B,
                        "call": e["call"],
                        **e["first"],
                    }
                )
    results = {}
    for r, by_dom in eps.items():
        res = {d: _summary(v) for d, v in sorted(by_dom.items())}
        res["pooled"] = _summary([e for v in by_dom.values() for e in v])
        results[r] = res
    report = {
        "source": "traces",
        "run": str(run),
        "policy": "L0",
        "budgets": str(budgets_file) if budgets_file else None,
        "header": {
            "tokenizer": tokens.current()["spec"],
            "tokenizer_sha256": sha,
            "B_source": f"file:{budgets_file}" if budgets_file else "trace meta",
        },
        "firing_threshold": FIRING_THRESHOLD,
        "episodes": len(eps_found),
        "ignored": ignored,
        "results": {TRACE_VARIANT: results},
    }
    return report, rows


def _write(stem: str, report: dict, rows: list[dict], fields: list[str]) -> None:
    Path(stem).parent.mkdir(parents=True, exist_ok=True)
    Path(stem + ".json").write_text(json.dumps(report, indent=1) + "\n")
    with open(stem + ".first_fire.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def _pct(x) -> str:
    return "n/a" if x is None else f"{x:.1%}"


def main(argv=None) -> None:
    p = argparse.ArgumentParser(
        description="Offline firing replay: reference trajectories "
        "(--budgets) or a run's L0 traces (--traces)."
    )
    p.add_argument(
        "--budgets",
        default=None,
        help="budgets/<model-slug>.json (with --traces: use its B instead of the traces')",
    )
    p.add_argument("--traces", default=None, help="results/<run>: replay its L0 episodes")
    p.add_argument(
        "--out",
        default=None,
        help="output stem (default results/replay/<model-slug>, or <run>/replay/l0 with --traces)",
    )
    a = p.parse_args(argv)
    if a.traces:
        report, rows = replay_traces(a.traces, a.budgets)
        stem = str(a.out or Path(a.traces) / "replay" / "l0")
        _write(stem, report, rows, TRACE_CSV_FIELDS)
        s = report["results"][TRACE_VARIANT][str(budgets.RS[0])]["pooled"]
        print(
            f"{a.traces}: {s['fired']} of {s['episodes']} L0 episodes fire "
            f"(B from {report['header']['B_source']}); firing {_pct(s['firing_rate'])} "
            f"(gate {'PASS' if s['firing_gate_pass'] else 'FAIL'}), request before first "
            f"fire: any {_pct(s['request_any_before_first_fire'])}, gold "
            f"{_pct(s['request_gold_before_first_fire'])}; ignored {report['ignored']}"
        )
        print(f"wrote {stem}.json and {stem}.first_fire.csv")
        return
    if not a.budgets:
        p.error("pass --budgets (reference replay) or --traces (a run's L0 traces)")
    b = budgets.load_budgets(a.budgets)
    tokens.configure(b["header"]["tokenizer"], b["header"]["tokenizer_family"])
    if tokens.tokenizer_sha256() != b["header"]["tokenizer_sha256"]:
        raise budgets.BudgetMismatch("tokenizer differs from the one the budgets were built with")
    report, rows = replay_all(b)
    stem = str(a.out or budgets.ROOT / "results" / "replay" / b["header"]["model_slug"])
    _write(stem, report, rows, CSV_FIELDS)
    for variant, by_r in report["results"].items():
        s = by_r[str(budgets.RS[0])]["pooled"]
        print(
            f"{variant}: firing {s['firing_rate']:.1%} (gate {'PASS' if s['firing_gate_pass'] else 'FAIL'}), "
            f"request before first fire: any {s['request_any_before_first_fire']:.1%}, "
            f"gold {s['request_gold_before_first_fire']:.1%}"
        )
    print(f"wrote {stem}.json and {stem}.first_fire.csv")


if __name__ == "__main__":
    main()
