"""Offline firing replay: does compaction fire, and after the customer's request? (FP2 §2.7; spec §6.2, §11 G2)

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

CLI:  python -m harness.replay --budgets budgets/qwen3.5-9b.json [--out results/replay/qwen3.5-9b]
"""
import argparse
import csv
import json
import re
import statistics
from pathlib import Path

from harness import budgets
from harness import tau2_adapter as t
from harness import tokens
from harness.context_manager import make_manager

FIRING_THRESHOLD = 0.70        # FP2 §2.7
VARIANTS = ("no_refetch", "raw")   # primary: no_refetch, the dialogue B was built from
CSV_FIELDS = ["variant", "domain", "task", "trial", "B", "live_msgs", "user_turns",
              "history_tokens", "request_any", "request_gold", "user_text"]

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


def replay_trial(pre: list[dict], live: list[dict], B: int, r: float,
                 domain_writes, gold_writes) -> dict:
    """Replay one trial through a fresh L1 manager; report the first firing and the rounds."""
    mgr = make_manager("L1", B, r)
    hist = list(pre)
    first = None
    for d in live:
        if d["role"] == "assistant":
            _view, event = mgr.compact([dict(m, _idx=i) for i, m in enumerate(hist)])
            if event is not None and first is None:
                users = [m.get("content") or "" for m in hist[len(pre):] if m["role"] == "user"]
                first = {
                    "live_msgs": len(hist) - len(pre), "user_turns": len(users),
                    "history_tokens": tokens.count_tokens(hist),
                    "request_any": request_match(users, domain_writes),
                    "request_gold": request_match(users, gold_writes),
                    "user_text": " || ".join(u.replace("\n", " ") for u in users),
                }
        hist.append(d)
    return {"fired": first is not None, "first": first, "rounds": mgr.rounds}


def _summary(eps: list[dict]) -> dict:
    fired = [e for e in eps if e["fired"]]
    n, k = len(eps), len(fired)
    share = (lambda key: round(sum(e["first"][key] is not None for e in fired) / k, 4) if k else None)
    return {
        "episodes": n, "fired": k, "firing_rate": round(k / n, 4) if n else None,
        "firing_gate_pass": (k / n >= FIRING_THRESHOLD) if n else None,
        "request_any_before_first_fire": share("request_any"),
        "request_gold_before_first_fire": share("request_gold"),
        "user_turns_before_first_fire_median": statistics.median(e["first"]["user_turns"] for e in fired) if k else None,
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
                raise budgets.BudgetMismatch(f"{domain} {tid}: preload differs from the budgets file")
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
                            rows.append({"variant": variant, "domain": domain, "task": tid, "trial": k,
                                         "B": row["B"], **e["first"]})
    report = {"header": {k: b["header"][k] for k in ("model_slug", "tokenizer", "tokenizer_sha256",
                                                      "factor", "git_sha")},
              "firing_threshold": FIRING_THRESHOLD, "results": {}}
    for (variant, r), by_dom in eps.items():
        res = {d: _summary(v) for d, v in by_dom.items()}
        res["pooled"] = _summary([e for v in by_dom.values() for e in v])
        report["results"].setdefault(variant, {})[str(r)] = res
    return report, rows


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="Offline firing replay of the reference trajectories.")
    p.add_argument("--budgets", required=True, help="budgets/<model-slug>.json")
    p.add_argument("--out", default=None, help="output stem (default results/replay/<model-slug>)")
    a = p.parse_args(argv)
    b = budgets.load_budgets(a.budgets)
    tokens.configure(b["header"]["tokenizer"], b["header"]["tokenizer_family"])
    if tokens.tokenizer_sha256() != b["header"]["tokenizer_sha256"]:
        raise budgets.BudgetMismatch("tokenizer differs from the one the budgets were built with")
    report, rows = replay_all(b)
    stem = str(a.out or budgets.ROOT / "results" / "replay" / b["header"]["model_slug"])
    Path(stem).parent.mkdir(parents=True, exist_ok=True)
    Path(stem + ".json").write_text(json.dumps(report, indent=1) + "\n")
    with open(stem + ".first_fire.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        w.writeheader()
        w.writerows(rows)
    for variant, by_r in report["results"].items():
        s = by_r[str(budgets.RS[0])]["pooled"]
        print(f"{variant}: firing {s['firing_rate']:.1%} (gate {'PASS' if s['firing_gate_pass'] else 'FAIL'}), "
              f"request before first fire: any {s['request_any_before_first_fire']:.1%}, "
              f"gold {s['request_gold_before_first_fire']:.1%}")
    print(f"wrote {stem}.json and {stem}.first_fire.csv")


if __name__ == "__main__":
    main()
