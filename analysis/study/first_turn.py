"""Exclusion rule A2 (zero-call blocks): generate its entries from the episode files.

    python -m analysis.study.first_turn --run results/<run> [--run ...] [--write]
                                        [--exclusions analysis/study/exclusions.json]

Rule (amendment A2, approved 2026-11-26; review B1). For each (domain, task, seed) block, take
every complete episode's FIRST user-simulator message: its reply to the fixed agent greeting
(harness.episode.GREETING), sent before any agent-generated turn. If in ANY condition of the
block that message is a τ² stop message (tau2 UserSimulator.is_stop: ###STOP###, ###TRANSFER###
or ###OUT-OF-SCOPE### in a text message), the whole block is excluded from every condition.
Later turns are not screened.

Input: results/<run>/episodes/<id>.trace.jsonl.gz (complete episodes, run_eval.complete_episodes;
only the meta record is used) and <id>.sim.json.gz (only `messages` up to the first user
message). BLINDING: no reward, success or evaluation output is read or printed.

--write replaces the A2 entries of the scanned seeds in the exclusions file (other rules and the
A2 entries of other seeds are kept; an unchanged block keeps its date), so seed 3 is added by
re-running with its folder. It also records each scanned seed's run folders and number of
complete episodes under "a2_scanned_seeds" (other seeds' records are kept): python -m
analysis.study refuses a seed that is not recorded there, or has more episodes than the scan saw.
Without --write the blocks are only printed.
"""

from __future__ import annotations

import argparse
import datetime
import gzip
import json
import sys
from pathlib import Path

from analysis.study import exclusions as ex

RULE = "A2"


def first_user_message(messages: list[dict], preload_msgs: int | None = None) -> dict | None:
    """The first user message of a τ² trajectory (dicts as in <id>.sim.json.gz), or None if the
    simulator never spoke. Raises ValueError unless it answers the fixed greeting with no agent
    turn before it: the message before it is the GREETING and, when the trace meta gives
    preload_msgs (preload + greeting), it sits right after them."""
    from harness.episode import GREETING

    i = next((k for k, m in enumerate(messages) if m.get("role") == "user"), None)
    if i is None:
        return None
    prev = messages[i - 1] if i > 0 else {}
    if prev.get("role") != "assistant" or prev.get("content") != GREETING:
        raise ValueError(f"message {i} (first user message) does not answer the greeting")
    if preload_msgs is not None and i != preload_msgs:
        raise ValueError(
            f"first user message at {i}, expected {preload_msgs} (after preload and greeting)"
        )
    return messages[i]


def is_stop(message: dict) -> bool:
    """τ²'s own UserSimulator.is_stop on the message (validated as a τ² UserMessage)."""
    from tau2.data_model.message import UserMessage
    from tau2.user.user_simulator import UserSimulator

    return UserSimulator.is_stop(UserMessage.model_validate(message))


def stop_tokens(message: dict) -> list[str]:
    """Which of τ²'s stop tokens the message contains (for the entry's reason)."""
    from tau2.user.user_simulator_base import OUT_OF_SCOPE, STOP, TRANSFER

    text = message.get("content") or ""
    return [t for t in (STOP, TRANSFER, OUT_OF_SCOPE) if t in text]


def _meta(trace_path: str) -> dict:
    with gzip.open(trace_path, "rt", encoding="utf-8") as f:
        meta = json.loads(f.readline())
    if meta.get("kind") != "meta":
        raise ValueError(f"{trace_path}: first record is not meta")
    return meta


def scan_run(run) -> list[dict]:
    """One row per complete episode of `run`: identity, stop (bool), tokens, no_user_turn."""
    from harness.evaluation.run_eval import complete_episodes

    rows = []
    for sim_path, trace_path in complete_episodes(str(run)):
        meta = _meta(trace_path)
        cfg = meta["config"]
        with gzip.open(sim_path, "rt", encoding="utf-8") as f:
            messages = json.load(f)["messages"]
        try:
            msg = first_user_message(messages, meta.get("preload_msgs"))
        except ValueError as e:
            raise ValueError(f"{meta['episode_id']}: {e}") from None
        rows.append(
            {
                "episode_id": meta["episode_id"],
                "domain": cfg["domain"],
                "task": str(cfg["task_id"]),
                "seed": int(cfg["seed"]),
                "policy": cfg["policy"],
                "r": None if cfg["policy"] == "L0" else cfg["r"],
                "no_user_turn": msg is None,
                "stop": msg is not None and is_stop(msg),
                "tokens": [] if msg is None else stop_tokens(msg),
            }
        )
    return rows


def blocks(rows: list[dict]) -> dict:
    """{(domain, task, seed): {"n": episodes, "stopped": [rows]}} of the blocks rule A2 excludes."""
    out: dict = {}
    for row in rows:
        b = out.setdefault((row["domain"], row["task"], row["seed"]), {"n": 0, "stopped": []})
        b["n"] += 1
        if row["stop"]:
            b["stopped"].append(row)
    return {k: v for k, v in sorted(out.items(), key=_order) if v["stopped"]}


def _order(item):
    (domain, task, seed), _ = item
    return (seed, domain, int(task) if task.isdigit() else 0, task)


def _cond(row) -> str:
    return row["policy"] if row["r"] is None else f"{row['policy']} r={float(row['r'])}"


def entries(found: dict, date: str) -> list[dict]:
    """Exclusion entries (rule A2, scope block) for the blocks of `blocks`."""
    out = []
    for (domain, task, seed), b in found.items():
        toks = sorted({t for row in b["stopped"] for t in row["tokens"]})
        conds = ", ".join(_cond(row) for row in sorted(b["stopped"], key=lambda r: r["episode_id"]))
        out.append(
            {
                "domain": domain,
                "task": task,
                "rule": RULE,
                "scope": "block",
                "seed": seed,
                "reason": f"user simulator's first message (reply to the greeting) is a "
                f"stop message ({' '.join(toks)}; tau2 UserSimulator.is_stop) in "
                f"{len(b['stopped'])} of {b['n']} conditions: {conds}",
                "date": date,
            }
        )
    return out


def merge_entries(doc: dict, new: list[dict], seeds) -> dict:
    """`doc` (an exclusions file) with its A2 entries of `seeds` replaced by `new`. An entry of
    the same block keeps its date (re-running changes nothing unless the data changed)."""
    seeds = {int(s) for s in seeds}
    old = {
        (e["domain"], str(e["task"]), int(e["seed"])): e
        for e in doc["exclusions"]
        if e.get("rule") == RULE
    }
    kept = [e for e in doc["exclusions"] if e.get("rule") != RULE or int(e["seed"]) not in seeds]
    fresh = []
    for e in new:
        prev = old.get((e["domain"], e["task"], e["seed"]))
        fresh.append({**e, "date": prev["date"]} if prev and prev["reason"] == e["reason"] else e)
    a2 = sorted(
        [e for e in kept if e.get("rule") == RULE] + fresh,
        key=lambda e: _order(((e["domain"], str(e["task"]), int(e["seed"])), None)),
    )
    return {**doc, "exclusions": [e for e in kept if e.get("rule") != RULE] + a2}


def _shown(run) -> str:
    try:
        return str(Path(run).resolve().relative_to(ex.ROOT))
    except ValueError:
        return str(run)


def scanned(rows_by_run: list[tuple]) -> dict:
    """{"<seed>": {"runs": [...], "complete_episodes": n}} of [(run, rows of scan_run)]."""
    out: dict = {}
    for run, rows in rows_by_run:
        for row in rows:
            rec = out.setdefault(row["seed"], {"runs": [], "complete_episodes": 0})
            if _shown(run) not in rec["runs"]:
                rec["runs"].append(_shown(run))
            rec["complete_episodes"] += 1
    return {str(s): out[s] for s in sorted(out)}


def merge_scanned(doc: dict, new: dict) -> dict:
    """`doc` with the a2_scanned_seeds records of the seeds in `new` replaced (others kept),
    placed before "exclusions"."""
    rec = {**(doc.get("a2_scanned_seeds") or {}), **new}
    head = {k: v for k, v in doc.items() if k not in ("a2_scanned_seeds", "exclusions")}
    return {
        **head,
        "a2_scanned_seeds": {s: rec[s] for s in sorted(rec, key=int)},
        "exclusions": doc["exclusions"],
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        prog="python -m analysis.study.first_turn", description=__doc__.split("\n")[0]
    )
    ap.add_argument(
        "--run",
        required=True,
        type=Path,
        action="append",
        help="results/<run> with episodes/; repeat for several seeds",
    )
    ap.add_argument(
        "--exclusions",
        type=Path,
        default=ex.DEFAULT_PATH,
        help="exclusions file to update with --write (default %(default)s)",
    )
    ap.add_argument(
        "--write",
        action="store_true",
        help="replace the A2 entries of the scanned seeds in --exclusions",
    )
    ap.add_argument(
        "--date",
        default=datetime.date.today().isoformat(),
        help="date of new entries (default today)",
    )
    a = ap.parse_args(argv)

    rows, by_run = [], []
    for run in a.run:
        got = scan_run(run)
        if not got:
            sys.exit(f"error: {run}: no complete episodes")
        rows += got
        by_run.append((run, got))
    ids = [r["episode_id"] for r in rows]
    if len(set(ids)) != len(ids):
        sys.exit("error: an episode id is in more than one run folder")
    seeds = sorted({r["seed"] for r in rows})
    found = blocks(rows)
    silent = sum(r["no_user_turn"] for r in rows)
    print(f"{len(rows)} complete episodes, seeds {seeds}; {silent} without a user message")
    print(f"rule A2: {len(found)} blocks, {sum(b['n'] for b in found.values())} episodes")
    for (domain, task, seed), b in found.items():
        print(f"  seed {seed} {domain} {task}: stop in {len(b['stopped'])} of {b['n']} conditions")
    new = entries(found, a.date)
    if a.write:
        doc = json.loads(a.exclusions.read_text())
        doc = merge_scanned(merge_entries(doc, new, seeds), scanned(by_run))
        for i, e in enumerate(doc["exclusions"]):
            ex._validate(i, e)
        a.exclusions.write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n")
        print(
            f"wrote {len(new)} A2 entries for seeds {seeds} to {a.exclusions} (seeds "
            f"scanned: {sorted(map(int, doc['a2_scanned_seeds']))})"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
