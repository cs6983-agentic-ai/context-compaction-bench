"""Preflight: every study-task check, run before any GPU job (spec §6.5, FP2 §2.2).

Inputs: the pinned τ² clone, harness.budgets.d_ref (median reference dialogue tokens),
the tokenizer configured with --tokenizer. Output: a JSON report (default preflight.json)
with a header, per-task rows, the overflow table, the error list and "ok". The sweep calls
require_preflight() and refuses to start unless the report exists, is ok, and matches the
pinned τ² SHA and the sweep's tokenizer.

Checks
  clone     τ² clone at TAU2_SHA with no modified tracked files
  tasks     26 airline + 103 retail tasks; 49 + 174 effective gold writes
  preload   every preloaded call is a READ tool (no identity lookup) and equals the live read
  gold      replayed after the preload, every effective gold write succeeds and changes the
            DB hash (NOOP_GOLD: succeeds, no change); every EXCLUDED_GOLD write errors
  reward    the gold trajectory scores 1.0 with strict replay; the preload alone scores 0.0
  overflow  max over tasks of P + pinned prompt + 2·D_ref < 40,960 tokens. A failure blocks
            the sweep and goes back to the user: the per-order retail preload is their call.

Run: uv run python -m harness.preflight --out preflight.json [--tokenizer cl100k]
"""

import argparse
import datetime
import json
import pathlib
import subprocess
import sys
import time

from harness import budgets, tokens
from harness import tau2_adapter as t
from harness.config import TAU2_SHA
from harness.episode import (
    _resolve_user_id,
    assert_preload_matches,
    build_preload,
    effective_gold_writes,
    excluded_tools,
    noop_tools,
    study_tasks,
)

WINDOW = 40_960  # vLLM --max-model-len (FP2 §2.3)
EXPECTED = {"airline": {"tasks": 26, "writes": 49}, "retail": {"tasks": 103, "writes": 174}}
ROOT = pathlib.Path(__file__).resolve().parents[1]


def _git(cwd, *args) -> str:
    return subprocess.run(
        ["git", *args], cwd=cwd, capture_output=True, text=True, check=True
    ).stdout.strip()


def check_clone(clone=ROOT / "tau2bench") -> list[str]:
    """Errors if the τ² clone is not at TAU2_SHA or has modified tracked files.
    Untracked files are allowed (as in scripts/setup_tau2.sh)."""
    try:
        head = _git(clone, "rev-parse", "HEAD")
        dirty = _git(clone, "status", "--porcelain", "--untracked-files=no")
    except (OSError, subprocess.CalledProcessError) as e:
        return [f"clone: cannot read git state of {clone}: {e}"]
    errors = []
    if head != TAU2_SHA:
        errors.append(f"clone: {clone} is at {head}, expected {TAU2_SHA}")
    if dirty:
        errors.append(f"clone: {clone} has modified tracked files:\n{dirty}")
    return errors


def check_task(domain: str, task) -> dict:
    """All per-task checks. Never raises: failures go to row["errors"]."""
    tid = str(task.id)
    row = {"domain": domain, "task_id": tid, "errors": []}
    stage = "preload"
    try:
        env = t.fresh_environment(domain)
        row["user_id"] = _resolve_user_id(task, env)
        preload = build_preload(domain, task, env)
        assert_preload_matches(preload, t.fresh_environment(domain))
        row["n_preload_calls"] = sum(1 for m in preload if getattr(m, "tool_calls", None))
        row["P"] = tokens.count_tokens(t.to_dicts(preload))
        stage = "gold"
        replay = t.replay_gold(
            domain,
            task,
            preload,
            expect_error=excluded_tools(domain, tid),
            expect_noop=noop_tools(domain, tid),
        )
        row["n_effective_writes"] = len(effective_gold_writes(domain, task))
        stage = "reward"
        row["gold_reward"] = t.env_reward(domain, task, replay["trajectory"], preload)
        row["preload_reward"] = t.env_reward(domain, task, preload, preload)
        if row["gold_reward"] != 1.0:
            row["errors"].append(f"reward: gold trajectory scored {row['gold_reward']}, not 1.0")
        if row["preload_reward"] != 0.0:
            row["errors"].append(f"reward: preload alone scored {row['preload_reward']}, not 0.0")
    except Exception as e:  # noqa: BLE001 - report every failure, keep checking other tasks
        row["errors"].append(f"{stage}: {type(e).__name__}: {e}")
    return row


def overflow_check(rows: list[dict], pinned: dict[str, int]) -> dict:
    """Worst case P + pinned prompt + 2·D_ref against the window, worst tasks first."""
    table = []
    for r in rows:
        if "P" not in r:
            continue
        d_ref = budgets.d_ref(r["domain"], r["task_id"])
        table.append(
            {
                "domain": r["domain"],
                "task_id": r["task_id"],
                "P": r["P"],
                "pinned": pinned[r["domain"]],
                "D_ref": d_ref,
                "total": r["P"] + pinned[r["domain"]] + 2 * d_ref,
            }
        )
    table.sort(key=lambda x: -x["total"])
    worst = table[0]["total"] if table else None
    ok = worst is not None and worst < WINDOW
    return {
        "window": WINDOW,
        "ok": ok,
        "max_total": worst,
        "headroom": None if worst is None else WINDOW - worst,
        "max_P": max(table, key=lambda x: x["P"]) if table else None,
        "worst": table[:10],
        "decision": None
        if ok
        else (
            "Worst-case L0 history does not fit the window. Do not sweep: ask the user "
            "whether to keep the per-order retail preload (spec §2, §6.5)."
        ),
    }


def run_preflight(clone=ROOT / "tau2bench") -> dict:
    """Run every check over all study tasks. Returns the report; writes nothing."""
    start = time.time()
    errors = check_clone(clone)
    rows, counts = [], {}
    for domain in ("airline", "retail"):
        tasks = study_tasks(domain)
        counts[domain] = {
            "tasks": len(tasks),
            "writes": sum(len(effective_gold_writes(domain, x)) for x in tasks),
        }
        if counts[domain] != EXPECTED[domain]:
            errors.append(f"tasks: {domain} has {counts[domain]}, expected {EXPECTED[domain]}")
        rows += [check_task(domain, task) for task in tasks]
    errors += [f"{r['domain']} {r['task_id']} {e}" for r in rows for e in r["errors"]]
    pinned = {d: tokens.count_tokens(t.pinned_prompt_dicts(d)) for d in ("airline", "retail")}
    overflow = overflow_check(rows, pinned)
    if not overflow["ok"]:
        errors.append(f"overflow: worst case {overflow['max_total']} >= {WINDOW} tokens")
    try:
        git_sha = _git(ROOT, "rev-parse", "HEAD")
        git_dirty = bool(_git(ROOT, "status", "--porcelain", "--untracked-files=no"))
    except (OSError, subprocess.CalledProcessError):
        git_sha, git_dirty = None, None
    return {
        "ok": not errors,
        "created": datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds"),
        "seconds": round(time.time() - start, 1),
        "tau2_sha": TAU2_SHA,
        "git_sha": git_sha,
        "git_dirty": git_dirty,
        "counts": counts,
        "pinned_prompt_tokens": pinned,
        "overflow": overflow,
        "errors": errors,
        "tasks": rows,
    }


def require_preflight(path, tokenizer: str | None = None) -> dict:
    """For the sweep: the report at `path`, or SystemExit saying why no sweep may start."""
    p = pathlib.Path(path)
    if not p.exists():
        raise SystemExit(f"{p} not found: run `python -m harness.preflight --out {p}` first")
    report = json.loads(p.read_text())
    if not report.get("ok"):
        raise SystemExit(f"{p}: preflight failed: {report.get('errors', [])[:5]}")
    if report.get("tau2_sha") != TAU2_SHA:
        raise SystemExit(f"{p}: made with τ² {report.get('tau2_sha')}, expected {TAU2_SHA}")
    if tokenizer is not None and report.get("tokenizer") != tokenizer:
        raise SystemExit(
            f"{p}: made with tokenizer {report.get('tokenizer')}, sweep uses {tokenizer}"
        )
    return report


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Preflight checks over all study tasks.")
    ap.add_argument("--out", default="preflight.json")
    ap.add_argument("--tokenizer", default="cl100k", help="spec passed to tokens.configure")
    a = ap.parse_args(argv)
    from loguru import logger  # τ² logs every tool call at DEBUG and swallowed gold errors

    logger.remove()
    logger.add(sys.stderr, level="ERROR")
    tokens.configure(a.tokenizer)
    report = run_preflight()
    report["tokenizer"] = a.tokenizer
    pathlib.Path(a.out).write_text(json.dumps(report, indent=1))
    o = report["overflow"]
    print(
        f"preflight {'OK' if report['ok'] else 'FAILED'} in {report['seconds']}s: "
        f"{report['counts']}"
    )
    print(
        f"overflow: worst {o['max_total']} of {o['window']} tokens "
        f"({o['worst'][0]['domain'] if o['worst'] else '-'} "
        f"{o['worst'][0]['task_id'] if o['worst'] else '-'}), headroom {o['headroom']}"
    )
    for e in report["errors"][:20]:
        print("  " + e)
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
