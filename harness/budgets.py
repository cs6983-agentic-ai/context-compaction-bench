"""Frozen per-task trigger budgets and the step cap (FP2 §2.4; spec §6.2, §6.6; defect 5).

Inputs:  τ²'s gpt-4.1 reference trajectories (4 trials per task) in the pinned clone, each
         task's account preload (episode.build_preload), and the configured tokenizer.
Output:  budgets/<model-slug>.json = {"header": {...}, "tasks": {domain: {task_id: row}}}.

Definitions (all counts are history tokens, tokens.count_tokens; the pinned prompt is never counted):
  P       the preload: profile, records, and the closing greeting.
  D       one reference trial's live dialogue: every message after τ²'s greeting, with
          re-fetches of preloaded records removed. A re-fetch is a tool call whose name and
          arguments equal a preloaded call; it is cut from its assistant message, its result
          is dropped, and an assistant message left with no text and no calls is dropped.
  D_ref   int(median of D over the task's 4 trials).
  B       P + int(FACTOR * D_ref).        target(r) = int(r * B) for r in RS.
  steps   τ² orchestrator steps of a raw reference trial: one per message after the
          greeting; the results of one assistant message count as one step.
  max_steps  ceil(p99 of steps over the study's trials) + 1. τ² ends an episode as
          MAX_STEPS once step_count reaches max_steps, even on the user's final stop
          message, so the +1 lets a p99-length trajectory end normally.

CLI:  python -m harness.budgets --tokenizer qwen3.5-9b [--out budgets/qwen3.5-9b.json]
"""
import argparse
import functools
import hashlib
import json
import math
import statistics
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

from harness import tau2_adapter as t
from harness import tokens
from harness.config import TAU2_SHA

FACTOR = 0.25
RS = (0.3, 0.5, 0.7)
DOMAINS = ("airline", "retail")
PRELOAD_MODE = "per_order"          # what episode.build_preload builds (spec §6.5)
DIALOGUE_VARIANT = "no_refetch"
REFERENCE_AGENT = "gpt-4.1-2025-04-14"
SCHEMA = 1
ROOT = Path(__file__).resolve().parents[1]


class BudgetMismatch(RuntimeError):
    """The budgets file was built with another tokenizer or another preload."""


# --------------------------------------------------------------------------- #
# Reference trajectories
# --------------------------------------------------------------------------- #
def reference_path(domain: str) -> Path:
    return (ROOT / "tau2bench" / "data" / "tau2" / "results" / "final"
            / f"{REFERENCE_AGENT}_{domain}_default_{REFERENCE_AGENT}_4trials.json")


@functools.lru_cache(maxsize=None)
def reference_trials(domain: str) -> dict:
    """{task_id: [messages of trial 0, 1, 2, 3]} as τ² Message objects."""
    from tau2.data_model.simulation import Results

    out: dict = {}
    sims = Results.load(reference_path(domain)).simulations
    for sim in sorted(sims, key=lambda s: (str(s.task_id), s.trial)):
        out.setdefault(str(sim.task_id), []).append(list(sim.messages))
    return out


def strip_idx(ds: list[dict]) -> list[dict]:
    return [{k: v for k, v in d.items() if k != "_idx"} for d in ds]


def preload_sha256(preload: list) -> str:
    """Content hash of a preload (roles, texts, tool calls), shared with preflight and traces."""
    canon = json.dumps(strip_idx(t.to_dicts(preload)), sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(canon.encode()).hexdigest()


def _call_key(name: str, arguments) -> tuple:
    if isinstance(arguments, str):
        arguments = json.loads(arguments or "{}")
    return name, json.dumps(arguments, sort_keys=True)


def preload_calls(pre: list[dict]) -> set:
    return {_call_key(tc["function"]["name"], tc["function"]["arguments"])
            for d in pre for tc in d.get("tool_calls") or []}


def live_dialogue(trial: list, pre_calls: set, drop_refetch: bool = True) -> list[dict]:
    """A reference trial after τ²'s greeting, as OpenAI dicts, optionally without re-fetches."""
    live = strip_idx(t.to_dicts(trial))[1:]
    if not drop_refetch:
        return live
    out, dropped = [], set()
    for d in live:
        if d["role"] == "tool":
            if d["tool_call_id"] not in dropped:
                out.append(d)
            continue
        if d.get("tool_calls"):
            keep = []
            for tc in d["tool_calls"]:
                if _call_key(tc["function"]["name"], tc["function"]["arguments"]) in pre_calls:
                    dropped.add(tc["id"])
                else:
                    keep.append(tc)
            if not keep and not d.get("content"):
                continue
            d = {k: v for k, v in d.items() if k != "tool_calls"}
            if keep:
                d["tool_calls"] = keep
        out.append(d)
    return out


def step_count(trial: list) -> int:
    """τ² orchestrator steps of a raw reference trial (module docstring)."""
    steps, prev_tool = 0, False
    for m in trial[1:]:
        is_tool = getattr(m, "role", None) == "tool"
        if not (is_tool and prev_tool):
            steps += 1
        prev_tool = is_tool
    return steps


def p99_cap(steps: list[int]) -> dict:
    p99 = statistics.quantiles(steps, n=100, method="inclusive")[98]
    return {"n": len(steps), "median": statistics.median(steps), "p99": round(p99, 2),
            "max": max(steps), "max_steps": math.ceil(p99) + 1}


def study_task_ids() -> dict[str, list[str]]:
    from harness.episode import task_ids

    return {d: task_ids(d) for d in DOMAINS}


def step_cap(task_ids: dict[str, list[str]]) -> dict:
    steps = [step_count(m) for d, ids in task_ids.items() for tid in ids
             for m in reference_trials(d)[str(tid)]]
    return p99_cap(steps)


# --------------------------------------------------------------------------- #
# Budgets
# --------------------------------------------------------------------------- #
def budget_B(P: int, D_ref: int) -> int:
    return P + int(FACTOR * D_ref)


def _build_preload(domain: str, task_id: str) -> list:
    from harness.episode import build_preload

    return build_preload(domain, t.load_task(domain, task_id), t.fresh_environment(domain))


def task_record(domain: str, task_id: str, preload: list | None = None) -> dict:
    """One task's row, counted with the configured tokenizer."""
    preload = preload if preload is not None else _build_preload(domain, task_id)
    pre = strip_idx(t.to_dicts(preload))
    calls = preload_calls(pre)
    P = tokens.count_tokens(pre)
    trials = reference_trials(domain)[str(task_id)]
    D = [tokens.count_tokens(pre + live_dialogue(m, calls)) - P for m in trials]
    D_ref = int(statistics.median(D))
    B = budget_B(P, D_ref)
    return {
        "P": P, "D_ref": D_ref, "D_trials": D, "B": B,
        "targets": {str(r): int(r * B) for r in RS},
        "preload_sha256": preload_sha256(preload), "preload_msgs": len(preload),
        "steps_trials": [step_count(m) for m in trials],
    }


def d_ref(domain: str, task_id: str) -> int:
    return task_record(domain, task_id)["D_ref"]


def _git() -> tuple[str, bool]:
    def run(*a):
        return subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True).stdout.strip()

    return run("rev-parse", "HEAD"), bool(run("status", "--porcelain", "--untracked-files=no"))


def build_budgets(task_ids: dict[str, list[str]], model_slug: str) -> dict:
    rows = {d: {str(tid): task_record(d, tid) for tid in ids} for d, ids in task_ids.items()}
    steps = p99_cap([s for d in rows for row in rows[d].values() for s in row["steps_trials"]])
    git_sha, dirty = _git()
    tok = tokens.current()
    header = {
        "schema": SCHEMA, "model_slug": model_slug,
        "tokenizer": tok["spec"], "tokenizer_family": tok["family"],
        "tokenizer_sha256": tok["sha256"],
        "factor": FACTOR, "rs": list(RS), "preload_mode": PRELOAD_MODE,
        "dialogue_variant": DIALOGUE_VARIANT, "reference_agent": REFERENCE_AGENT,
        "reference_sha256": {d: hashlib.sha256(reference_path(d).read_bytes()).hexdigest() for d in rows},
        "tau2_sha": TAU2_SHA, "git_sha": git_sha, "git_dirty": dirty,
        "n_tasks": {d: len(v) for d, v in rows.items()},
        "steps": steps, "max_steps": steps["max_steps"],
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    return {"header": header, "tasks": rows}


def load_budgets(path) -> dict:
    return json.loads(Path(path).read_text())


def task_budget(budgets: dict, domain: str, task_id: str) -> dict:
    row = budgets["tasks"][domain][str(task_id)]
    return {k: row[k] for k in ("P", "D_ref", "B", "targets")}


def episode_budget(cfg, preload: list) -> dict:
    """B, target and step cap for one episode: from cfg.budgets_file, else computed now.

    With a file, the tokenizer and the preload must be the ones it was built with.
    """
    if cfg.budgets_file:
        b = load_budgets(cfg.budgets_file)
        h = b["header"]
        if h["tokenizer_sha256"] != tokens.tokenizer_sha256():
            raise BudgetMismatch(f"{cfg.budgets_file} was built with {h['tokenizer']}, "
                                 f"but the configured tokenizer is {tokens.current()['spec']}")
        row = b["tasks"][cfg.domain][str(cfg.task_id)]
        if row["preload_sha256"] != preload_sha256(preload):
            raise BudgetMismatch(f"{cfg.domain} task {cfg.task_id}: preload differs from {cfg.budgets_file}")
        cap, source = h["max_steps"], f"file:{cfg.budgets_file}"
    else:
        row = task_record(cfg.domain, cfg.task_id, preload)
        cap, source = None, "computed"
    max_steps = cfg.max_steps or cap or step_cap(study_task_ids())["max_steps"]
    return {
        "B": row["B"], "target": row["targets"].get(str(cfg.r), int(cfg.r * row["B"])),
        "P": row["P"], "D_ref": row["D_ref"], "max_steps": max_steps,
        "budget_source": source, "preload_sha256": row["preload_sha256"],
        "tokenizer_sha256": tokens.tokenizer_sha256(),
    }


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="Build the frozen per-task budgets file (spec §6.2).")
    p.add_argument("--tokenizer", required=True, help="qwen3.5-9b | qwen3-8b | hf:<repo>@<sha> | path | cl100k")
    p.add_argument("--family", default=None, help="qwen3 | qwen3.5 (inferred for Qwen specs)")
    p.add_argument("--out", default=None, help="default: budgets/<model-slug>.json")
    p.add_argument("--allow-dirty", action="store_true", help="build from a tree with uncommitted changes")
    a = p.parse_args(argv)
    tokens.configure(a.tokenizer, a.family)
    slug = tokens.slug(a.tokenizer)
    _, dirty = _git()
    if dirty and not a.allow_dirty:
        sys.exit("refusing to build budgets from a dirty tree (commit first, or --allow-dirty)")
    b = build_budgets(study_task_ids(), slug)
    out = Path(a.out or ROOT / "budgets" / f"{slug}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(b, indent=1, sort_keys=True) + "\n")
    h = b["header"]
    for d, rows in b["tasks"].items():
        Bs = [r["B"] for r in rows.values()]
        print(f"{d}: {len(rows)} tasks, B median {statistics.median(Bs):.0f} (min {min(Bs)}, max {max(Bs)})")
    print(f"max_steps {h['max_steps']} (p99 {h['steps']['p99']} over {h['steps']['n']} trials)")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
