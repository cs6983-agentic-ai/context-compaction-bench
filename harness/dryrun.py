"""FP3 dry run: N retail tasks x {L0, L1, L2} at r=0.5, seed 1 -> results CSV.

Tasks are selected deterministically: the first N retail tasks that have at least
one gold write and a resolvable preload (so every cell is meaningful).

Example:
  uv run python -m harness.dryrun --n-tasks 5 --max-steps 30
"""
import argparse
import csv
import os

from harness import tau2_adapter as t
from harness.config import RunConfig
from harness.episode import _resolve_user_id, run_one

POLICIES = ["L0", "L1", "L2"]


def select_tasks(domain: str, n: int, distinct_users: bool = True) -> list[str]:
    """First N tasks with a gold write and a resolvable preload.

    With distinct_users=True (default), at most one task per customer, so the dry
    run spans different account sizes (and therefore different budgets B).
    """
    chosen, seen_users = [], set()
    for task in t.all_tasks(domain):
        if not t.gold_writes(task, domain):
            continue
        try:
            uid = _resolve_user_id(task, t.fresh_environment(domain))
        except Exception:
            continue
        if distinct_users and uid in seen_users:
            continue
        seen_users.add(uid)
        chosen.append(str(task.id))
        if len(chosen) >= n:
            break
    return chosen


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--domain", default="retail")
    p.add_argument("--n-tasks", type=int, default=5)
    p.add_argument("--r", type=float, default=0.5)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--model", default="ollama_chat/qwen2.5:7b-instruct")
    p.add_argument("--max-steps", type=int, default=30)
    p.add_argument("--out", default="out")
    p.add_argument("--task-ids", nargs="*", default=None, help="override task selection")
    a = p.parse_args()

    tasks = a.task_ids or select_tasks(a.domain, a.n_tasks)
    print(f"dry run over tasks {tasks} x {POLICIES}")

    rows = []
    for task_id in tasks:
        for policy in POLICIES:
            cfg = RunConfig(
                domain=a.domain, task_id=task_id, policy=policy, r=a.r, seed=a.seed,
                model=a.model, user_model=a.model, max_steps=a.max_steps, out_dir=a.out,
            )
            try:
                s = run_one(cfg)
                labels = s["labels"]
                rows.append({
                    "task": task_id, "policy": policy, "B": s["B"], "reward": s["reward"],
                    "termination": s["termination"],
                    "correct": labels.count("correct"),
                    "wrong_argument": labels.count("wrong-argument"),
                    "missing": labels.count("missing"),
                    "n_agent_writes": s["n_agent_writes"],
                })
            except Exception as e:  # keep the matrix going; record the failure
                rows.append({
                    "task": task_id, "policy": policy, "B": "", "reward": "ERROR",
                    "termination": repr(e)[:120], "correct": "", "wrong_argument": "",
                    "missing": "", "n_agent_writes": "",
                })
            print("  done:", rows[-1])

    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, "dryrun_results.csv")
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {path} ({len(rows)} episodes)")


if __name__ == "__main__":
    main()
