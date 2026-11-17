"""One-command episode runner.

Example:
  uv run python -m harness.run --task 0 --policy L2 --r 0.5 --seed 1
"""
import argparse
import json

from harness.config import RunConfig
from harness.episode import run_one


def main():
    p = argparse.ArgumentParser(description="Run one FP3 retail episode under a context policy.")
    p.add_argument("--domain", default="retail")
    p.add_argument("--task", required=True, help="task id, e.g. 0")
    p.add_argument("--policy", default="L0", choices=["L0", "L1", "L2"])
    p.add_argument("--r", type=float, default=0.5, help="kept fraction of the trigger budget B")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--model", default="ollama_chat/qwen2.5:7b-instruct")
    p.add_argument("--max-steps", type=int, default=30)
    p.add_argument("--out", default="out")
    a = p.parse_args()

    cfg = RunConfig(
        domain=a.domain, task_id=a.task, policy=a.policy, r=a.r, seed=a.seed,
        model=a.model, user_model=a.model, out_dir=a.out,
    )
    summary = run_one(cfg, max_steps=a.max_steps)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
