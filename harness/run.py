"""One-command episode runner, and the front door to the other CLIs.

Examples:
  uv run python -m harness.run --task 0 --policy L2 --r 0.5 --seed 1
  uv run python -m harness.run --task 0 --model hosted_vllm/qwen3-8b \
      --api-base http://127.0.0.1:8000/v1
  uv run python -m harness.run sweep list --manifest manifests/core-qwen3-8b.json
  uv run python -m harness.run preflight|budgets|replay ...   (same flags as the module)

Set LITELLM_LOCAL_MODEL_COST_MAP=True (slurm/common.sh does on Delta): otherwise LiteLLM
fetches its cost map from GitHub at import, and waits for it to time out when offline.
"""
import argparse
import importlib
import json
import sys

from harness.config import RunConfig, quiet_logs
from harness.episode import run_one


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Run one retail episode under a context policy.")
    p.add_argument("--domain", default="retail")
    p.add_argument("--task", required=True, help="task id, e.g. 0")
    p.add_argument("--policy", default="L0", choices=["L0", "L1", "L2", "L3", "L4"])
    p.add_argument("--r", type=float, default=0.5, help="kept fraction of the trigger budget B")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--model", default="ollama_chat/qwen2.5:7b-instruct", help="agent model")
    p.add_argument("--user-model", default=None, help="user-simulator model (default: --model)")
    p.add_argument("--api-base", default=None, help="agent endpoint, e.g. http://127.0.0.1:8000/v1")
    p.add_argument("--user-api-base", default=None, help="simulator endpoint (default: --api-base)")
    p.add_argument("--max-steps", type=int, default=None,
                   help="default: the budgets file's cap (p99 of reference step counts)")
    p.add_argument("--tokenizer", default="cl100k", help="qwen3.5-9b | qwen3-8b | hf:<repo>@<sha> | cl100k")
    p.add_argument("--budgets", default=None, help="budgets/<model-slug>.json (default: compute for this task)")
    p.add_argument("--num-retries", type=int, default=3)
    p.add_argument("--timeout", type=int, default=300, help="seconds per LLM request")
    p.add_argument("--out", default="out")
    return p


def config_from_args(a: argparse.Namespace) -> RunConfig:
    return RunConfig(
        domain=a.domain, task_id=a.task, policy=a.policy, r=a.r, seed=a.seed,
        model=a.model, user_model=a.user_model or a.model,
        api_base=a.api_base, user_api_base=a.user_api_base,
        max_steps=a.max_steps, num_retries=a.num_retries, timeout=a.timeout,
        out_dir=a.out, tokenizer=a.tokenizer, budgets_file=a.budgets,
    )


SUBCOMMANDS = {"sweep": "harness.sweep", "preflight": "harness.preflight",
               "budgets": "harness.budgets", "replay": "harness.replay"}


def main(argv=None):
    argv = sys.argv[1:] if argv is None else list(argv)
    if argv and argv[0] in SUBCOMMANDS:
        return importlib.import_module(SUBCOMMANDS[argv[0]]).main(argv[1:])
    cfg = config_from_args(build_parser().parse_args(argv))
    quiet_logs()
    summary = run_one(cfg)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    sys.exit(main())
