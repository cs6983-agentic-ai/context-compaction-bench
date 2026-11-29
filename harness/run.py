"""One-command episode runner, and the front door to the other CLIs.

Examples:
  uv run python -m harness.run --task 0 --policy L2 --r 0.5 --seed 1
  uv run python -m harness.run --study --task 0 --policy L3 --r 0.5   (the study's settings)
  uv run python -m harness.run --task 0 --model hosted_vllm/qwen3.5-9b \
      --api-base http://127.0.0.1:8000/v1
  uv run python -m harness.run sweep list --manifest manifests/core-qwen3.5-9b.json
  uv run python -m harness.run preflight|budgets|replay ...   (same flags as the module)

Set LITELLM_LOCAL_MODEL_COST_MAP=True (slurm/common.sh does on Delta): otherwise LiteLLM
fetches its cost map from GitHub at import, and waits for it to time out when offline.
"""
import argparse
import dataclasses
import importlib
import json
import sys

from harness.config import RunConfig, quiet_logs
from harness.episode import run_one

# --study: the primary model's core manifest supplies tokenizer, frozen budgets and step cap.
STUDY_MANIFEST = "manifests/core-qwen3.5-9b.json"
# Local stand-in for the study's Qwen3.5-9B (agent and simulator), served by Ollama.
LOCAL_MODEL = "ollama_chat/qwen3.5:9b"


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Run one retail episode under a context policy.")
    p.add_argument("--domain", default="retail")
    p.add_argument("--task", required=True, help="task id, e.g. 0")
    p.add_argument("--policy", default="L0", choices=["L0", "L1", "L2", "L3", "L4"])
    p.add_argument("--r", type=float, default=0.5, help="kept fraction of the trigger budget B")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--study", action="store_true",
                   help=f"the study's settings from {STUDY_MANIFEST} (tokenizer, frozen budgets, "
                        "step cap); only the served model differs")
    p.add_argument("--model", default=LOCAL_MODEL, help="agent model")
    p.add_argument("--user-model", default=None, help="user-simulator model (default: --model)")
    p.add_argument("--api-base", default=None, help="agent endpoint, e.g. http://127.0.0.1:8000/v1")
    p.add_argument("--user-api-base", default=None, help="simulator endpoint (default: --api-base)")
    p.add_argument("--max-steps", type=int, default=None,
                   help="default: the budgets file's cap (p99 of reference step counts)")
    p.add_argument("--tokenizer", default=None,
                   help="qwen3.5-9b | qwen3-8b | hf:<repo>@<sha> | cl100k (default: cl100k)")
    p.add_argument("--budgets", default=None, help="budgets/<model-slug>.json (default: compute for this task)")
    p.add_argument("--num-retries", type=int, default=3)
    p.add_argument("--timeout", type=int, default=300, help="seconds per LLM request")
    p.add_argument("--out", default="out")
    return p


def config_from_args(a: argparse.Namespace) -> RunConfig:
    if a.study:
        return study_config(a)
    return RunConfig(
        domain=a.domain, task_id=a.task, policy=a.policy, r=a.r, seed=a.seed,
        model=a.model, user_model=a.user_model or a.model,
        api_base=a.api_base, user_api_base=a.user_api_base,
        max_steps=a.max_steps, num_retries=a.num_retries, timeout=a.timeout,
        out_dir=a.out, tokenizer=a.tokenizer or "cl100k", budgets_file=a.budgets,
    )


def study_config(a: argparse.Namespace) -> RunConfig:
    """The sweep's own RunConfig for this episode (sweep.run_config on STUDY_MANIFEST), with
    the served model and endpoints from the flags. --max-steps, --num-retries and --timeout
    still apply; their defaults are the sweep's."""
    from harness.sweep import repo_path, run_config

    if a.tokenizer or a.budgets:
        raise SystemExit("--study sets --tokenizer and --budgets from " + STUDY_MANIFEST)
    manifest = json.loads(repo_path(STUDY_MANIFEST).read_text())
    spec = {"domain": a.domain, "task_id": a.task, "policy": a.policy, "r": a.r, "seed": a.seed}
    cfg = run_config(manifest, spec, a.out, api_base=a.api_base, user_api_base=a.user_api_base,
                     models=(a.model, a.user_model or a.model))
    changes = {"num_retries": a.num_retries, "timeout": a.timeout}
    if a.max_steps is not None:
        changes["max_steps"] = a.max_steps
    return dataclasses.replace(cfg, **changes)


def ollama_think_off() -> None:
    """Ask Ollama for no thinking on every ollama_chat request in this process (fp4-35k.32).

    The study turns Qwen3.5's thinking off on the vLLM server (slurm/serve_vllm.sh,
    --default-chat-template-kwargs). Ollama has no server switch and its qwen3.5 thinks by
    default: the reply lands in `thinking`, the content is '', and τ²'s simulator turn fails
    ("UserMessage must have either content or tool_calls"). LiteLLM builds every ollama_chat
    request body in OllamaChatConfig.transform_request and copies optional_params["think"]
    into the body's "think" (litellm 1.82.6, llms/ollama/chat/transformation.py:255, 319-320),
    so this defaults it to False there. Agent, simulator and summarizer requests all pass
    through it; hosted_vllm requests never do. Done here, not in harness/config.py or
    summarizer.py, because scripts/dump_prompts.py pins those files to the study's commit.
    """
    from litellm.llms.ollama.chat.transformation import OllamaChatConfig

    original = OllamaChatConfig.transform_request
    if getattr(original, "think_off", False):
        return

    def transform_request(self, model, messages, optional_params, litellm_params, headers):
        optional_params.setdefault("think", False)
        return original(self, model, messages, optional_params, litellm_params, headers)

    transform_request.think_off = True
    OllamaChatConfig.transform_request = transform_request


SUBCOMMANDS = {"sweep": "harness.sweep", "preflight": "harness.preflight",
               "budgets": "harness.budgets", "replay": "harness.replay"}


def main(argv=None):
    argv = sys.argv[1:] if argv is None else list(argv)
    if argv and argv[0] in SUBCOMMANDS:
        return importlib.import_module(SUBCOMMANDS[argv[0]]).main(argv[1:])
    cfg = config_from_args(build_parser().parse_args(argv))
    quiet_logs()
    if any(m.startswith("ollama_chat/") for m in (cfg.model, cfg.user_model)):
        ollama_think_off()   # imports a litellm internal; vLLM runs must not depend on it
    summary = run_one(cfg)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    sys.exit(main())
