"""Smoke test for one served model (FP4 spec §10).

Runs n retail tasks x {L0, L2@r} at seed 0 against a local vLLM server, with the same
model as agent and user simulator (the current harness: the model's own tokenizer and frozen budgets/<slug>.json;
DEVIATIONS D38), then writes:

  <out>/episodes.csv                one row per episode
  <out>/metrics_before.txt / _after raw vLLM Prometheus metrics around the run
  <out>/smoke_summary.json          rates (agent_empty_rate: PREREG §9.1, per agent call),
                                    throughput, projected sweep cost (gate G1 input)
  <out>/episodes/                   per-episode sim, trace and result files (run_one, spec §6.7)

Usage (inside slurm/smoke.sbatch):
  python -m harness.smoke --model hosted_vllm/qwen3-8b --api-base http://127.0.0.1:8000/v1 \
      --out results/smoke/<job>/qwen3-8b
  python -m harness.smoke --ping --model hosted_vllm/qwen3-8b --api-base http://127.0.0.1:8000/v1
"""
import argparse
import csv
import json
import os
import sys
import time
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

from harness.config import RunConfig
from harness.episode import run_one, select_tasks
from harness.gates import empty_reply_stats

SWEEP_EPISODES = 3354   # 13 conditions x 129 tasks x 2 seeds (spec §2)
SMOKE_METRICS = (
    "vllm:prompt_tokens_total",
    "vllm:generation_tokens_total",
    "vllm:prefix_cache_queries_total",
    "vllm:prefix_cache_hits_total",
    "vllm:request_prefill_time_seconds_sum",
    "vllm:request_decode_time_seconds_sum",
    "vllm:num_preemptions_total",
)


# ----------------------------------------------------------------------------- #
# Pure helpers
# ----------------------------------------------------------------------------- #
def parse_prometheus(text: str) -> dict[str, float]:
    """Metric name -> value summed over its label sets. Comments are skipped."""
    out: dict[str, float] = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        name_part, _, value = line.rpartition(" ")
        try:
            v = float(value)
        except ValueError:
            continue
        name = name_part.split("{", 1)[0]
        out[name] = out.get(name, 0.0) + v
    return out


def metric_deltas(before: str, after: str, names=SMOKE_METRICS) -> dict[str, float]:
    b, a = parse_prometheus(before), parse_prometheus(after)
    return {n: a[n] - b.get(n, 0.0) for n in names if n in a}


def norm_termination(term) -> str:
    """'TerminationReason.AGENT_ERROR' or 'agent_error' -> 'agent_error'; None -> 'exception'."""
    if term is None:
        return "exception"
    return str(term).split(".")[-1].lower()


def summarize(rows: list[dict], wall_s: float, deltas: dict, charge_factor: float,
              sweep_episodes: int = SWEEP_EPISODES) -> dict:
    n = len(rows)
    terms = Counter(norm_termination(r["termination"]) for r in rows)
    calls = sum(r["stats"].get("agent_calls", 0) for r in rows)
    parse_fail = sum(r["stats"].get("suspected_parse_failures", 0) for r in rows)
    rewards = [r["reward"] for r in rows if r["reward"] is not None]
    eph = n / (wall_s / 3600) if wall_s > 0 else 0.0
    gpu_h = sweep_episodes / eph if eph else None

    def ratio(a: str, b: str):
        return deltas.get(a, 0.0) / deltas[b] if deltas.get(b) else None

    tokens = deltas.get("vllm:prompt_tokens_total", 0.0) + deltas.get("vllm:generation_tokens_total", 0.0)
    return {
        "n_episodes": n,
        "terminations": dict(terms),
        "agent_error_rate": terms.get("agent_error", 0) / n if n else None,
        "exception_rate": terms.get("exception", 0) / n if n else None,
        "agent_calls": calls,
        "parse_failure_rate": parse_fail / calls if calls else None,
        "mean_reward": sum(rewards) / len(rewards) if rewards else None,
        "wall_s": round(wall_s, 1),
        "episodes_per_gpu_hour": round(eph, 2),
        "projected_sweep_gpu_hours": round(gpu_h, 1) if gpu_h else None,
        "charge_factor": charge_factor,
        "projected_sweep_su": round(gpu_h * charge_factor, 1) if gpu_h else None,
        "vllm": {
            **deltas,
            "prefix_cache_hit_rate": ratio("vllm:prefix_cache_hits_total", "vllm:prefix_cache_queries_total"),
            "prefill_tok_per_s_per_request": ratio("vllm:prompt_tokens_total", "vllm:request_prefill_time_seconds_sum"),
            "decode_tok_per_s_per_request": ratio("vllm:generation_tokens_total", "vllm:request_decode_time_seconds_sum"),
            "throughput_tok_per_s": tokens / wall_s if wall_s > 0 and deltas else None,
        },
    }


# ----------------------------------------------------------------------------- #
# I/O
# ----------------------------------------------------------------------------- #
def fetch_metrics(api_base: str) -> str:
    """vLLM's Prometheus text from <server>/metrics, or '' if unreachable."""
    url = api_base.rstrip("/").removesuffix("/v1") + "/metrics"
    try:
        with urllib.request.urlopen(url, timeout=10) as r:
            return r.read().decode()
    except OSError:
        return ""


def run_episodes(cfgs: list[RunConfig], workers: int, run_fn=None) -> list[dict]:
    """Run episodes concurrently; an exception becomes a row, never stops the batch."""
    run_fn = run_fn or run_one

    def one(cfg: RunConfig) -> dict:
        t0 = time.perf_counter()
        row = {"task": cfg.task_id, "policy": cfg.policy, "r": cfg.r, "seed": cfg.seed}
        try:
            s = run_fn(cfg)
            row.update(reward=s["reward"], termination=s["termination"], error=None,
                       stats=s.get("stats", {}))
        except Exception as e:  # recorded, not raised: the smoke test measures failures
            row.update(reward=None, termination=None, error=repr(e)[:300], stats={})
        row["seconds"] = round(time.perf_counter() - t0, 1)
        return row

    with ThreadPoolExecutor(max_workers=workers) as ex:
        return list(ex.map(one, cfgs))


def write_episodes_csv(rows: list[dict], path: str) -> None:
    stat_keys = sorted({k for r in rows for k in r["stats"]})
    fields = ["task", "policy", "r", "seed", "reward", "termination", "error", "seconds", *stat_keys]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, restval="")
        w.writeheader()
        for r in rows:
            w.writerow({**{k: v for k, v in r.items() if k != "stats"}, **r["stats"]})


def ping(model: str, api_base: str) -> dict:
    """One tool-call request; ok iff the server returns a parsed get_order_details call."""
    import litellm

    tools = [{
        "type": "function",
        "function": {
            "name": "get_order_details",
            "description": "Look up an order by its id.",
            "parameters": {
                "type": "object",
                "properties": {"order_id": {"type": "string"}},
                "required": ["order_id"],
            },
        },
    }]
    resp = litellm.completion(
        model=model, api_base=api_base, tools=tools, tool_choice="auto",
        messages=[{"role": "user", "content": "Please look up order #W1234567."}],
        temperature=0, max_tokens=256,
    )
    msg = resp.choices[0].message
    calls = [[c.function.name, c.function.arguments] for c in (msg.tool_calls or [])]
    return {"ok": any(name == "get_order_details" for name, _ in calls),
            "content": msg.content, "tool_calls": calls}


def study_settings(model: str) -> tuple[str, str | None]:
    """(tokenizer spec, budgets file) for a served model. The study models count tokens with
    their own tokenizer and use the frozen budgets/<slug>.json (B, targets, step cap), exactly
    as the sweep does; any other model falls back to cl100k with budgets computed per task."""
    from harness.tokens import PINNED

    slug = model.split("/")[-1]
    if slug in PINNED:
        return slug, f"budgets/{slug}.json"
    return "cl100k", None


# ----------------------------------------------------------------------------- #
# CLI
# ----------------------------------------------------------------------------- #
def main(argv=None):
    p = argparse.ArgumentParser(description="Smoke-test one served model (spec §10).")
    p.add_argument("--model", required=True, help="e.g. hosted_vllm/qwen3-8b")
    p.add_argument("--user-model", default=None, help="default: --model")
    p.add_argument("--api-base", required=True, help="e.g. http://127.0.0.1:8000/v1")
    p.add_argument("--ping", action="store_true", help="send one tool-call request and exit")
    p.add_argument("--n-tasks", type=int, default=10)
    p.add_argument("--policies", nargs="+", default=["L0", "L2"])
    p.add_argument("--r", type=float, default=0.5)
    p.add_argument("--seed", type=int, default=0, help="pilot/smoke seed; never used in the sweep")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--max-steps", type=int, default=None,
                   help="default: the budgets file's cap (44), else 50")
    p.add_argument("--charge-factor", type=float, default=1.0, help="SU per GPU-hour (A40=0.5)")
    p.add_argument("--out", default="out/smoke")
    a = p.parse_args(argv)

    if a.ping:
        result = ping(a.model, a.api_base)
        print(json.dumps(result, indent=2))
        sys.exit(0 if result["ok"] else 1)

    tokenizer, budgets_file = study_settings(a.model)
    if a.max_steps is None and budgets_file is None:
        a.max_steps = 50
    tasks = select_tasks("retail", a.n_tasks)
    cfgs = [
        RunConfig(domain="retail", task_id=tid, policy=pol, r=a.r, seed=a.seed,
                  model=a.model, user_model=a.user_model or a.model, api_base=a.api_base,
                  max_steps=a.max_steps, out_dir=a.out,   # run_one writes <out>/episodes/
                  tokenizer=tokenizer, budgets_file=budgets_file)
        for tid in tasks for pol in a.policies
    ]
    os.makedirs(a.out, exist_ok=True)
    before = fetch_metrics(a.api_base)
    t0 = time.perf_counter()
    rows = run_episodes(cfgs, a.workers)
    wall = time.perf_counter() - t0
    after = fetch_metrics(a.api_base)

    for name, text in (("metrics_before.txt", before), ("metrics_after.txt", after)):
        with open(os.path.join(a.out, name), "w") as f:
            f.write(text)
    write_episodes_csv(rows, os.path.join(a.out, "episodes.csv"))
    summary = summarize(rows, wall, metric_deltas(before, after), a.charge_factor)
    # PREREG §9.1 empty rate, per agent call before retry, from the episodes' traces
    # (harness.gates.empty_reply_counts); `agent_error_rate` above stays per episode.
    summary.update(empty_reply_stats(os.path.join(a.out, "episodes")) or
                   {"agent_calls_traced": 0, "agent_empty_calls": 0,
                    "agent_empty_replies": 0, "agent_empty_rate": None})
    summary["config"] = {
        "model": a.model, "user_model": a.user_model or a.model, "api_base": a.api_base,
        "tasks": tasks, "policies": a.policies, "r": a.r, "seed": a.seed,
        "workers": a.workers, "max_steps": a.max_steps,
        "tokenizer": tokenizer, "budgets_file": budgets_file,
    }
    with open(os.path.join(a.out, "smoke_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
