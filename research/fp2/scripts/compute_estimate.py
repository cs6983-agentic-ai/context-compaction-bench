"""Q6: token + GPU-hour + API-dollar estimate for the experiment grid.

Per-session token model is built from the shipped gpt-4.1 reference trajectories,
tokenized with the Qwen3-8B tokenizer, concatenated into random cross-user k-chains:
  agent prompt  = sum over agent calls of (pinned prefix + visible history)
                  full history: visible = all history so far
                  compacted at B: visible = min(history so far, B * session peak)
                  summary/hybrid: + summarizer calls (read ~B*peak, write SUMMARY_OUT)
                  each time history exceeds the budget (re-trigger after 50% of B freed)
  agent output  = assistant message tokens (+ THINK tokens per call if thinking mode)
  user sim      = per user turn: USER_SYS tokens + user-visible text history; output = user msg
All assumptions are module constants below and are printed.

Usage: <repo>/.venv/bin/python compute_estimate.py <repo_dir> <out_dir> <qwen_tokenizer.json> [chain_len]
"""
import json
import random
import statistics
import sys
from collections import defaultdict
from pathlib import Path

from loguru import logger
from tokenizers import Tokenizer

logger.remove()
sys.path.insert(0, str(Path(__file__).resolve().parent))
from history_tokens import PER_MSG, msg_text  # noqa: E402

TRANSITION = 60          # tokens between chained tasks
USER_SYS = 700           # user-sim system prompt: guidelines (262 Qwen3 tok) + 3 chained instructions (~3x120) + template
SUMMARY_OUT = 400        # tokens written per summarization
THINK = 0                # extra reasoning tokens per agent call (Qwen3 non-thinking mode); see sensitivity
SAFETY = 1.5             # Qwen3-8B/Llama-8B episodes assumed 1.5x longer than gpt-4.1 (loops, retries)
PRICE = {"in": 0.40, "cached_in": 0.10, "out": 1.60}  # gpt-4.1-mini $/1M tokens (developers.openai.com, 2026-11-05)
# vLLM throughput assumptions, one A100-80GB, many concurrent episodes
PREFILL_TPS_8B = 8000    # uncached prompt tokens/s
DECODE_TPS_8B = 1500     # aggregate generated tokens/s (batch ~32-64)
PREFILL_TPS_32B = 2500   # Qwen3-32B (FP8/AWQ on 1 A100 or bf16 TP=2 per 2 GPUs -> per-GPU equivalent)
DECODE_TPS_32B = 450
CACHE_HIT_FULL = 0.85    # prefix-cache hit rate for append-only (full-history) prompts
CACHE_HIT_COMPACT = 0.5  # compaction rewrites the history -> lower reuse


def session_profiles(repo, qtok, prefix_q, L, n=300, seed=4):
    from tau2.agent.llm_agent import AGENT_INSTRUCTION  # noqa: F401  (ensures repo importable)
    out = {}
    for dom in ("airline", "retail"):
        f = next((repo / "data/tau2/results/final").glob(f"gpt-4.1-2025-04-14_{dom}_default_*.json"))
        r = json.loads(f.read_text())
        by_task = defaultdict(list)
        for s in r["simulations"]:
            msgs = [m for m in s["messages"] if m["role"] != "system"]
            seq = [(m["role"], len(qtok.encode(msg_text(m)).ids) + PER_MSG) for m in msgs]
            by_task[s["task_id"]].append(seq)
        ids = list(by_task)
        rng = random.Random(seed)
        profs = []
        for _ in range(n):
            c = rng.sample(ids, L)
            seq = []
            for i, t in enumerate(c):
                if i:
                    seq.append(("user", TRANSITION))
                seq += rng.choice(by_task[t])
            profs.append(seq)
        out[dom] = (profs, prefix_q[dom])
    return out


def cost_session(seq, prefix, B=None, summary=False):
    peak = sum(t for _, t in seq)
    hist = 0
    a_in = a_out = u_in = u_out = summ_in = summ_out = 0
    user_hist = 0
    budget = None if B is None else B * peak
    since_summary = 0
    for role, t in seq:
        if role == "assistant":
            vis = hist if budget is None else min(hist, budget)
            a_in += prefix + vis
            a_out += t + THINK
            user_hist += t  # assistant text visible to user (tool-call JSON over-counts slightly)
        elif role == "user":
            u_in += USER_SYS + user_hist
            u_out += t
            user_hist += t
        hist += t
        if summary and budget is not None and hist > budget:
            since_summary += t
            if since_summary >= 0.5 * budget or summ_in == 0:
                summ_in += budget + 300
                summ_out += SUMMARY_OUT
                since_summary = 0
    return {"agent_in": a_in, "agent_out": a_out, "user_in": u_in, "user_out": u_out,
            "summ_in": summ_in, "summ_out": summ_out, "peak": peak}


def mean_cost(profs, prefix, **kw):
    cs = [cost_session(s, prefix, **kw) for s in profs]
    return {k: statistics.mean(c[k] for c in cs) * SAFETY for k in cs[0]}


def main(repo, out, qpath, L=3):
    repo, out, L = Path(repo), Path(out), int(L)
    qtok = Tokenizer.from_file(qpath)
    ht = json.loads((out / "history_tokens.json").read_text())
    prefix_q = {d: v["system_prompt_qwen3"] + v["tool_schemas_qwen3"] for d, v in ht["prefix"].items()}
    profiles = session_profiles(repo, qtok, prefix_q, L)
    conds = [("full", None, False)]
    for pol, summ in (("trunc", False), ("mask", False), ("summary", True), ("hybrid", True)):
        for B in (0.3, 0.5, 0.7):
            conds.append((f"{pol}@{B}", B, summ))
    per_cond = {}
    for name, B, summ in conds:
        acc = defaultdict(float)
        for dom, (profs, pre) in profiles.items():
            c = mean_cost(profs, pre, B=B, summary=summ)
            w = 0.5  # 50 sessions per domain
            for k, v in c.items():
                acc[k] += w * v
        per_cond[name] = dict(acc)
    full = per_cond["full"]
    print(f"chain length {L}; per-session means (x{SAFETY} safety), Qwen3 tokenizer:")
    for n, c in per_cond.items():
        print(f"  {n:12s} agent_in {c['agent_in']:>9.0f} agent_out {c['agent_out']:>6.0f} summ_in {c['summ_in']:>7.0f} "
              f"user_in {c['user_in']:>8.0f} user_out {c['user_out']:>6.0f} peak {c['peak']:>6.0f}")

    def grid_tokens(cond_names, sessions, seeds):
        tot = defaultdict(float)
        for n in cond_names:
            for k, v in per_cond[n].items():
                if k != "peak":
                    tot[k] += v * sessions * seeds
            tot["n_episodes"] += sessions * seeds
        return dict(tot)

    def gpu_hours_agent(tok, compact_share):
        hit = CACHE_HIT_FULL * (1 - compact_share) + CACHE_HIT_COMPACT * compact_share
        pre_nocache = (tok["agent_in"] + tok["summ_in"]) / PREFILL_TPS_8B / 3600
        pre_cache = pre_nocache * (1 - hit)
        dec = (tok["agent_out"] + tok["summ_out"]) / DECODE_TPS_8B / 3600
        return pre_nocache + dec, pre_cache + dec

    def gpu_hours_user(tok):
        pre_nocache = tok["user_in"] / PREFILL_TPS_32B / 3600
        pre_cache = pre_nocache * (1 - CACHE_HIT_FULL)
        dec = tok["user_out"] / DECODE_TPS_32B / 3600
        return pre_nocache + dec, pre_cache + dec

    all13 = [n for n, _, _ in conds]
    mid5 = ["full", "trunc@0.5", "mask@0.5", "summary@0.5", "hybrid@0.5"]
    plans = {
        "qwen3_8b_13cond_100s_3seeds": (all13, 100, 3),
        "qwen3_8b_13cond_100s_2seeds": (all13, 100, 2),
        "llama31_8b_5cond_100s_3seeds": (mid5, 100, 3),
        "llama31_8b_5cond_100s_1seed": (mid5, 100, 1),
    }
    res = {"assumptions": {k: v for k, v in globals().items() if k.isupper()}, "chain_len": L,
           "per_session": per_cond, "plans": {}}
    for pname, (cn, s, sd) in plans.items():
        tok = grid_tokens(cn, s, sd)
        share = (len(cn) - 1) / len(cn)
        a_hi, a_lo = gpu_hours_agent(tok, share)
        u_hi, u_lo = gpu_hours_user(tok)
        res["plans"][pname] = {**{k: round(v) for k, v in tok.items()},
                               "agent_gpu_h_nocache": round(a_hi, 1), "agent_gpu_h_cache": round(a_lo, 1),
                               "usersim_gpu_h_nocache": round(u_hi, 1), "usersim_gpu_h_cache": round(u_lo, 1)}
        p = res["plans"][pname]
        print(f"{pname}: episodes {p['n_episodes']} agent_in {p['agent_in']/1e6:.1f}M agent_out {p['agent_out']/1e6:.2f}M "
              f"summ_in {p['summ_in']/1e6:.1f}M user_in {p['user_in']/1e6:.1f}M user_out {p['user_out']/1e6:.2f}M | "
              f"GPU-h agent {p['agent_gpu_h_cache']}-{p['agent_gpu_h_nocache']} usersim {p['usersim_gpu_h_cache']}-{p['usersim_gpu_h_nocache']}")
    # API check: gpt-4.1-mini agent, 50 sessions x 3 conditions x 1 seed
    api_conds = ["full", "trunc@0.5", "summary@0.5"]
    tok = grid_tokens(api_conds, 50, 1)
    cost_nocache = (tok["agent_in"] + tok["summ_in"]) / 1e6 * PRICE["in"] + (tok["agent_out"] + tok["summ_out"]) / 1e6 * PRICE["out"]
    hit = 0.6
    cost_cache = (tok["agent_in"] + tok["summ_in"]) / 1e6 * (PRICE["in"] * (1 - hit) + PRICE["cached_in"] * hit) + (tok["agent_out"] + tok["summ_out"]) / 1e6 * PRICE["out"]
    user_api = tok["user_in"] / 1e6 * PRICE["in"] + tok["user_out"] / 1e6 * PRICE["out"]
    res["api_check"] = {"conds": api_conds, "tokens": {k: round(v) for k, v in tok.items()},
                        "usd_agent_no_cache": round(cost_nocache, 2), "usd_agent_60pct_cache": round(cost_cache, 2),
                        "usd_if_user_sim_also_gpt41mini": round(user_api, 2)}
    print("API check:", res["api_check"])
    (out / f"compute_estimate_L{L}.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:5])
