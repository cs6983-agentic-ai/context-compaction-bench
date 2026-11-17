"""Item 5/6: token + A100-hour + API-dollar estimate for single-customer PRELOAD episodes.

Adapts analysis/feasibility/scripts/compute_estimate.py (same throughput constants, 1.5x safety factor, cache
hit rates, user-sim model, gpt-4.1-mini prices) to the revised design:
  episode = preload (scripted tool calls+outputs; no agent generation) + one gpt-4.1 reference
            trajectory of the same task (each of the 4 trials is one profile; per-task mean)
  B = p x (L0 peak history of the same profile), p in {0.3, 0.5, 0.7}; history excludes prefix
  trigger: checked before each agent call; if visible history > B -> compact to 0.7*B
  L3/L4: each compaction = 1 summarizer call reading (visible history + 300) and writing SUMMARY_OUT
  upper/lower = with / without the reference run's re-fetches of preloaded records
Token units: Qwen3 = digit-adjusted cl100k estimate (validated = measured Qwen3/cl100k ratio on
the gpt-4.1 trajectories, see preload_stats.json); Llama-3.1 and gpt-4.1-mini use cl100k
(both tokenizers also chunk digits 1-3, like cl100k) [assumption].
Input: preload_episodes.json written by preload_stats.py.

Usage: python -I compute_estimate_preload.py <preload_episodes.json> <out_json>
"""
import json
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

USER_SYS = 700           # same as compute_estimate.py (upper bound for a single-task instruction)
SUMMARY_OUT = 512        # L3 cap (<=512 tokens); compute_estimate.py used 400
SUMM_PROMPT = 300
SAFETY = 1.5
COMPACT_TO = 0.7
PRICE = {"in": 0.40, "cached_in": 0.10, "out": 1.60}
API_CACHE_HIT = 0.6
PREFILL_TPS_8B, DECODE_TPS_8B = 8000, 1500
PREFILL_TPS_32B, DECODE_TPS_32B = 2500, 450
CACHE_HIT_FULL, CACHE_HIT_COMPACT = 0.85, 0.5
PREFIX = {"airline": {"cl": 1702 + 2978, "qw": 1715 + 3032}, "retail": {"cl": 1481 + 3186, "qw": 1487 + 3306}}
CTX = 32768
POLS = [("L1", False), ("L2", False), ("L3", True), ("L4", True)]
OLD_CORE = {"agent_gpu_h": [23.2, 46.4], "usersim_gpu_h": [6.1, 27.2], "total": [29.3, 73.6],
            "source": "out/compute_estimate_L3.json qwen3_8b_13cond_100s_2seeds (3-chain agent-shift)"}


def cost(preload, seq, prefix, col, p=None, B_abs=None, summary=False):
    ci = 1 if col == "cl" else 2
    pre = [r[ci] for r in preload]
    peak = sum(pre) + sum(m[ci] for m in seq)
    B = B_abs if B_abs is not None else (p * peak if p else None)
    vis = sum(pre)
    c = defaultdict(float)
    user_hist = 0
    n_comp = 0
    for m in seq:
        role, t = m[0], m[ci]
        if role == "a":
            if B is not None and vis > B:
                if summary:
                    c["summ_in"] += vis + SUMM_PROMPT
                    c["summ_out"] += SUMMARY_OUT
                vis = COMPACT_TO * B
                n_comp += 1
            c["agent_in"] += prefix + vis
            c["agent_out"] += t
            c["agent_calls"] += 1
            user_hist += t
        elif role == "u":
            c["user_in"] += USER_SYS + user_hist
            c["user_out"] += t
            user_hist += t
        vis += t
    c["peak"] = peak
    c["n_compactions"] = n_comp
    return c


def conds13():
    out = [("L0", None, False)]
    for pol, s in POLS:
        for p in (0.3, 0.5, 0.7):
            out.append((f"{pol}@{p}", p, s))
    return out


def episode_mean(ep, dom, col, variant, p, summary, B_abs_from=None):
    """Mean over the task's reference trials, x SAFETY."""
    acc = defaultdict(float)
    trials = ep["trials"]
    for tr in trials:
        if B_abs_from is not None:  # no-preload control: no preload, absolute budget from preload L0 peak
            ci = 1 if col == "cl" else 2
            B = 0.5 * (sum(r[ci] for r in ep["preload"]) + sum(m[ci] for m in tr[B_abs_from]))
            c = cost([], tr["upper"], PREFIX[dom][col], col, B_abs=(B if p else None), summary=summary)
        else:
            c = cost(ep["preload"], tr[variant], PREFIX[dom][col], col, p=p, summary=summary)
        for k, v in c.items():
            acc[k] += v / len(trials)
    return {k: (v * SAFETY if k not in ("n_compactions",) else v) for k, v in acc.items()}


def grid(eps, tasks_by_dom, conds, seeds, col, variant, control=False):
    tot = defaultdict(float)
    per_cond = {}
    for name, p, summ in conds:
        pc = defaultdict(float)
        n = 0
        for dom, tids in tasks_by_dom.items():
            for tid in tids:
                c = episode_mean(eps[dom][tid], dom, col, variant, p, summ,
                                 B_abs_from=(variant if control else None))
                for k, v in c.items():
                    pc[k] += v
                n += 1
        per_cond[name] = {k: round(v / n) for k, v in pc.items()}
        for k, v in pc.items():
            if k not in ("peak", "n_compactions"):
                tot[k] += v * seeds
        tot["n_episodes"] += n * seeds
    return dict(tot), per_cond


def gpu_hours(tok, compact_share):
    hit = CACHE_HIT_FULL * (1 - compact_share) + CACHE_HIT_COMPACT * compact_share
    pre = (tok["agent_in"] + tok["summ_in"]) / PREFILL_TPS_8B / 3600
    dec = (tok["agent_out"] + tok["summ_out"]) / DECODE_TPS_8B / 3600
    upre = tok["user_in"] / PREFILL_TPS_32B / 3600
    udec = tok["user_out"] / DECODE_TPS_32B / 3600
    return {"agent_cache": round(pre * (1 - hit) + dec, 1), "agent_nocache": round(pre + dec, 1),
            "usersim_cache": round(upre * (1 - CACHE_HIT_FULL) + udec, 1), "usersim_nocache": round(upre + udec, 1)}


def main(epp, outp):
    E = json.loads(Path(epp).read_text())
    eps, samples = E["episodes"], E["samples"]
    core = {"airline": samples["airline"]["all26"], "retail": samples["retail"]["stratified74"]}
    ctrl = {"retail": samples["retail"]["control30"]}
    C13 = conds13()
    C5 = [("L0", None, False)] + [(f"{pol}@0.5", 0.5, s) for pol, s in POLS]
    CTRL = [("L0", None, False)] + [(f"{pol}@Babs", 0.5, s) for pol, s in POLS]
    API = [("L0", None, False), ("L1@0.5", 0.5, False), ("L3@0.5", 0.5, True)]
    res = {"assumptions": {k: v for k, v in globals().items() if k.isupper() and k != "OLD_CORE"},
           "old_agent_shift_core": OLD_CORE, "plans": {}, "per_episode": {}}
    plans = {
        "a_core_qwen3_13cond_100ep_2seeds": (core, C13, 2, "qw", False),
        "b_third_seed_qwen3": (core, C13, 1, "qw", False),
        "c_nopreload_control_30retail_5cond_1seed": (ctrl, CTRL, 1, "qw", True),
        "d_llama31_8b_5cond_p0.5_100ep_1seed": (core, C5, 1, "cl", False),
    }
    for pname, (tb, cn, seeds, col, is_ctrl) in plans.items():
        res["plans"][pname] = {}
        for variant in ("upper", "lower"):
            tok, pc = grid(eps, tb, cn, seeds, col, variant, control=is_ctrl)
            gh = gpu_hours(tok, (len(cn) - 1) / len(cn))
            res["plans"][pname][variant] = {**{k: round(v) for k, v in tok.items()}, "gpu_h": gh,
                                            "total_gpu_h": round(gh["agent_cache"] + gh["usersim_cache"], 1),
                                            "total_gpu_h_nocache": round(gh["agent_nocache"] + gh["usersim_nocache"], 1)}
            if pname.startswith("a_") or is_ctrl:
                res["per_episode"][f"{pname}|{variant}"] = pc
        lo, hi = res["plans"][pname]["lower"]["total_gpu_h"], res["plans"][pname]["upper"]["total_gpu_h_nocache"]
        res["plans"][pname]["range_total_gpu_h"] = [lo, hi]
        print(f"{pname}: episodes {res['plans'][pname]['upper']['n_episodes']}  A100-h {lo}-{hi}  "
              f"(upper agent_in {res['plans'][pname]['upper']['agent_in']/1e6:.0f}M, "
              f"lower {res['plans'][pname]['lower']['agent_in']/1e6:.0f}M)")
    # e) gpt-4.1-mini: 50 episodes, domain mix as the core sample (13 airline / 37 retail), cl100k proxy
    api = {}
    for variant in ("upper", "lower"):
        tok_d = {}
        for dom, tids in core.items():
            t, _ = grid(eps, {dom: tids}, API, 1, "cl", variant)
            tok_d[dom] = {k: v / len(tids) / len(API) for k, v in t.items() if k != "n_episodes"}
        n = {"airline": 13, "retail": 37}
        tok = {k: sum(tok_d[d][k] * n[d] * len(API) for d in n) for k in tok_d["airline"]}
        ain, aout = tok["agent_in"] + tok["summ_in"], tok["agent_out"] + tok["summ_out"]
        api[variant] = {"agent_in_M": round(ain / 1e6, 1), "agent_out_M": round(aout / 1e6, 2),
                        "usd_no_cache": round(ain / 1e6 * PRICE["in"] + aout / 1e6 * PRICE["out"], 2),
                        "usd_60pct_cache": round(ain / 1e6 * (PRICE["in"] * (1 - API_CACHE_HIT) + PRICE["cached_in"] * API_CACHE_HIT)
                                                 + aout / 1e6 * PRICE["out"], 2),
                        "usd_user_sim_also_api": round(tok["user_in"] / 1e6 * PRICE["in"] + tok["user_out"] / 1e6 * PRICE["out"], 2)}
    res["plans"]["e_gpt41mini_50ep_L0_L1_L3_p0.5"] = api
    print("gpt-4.1-mini:", api)
    # context-window check per trial (L0 = full history), Qwen3 digit-adjusted estimate
    cc = {}
    for dom, tids in core.items():
        vals, vals15 = [], []
        for tid in tids:
            ep = eps[dom][tid]
            P = sum(r[2] for r in ep["preload"])
            for tr in ep["trials"]:
                R = sum(m[2] for m in tr["upper"])
                vals.append(P + R + PREFIX[dom]["qw"])
                vals15.append(P + SAFETY * R + PREFIX[dom]["qw"])
        cc[dom] = {"n_trials": len(vals), "max_trial_qw": max(vals), "n_trials_gt_28k": sum(v > 28000 for v in vals),
                   "n_trials_gt_32k": sum(v > CTX for v in vals),
                   "max_with_1.5x_ref_part": round(max(vals15)), "n_gt_32k_with_1.5x_ref_part": sum(v > CTX for v in vals15),
                   "n_tasks_gt_32k_with_1.5x_ref_part": len({tid for tid in tids for tr in eps[dom][tid]["trials"]
                                                             if sum(r[2] for r in eps[dom][tid]["preload"]) + SAFETY * sum(m[2] for m in tr["upper"]) + PREFIX[dom]["qw"] > CTX})}
    res["context_check_qw_est"] = cc
    print("context:", cc)
    Path(outp).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:3])
