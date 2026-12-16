"""Cache-aware cost sensitivity (fp4-35k.34): prefix-cache hits from the traces, T22."""

from __future__ import annotations

import glob
import json
import os

import numpy as np
import pandas as pd
import pytest

from analysis.study import cache_cost as cc
from analysis.study import numbers as nb
from analysis.study import stats

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# A tiny chat template in the Qwen shape: specials split the text into chunks.
TEMPLATE = (
    "{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content or '' }}"
    "{% for tc in m.tool_calls or [] %}<call {{ tc.function.name }}>{% endfor %}"
    "<|im_end|>\n{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant\n"
    "{% endif %}"
)


def char_encode(text: str) -> list[int]:
    return [ord(c) for c in text]


@pytest.fixture
def renderer():
    return cc.ChatRenderer(TEMPLATE, char_encode)


# --- prefix overlap ------------------------------------------------------------------------------


def test_common_prefix():
    assert cc.common_prefix([1, 2, 3], [1, 2, 4, 5]) == 2
    assert cc.common_prefix([], [1]) == 0
    assert cc.common_prefix([1, 2], [1, 2]) == 2
    assert cc.common_prefix([1, 2], [1, 2, 3]) == 2


def test_split_specials_keeps_the_specials_as_own_chunks():
    text = "<|im_start|>system\nhi<|im_end|>\n<|im_start|>user\nyo<|im_end|>\n"
    parts = cc.split_specials(text)
    assert "".join(parts) == text
    assert parts[:3] == ["<|im_start|>", "system\nhi", "<|im_end|>"]


def test_chunk_prefix_equals_the_flat_prefix():
    a = [(1, 2), (3,), (4, 5, 6)]
    b = [(1, 2), (3,), (4, 9)]
    assert cc.chunk_prefix(a, b) == cc.common_prefix([1, 2, 3, 4, 5, 6], [1, 2, 3, 4, 9]) == 4
    assert cc.chunk_prefix([], b) == 0
    assert cc.chunk_prefix(a, a) == 6
    # chunk borders need not line up
    assert cc.chunk_prefix([(1,), (2, 3)], [(1, 2), (3, 4)]) == 3


def test_renderer_chunks_concatenate_to_the_rendered_text(renderer):
    msgs = [{"role": "system", "content": "S"}, {"role": "user", "content": "q"}]
    chunks = renderer.chunks(msgs, None)
    flat = [t for c in chunks for t in c]
    assert flat == char_encode(renderer.render(msgs, None))
    assert renderer.render(msgs, None).endswith("<|im_start|>assistant\n")


# --- pricing one call ----------------------------------------------------------------------------


def test_price_call_first_attempt_against_previous_prompt_retries_fully_cached():
    assert cc.price_call(0, [100]) == (100, 0)  # first call: all new
    assert cc.price_call(80, [100]) == (20, 80)
    assert cc.price_call(80, [100, 100, 100]) == (20, 280)  # two empty-reply retries: same prompt
    assert cc.price_call(120, [100]) == (0, 100)  # never more cached than sent
    assert cc.price_call(5, []) == (0, 0)


# --- one episode from trace records ---------------------------------------------------------------


def _history():
    return [
        {"role": "user", "content": "hello", "_idx": 0},
        {
            "role": "assistant",
            "content": None,
            "_idx": 1,
            "tool_calls": [
                {
                    "id": "c1",
                    "type": "function",
                    "function": {"name": "get", "arguments": '{"id": 1}'},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "c1", "name": "get", "content": "RECORD", "_idx": 2},
        {"role": "user", "content": "more", "_idx": 3},
    ]


def _call(call, history_len, prompt, completion=10, retry=()):
    return {
        "kind": "model_call",
        "call": call,
        "history_len": history_len,
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "retry_usage": [{"prompt_tokens": p, "completion_tokens": c} for p, c in retry],
    }


def test_agent_calls_l0_grow_append_only(renderer):
    hist = _history()
    recs = [
        {"kind": "meta", "config": {"policy": "L0"}},
        _call(1, 1, 1),
        _call(2, 3, 1),
        _call(3, 4, 1),
    ]
    calls = cc.episode_calls(recs, hist, "SYS", [], lambda pol, lim: "SUM")
    assert [c.stream for c in calls] == ["agent"] * 3
    assert calls[0].messages[0] == {"role": "system", "content": "SYS"}
    assert [m["role"] for m in calls[2].messages] == ["system", "user", "assistant", "tool", "user"]
    # vLLM parses tool-call arguments before templating
    assert calls[1].messages[2]["tool_calls"][0]["function"]["arguments"] == {"id": 1}
    # each prompt extends the previous one
    for a, b in zip(calls, calls[1:]):
        ra, rb = renderer.render(a.messages, a.tools), renderer.render(b.messages, b.tools)
        assert rb.startswith(ra[: -len("<|im_start|>assistant\n")])


def test_summary_block_goes_into_the_system_message_and_summarizer_calls_are_priced(renderer):
    hist = _history()
    snap = {"history_len": 3, "view_idx": [2], "masked": {}, "summary": "[S1]"}
    recs = [
        {"kind": "meta", "config": {"policy": "L3"}},
        _call(1, 1, 1),
        {
            "kind": "summarizer_call",
            "call": 2,
            "input": "<EVENT>x</EVENT>",
            "limit": 50,
            "policy": "L3",
            "usage": {"prompt_tokens": 40, "completion_tokens": 7},
        },
        {"kind": "compaction", "call": 2, "event": {}, "snapshot": snap},
        _call(2, 3, 1),
        {
            "kind": "summarizer_call",
            "call": 3,
            "input": "bad",
            "limit": 50,
            "policy": "L3",
            "usage": None,
            "ok": False,
        },
    ]
    calls = cc.episode_calls(recs, hist, "SYS", [], lambda pol, lim: f"SUMMARIZE {pol} {lim}")
    assert [c.stream for c in calls] == ["agent", "summarizer", "agent"]
    s = calls[1]
    assert s.messages == [
        {"role": "system", "content": "SUMMARIZE L3 50"},
        {"role": "user", "content": "<EVENT>x</EVENT>"},
    ]
    assert s.attempts == [40] and s.completion == 7 and s.tools is None
    a2 = calls[2]
    assert a2.messages[0]["content"] == "SYS" + cc.SUMMARY_SEP + "[S1]"
    # the manager's user-query stub (render_view) leads a view that starts mid-dialogue
    assert [m["role"] for m in a2.messages] == ["system", "user", "tool"]


def test_price_episode_streams_and_totals(renderer):
    hist = _history()
    recs = [
        {"kind": "meta", "config": {"policy": "L0"}},
        _call(1, 1, 0),
        _call(2, 3, 0, retry=[(0, 0)]),
    ]
    calls = cc.episode_calls(recs, hist, "SYS", [], lambda pol, lim: "SUM")
    lens = [len(char_encode(renderer.render(c.messages, c.tools))) for c in calls]
    # pretend vLLM counted exactly what we render
    recs = [
        {"kind": "meta", "config": {"policy": "L0"}},
        _call(1, 1, lens[0], 5),
        _call(2, 3, lens[1], 6, retry=[(lens[1], 0)]),
    ]
    calls = cc.episode_calls(recs, hist, "SYS", [], lambda pol, lim: "SUM")
    row = cc.price_episode(calls, renderer)
    lcp = cc.common_prefix(
        char_encode(renderer.render(calls[0].messages, None)),
        char_encode(renderer.render(calls[1].messages, None)),
    )
    assert row["agent_prompt_tokens"] == lens[0] + 2 * lens[1]
    assert row["agent_prompt_cached"] == lcp + lens[1]
    assert row["agent_completion_tokens"] == 5 + 6
    assert row["summarizer_prompt_tokens"] == row["summarizer_prompt_cached"] == 0
    assert row["offset_min"] == row["offset_max"] == 0
    assert row["n_priced_calls"] == 2


def test_a_failed_call_without_usage_is_not_priced(renderer):
    hist = _history()
    recs = [{"kind": "meta", "config": {"policy": "L0"}}, _call(1, 1, None, 0)]
    calls = cc.episode_calls(recs, hist, "SYS", [], lambda pol, lim: "SUM")
    assert calls == []


# --- estimates and macros ------------------------------------------------------------------------

TASKS = {"airline": ["a1", "a2", "a3"], "retail": ["r1", "r2", "r3", "r4"]}


def _df():
    rng = np.random.default_rng(3)
    rows = []
    for dom, tasks in TASKS.items():
        for t in tasks:
            for seed in (1, 2):
                for pol, rs in [
                    ("L0", [np.nan]),
                    ("L1", [0.3, 0.5]),
                    ("L2", [0.3, 0.5]),
                    ("L3", [0.3, 0.5]),
                    ("L4", [0.3, 0.5]),
                ]:
                    for r in rs:
                        prompt = int(rng.integers(5_000, 50_000))
                        frac = 0.9 if pol == "L0" else 0.5
                        rows.append(
                            {
                                "episode_id": f"{dom}_{t}_{pol}_r{r}_s{seed}",
                                "domain": dom,
                                "task": t,
                                "seed": seed,
                                "policy": pol,
                                "r": r,
                                "success": int(rng.integers(0, 2)) if t != "a1" else 1,
                                "agent_prompt_tokens": prompt,
                                "agent_completion_tokens": 1000,
                                "summarizer_prompt_tokens": 0,
                                "summarizer_completion_tokens": 0,
                                "agent_tokens": prompt + 1000,
                                "cache_agent_prompt_tokens": prompt,
                                "cache_agent_prompt_cached": int(frac * prompt),
                                "cache_agent_completion_tokens": 1000,
                                "cache_summarizer_prompt_tokens": 0,
                                "cache_summarizer_prompt_cached": 0,
                                "cache_summarizer_completion_tokens": 0,
                            }
                        )
    return pd.DataFrame(rows)


@pytest.fixture(scope="module")
def W():
    return stats.weights(TASKS, n_boot=300, seed=5)


def test_add_costs_weight_one_is_the_prereg_metric():
    d = cc.add_costs(_df())
    for name, w in cc.WEIGHTS.items():
        col = cc.cost_column(name)
        cached = d["cache_agent_prompt_cached"] + d["cache_summarizer_prompt_cached"]
        assert np.allclose(d[col], d["agent_tokens"] - (1 - w) * cached)
    assert (d[cc.cost_column("Tenth")] < d[cc.cost_column("Half")]).all()


def test_estimates_match_stats_and_prereg_levels(W):
    d = cc.add_costs(_df())
    est = cc.estimates(d, W)
    rs = (0.3, 0.5)
    prereg = {
        r["policy"]: r for r in est["rows"] if r["scope"] == "all" and r["weighting"] == "prereg"
    }
    want = stats.boot_ratio(d, "agent_tokens", "success", stats.Cond("L0"), W).point
    assert prereg["L0"]["tps"] == pytest.approx(want)
    diff = stats.contrast(
        d, cc.cost_column("Tenth"), stats.Cond("L2", rs), stats.Cond("L0"), W, den="success"
    )
    tenth = {
        r["policy"]: r for r in est["rows"] if r["scope"] == "all" and r["weighting"] == "Tenth"
    }
    assert tenth["L2"]["diff"] == pytest.approx(diff.point)
    assert (tenth["L2"]["diff_lo"], tenth["L2"]["diff_hi"]) == pytest.approx(diff.ci())
    assert tenth["L0"]["diff"] is None
    assert tenth["L0"]["hit_share"] == pytest.approx(
        d.loc[d.policy == "L0", "cache_agent_prompt_cached"].sum()
        / d.loc[d.policy == "L0", "cache_agent_prompt_tokens"].sum()
    )
    scopes = {r["scope"] for r in est["rows"]}
    assert scopes == {"all", "airline", "retail"}
    assert len(est["rows"]) == 3 * 5 * (1 + len(cc.WEIGHTS))


def _doc(W):
    d = cc.add_costs(_df())
    return {
        "estimates": cc.estimates(d, W),
        "weights": dict(cc.WEIGHTS),
        "validation": {
            "n_calls": 10,
            "offset_min": -2,
            "offset_max": -2,
            "token_mismatch_episodes": 0,
        },
        "runtime_s": 1.0,
        "n_episodes": len(d),
        "bootstrap": {"n_boot": 300, "seed": 5},
    }


def test_macros_same_names_with_and_without_data(W):
    full, empty = cc.macros(_doc(W)), cc.macros(None)
    assert list(full) == list(empty)
    assert all(m.value == nb.NA for m in empty.values())
    for name in (
        "TPSLZero",
        "TPSLFour",
        "TPSLZeroAirline",
        "TPSLZeroRetail",
        "TPSDiffLOneCI",
        "TPSCacheTenthLZero",
        "TPSCacheHalfLTwo",
        "TPSCacheTenthDiffLThreeCI",
        "TPSCacheHalfDiffLFour",
        "CacheHitShareLZero",
        "CacheWeightTenth",
        "TPSCacheTenthLZeroRetail",
    ):
        assert name in full, name
    assert full["CacheWeightTenth"].value == "0.1"
    assert full["TPSLZero"].value.endswith("k")
    assert cc.macros(_doc(W), prefix="KeepAtwo").keys() == {"KeepAtwo" + k for k in full}


def test_write_table_and_json(W, tmp_path):
    doc = _doc(W)
    paths = cc.write(doc, tmp_path, tmp_path / "tables")
    names = {p.name for p in paths}
    assert {
        "cache_cost.json",
        "T22_cache_cost.csv",
        "T22_cache_cost.tex",
        "T22_cache_cost.md",
    } <= names
    back = json.loads((tmp_path / "cache_cost.json").read_text())
    assert back["weights"] == {"Half": 0.5, "Tenth": 0.1}
    t = pd.read_csv(tmp_path / "tables" / "T22_cache_cost.csv")
    assert set(t["weighting"]) == {"prereg", "Half", "Tenth"}
    assert cc.write(None, tmp_path / "x", tmp_path / "x") == []


# --- the real tokenizer on a committed trace (integration: needs the cached HF files) -----------

TRACE = os.path.join(
    ROOT,
    "results",
    "2026-11-25-core-qwen3.5-9b-seed1-dtai",
    "episodes",
    "airline_11_L0_r1.0_s1.trace.jsonl.gz",
)


@pytest.mark.integration
def test_rendered_prompts_match_vllm_prompt_tokens_exactly():
    ctx = cc.Context.load("hf:Qwen/Qwen3.5-9B@c202236235762e1c871ad0ccb60c8ee5ba337b9a")
    row = cc.episode_row(TRACE, ctx)
    assert row["offset_min"] == row["offset_max"] == 0  # exactly vLLM's prompt_tokens
    assert row["agent_prompt_tokens"] == 77435
    assert 0 < row["agent_prompt_cached"] < row["agent_prompt_tokens"]


@pytest.mark.integration
def test_chunked_encoding_equals_whole_text_encoding():
    ctx = cc.Context.load("hf:Qwen/Qwen3.5-9B@c202236235762e1c871ad0ccb60c8ee5ba337b9a")
    for path in sorted(glob.glob(TRACE.replace("airline_11_L0_r1.0", "airline_1*_L[24]_r0.5")))[:4]:
        from harness.trace import read_trace

        recs = read_trace(path)
        calls = ctx.calls(path, recs)
        for c in calls:
            text = ctx.renderer.render(c.messages, c.tools)
            flat = [t for ch in ctx.renderer.chunks(c.messages, c.tools) for t in ch]
            assert flat == ctx.renderer.encode(text)


def test_run_skips_traces_without_a_chat_template(tmp_path, W):
    """cl100k test runs have no model chat template: T22 is skipped (None), not an error."""
    import gzip

    ep = tmp_path / "run" / "episodes"
    ep.mkdir(parents=True)
    with gzip.open(ep / "airline_a1_L0_r1.0_s1.trace.jsonl.gz", "wt") as f:
        f.write(
            json.dumps(
                {"kind": "meta", "episode_id": "airline_a1_L0_r1.0_s1", "tokenizer": "cl100k"}
            )
            + "\n"
        )
    df = pd.DataFrame({"episode_id": ["airline_a1_L0_r1.0_s1"]})
    said = []
    assert cc.run(df, [tmp_path / "run"], W, None, workers=1, log=said.append) is None
    assert "skip T22" in said[-1]
