"""harness/viewer.py on hand-built trace records (no τ², no LLM): page sections, the
sawtooth sparkline, per-round stats, escaping, determinism, and the FP3 CLI behaviour."""
import re

from harness.viewer import render_html

META = {"kind": "meta", "schema": 1, "episode_id": "retail_64_L2_r0.5_s3",
        "config": {"domain": "retail", "task_id": "64", "policy": "L2", "r": 0.5, "seed": 3,
                   "model": "hosted_vllm/qwen", "user_model": "hosted_vllm/user"},
        "B": 1000, "target": 500, "max_steps": 200, "seed": 3,
        "models": {"agent": "hosted_vllm/qwen", "user": "hosted_vllm/user"},
        "tokenizer": "cl100k"}


def _call(k, hl, vt, st=0, **kw):
    return {"kind": "model_call", "call": k, "history_len": hl, "view_len": hl,
            "view_tokens": vt, "summary_tokens": st, "prompt_tokens": vt + 900,
            "completion_tokens": 20, "latency_s": 0.1, "retries": 0,
            "finish_reason": "stop", "view_sha256": "0" * 64, "stub": False, "error": None,
            **kw}


def _round(call, n, before, after, hl, view_idx, masked=None, dropped=(), summary=None,
           stub=False, policy="L2", rule="mask"):
    masked = masked or {}
    return {"kind": "compaction", "call": call,
            "event": {"round": n, "policy": policy, "rule": rule, "B": 1000, "target": 500,
                      "tokens_before": before, "tokens_after": after,
                      "overshoot": after > 500, "dropped": list(dropped),
                      "masked": sorted(int(k) for k in masked), "summarized": [],
                      "stub": stub, "history_len": hl},
            "snapshot": {"history_len": hl, "view_idx": view_idx,
                         "masked": masked, "summary": summary}}


def l2_records():
    return [META, _call(1, 1, 300), _call(2, 3, 800),
            _round(3, 1, 1100, 450, 5, [0, 1, 2, 3, 4], {"2": "[output hidden: x]"}),
            _call(3, 5, 450),
            _round(4, 2, 1050, 520, 7, [3, 4, 5, 6], dropped=[0, 1, 2], stub=False),
            _call(4, 7, 520),
            {"kind": "end", "model_calls": 4, "reward": 1.0, "termination": "user_stop",
             "retryable": False, "rounds": 2, "stub_inserts": 0, "sim_messages": 9}]


def test_header_names_the_episode():
    page = render_html(l2_records())
    header = page.split('id="episode"')[1].split("</section>")[0]
    for text in ("retail_64_L2_r0.5_s3", "retail", "64", "L2", "0.5", "user_stop", "1.0",
                 "1000", "500"):
        assert text in header, text


def test_timeline_has_one_row_per_model_call_and_links_rounds():
    page = render_html(l2_records())
    timeline = page.split('id="timeline"')[1].split("</section>")[0]
    assert timeline.count('<tr class="call') == 4
    assert 'href="#round-1"' in timeline and 'href="#round-2"' in timeline


def test_sparkline_drops_at_each_round_and_draws_B_and_target():
    page = render_html(l2_records())
    svg = page.split('id="sparkline"')[1].split("</svg>")[0]
    pts = re.search(r'<polyline class="tokens" points="([^"]+)"', svg).group(1).split()
    # 4 calls + one extra "before" point per round: the sawtooth
    assert len(pts) == 6
    xs = [p.split(",")[0] for p in pts]
    assert xs[2] == xs[3] and xs[4] == xs[5]        # vertical drops at calls 3 and 4
    assert 'class="budget"' in svg and 'class="target"' in svg


def test_each_round_lists_its_stats():
    page = render_html(l2_records())
    r2 = page.split('id="round-2"')[1].split("</article>")[0]
    for text in ("1050", "520", "mask", "dropped", "3"):
        assert text in r2, text
    assert "overshoot" in r2.lower()
    assert page.count('class="round"') == 2


def test_l0_shows_no_compaction():
    recs = [{**META, "config": {**META["config"], "policy": "L0"}}, _call(1, 1, 300),
            _call(2, 3, 900), {"kind": "end", "model_calls": 2, "reward": 0.0,
                               "termination": "user_stop", "rounds": 0, "stub_inserts": 0}]
    page = render_html(recs)
    comps = page.split('id="compactions"')[1].split("</section>")[0]
    assert "No compaction" in comps and 'class="round"' not in page
    assert "#round-" not in page


def test_all_trace_text_is_escaped():
    evil = '<script>alert(1)</script></pre>"x'
    recs = l2_records()
    recs[0] = {**META, "episode_id": evil}
    recs[3] = _round(3, 1, 1100, 450, 5, [0, 1], summary=evil, rule=evil)
    recs[-1] = {**recs[-1], "termination": evil}
    page = render_html(recs)
    assert "<script" not in page and "alert(1)</script>" not in page
    assert "&lt;script&gt;alert(1)&lt;/script&gt;&lt;/pre&gt;&quot;x" in page


def test_output_is_deterministic_and_self_contained():
    a, b = render_html(l2_records()), render_html(l2_records())
    assert a == b
    assert "http://" not in a.replace("http://www.w3.org/2000/svg", "")
    assert "https://" not in a and "<link" not in a and "<script" not in a
    assert "prefers-color-scheme: dark" in a


def test_main_renders_a_gzipped_trace_next_to_it(tmp_path):
    from harness import viewer
    from harness.trace import TraceWriter

    path = tmp_path / "retail_0_L2_r0.5_s1.trace.jsonl.gz"
    w = TraceWriter(str(path))
    w.meta({"episode_id": "retail_0_L2_r0.5_s1"})
    w.compaction({"round": 1, "rule": "mask", "tokens_before": 6000, "tokens_after": 2400},
                 {"history_len": 9, "view_idx": [0, 5, 8], "masked": {}, "summary": None})
    w.end(reward=1.0)
    w.close()
    out = viewer.main([str(path)])
    assert out == str(tmp_path / "retail_0_L2_r0.5_s1.trace.html")
    page = open(out).read()
    assert "retail_0_L2_r0.5_s1" in page and "6000" in page and "view_idx" in page


def test_main_writes_to_the_output_flag(tmp_path):
    from harness import viewer
    from harness.trace import TraceWriter

    path = tmp_path / "x.trace.jsonl.gz"
    w = TraceWriter(str(path))
    w.meta({"episode_id": "x"})
    w.end(reward=None)
    w.close()
    out = viewer.main([str(path), "-o", str(tmp_path / "page.html")])
    assert out == str(tmp_path / "page.html") and "No compaction" in open(out).read()
