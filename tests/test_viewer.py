"""harness/viewer.py on hand-built trace records (no τ², no LLM): page sections, the
sawtooth sparkline, per-round stats, escaping, determinism, and the FP3 CLI behaviour."""
import json
import re

import pytest

from harness import tokens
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


# --------------------------------------------------------------------------- #
# Before / after views (T2): a bridge-dict history behind l2_records()
# --------------------------------------------------------------------------- #
@pytest.fixture(autouse=True)
def _cl100k():
    tokens.reset()
    yield
    tokens.reset()


def _tc(name, args, cid):
    return [{"id": cid, "type": "function",
             "function": {"name": name, "arguments": json.dumps(args)}}]


HISTORY = [
    {"role": "user", "content": "Hi, I need help with order #W1.", "_idx": 0},
    {"role": "assistant", "content": None, "_idx": 1,
     "tool_calls": _tc("get_order_details", {"order_id": "#W1"}, "c1")},
    {"role": "tool", "tool_call_id": "c1", "name": "get_order_details", "_idx": 2,
     "content": '{"order_id": "#W1", "items": ["lamp", "kettle"], "note": "' + "x" * 400 + '"}'},
    {"role": "assistant", "content": "Your order has 2 items.", "_idx": 3},
    {"role": "user", "content": "Please cancel it <script>alert(2)</script>", "_idx": 4},
    {"role": "assistant", "content": None, "_idx": 5,
     "tool_calls": _tc("cancel_pending_order", {"order_id": "#W1", "reason": "no longer needed"}, "c2")},
    {"role": "tool", "tool_call_id": "c2", "name": "cancel_pending_order", "_idx": 6,
     "content": '{"status": "cancelled"}'},
    {"role": "assistant", "content": "Done.", "_idx": 7},
]


def _article(page, n):
    return page.split(f'id="round-{n}"')[1].split("</article>")[0]


def _view(article, side):
    return article.split(f'class="view {side}"')[1].split("</table>")[0]


def test_round_shows_context_before_and_after_side_by_side():
    page = render_html(l2_records(), HISTORY)
    r2 = _article(page, 2)
    before, after = _view(r2, "before"), _view(r2, "after")
    assert before.count('<tr class="msg') == 7 and after.count('<tr class="msg') == 4
    assert before.count('class="msg dropped"') == 3
    assert "[output hidden: x]" in before      # masked in round 1, dropped in round 2
    assert "dropped" not in after
    expected = tokens.count_tokens(HISTORY[3:7])
    assert f'<td class="total">{expected}</td>' in after


def test_masked_message_and_its_placeholder():
    page = render_html(l2_records(), HISTORY)
    r1 = _article(page, 1)
    before, after = _view(r1, "before"), _view(r1, "after")
    assert before.count('class="msg masked"') == 1 and "lamp" in before
    assert after.count('class="msg masked"') == 1 and "[output hidden: x]" in after
    assert "get_order_details" in before                         # tool name / tool call


def test_stub_and_summary_rows():
    recs = l2_records()
    recs[5] = _round(4, 2, 1050, 300, 7, [5, 6], dropped=[], stub=True, policy="L3",
                     rule="summarize", summary="SUMMARY: customer wants <b>cancel</b>")
    recs[5]["event"]["summarized"] = [0, 1, 2, 3, 4]
    page = render_html(recs, HISTORY)
    r2 = _article(page, 2)
    before, after = _view(r2, "before"), _view(r2, "after")
    assert before.count('class="msg summarized"') == 5
    assert after.count('class="msg summary"') == 1 and after.count('class="msg stub"') == 1
    assert "SUMMARY: customer wants &lt;b&gt;cancel&lt;/b&gt;" in r2


def test_message_text_is_escaped():
    page = render_html(l2_records(), HISTORY)
    assert "<script" not in page
    assert "&lt;script&gt;alert(2)&lt;/script&gt;" in page


def test_long_messages_are_folded():
    page = render_html(l2_records(), HISTORY)
    before = _view(_article(page, 1), "before")
    assert "<details>" in before and "x" * 400 in before


def test_a_placeholder_from_an_earlier_round_is_marked_as_such():
    recs = l2_records()
    recs[5] = _round(4, 2, 1050, 900, 7, [0, 1, 2, 3, 4, 5, 6], {"2": "[output hidden: x]"})
    recs[5]["event"]["masked"] = []
    after = _view(_article(render_html(recs, HISTORY), 2), "after")
    assert after.count('class="msg was-masked"') == 1 and 'class="msg masked"' not in after


# --------------------------------------------------------------------------- #
# Gold writes (T3): matching.episode_rows-shaped input
# --------------------------------------------------------------------------- #
def _gold(i, tool, label, call_index, cost):
    return {"episode_id": "e", "gold_index": i, "tool": tool, "primary_key": "order_id",
            "primary_value": f"#W{i}", "label": label, "agent_call_index": call_index,
            "cost": cost, "n_leaves": 3, "n_wrong_leaves": cost or 0, "n_extra_leaves": 0}


def _agent(j, tool, mi, label, gold_index):
    return {"episode_id": "e", "call_index": j, "message_index": mi, "tool_call_id": f"c{j}",
            "tool": tool, "primary_key": "order_id", "primary_value": "#W1",
            "arguments": "{}", "canonical_arguments": "{}", "created_id": None,
            "error": label == "error", "label": label, "gold_index": gold_index}


WRITES = {
    "gold_writes": [_gold(0, "cancel_pending_order", "correct", 0, 0),
                    _gold(1, "modify_user_address", "missing", None, None),
                    _gold(2, "exchange_delivered_order_items", "wrong-argument", 1, 2)],
    "agent_writes": [_agent(0, "cancel_pending_order", 5, "matched", 0),
                     _agent(1, "exchange_delivered_order_items", 7, "matched", 2),
                     _agent(2, "<img src=x onerror=alert(3)>", 7, "extra", None)],
}


def test_gold_writes_with_labels_and_the_call_that_made_them():
    page = render_html(l2_records(), HISTORY, WRITES)
    sec = page.split('id="writes"')[1].split("</section>")[0]
    for label in ("correct", "wrong-argument", "missing", "extra"):
        assert f'class="badge {label}"' in sec, label
    rows = sec.split("<tr")[1:]
    gold0 = next(r for r in rows if "cancel_pending_order" in r)
    assert 'href="#call-3"' in gold0                      # message 5 came from call 3
    gold2 = next(r for r in rows if "exchange_delivered_order_items" in r)
    assert 'href="#call-4"' in gold2
    assert "1 correct, 1 wrong-argument, 1 missing, 1 extra" in sec
    assert "<img" not in page and "&lt;img src=x onerror=alert(3)&gt;" in sec


def test_timeline_lists_the_writes_of_each_call():
    page = render_html(l2_records(), HISTORY, WRITES)
    timeline = page.split('id="timeline"')[1].split("</section>")[0]
    call3 = timeline.split('id="call-3"')[1].split("</tr>")[0]
    call4 = timeline.split('id="call-4"')[1].split("</tr>")[0]
    assert "cancel_pending_order" in call3 and 'class="badge correct"' in call3
    assert 'class="badge wrong-argument"' in call4 and 'class="badge extra"' in call4


def test_without_writes_the_section_says_so():
    page = render_html(l2_records())
    assert "No gold-write labels" in page.split('id="writes"')[1].split("</section>")[0]
