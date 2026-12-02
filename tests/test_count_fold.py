"""analysis/checks/count_fold.py: L4 fold counts (D20 correction) on a synthetic episode."""

import pytest

from analysis.checks import count_fold as cf


def call(cid, text=None):
    return {
        "role": "assistant",
        "content": text,
        "tool_calls": [
            {
                "id": cid,
                "type": "function",
                "function": {"name": "get_order_details", "arguments": "{}"},
            }
        ],
    }


def result(cid):
    return {"role": "tool", "tool_call_id": cid, "content": "{}"}


HISTORY = [
    call("pre_0"),
    result("pre_0"),  # 0-1 preload: never counted
    {"role": "assistant", "content": "Hello"},  # 2
    {"role": "user", "content": "refund please"},  # 3
    call("c1", "Refund is $53 + $106 = $159."),
    result("c1"),  # 4-5 text, folded
    call("c2", "   "),
    result("c2"),  # 6-7 blank text: no text
    call("c3", "Let me check."),
    result("c3"),  # 8-9 text, dropped
    call("c4", "Checking the return flight."),
    result("c4"),  # 10-11 text, still visible
]


def compaction(summarized, dropped=()):
    return {
        "kind": "compaction",
        "event": {"summarized": list(summarized), "dropped": list(dropped), "compacted": True},
    }


def test_scan_episode_counts():
    records = [
        {"kind": "meta"},
        compaction([0, 1, 4, 5, 6, 7]),
        compaction([], [8, 9]),
        {"kind": "end"},
    ]
    s = cf.scan_episode(HISTORY, records, count=lambda t: len(t.split()), eid="e")
    out = cf.summarize(s)
    assert {k: out[k] for k in cf.COUNTS} == {
        "episodes": 1,
        "calls": 4,
        "text": 3,
        "folded": 1,
        "dropped_text": 1,
        "fired": 2,
        "compacted": 2,
        "rounds_fold_text": 1,
        "folded_digit": 1,
    }
    assert out["tok_median"] == out["tok_max"] == 7
    assert s["examples"] == [["e", 4, 7, "Refund is $53 + $106 = $159."]]


def test_pool_adds_runs():
    records = [compaction([4, 5])]
    a = cf.scan_episode(HISTORY, records, count=len)
    b = cf.scan_episode(HISTORY, records, count=len)
    p = cf.summarize(cf.pool([a, b]))
    assert (p["episodes"], p["calls"], p["text"], p["folded"]) == (2, 8, 6, 2)


def test_scan_run_uses_trace_tokenizer(tmp_path, monkeypatch):
    from harness import tau2_adapter, tokens, trace
    from harness.evaluation import measures

    (tmp_path / "episodes").mkdir()
    (tmp_path / "episodes" / "airline_1_L4_r0.5_s1.trace.jsonl.gz").touch()
    meta = {"kind": "meta", "tokenizer": "fake:tok", "tokenizer_sha256": "abc"}
    used = []
    monkeypatch.setattr(tokens, "configure", lambda spec, family=None: used.append(spec))
    monkeypatch.setattr(tokens, "tokenizer_sha256", lambda: "abc")
    monkeypatch.setattr(tokens, "count_text", lambda t: 1000 if used == ["fake:tok"] else -1)
    monkeypatch.setattr(trace, "read_trace", lambda p: [meta, compaction([4, 5])])
    monkeypatch.setattr(tau2_adapter, "load_simulation", lambda p: None)
    monkeypatch.setattr(measures, "history_dicts", lambda sim: HISTORY)
    out = cf.summarize(cf.scan_run(str(tmp_path)))
    assert used == ["fake:tok"] and out["tok_max"] == 1000
    del meta["tokenizer"]
    with pytest.raises(ValueError, match="no tokenizer"):
        cf.scan_run(str(tmp_path))
