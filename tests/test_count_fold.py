"""analysis/checks/count_fold.py: L4 fold counts (D20 correction) on a synthetic episode."""
from analysis.checks import count_fold as cf


def call(cid, text=None):
    return {"role": "assistant", "content": text,
            "tool_calls": [{"id": cid, "type": "function",
                            "function": {"name": "get_order_details", "arguments": "{}"}}]}


def result(cid):
    return {"role": "tool", "tool_call_id": cid, "content": "{}"}


HISTORY = [
    call("pre_0"), result("pre_0"),                          # 0-1 preload: never counted
    {"role": "assistant", "content": "Hello"},               # 2
    {"role": "user", "content": "refund please"},            # 3
    call("c1", "Refund is $53 + $106 = $159."), result("c1"),  # 4-5 text, folded
    call("c2", "   "), result("c2"),                         # 6-7 blank text: no text
    call("c3", "Let me check."), result("c3"),               # 8-9 text, dropped
    call("c4", "Checking the return flight."), result("c4"),   # 10-11 text, still visible
]


def compaction(summarized, dropped=()):
    return {"kind": "compaction",
            "event": {"summarized": list(summarized), "dropped": list(dropped),
                      "compacted": True}}


def test_scan_episode_counts():
    records = [{"kind": "meta"}, compaction([0, 1, 4, 5, 6, 7]), compaction([], [8, 9]),
               {"kind": "end"}]
    s = cf.scan_episode(HISTORY, records, count=lambda t: len(t.split()), eid="e")
    out = cf.summarize(s)
    assert {k: out[k] for k in cf.COUNTS} == {
        "episodes": 1, "calls": 4, "text": 3, "folded": 1, "dropped_text": 1, "fired": 2,
        "compacted": 2, "rounds_fold_text": 1, "folded_digit": 1}
    assert out["tok_median"] == out["tok_max"] == 7
    assert s["examples"] == [["e", 4, 7, "Refund is $53 + $106 = $159."]]


def test_pool_adds_runs():
    records = [compaction([4, 5])]
    a = cf.scan_episode(HISTORY, records, count=len)
    b = cf.scan_episode(HISTORY, records, count=len)
    p = cf.summarize(cf.pool([a, b]))
    assert (p["episodes"], p["calls"], p["text"], p["folded"]) == (2, 8, 6, 2)
