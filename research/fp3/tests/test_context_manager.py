from harness.context_manager import make_manager

HIST = [
    {"role": "user", "content": "I want to return order W1"},
    {"role": "assistant", "content": None, "tool_calls": [
        {"id": "c1", "type": "function",
         "function": {"name": "get_order_details", "arguments": '{"order_id":"W1"}'}}]},
    {"role": "tool", "tool_call_id": "c1", "name": "get_order_details",
     "content": "x" * 400},
]

def test_l0_is_identity():
    mgr = make_manager("L0", trigger_budget_B=10, r=0.5)
    out, event = mgr.compact(HIST)
    assert out == HIST
    assert event is None

from harness.tokens import count_tokens

def _big_history(n_pairs=6):
    msgs = [{"role": "user", "content": "start"}]
    for i in range(n_pairs):
        msgs.append({"role": "assistant", "content": None, "tool_calls": [
            {"id": f"c{i}", "type": "function",
             "function": {"name": "get_order_details",
                          "arguments": f'{{"order_id":"W{i}"}}'}}]})
        msgs.append({"role": "tool", "tool_call_id": f"c{i}",
                     "name": "get_order_details", "content": "y" * 300})
    return msgs

def test_l1_no_fire_under_budget():
    mgr = make_manager("L1", trigger_budget_B=10_000, r=0.5)
    hist = _big_history()
    out, event = mgr.compact(hist)
    assert out == hist and event is None

def test_l1_truncates_to_target_and_keeps_newest():
    hist = _big_history()
    B = count_tokens(hist) - 50          # force a fire
    mgr = make_manager("L1", trigger_budget_B=B, r=0.5)
    out, event = mgr.compact(hist)
    assert event is not None and event["policy"] == "L1"
    assert count_tokens(out) <= mgr.target or event.get("overshoot")
    assert out[-1] == hist[-1] and out[-2] == hist[-2]   # newest pair kept

def test_l2_masks_old_tool_results_keeps_args():
    hist = _big_history()
    B = count_tokens(hist) - 50
    mgr = make_manager("L2", trigger_budget_B=B, r=0.5)
    out, event = mgr.compact(hist)
    assert event is not None and event["policy"] == "L2"
    masked = [m for m in out if m["role"] == "tool"
              and isinstance(m["content"], str) and m["content"].startswith("[output hidden:")]
    assert masked
    assert "get_order_details" in masked[0]["content"]
    assert out[-1]["content"] == hist[-1]["content"]   # newest tool result verbatim
