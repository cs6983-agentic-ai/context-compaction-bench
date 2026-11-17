"""Tool-call/tool-result pairing integrity after compaction.

An OpenAI-compatible chat endpoint (Ollama now, vLLM later) rejects a message
list in which a `tool` message has no preceding assistant `tool_calls` with a
matching id. Truncation must never leave such an orphan.
"""
from harness.context_manager import make_manager
from harness.tokens import count_tokens


def _big_history(n_pairs=8):
    msgs = [{"role": "user", "content": "start"}]
    for i in range(n_pairs):
        msgs.append({"role": "assistant", "content": None, "tool_calls": [
            {"id": f"c{i}", "type": "function",
             "function": {"name": "get_order_details",
                          "arguments": f'{{"order_id":"W{i}"}}'}}]})
        msgs.append({"role": "tool", "tool_call_id": f"c{i}",
                     "name": "get_order_details", "content": "y" * 300})
    return msgs


def _has_orphan_tool(msgs):
    seen_ids = set()
    for m in msgs:
        for tc in m.get("tool_calls") or []:
            seen_ids.add(tc["id"])
        if m.get("role") == "tool" and m.get("tool_call_id") not in seen_ids:
            return True
    return False


def test_l1_truncation_leaves_no_orphan_tool_results():
    hist = _big_history()
    B = max(1, count_tokens(hist) // 3)   # force aggressive truncation
    out, _ = make_manager("L1", trigger_budget_B=B, r=0.5).compact(hist)
    assert not _has_orphan_tool(out)


def test_l2_fallback_leaves_no_orphan_tool_results():
    hist = _big_history()
    B = max(1, count_tokens(hist) // 3)
    out, _ = make_manager("L2", trigger_budget_B=B, r=0.5).compact(hist)
    assert not _has_orphan_tool(out)
