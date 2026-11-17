from harness.tokens import count_tokens

def test_empty_history_is_zero():
    assert count_tokens([]) == 0

def test_counts_grow_with_content():
    short = [{"role": "user", "content": "hi"}]
    long = [{"role": "user", "content": "hello " * 100}]
    assert count_tokens(long) > count_tokens(short) > 0

def test_counts_tool_calls_and_results():
    msgs = [
        {"role": "assistant", "content": None,
         "tool_calls": [{"id": "c1", "type": "function",
             "function": {"name": "get_order_details",
                          "arguments": '{"order_id": "#W1"}'}}]},
        {"role": "tool", "tool_call_id": "c1", "name": "get_order_details",
         "content": '{"status": "delivered"}'},
    ]
    assert count_tokens(msgs) > 0
