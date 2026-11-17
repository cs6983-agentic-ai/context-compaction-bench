from harness.trace import TraceLogger, read_trace

def test_roundtrip(tmp_path):
    path = tmp_path / "ep.jsonl"
    log = TraceLogger(str(path), meta={"task_id": "37", "policy": "L1"})
    log.step(kind="model_call", tokens_before=100, tokens_after=60,
             compaction={"policy": "L1", "rule": "truncate"})
    log.step(kind="tool_result", name="get_order_details")
    log.close(reward=1.0)
    records = read_trace(str(path))
    assert records[0]["kind"] == "meta"
    assert records[0]["task_id"] == "37"
    assert records[1]["tokens_after"] == 60
    assert records[-1]["kind"] == "end" and records[-1]["reward"] == 1.0
