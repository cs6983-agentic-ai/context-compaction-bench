from harness.viewer import render_html

def test_render_contains_compaction_and_reward():
    records = [
        {"kind": "meta", "task_id": "37", "policy": "L2", "B": 5000},
        {"kind": "compaction", "policy": "L2", "rule": "mask",
         "tokens_before": 6000, "tokens_after": 2400},
        {"kind": "end", "reward": 1.0},
    ]
    html = render_html(records)
    assert "<html" in html.lower()
    assert "task_id" in html and "37" in html
    assert "6000" in html and "2400" in html
    assert "1.0" in html
