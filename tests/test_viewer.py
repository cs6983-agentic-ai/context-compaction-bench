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
