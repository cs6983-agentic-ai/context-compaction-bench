import json
import types

import pytest

pytest.importorskip("tau2")

from harness import smoke  # noqa: E402
from harness.config import RunConfig  # noqa: E402

METRICS = """# HELP vllm:prompt_tokens_total Number of prefill tokens processed.
# TYPE vllm:prompt_tokens_total counter
vllm:prompt_tokens_total{engine="0",model_name="qwen3-8b"} 1200.0
vllm:prompt_tokens_total{engine="1",model_name="qwen3-8b"} 300.0
vllm:generation_tokens_total{model_name="qwen3-8b"} 50.0
vllm:num_requests_running{model_name="qwen3-8b"} 2.0
"""


def test_parse_prometheus_sums_label_sets():
    m = smoke.parse_prometheus(METRICS)
    assert m["vllm:prompt_tokens_total"] == 1500.0
    assert m["vllm:generation_tokens_total"] == 50.0


def test_metric_deltas_only_reports_present_counters():
    after = METRICS.replace("1200.0", "1700.0")
    d = smoke.metric_deltas(METRICS, after)
    assert d["vllm:prompt_tokens_total"] == 500.0
    assert d["vllm:generation_tokens_total"] == 0.0
    assert "vllm:prefix_cache_hits_total" not in d


def test_norm_termination():
    assert smoke.norm_termination("TerminationReason.AGENT_ERROR") == "agent_error"
    assert smoke.norm_termination("user_stop") == "user_stop"
    assert smoke.norm_termination(None) == "exception"


def test_summarize_rates_and_projection():
    rows = [
        {"termination": "TerminationReason.AGENT_STOP", "reward": 1.0,
         "stats": {"agent_calls": 10, "suspected_parse_failures": 0}},
        {"termination": "agent_error", "reward": 0.0,
         "stats": {"agent_calls": 5, "suspected_parse_failures": 1}},
        {"termination": None, "reward": None, "stats": {}},
        {"termination": "user_stop", "reward": 0.0,
         "stats": {"agent_calls": 5, "suspected_parse_failures": 0}},
    ]
    deltas = {
        "vllm:prompt_tokens_total": 9000.0, "vllm:generation_tokens_total": 1000.0,
        "vllm:prefix_cache_queries_total": 9000.0, "vllm:prefix_cache_hits_total": 6000.0,
        "vllm:request_prefill_time_seconds_sum": 3.0, "vllm:request_decode_time_seconds_sum": 20.0,
    }
    s = smoke.summarize(rows, wall_s=3600.0, deltas=deltas, charge_factor=0.5)
    assert s["n_episodes"] == 4
    assert s["agent_error_rate"] == 0.25
    assert s["exception_rate"] == 0.25
    assert s["parse_failure_rate"] == pytest.approx(1 / 20)
    assert s["mean_reward"] == pytest.approx(1 / 3)
    assert s["episodes_per_gpu_hour"] == 4.0
    assert s["projected_sweep_gpu_hours"] == pytest.approx(3354 / 4, abs=0.1)
    assert s["projected_sweep_su"] == pytest.approx(3354 / 8, abs=0.1)
    v = s["vllm"]
    assert v["prefix_cache_hit_rate"] == pytest.approx(2 / 3)
    assert v["prefill_tok_per_s_per_request"] == 3000.0
    assert v["decode_tok_per_s_per_request"] == 50.0
    assert v["throughput_tok_per_s"] == pytest.approx(10000 / 3600)


def test_run_episodes_survives_exceptions():
    def fake(cfg):
        if cfg.task_id == "bad":
            raise RuntimeError("boom")
        return {"reward": 1.0, "termination": "agent_stop", "stats": {"agent_calls": 3}}

    rows = smoke.run_episodes([RunConfig(task_id="ok"), RunConfig(task_id="bad")], 2, run_fn=fake)
    assert [r["task"] for r in rows] == ["ok", "bad"]
    assert rows[0]["termination"] == "agent_stop"
    assert rows[1]["termination"] is None and "boom" in rows[1]["error"]


def test_main_writes_outputs(monkeypatch, tmp_path):
    monkeypatch.setattr(smoke, "select_tasks", lambda domain, n: ["1", "2"])
    monkeypatch.setattr(smoke, "run_one", lambda cfg: {
        "reward": 1.0, "termination": "agent_stop",
        "stats": {"agent_calls": 4, "suspected_parse_failures": 0}})
    texts = iter(["vllm:prompt_tokens_total 100.0\n", "vllm:prompt_tokens_total 900.0\n"])
    monkeypatch.setattr(smoke, "fetch_metrics", lambda api_base: next(texts))

    smoke.main(["--model", "hosted_vllm/m", "--api-base", "http://127.0.0.1:8000/v1",
                "--n-tasks", "2", "--out", str(tmp_path)])

    s = json.loads((tmp_path / "smoke_summary.json").read_text())
    assert s["n_episodes"] == 4                      # 2 tasks x {L0, L2}
    assert s["config"]["tasks"] == ["1", "2"]
    assert s["vllm"]["vllm:prompt_tokens_total"] == 800.0
    assert (tmp_path / "episodes.csv").read_text().count("\n") == 5   # header + 4
    assert (tmp_path / "metrics_before.txt").read_text().startswith("vllm:")


def test_ping_reports_parsed_tool_call(monkeypatch):
    fn = types.SimpleNamespace(name="get_order_details", arguments='{"order_id": "#W1234567"}')
    msg = types.SimpleNamespace(content=None, tool_calls=[types.SimpleNamespace(function=fn)])
    resp = types.SimpleNamespace(choices=[types.SimpleNamespace(message=msg)])
    monkeypatch.setattr("litellm.completion", lambda **kw: resp)

    out = smoke.ping("hosted_vllm/m", "http://127.0.0.1:8000/v1")
    assert out["ok"] is True
    assert out["tool_calls"] == [["get_order_details", '{"order_id": "#W1234567"}']]


def test_main_puts_episode_files_under_out_episodes(monkeypatch, tmp_path):
    # run_one itself writes into <out_dir>/episodes/, so smoke passes --out unchanged.
    seen = []
    monkeypatch.setattr(smoke, "select_tasks", lambda domain, n: ["1"])
    monkeypatch.setattr(smoke, "run_one", lambda cfg: seen.append(cfg.out_dir) or {
        "reward": 1.0, "termination": "agent_stop", "stats": {}})
    monkeypatch.setattr(smoke, "fetch_metrics", lambda api_base: "")
    smoke.main(["--model", "hosted_vllm/m", "--api-base", "http://127.0.0.1:8000/v1",
                "--n-tasks", "1", "--out", str(tmp_path)])
    assert seen == [str(tmp_path), str(tmp_path)]


def test_study_model_uses_its_tokenizer_and_frozen_budgets():
    from harness import smoke as s

    assert s.study_settings("hosted_vllm/qwen3.5-9b") == ("qwen3.5-9b", "budgets/qwen3.5-9b.json")
    assert s.study_settings("hosted_vllm/qwen3-8b") == ("qwen3-8b", "budgets/qwen3-8b.json")
    assert s.study_settings("hosted_vllm/m") == ("cl100k", None)


def test_main_reports_the_per_call_empty_rate_from_traces(monkeypatch, tmp_path):
    # PREREG §9.1: empty rate = agent calls whose reply was empty before retry ÷ agent calls,
    # read from the episodes' model_call records (gate G1 reads it; harness.gates).
    import gzip

    def fake_run_one(cfg):
        n = 1 if cfg.policy == "L0" else 0
        calls = ([{"kind": "model_call", "retries": 1, "retry_usage": [
            {"prompt_tokens": 9, "completion_tokens": 0}]}] * n +
            [{"kind": "model_call", "retries": 0, "retry_usage": []}] * (5 - n))
        path = tmp_path / "episodes" / f"{cfg.task_id}-{cfg.policy}.trace.jsonl.gz"
        path.parent.mkdir(exist_ok=True)
        with gzip.open(path, "wt") as f:
            for r in [{"kind": "meta"}, *calls, {"kind": "end"}]:
                f.write(json.dumps(r) + "\n")
        return {"reward": 1.0, "termination": "agent_stop", "stats": {"agent_calls": 5}}

    monkeypatch.setattr(smoke, "select_tasks", lambda domain, n: ["1", "2"])
    monkeypatch.setattr(smoke, "run_one", fake_run_one)
    monkeypatch.setattr(smoke, "fetch_metrics", lambda api_base: "")
    smoke.main(["--model", "hosted_vllm/m", "--api-base", "http://127.0.0.1:8000/v1",
                "--n-tasks", "2", "--out", str(tmp_path)])
    s = json.loads((tmp_path / "smoke_summary.json").read_text())
    assert s["agent_calls_traced"] == 20
    assert s["agent_empty_calls"] == 2
    assert s["agent_empty_rate"] == pytest.approx(0.10)
    assert s["agent_error_rate"] == 0.0              # episode-level field kept unchanged
