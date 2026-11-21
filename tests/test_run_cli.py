import pytest

pytest.importorskip("tau2")

from harness.run import build_parser, config_from_args  # noqa: E402


def test_cli_sets_separate_user_model_and_endpoints():
    a = build_parser().parse_args([
        "--task", "0", "--model", "hosted_vllm/agent", "--user-model", "hosted_vllm/sim",
        "--api-base", "http://127.0.0.1:8000/v1", "--user-api-base", "http://127.0.0.1:8001/v1",
        "--max-steps", "50", "--num-retries", "5", "--timeout", "60",
    ])
    cfg = config_from_args(a)
    assert cfg.model == "hosted_vllm/agent"
    assert cfg.user_model == "hosted_vllm/sim"
    assert cfg.api_base == "http://127.0.0.1:8000/v1"
    assert cfg.user_api_base == "http://127.0.0.1:8001/v1"
    assert (cfg.max_steps, cfg.num_retries, cfg.timeout) == (50, 5, 60)


def test_cli_user_model_defaults_to_agent_model():
    cfg = config_from_args(build_parser().parse_args(["--task", "0", "--model", "hosted_vllm/m"]))
    assert cfg.user_model == "hosted_vllm/m"
    assert cfg.api_base is None


def test_cli_budget_flags():
    a = build_parser().parse_args(["--task", "0", "--tokenizer", "qwen3.5-9b",
                                   "--budgets", "budgets/qwen3.5-9b.json"])
    cfg = config_from_args(a)
    assert (cfg.tokenizer, cfg.budgets_file, cfg.max_steps) == ("qwen3.5-9b", "budgets/qwen3.5-9b.json", None)


def test_single_episode_cli_quiets_logs(monkeypatch):
    from harness import run as run_cli

    calls = []
    monkeypatch.setattr(run_cli, "quiet_logs", lambda: calls.append("quiet"))
    monkeypatch.setattr(run_cli, "run_one", lambda cfg: calls.append("run") or {})
    run_cli.main(["--task", "0"])
    assert calls == ["quiet", "run"]
