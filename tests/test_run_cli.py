import pytest

pytest.importorskip("tau2")

from harness.run import build_parser, config_from_args  # noqa: E402


def test_cli_sets_separate_user_model_and_endpoints():
    a = build_parser().parse_args(
        [
            "--task",
            "0",
            "--model",
            "hosted_vllm/agent",
            "--user-model",
            "hosted_vllm/sim",
            "--api-base",
            "http://127.0.0.1:8000/v1",
            "--user-api-base",
            "http://127.0.0.1:8001/v1",
            "--max-steps",
            "50",
            "--num-retries",
            "5",
            "--timeout",
            "60",
        ]
    )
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
    a = build_parser().parse_args(
        ["--task", "0", "--tokenizer", "qwen3.5-9b", "--budgets", "budgets/qwen3.5-9b.json"]
    )
    cfg = config_from_args(a)
    assert (cfg.tokenizer, cfg.budgets_file, cfg.max_steps) == (
        "qwen3.5-9b",
        "budgets/qwen3.5-9b.json",
        None,
    )


def test_single_episode_cli_quiets_logs(monkeypatch):
    from harness import run as run_cli

    calls = []
    monkeypatch.setattr(run_cli, "quiet_logs", lambda: calls.append("quiet"))
    monkeypatch.setattr(run_cli, "ollama_think_off", lambda: None)  # tests/test_ollama_think.py
    monkeypatch.setattr(run_cli, "run_one", lambda cfg: calls.append("run") or {})
    run_cli.main(["--task", "0"])
    assert calls == ["quiet", "run"]


def test_default_model_is_the_local_study_model():
    # fp4-35k.32: qwen2.5 (the old default) ends retail episodes with too_many_errors;
    # Ollama's qwen3.5:9b is the study's Qwen3.5-9B (thinking off, see harness.config).
    cfg = config_from_args(build_parser().parse_args(["--task", "0"]))
    assert cfg.model == cfg.user_model == "ollama_chat/qwen3.5:9b"


def test_study_preset_matches_the_sweep_except_the_served_model():
    # --study: the core manifest's tokenizer, frozen budgets and step cap, built by the
    # sweep's own run_config, so a local run differs from a Delta episode only in the model.
    import json

    from harness.sweep import repo_path, run_config

    a = build_parser().parse_args(
        ["--study", "--task", "5", "--policy", "L3", "--r", "0.3", "--seed", "2", "--out", "o"]
    )
    cfg = config_from_args(a)
    m = json.loads(repo_path("manifests/core-qwen3.5-9b.json").read_text())
    spec = {"domain": "retail", "task_id": "5", "policy": "L3", "r": 0.3, "seed": 2}
    model = "ollama_chat/qwen3.5:9b"
    assert cfg == run_config(m, spec, "o", models=(model, model))
    assert (cfg.tokenizer, cfg.max_steps) == ("qwen3.5-9b", None)
    assert cfg.budgets_file.endswith("budgets/qwen3.5-9b.json")


def test_study_preset_keeps_endpoint_and_request_flags():
    a = build_parser().parse_args(
        [
            "--study",
            "--task",
            "0",
            "--model",
            "hosted_vllm/q",
            "--api-base",
            "http://h:8000/v1",
            "--max-steps",
            "7",
            "--num-retries",
            "1",
            "--timeout",
            "9",
        ]
    )
    cfg = config_from_args(a)
    assert (cfg.model, cfg.user_model, cfg.api_base) == (
        "hosted_vllm/q",
        "hosted_vllm/q",
        "http://h:8000/v1",
    )
    assert (cfg.max_steps, cfg.num_retries, cfg.timeout) == (7, 1, 9)


def test_study_preset_rejects_its_own_settings():
    import pytest

    for extra in (["--tokenizer", "cl100k"], ["--budgets", "b.json"]):
        a = build_parser().parse_args(["--study", "--task", "0", *extra])
        with pytest.raises(SystemExit, match="--study sets"):
            config_from_args(a)
