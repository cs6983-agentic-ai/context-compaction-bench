from harness.config import RunConfig, llm_args


def test_llm_args_wires_endpoints_and_temperatures():
    cfg = RunConfig(
        api_base="http://a:8000/v1", user_api_base="http://u:8001/v1", num_retries=5, timeout=60
    )
    agent, user = llm_args(cfg)
    assert agent == {
        "temperature": 0.0, "max_tokens": 2048, "num_retries": 5, "timeout": 60,
        "api_base": "http://a:8000/v1",
    }
    assert user == {
        "temperature": 0.7, "num_retries": 5, "timeout": 60, "api_base": "http://u:8001/v1"
    }


def test_user_endpoint_defaults_to_agent_endpoint():
    _, user = llm_args(RunConfig(api_base="http://a:8000/v1"))
    assert user["api_base"] == "http://a:8000/v1"


def test_no_endpoint_means_litellm_default():
    agent, user = llm_args(RunConfig())
    assert "api_base" not in agent and "api_base" not in user


def test_llm_args_are_fresh_dicts():
    # τ²'s LLMAgent.set_seed writes llm_args["seed"] in place; dicts must not be shared.
    cfg = RunConfig(api_base="http://a:8000/v1")
    a1, _ = llm_args(cfg)
    a1["seed"] = 7
    a2, _ = llm_args(cfg)
    assert "seed" not in a2


def test_new_fields_have_defaults():
    cfg = RunConfig()
    assert (cfg.max_steps, cfg.num_retries, cfg.timeout, cfg.user_api_base) == (None, 3, 300, None)
    assert (cfg.tokenizer, cfg.budgets_file) == ("cl100k", None)


def test_agent_output_is_capped_at_2048_tokens():
    # spec §6.6; the simulator keeps the provider default.
    agent, user = llm_args(RunConfig())
    assert agent["max_tokens"] == 2048
    assert "max_tokens" not in user
    assert llm_args(RunConfig(agent_max_tokens=512))[0]["max_tokens"] == 512
