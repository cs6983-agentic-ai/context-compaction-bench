"""run_one must pass endpoints, the user model and limits through to τ² (defect 3)."""

import pytest

pytest.importorskip("tau2")

from harness import episode  # noqa: E402
from harness.config import RunConfig  # noqa: E402


def test_run_one_passes_endpoints_and_limits(monkeypatch, tmp_path):
    seen = {}

    def fake_run_episode(
        domain,
        task,
        model,
        user_model,
        seed,
        manager,
        trace=None,
        agent_args=None,
        user_args=None,
        max_steps=30,
    ):
        seen.update(
            model=model,
            user_model=user_model,
            seed=seed,
            agent_args=agent_args,
            user_args=user_args,
            max_steps=max_steps,
        )
        return {"messages": [], "agent_writes": [], "reward": 0.0, "termination": "agent_stop"}

    monkeypatch.setattr(episode.t, "run_episode", fake_run_episode)
    cfg = RunConfig(
        task_id="0",
        model="hosted_vllm/agent",
        user_model="hosted_vllm/sim",
        api_base="http://127.0.0.1:8000/v1",
        user_api_base="http://127.0.0.1:8001/v1",
        seed=3,
        max_steps=50,
        out_dir=str(tmp_path),
    )
    summary = episode.run_one(cfg)

    assert (seen["model"], seen["user_model"], seen["seed"]) == (
        "hosted_vllm/agent",
        "hosted_vllm/sim",
        3,
    )
    assert seen["agent_args"]["api_base"] == "http://127.0.0.1:8000/v1"
    assert seen["agent_args"]["temperature"] == 0.0
    assert seen["user_args"]["api_base"] == "http://127.0.0.1:8001/v1"
    assert seen["user_args"]["temperature"] == 0.7
    assert seen["max_steps"] == 50
    assert summary["max_steps"] == 50
