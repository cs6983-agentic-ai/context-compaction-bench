"""run_one passes the agent's ending through to the episode summary (spec §6.6)."""

import pytest

pytest.importorskip("tau2")

from harness import episode  # noqa: E402
from harness.config import RunConfig  # noqa: E402


def test_summary_carries_termination_label_and_retryable(monkeypatch, tmp_path):
    def fake_run_episode(*args, **kwargs):
        return {
            "messages": [],
            "agent_writes": [],
            "reward": 0.0,
            "termination": "infrastructure_error",
            "retryable": True,
        }

    monkeypatch.setattr(episode.t, "run_episode", fake_run_episode)
    summary = episode.run_one(RunConfig(task_id="0", out_dir=str(tmp_path)))
    assert summary["termination"] == "infrastructure_error"
    assert summary["retryable"] is True
