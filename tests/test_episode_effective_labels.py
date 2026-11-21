"""run_one labels only the effective gold writes (spec §6.5: EXCLUDED_GOLD)."""
import pytest

pytest.importorskip("tau2")

from harness import episode  # noqa: E402
from harness import tau2_adapter as t  # noqa: E402
from harness.config import RunConfig  # noqa: E402


def test_excluded_gold_write_is_not_labelled(monkeypatch, tmp_path):
    def fake_run_episode(*args, **kwargs):
        return {"messages": [], "agent_writes": [], "reward": 0.0,
                "termination": "user_stop", "retryable": False}

    monkeypatch.setattr(episode.t, "run_episode", fake_run_episode)
    task = t.load_task("retail", "64")
    effective = episode.effective_gold_writes("retail", task)
    assert len(effective) < len(t.gold_writes(task, "retail"))

    summary = episode.run_one(RunConfig(domain="retail", task_id="64", out_dir=str(tmp_path)))
    assert len(summary["labels"]) == len(effective)
    assert set(summary["labels"]) == {"missing"}
