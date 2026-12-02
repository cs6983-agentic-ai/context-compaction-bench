"""run_one labels only the effective gold writes (spec §6.5: EXCLUDED_GOLD)."""

import pytest

pytest.importorskip("tau2")

from harness import episode  # noqa: E402
from harness import tau2_adapter as t  # noqa: E402
from harness.config import RunConfig  # noqa: E402


def test_excluded_gold_write_is_not_labelled(monkeypatch, tmp_path):
    def fake_run_episode(*args, **kwargs):
        return {
            "messages": [],
            "agent_writes": [],
            "reward": 0.0,
            "termination": "user_stop",
            "retryable": False,
        }

    monkeypatch.setattr(episode.t, "run_episode", fake_run_episode)
    task = t.load_task("retail", "64")
    effective = episode.effective_gold_writes("retail", task)
    assert len(effective) < len(t.gold_writes(task, "retail"))

    summary = episode.run_one(RunConfig(domain="retail", task_id="64", out_dir=str(tmp_path)))
    assert len(summary["labels"]) == len(effective)
    assert set(summary["labels"]) == {"missing"}


def test_labels_come_from_the_study_matcher(monkeypatch, tmp_path):
    """result.json labels use evaluation/matching.py (the CSV labeler): whitespace around a
    string argument is normalized away, the repeated call is an extra write, the failed call
    an error call."""
    call = {"order_id": "#W8835847", "reason": "  ordered by mistake "}

    def msg(i, error=False):
        return [
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": f"c{i}",
                        "name": "cancel_pending_order",
                        "arguments": call,
                        "requestor": "assistant",
                    }
                ],
            },
            {
                "role": "tool",
                "id": f"c{i}",
                "content": "ok",
                "error": error,
                "requestor": "assistant",
            },
        ]

    def fake_run_episode(*args, **kwargs):
        return {
            "messages": msg(0) + msg(1) + msg(2, error=True),
            "agent_writes": [],
            "reward": 0.0,
            "termination": "user_stop",
            "retryable": False,
        }

    monkeypatch.setattr(episode.t, "run_episode", fake_run_episode)
    summary = episode.run_one(RunConfig(domain="retail", task_id="88", out_dir=str(tmp_path)))
    assert summary["labels"] == ["correct"]
    assert summary["writes"]["n_correct"] == 1
    assert summary["writes"]["n_extra_writes"] == 1
    assert summary["writes"]["n_error_writes"] == 1
