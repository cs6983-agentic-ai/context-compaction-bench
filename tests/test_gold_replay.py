"""Defect 4: τ²'s evaluator swallows gold-action exceptions, so a gold replay can score
1.0 even when a gold write fails. Our replay (tau2_adapter.replay_gold) fails loudly.
Read-only τ², no LLM calls."""

import pytest

pytest.importorskip("tau2")

from harness import tau2_adapter as t  # noqa: E402
from harness.episode import build_preload, excluded_tools, noop_tools  # noqa: E402


def _preload(domain, tid):
    return build_preload(domain, t.load_task(domain, tid), t.fresh_environment(domain))


def test_tau2_scores_a_do_nothing_trajectory_1_on_task_105():
    """Documents the defect: 105's only gold write fails, so doing nothing 'succeeds'."""
    task = t.load_task("retail", "105")
    pre = _preload("retail", "105")
    assert t.env_reward("retail", task, pre, pre) == 1.0


def test_replay_raises_when_a_gold_write_fails():
    task = t.load_task("retail", "105")
    with pytest.raises(t.GoldReplayError, match="Insufficient gift card balance"):
        t.replay_gold("retail", task, _preload("retail", "105"))


def test_replay_accepts_listed_exclusions_and_noops():
    task = t.load_task("retail", "64")
    out = t.replay_gold(
        "retail", task, _preload("retail", "64"), expect_error=excluded_tools("retail", "64")
    )
    assert [(w["name"], w["error"], w["changed"]) for w in out["writes"]] == [
        ("exchange_delivered_order_items", True, False),
        ("modify_pending_order_items", False, True),
    ]
    with pytest.raises(t.GoldReplayError, match="modify_user_address"):
        t.replay_gold("retail", t.load_task("retail", "110"), _preload("retail", "110"))
    t.replay_gold(
        "retail",
        t.load_task("retail", "110"),
        _preload("retail", "110"),
        expect_noop=noop_tools("retail", "110"),
    )


def test_replay_raises_when_an_excluded_write_succeeds():
    task = t.load_task("retail", "0")
    with pytest.raises(t.GoldReplayError, match="expected an error"):
        t.replay_gold(
            "retail",
            task,
            _preload("retail", "0"),
            expect_error={t.gold_writes(task, "retail")[0]["name"]},
        )


@pytest.mark.parametrize("domain,tid", [("airline", "7"), ("airline", "8"), ("retail", "64")])
def test_gold_trajectory_scores_1_and_preload_alone_scores_0(domain, tid):
    task = t.load_task(domain, tid)
    pre = _preload(domain, tid)
    out = t.replay_gold(domain, task, pre, expect_error=excluded_tools(domain, tid))
    assert out["trajectory"][: len(pre)] == pre
    assert t.env_reward(domain, task, out["trajectory"], pre) == 1.0
    assert t.env_reward(domain, task, pre, pre) == 0.0
