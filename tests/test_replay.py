"""Offline firing replay (spec §6.2, §11 G2). A stub manager keeps these independent of L1."""

import csv
import json

import pytest

pytest.importorskip("tau2")

from harness import budgets, replay, tokens  # noqa: E402
from harness.tokens import count_tokens  # noqa: E402


class StubManager:
    """Fires when the history it is given exceeds B (the shared trigger), counts rounds."""

    def __init__(self, policy, B, r):
        assert policy == "L1"
        self.B, self.r, self.rounds, self.calls = B, r, 0, []

    def compact(self, history):
        self.calls.append(len(history))
        assert [m["_idx"] for m in history] == list(range(len(history)))
        if count_tokens(history) > self.B:
            self.rounds += 1
            return history, {"rule": "truncate"}
        return history, None


@pytest.fixture(autouse=True)
def _stub(monkeypatch):
    tokens.reset()
    monkeypatch.setattr(replay, "make_manager", StubManager)
    yield
    tokens.reset()


PRE = [{"role": "assistant", "content": "Hi, how can I help?"}]
LIVE = [
    {"role": "user", "content": "Hello, I need help with my email address."},
    {"role": "assistant", "content": "Sure, what do you need?"},
    {
        "role": "user",
        "content": "I want to return the lamp from order #W1. " + "It flickers. " * 40,
    },
    {"role": "assistant", "content": "Let me look."},
    {"role": "user", "content": "###STOP###"},
]


def test_request_lexicon():
    assert replay.request_match(["My email address is a@b.c"], ["modify_user_address"]) is None
    assert replay.request_match(["I moved last week"], ["modify_user_address"]) == "moved"
    assert (
        replay.request_match(["I'd like to return a lamp"], ["return_delivered_order_items"])
        == "return"
    )
    assert set(replay.REQUEST_TERMS) == set().union(*replay.t.WRITE_TOOLS.values())


def test_first_firing_after_the_request():
    B = count_tokens(PRE + LIVE[:2]) + 5  # crossed only once the long request is in
    e = replay.replay_trial(
        PRE,
        LIVE,
        B,
        0.5,
        ["return_delivered_order_items", "cancel_pending_order"],
        ["cancel_pending_order"],
    )
    assert e["fired"] and e["rounds"] == 1
    f = e["first"]
    assert (f["live_msgs"], f["user_turns"]) == (3, 2)
    assert f["request_any"] == "return" and f["request_gold"] is None
    assert "flickers" in f["user_text"]


def test_never_fires_under_a_large_budget():
    e = replay.replay_trial(PRE, LIVE, 10**6, 0.5, ["return_delivered_order_items"], [])
    assert not e["fired"] and e["first"] is None and e["rounds"] == 0


def test_main_writes_report_and_first_fire_csv(tmp_path):
    b = budgets.build_budgets({"retail": ["0"]}, "cl100k")
    bf = tmp_path / "cl100k.json"
    bf.write_text(json.dumps(b))
    replay.main(["--budgets", str(bf), "--out", str(tmp_path / "rep" / "qwen3.5-9b")])
    rep = json.loads((tmp_path / "rep" / "qwen3.5-9b.json").read_text())
    pooled = rep["results"]["no_refetch"]["0.5"]["pooled"]
    assert pooled["episodes"] == 4 and pooled["firing_rate"] == pooled["fired"] / 4
    assert set(rep["results"]) == {"no_refetch", "raw"}
    rows = list(csv.DictReader(open(tmp_path / "rep" / "qwen3.5-9b.first_fire.csv")))
    assert (
        len(rows)
        == rep["results"]["no_refetch"]["0.3"]["pooled"]["fired"]
        + rep["results"]["raw"]["0.3"]["pooled"]["fired"]
    )
