"""measures.reconstruct_view rebuilds the view at any model call from the trace and the
full history: the last compaction snapshot plus the messages appended since (spec §6.7).
Pure: the history is bridge dicts and the manager is driven directly, as the agent does."""

import pytest

from harness import context_manager as cm
from harness.context_manager import make_manager
from harness.evaluation.measures import reconstruct_view
from harness.trace import TraceWriter, model_view, read_trace, view_sha256
from tests.test_context_manager_state import agent_call_points, char_count, conversation


@pytest.fixture(autouse=True)
def fake_tokens(monkeypatch):
    monkeypatch.setattr(cm, "count_tokens", char_count)


class Summarizing(cm.L1):
    """Stands in for L3/L4: truncates like L1 and carries a summary block once it fired."""

    policy = "L3"

    def summary_block(self):
        return f"Summary after {self.rounds} round(s)." if self.rounds else None


def drive(mgr, msgs, path):
    """Do what CompactingAgent does at each agent call; return the views sent, by call."""
    w = TraceWriter(str(path))
    w.meta({})
    sent = []
    for n in agent_call_points(msgs):
        history = msgs[:n]
        view, event = mgr.compact(history)
        if event:
            w.compaction({k: v for k, v in event.items() if k != "view_idx"}, mgr.snapshot(history))
        sent.append(model_view(view, mgr.summary_block()))
        w.model_call(history_len=n, view_sha256=view_sha256(sent[-1]))
    w.end()
    w.close()
    return sent


@pytest.mark.parametrize(
    "make",
    [
        lambda: make_manager("L0", 900, 0.5),
        lambda: make_manager("L1", 900, 0.5),
        lambda: make_manager("L2", 900, 0.5),
        lambda: make_manager("L2", 900, 0.2),
        lambda: Summarizing(900, 0.5),
    ],
    ids=["L0", "L1", "L2", "L2-r0.2", "summary"],
)
def test_reconstruction_equals_the_view_sent_at_every_call(make, tmp_path):
    msgs = conversation(12)
    mgr = make()
    sent = drive(mgr, msgs, tmp_path / "ep.trace.jsonl.gz")
    records = read_trace(str(tmp_path / "ep.trace.jsonl.gz"))
    calls = [r for r in records if r["kind"] == "model_call"]
    assert len(calls) == len(sent)
    for rec, view in zip(calls, sent):
        rebuilt = reconstruct_view(records, msgs, rec["call"])
        assert rebuilt == view
        assert view_sha256(rebuilt) == rec["view_sha256"]
    if mgr.compacts:
        assert mgr.rounds >= 2  # the sawtooth fired more than once


def test_unknown_call_is_an_error(tmp_path):
    msgs = conversation(2)
    drive(make_manager("L0", 900, 0.5), msgs, tmp_path / "ep.trace.jsonl.gz")
    records = read_trace(str(tmp_path / "ep.trace.jsonl.gz"))
    with pytest.raises(KeyError):
        reconstruct_view(records, msgs, 99)


def test_history_shorter_than_the_logged_call_is_an_error(tmp_path):
    msgs = conversation(2)
    drive(make_manager("L0", 900, 0.5), msgs, tmp_path / "ep.trace.jsonl.gz")
    records = read_trace(str(tmp_path / "ep.trace.jsonl.gz"))
    with pytest.raises(ValueError, match="history"):
        reconstruct_view(records, msgs[:3], 4)  # call 4 saw 7 messages
