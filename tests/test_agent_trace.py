"""CompactingAgent's trace records (spec §6.7): one compaction record per round, before the
call it belongs to, and one model_call per agent call whose view_sha256 is the hash of
exactly what was sent after the pinned prompt. τ²'s `generate` is a scripted fake; the
trace is a real TraceWriter file."""
import pytest

pytest.importorskip("tau2")

from tau2.data_model.message import AssistantMessage, UserMessage  # noqa: E402

from harness import agent as agent_mod  # noqa: E402
from harness import tau2_adapter as t  # noqa: E402
from harness.agent import CompactingAgent  # noqa: E402
from harness.context_manager import L1, make_manager  # noqa: E402
from harness.errors import EmptyAgentResponse  # noqa: E402
from harness.tokens import count_tokens  # noqa: E402
from harness.trace import TraceWriter, model_view, read_trace, view_sha256  # noqa: E402

SUMMARY = "The customer wants order #W1 cancelled."


def reply(text="ok"):
    return AssistantMessage(role="assistant", content=text,
                            usage={"prompt_tokens": 120, "completion_tokens": 7},
                            raw_data={"choices": [{"finish_reason": "stop"}]})


class Script:
    """Fake `generate`: returns the scripted replies in order; keeps what it was sent."""

    def __init__(self, *items):
        self.items, self.sent = list(items), []

    def __call__(self, model, messages, tools=None, call_name=None, **kwargs):
        self.sent.append(list(messages))
        return self.items.pop(0)


def turn(k):
    return f"turn {k}: " + "please help " * 40


def converse(manager, script, turns, monkeypatch, path):
    """`turns` customer messages through a CompactingAgent writing a real trace to `path`."""
    monkeypatch.setattr(agent_mod, "generate", script)
    writer = TraceWriter(str(path))
    writer.meta({})
    agent = CompactingAgent(tools=[], domain_policy="Be helpful.", llm="hosted_vllm/fake",
                            llm_args={"temperature": 0.0})
    agent.configure_compaction(manager, writer)
    state = agent.get_init_state()
    try:
        for k in range(turns):
            _, state = agent.generate_next_message(UserMessage(role="user", content=turn(k)), state)
    finally:
        writer.end()
        writer.close()
    return state


def test_model_call_fields_and_hash_of_what_was_sent(monkeypatch, tmp_path):
    path = tmp_path / "ep.trace.jsonl.gz"
    script = Script(*[reply(f"reply {k}") for k in range(6)])
    state = converse(make_manager("L1", 300, 0.5), script, 6, monkeypatch, path)
    records = read_trace(str(path))
    calls = [r for r in records if r["kind"] == "model_call"]
    assert [c["call"] for c in calls] == [1, 2, 3, 4, 5, 6]
    assert any(r["kind"] == "compaction" for r in records)
    for c, sent in zip(calls, script.sent):
        assert sent[0].role == "system"
        view = t.to_dicts(sent[1:])                        # exactly what the model got
        assert c["view_sha256"] == view_sha256(view)
        assert c["view_len"] == len(view)
        assert c["view_tokens"] == count_tokens(view)
        assert (c["prompt_tokens"], c["completion_tokens"]) == (120, 7)
        assert c["finish_reason"] == "stop"
        assert c["retries"] == 0 and c["error"] is None and c["stub"] is False
        assert c["latency_s"] >= 0
    assert [c["history_len"] for c in calls] == [1, 3, 5, 7, 9, 11]
    assert len(state.messages) == 12


def test_compaction_record_precedes_its_call_and_snapshots_the_view(monkeypatch, tmp_path):
    path = tmp_path / "ep.trace.jsonl.gz"
    converse(make_manager("L1", 300, 0.5), Script(*[reply() for _ in range(6)]), 6,
             monkeypatch, path)
    records = read_trace(str(path))
    i = [r["kind"] for r in records].index("compaction")
    comp, call = records[i], records[i + 1]
    assert call["kind"] == "model_call" and comp["call"] == call["call"]
    assert comp["event"]["round"] == 1 and comp["event"]["policy"] == "L1"
    assert "view_idx" not in comp["event"]                 # lives in the snapshot only
    snap = comp["snapshot"]
    assert snap["history_len"] == call["history_len"]
    assert len(snap["view_idx"]) == call["view_len"]


def test_summary_block_is_part_of_the_hashed_view(monkeypatch, tmp_path):
    class WithSummary(L1):                                 # stands in for an L3/L4 manager
        def summary_block(self):
            return SUMMARY

    path = tmp_path / "ep.trace.jsonl.gz"
    script = Script(reply())
    converse(WithSummary(10_000, 0.5), script, 1, monkeypatch, path)
    call = read_trace(str(path))[-2]
    view = t.to_dicts(script.sent[0][1:])
    assert call["view_sha256"] == view_sha256(model_view(view, SUMMARY))
    assert call["view_sha256"] != view_sha256(view)


def test_failed_call_is_still_logged_with_its_error(monkeypatch, tmp_path):
    path = tmp_path / "ep.trace.jsonl.gz"
    empty = AssistantMessage(role="assistant", content=None)
    with pytest.raises(EmptyAgentResponse):
        converse(make_manager("L0", 10_000, 0.5), Script(empty, empty, empty), 1,
                 monkeypatch, path)
    call = read_trace(str(path))[-2]
    assert call["kind"] == "model_call" and call["call"] == 1
    assert call["error"] == "agent_empty" and call["retries"] == 2
    assert call["prompt_tokens"] is None and call["finish_reason"] is None
    assert call["view_sha256"] == view_sha256([{"role": "user", "content": turn(0)}])


def test_end_record_carries_the_round_counts(monkeypatch, tmp_path):
    # fp4-1ey.8 #7: the agent registers its manager's round counts with the trace, so `end`
    # separates compacting rounds from rounds that fired with nothing to compact.
    path = tmp_path / "ep.trace.jsonl.gz"
    mgr = make_manager("L1", 300, 0.5)
    converse(mgr, Script(*[reply() for _ in range(6)]), 6, monkeypatch, path)
    end = read_trace(str(path))[-1]
    assert end["kind"] == "end" and mgr.rounds >= 1
    assert (end["rounds"], end["noop_rounds"], end["cut_rounds"]) == (
        mgr.rounds, mgr.noop_rounds, 0)


def test_empty_reply_retries_keep_their_usage(monkeypatch, tmp_path):
    # An empty reply is re-asked (EMPTY_RETRIES); the tokens it cost must still be counted:
    # each retry's usage goes in the model_call record, and `end` totals include it.
    path = tmp_path / "ep.trace.jsonl.gz"
    empty = AssistantMessage(role="assistant", content=None,
                             usage={"prompt_tokens": 100, "completion_tokens": 3})
    converse(make_manager("L0", 10_000, 0.5), Script(empty, empty, reply(), reply()), 2,
             monkeypatch, path)
    records = read_trace(str(path))
    calls = [r for r in records if r["kind"] == "model_call"]
    assert calls[0]["retries"] == 2
    assert calls[0]["retry_usage"] == [{"prompt_tokens": 100, "completion_tokens": 3}] * 2
    assert calls[1]["retry_usage"] == []
    assert records[-1]["agent_usage"] == {
        "prompt_tokens": 120 + 200 + 120, "completion_tokens": 7 + 6 + 7,
        "retry_prompt_tokens": 200, "retry_completion_tokens": 6}


def test_all_empty_replies_keep_their_usage(monkeypatch, tmp_path):
    path = tmp_path / "ep.trace.jsonl.gz"
    empty = AssistantMessage(role="assistant", content=None,
                             usage={"prompt_tokens": 100, "completion_tokens": 3})
    with pytest.raises(EmptyAgentResponse):
        converse(make_manager("L0", 10_000, 0.5), Script(empty, empty, empty), 1,
                 monkeypatch, path)
    call, end = read_trace(str(path))[-2:]
    assert call["prompt_tokens"] is None and len(call["retry_usage"]) == 3
    assert end["agent_usage"]["prompt_tokens"] == 300
