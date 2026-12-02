"""Integration (τ² venv, no LLM): the L3/L4 summary is appended to the single leading
system message, after the byte-identical pinned prompt; it never enters the trajectory,
so the user simulator never sees it (spec §6.4)."""

import pytest

pytest.importorskip("tau2")

from tau2.data_model.message import (  # noqa: E402
    AssistantMessage,
    SystemMessage,
    ToolCall,
    ToolMessage,
    UserMessage,
)

from harness import agent as agent_mod  # noqa: E402
from harness import tau2_adapter as t  # noqa: E402
from harness.agent import CompactingAgent  # noqa: E402
from harness.context_manager import SUMMARY_HEADER, SUMMARY_SEP, make_manager  # noqa: E402
from harness.summarizer import FakeSummarizer  # noqa: E402
from harness.tokens import count_tokens  # noqa: E402
from harness.trace import model_view, view_sha256  # noqa: E402


def _history():
    msgs = [UserMessage(role="user", content="I want to return the lamp from my last order.")]
    for k in range(6):
        msgs += [
            AssistantMessage(
                role="assistant",
                content=None,
                tool_calls=[
                    ToolCall(
                        id=f"c{k}",
                        name="get_order_details",
                        arguments={"order_id": f"#W{k}"},
                        requestor="assistant",
                    )
                ],
            ),
            ToolMessage(
                id=f"c{k}", role="tool", content=f"order #W{k} " + "X" * 400, requestor="assistant"
            ),
        ]
    return msgs


def _run(policy, summarizer=None):
    sent = []

    def fake_generate(model, messages, tools=None, call_name=None, **kwargs):
        sent.append(messages)
        return AssistantMessage(role="assistant", content="ok")

    history = _history()
    nxt = UserMessage(role="user", content="Is it eligible?")
    B = count_tokens(t.to_dicts(history + [nxt])) - 1
    agent = CompactingAgent(tools=[], domain_policy="Be helpful.", llm="hosted_vllm/fake")
    mgr = make_manager(policy, B, 0.5, summarizer=summarizer)
    agent.configure_compaction(mgr)
    state = agent.get_init_state()
    pinned = state.system_messages[0].content
    state.messages += history
    return agent, mgr, state, pinned, nxt, sent, fake_generate


@pytest.mark.parametrize("policy", ["L3", "L4"])
def test_summary_is_appended_to_the_pinned_system_message(monkeypatch, policy):
    agent, mgr, state, pinned, nxt, sent, fake = _run(policy, FakeSummarizer("RECORDS: #W0"))
    monkeypatch.setattr(agent_mod, "generate", fake)
    agent.generate_next_message(nxt, state)
    msgs = sent[0]
    assert [type(m).__name__ for m in msgs].count("SystemMessage") == 1
    assert isinstance(msgs[0], SystemMessage)
    assert msgs[0].content == pinned + SUMMARY_SEP + mgr.summary_block()
    assert msgs[0].content.startswith(pinned + SUMMARY_SEP + SUMMARY_HEADER)
    assert "RECORDS: #W0" in msgs[0].content
    assert state.system_messages[0].content == pinned  # the pinned prompt is untouched
    assert not any(SUMMARY_HEADER in (m.content or "") for m in state.messages)
    assert not any(
        isinstance(m, UserMessage) and SUMMARY_HEADER in (m.content or "") for m in msgs
    )  # never in the customer's voice


def test_no_summary_means_the_pinned_message_object_itself(monkeypatch):
    agent, mgr, state, pinned, nxt, sent, fake = _run("L2")
    monkeypatch.setattr(agent_mod, "generate", fake)
    agent.generate_next_message(nxt, state)
    assert sent[0][0] is state.system_messages[0]


class Trace:
    """Records the agent's trace calls (stands in for harness.trace.TraceWriter)."""

    def __init__(self):
        self.records = []

    def compaction(self, event, snapshot):
        self.records.append({"kind": "compaction", "event": event, "snapshot": snapshot})

    def model_call(self, **fields):
        self.records.append({"kind": "model_call", **fields})


@pytest.mark.parametrize("policy", ["L3", "L4"])
def test_logged_hash_covers_the_summary_block_exactly_as_sent(monkeypatch, policy):
    # Merge check (parts S + T): the block appended to the system message is the snapshot's
    # summary and the block inside the logged view_sha256; view_tokens excludes it.
    agent, mgr, state, pinned, nxt, sent, fake = _run(policy, FakeSummarizer("RECORDS: #W0"))
    monkeypatch.setattr(agent_mod, "generate", fake)
    trace = Trace()
    agent.configure_compaction(mgr, trace)
    agent.generate_next_message(nxt, state)
    comp, call = trace.records
    block = sent[0][0].content[len(pinned + SUMMARY_SEP) :]  # the block as sent
    assert block == mgr.summary_block() == comp["snapshot"]["summary"]
    view = t.to_dicts(sent[0][1:])
    assert call["view_sha256"] == view_sha256(model_view(view, block))
    assert call["view_tokens"] == count_tokens(view)
    assert call["summary_tokens"] == mgr.summary_tokens() > 0
