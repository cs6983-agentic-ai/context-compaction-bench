"""Integration (τ² venv, no LLM): the stub and the system-message rule survive the
dict -> τ² Message bridge (spec §6.3; defect 7)."""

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
from harness.context_manager import STUB_USER_TEXT, make_manager  # noqa: E402
from harness.tokens import count_tokens  # noqa: E402


def _tool_pair(cid, size=400):
    return [
        AssistantMessage(
            role="assistant",
            content=None,
            tool_calls=[
                ToolCall(
                    id=cid,
                    name="get_order_details",
                    arguments={"order_id": f"#{cid}"},
                    requestor="assistant",
                )
            ],
        ),
        ToolMessage(id=cid, role="tool", content="X" * size, requestor="assistant"),
    ]


def test_stub_becomes_a_user_message_and_masks_stay_copies():
    msgs = [UserMessage(role="user", content="I want to return something.")]
    for k in range(5):
        msgs += _tool_pair(f"c{k}")
    B = count_tokens(t.to_dicts(msgs)) - 1
    view, event = t.compact_view(make_manager("L1", B, 0.2), msgs)
    assert isinstance(view[0], UserMessage) and view[0].content == STUB_USER_TEXT
    assert all(m is not msgs[0] for m in view)  # the real customer turn is gone
    assert view[-2:] == msgs[-2:] and view[-1] is msgs[-1]
    assert event["stub"] is True


def test_system_message_in_history_is_never_sent():
    msgs = [
        UserMessage(role="user", content="hi"),
        SystemMessage(role="system", content="mid-history note"),
    ] + _tool_pair("c0")
    view, _ = t.compact_view(make_manager("L0", 10_000, 0.5), msgs)
    assert not any(isinstance(m, SystemMessage) for m in view)
    assert view == [msgs[0], msgs[2], msgs[3]]


def test_agent_sends_only_the_pinned_system_prompt(monkeypatch):
    sent = []

    def fake_generate(model, messages, tools=None, call_name=None, **kwargs):
        sent.append(messages)
        return AssistantMessage(role="assistant", content="ok")

    monkeypatch.setattr(agent_mod, "generate", fake_generate)
    agent = CompactingAgent(tools=[], domain_policy="Be helpful.", llm="hosted_vllm/fake")
    agent.configure_compaction(make_manager("L0", 10_000, 0.5))
    state = agent.get_init_state()
    state.messages += [
        UserMessage(role="user", content="hi"),
        SystemMessage(role="system", content="stray note"),
    ]
    agent.generate_next_message(UserMessage(role="user", content="still there?"), state)
    assert [type(m).__name__ for m in sent[0]] == ["SystemMessage", "UserMessage", "UserMessage"]
    assert sent[0][0] is state.system_messages[0]
