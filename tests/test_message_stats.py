import pytest

pytest.importorskip("tau2")

from tau2.data_model.message import AssistantMessage, ToolCall, UserMessage  # noqa: E402

from harness import tau2_adapter as t  # noqa: E402


def _call(i, name):
    return ToolCall(id=i, name=name, arguments={}, requestor="assistant")


def test_message_stats_counts_generated_messages_only():
    preload = AssistantMessage(role="assistant", content=None,
                               tool_calls=[_call("p1", "get_user_details")])  # no usage: scripted
    ok = AssistantMessage(role="assistant", content=None,
                          tool_calls=[_call("c1", "get_order_details")],
                          usage={"prompt_tokens": 100, "completion_tokens": 20},
                          generation_time_seconds=0.5)
    unparsed = AssistantMessage(role="assistant",
                                content='<tool_call>\n{"name": "get_order_details"}\n</tool_call>',
                                usage={"prompt_tokens": 120, "completion_tokens": 30},
                                generation_time_seconds=0.25)
    user = UserMessage(role="user", content="hi",
                       usage={"prompt_tokens": 50, "completion_tokens": 5})

    s = t.message_stats([preload, ok, unparsed, user])

    assert s == {
        "agent_calls": 2,
        "agent_tool_calls": 1,
        "suspected_parse_failures": 1,
        "agent_prompt_tokens": 220,
        "agent_completion_tokens": 50,
        "agent_generation_s": 0.75,
        "user_prompt_tokens": 50,
        "user_completion_tokens": 5,
    }


def test_message_stats_empty():
    assert t.message_stats([])["agent_calls"] == 0
