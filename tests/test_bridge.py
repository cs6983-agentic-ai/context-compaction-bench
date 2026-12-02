"""Integration test (requires the tau2 venv): the tau2 Message <-> dict bridge
round-trips under L0 and masks tool results under L2, producing valid tau2 objects."""

import pytest

pytest.importorskip("tau2")

from tau2.data_model.message import (  # noqa: E402
    AssistantMessage,
    ToolCall,
    ToolMessage,
    UserMessage,
)

from harness import tau2_adapter as t  # noqa: E402
from harness.context_manager import make_manager  # noqa: E402
from harness.tokens import count_tokens  # noqa: E402


def _history(n=6):
    msgs = [UserMessage(role="user", content="I'd like to change my order.")]
    for i in range(n):
        cid = f"c{i}"
        msgs.append(
            AssistantMessage(
                role="assistant",
                content=None,
                tool_calls=[
                    ToolCall(
                        id=cid,
                        name="get_order_details",
                        arguments={"order_id": f"#W{i}"},
                        requestor="assistant",
                    )
                ],
            )
        )
        msgs.append(ToolMessage(id=cid, role="tool", content="X" * 300, requestor="assistant"))
    return msgs


def test_l0_roundtrip_is_identity():
    msgs = _history()
    view, event = t.compact_view(make_manager("L0", 10_000, 0.5), msgs)
    assert event is None
    assert view == msgs  # same objects, unchanged


def test_l2_masks_and_returns_valid_tau2_messages():
    msgs = _history()
    B = count_tokens(t.to_dicts(msgs)) - 50  # force a fire
    view, event = t.compact_view(make_manager("L2", B, 0.5), msgs)
    assert event is not None and event["policy"] == "L2"
    # every item is still a real tau2 message object
    assert all(isinstance(m, (UserMessage, AssistantMessage, ToolMessage)) for m in view)
    # at least one tool result is now a masked copy; the newest is untouched
    masked = [
        m for m in view if isinstance(m, ToolMessage) and m.content.startswith("[output hidden:")
    ]
    assert masked
    assert view[-1] is msgs[-1]  # newest tool result preserved verbatim (same object)
