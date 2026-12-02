"""tau2_adapter knows both domains' WRITE tools, and reads that fail raise."""

import pytest

pytest.importorskip("tau2")

from harness import tau2_adapter as t  # noqa: E402


@pytest.mark.parametrize("domain", ["airline", "retail"])
def test_write_tools_match_tau2_tool_types(domain):
    env = t.fresh_environment(domain)
    from_tau2 = {name for name in env.tools.tools if t.tool_type(env, name) == "write"}
    assert t.WRITE_TOOLS[domain] == from_tau2


def test_airline_gold_writes():
    task = t.load_task("airline", "7")
    names = [w["name"] for w in t.gold_writes(task, "airline")]
    assert names and set(names) <= t.WRITE_TOOLS["airline"]


def test_tool_type_of_reads():
    env = t.fresh_environment("retail")
    assert t.tool_type(env, "get_order_details") == "read"
    assert t.tool_type(env, "cancel_pending_order") == "write"


def test_failing_read_raises():
    env = t.fresh_environment("retail")
    with pytest.raises(ValueError, match="Order not found"):
        t.read_tool_output(env, "get_order_details", {"order_id": "#9502126"})
