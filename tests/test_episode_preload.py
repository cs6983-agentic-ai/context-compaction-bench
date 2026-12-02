"""Account preloads (FP2 §2.2, spec §6.5): airline = profile + every reservation;
retail = profile + each order followed by that order's products (deduplicated within
the order). READ tools only, no identity lookups, outputs equal the live reads.
Read-only, no LLM calls."""

import pytest

pytest.importorskip("tau2")

from tau2.data_model.message import AssistantMessage, ToolCall, ToolMessage  # noqa: E402

from harness import tau2_adapter as t  # noqa: E402
from harness.episode import (  # noqa: E402
    GREETING,
    _resolve_user_id,
    assert_preload_matches,
    build_preload,
    select_tasks,
    task_ids,
)


def _calls(preload):
    return [
        (m.tool_calls[0].name, m.tool_calls[0].arguments)
        for m in preload
        if isinstance(m, AssistantMessage) and m.tool_calls
    ]


def test_retail_preload_matches_live_reads():
    task = t.load_task("retail", "0")
    env = t.fresh_environment("retail")
    preload = build_preload("retail", task, env)
    assert_preload_matches(preload, t.fresh_environment("retail"))  # raises on any mismatch
    assert any(isinstance(m, ToolMessage) for m in preload)
    assert preload[-1].content == GREETING and not preload[-1].tool_calls


def test_airline_preload_is_profile_then_every_reservation():
    task = t.load_task("airline", "7")  # gold names reservations only, no user_id
    env = t.fresh_environment("airline")
    preload = build_preload("airline", task, env)
    assert_preload_matches(preload, t.fresh_environment("airline"))
    user = t.read_tool_object(env, "get_user_details", user_id="daiki_muller_1116")
    assert _calls(preload) == [("get_user_details", {"user_id": "daiki_muller_1116"})] + [
        ("get_reservation_details", {"reservation_id": r}) for r in user.reservations
    ]
    assert preload[-1].content == GREETING


def test_retail_products_follow_each_order_once_per_order():
    # sofia_hernandez_5364 has a product in two orders and a product twice in one order.
    task = t.load_task("retail", "23")
    env = t.fresh_environment("retail")
    calls = _calls(build_preload("retail", task, env))
    assert calls[0] == ("get_user_details", {"user_id": "sofia_hernandez_5364"})
    user = t.read_tool_object(env, "get_user_details", user_id="sofia_hernandez_5364")
    expected = [calls[0]]
    for order_id in user.orders:
        expected.append(("get_order_details", {"order_id": order_id}))
        items = t.read_tool_object(env, "get_order_details", order_id=order_id).items
        expected += [
            ("get_product_details", {"product_id": p})
            for p in dict.fromkeys(i.product_id for i in items)
        ]
    assert calls == expected
    products = [a["product_id"] for name, a in calls if name == "get_product_details"]
    assert len(products) > len(set(products))  # repeated across orders, by design


def test_no_identity_lookups_in_any_preload():
    for domain in ("airline", "retail"):
        for tid in task_ids(domain)[:5]:
            names = {
                n
                for n, _ in _calls(
                    build_preload(domain, t.load_task(domain, tid), t.fresh_environment(domain))
                )
            }
            assert not names & {"find_user_id_by_name_zip", "find_user_id_by_email"}


def test_resolver_skips_orders_that_do_not_exist():
    env = t.fresh_environment("retail")
    for tid in ("46", "47"):  # gold looks up #9502126, which doesn't exist
        assert _resolve_user_id(t.load_task("retail", tid), env) == "daiki_johnson_9523"


@pytest.mark.parametrize("domain", ["airline", "retail"])
def test_every_study_task_resolves(domain):
    env = t.fresh_environment(domain)
    for tid in task_ids(domain):
        assert _resolve_user_id(t.load_task(domain, tid), env)


def test_preload_with_a_write_call_is_rejected():
    env = t.fresh_environment("retail")
    args = {"order_id": "#W2378156", "reason": "no longer needed"}
    bad = [
        AssistantMessage(
            role="assistant",
            content=None,
            tool_calls=[
                ToolCall(
                    id="pre_1", name="cancel_pending_order", arguments=args, requestor="assistant"
                )
            ],
        ),
        ToolMessage(id="pre_1", role="tool", content="{}", requestor="assistant"),
    ]
    with pytest.raises(AssertionError, match="not READ"):
        assert_preload_matches(bad, env)


def test_select_tasks_without_user_filter_is_the_study_list():
    assert select_tasks("retail", 500, distinct_users=False) == task_ids("retail")
