"""The study's task list (spec §6.5, FP2 §2.2): 26 airline + 103 retail tasks,
49 + 174 effective gold writes. Pinned so τ² data drift fails loudly."""

import pytest

pytest.importorskip("tau2")

from harness import tau2_adapter as t  # noqa: E402
from harness.episode import (  # noqa: E402
    EXCLUDED_GOLD,
    NOOP_GOLD,
    effective_gold_writes,
    excluded_tools,
    noop_tools,
    task_ids,
)

AIRLINE = [
    "7",
    "8",
    "11",
    "12",
    "14",
    "15",
    "16",
    "17",
    "18",
    "19",
    "20",
    "21",
    "22",
    "23",
    "24",
    "25",
    "29",
    "30",
    "32",
    "33",
    "35",
    "37",
    "39",
    "40",
    "42",
    "44",
]
RETAIL_WITHOUT_WRITES = {10, 12, 24, 25, 50, 57, 62, 65, 67, 68}
RETAIL = [str(i) for i in range(114) if i not in RETAIL_WITHOUT_WRITES | {105}]


def test_airline_task_list():
    assert task_ids("airline") == AIRLINE


def test_retail_task_list():
    ids = task_ids("retail")
    assert ids == RETAIL
    assert len(ids) == 103 and "105" not in ids and "64" in ids


@pytest.mark.parametrize("domain,n", [("airline", 49), ("retail", 174)])
def test_effective_write_counts(domain, n):
    total = sum(
        len(effective_gold_writes(domain, t.load_task(domain, tid))) for tid in task_ids(domain)
    )
    assert total == n


def test_exclusions():
    assert excluded_tools("retail", "105") == t.WRITE_TOOLS["retail"]
    assert excluded_tools("retail", "64") == {"exchange_delivered_order_items"}
    assert excluded_tools("retail", "0") == set()
    names = [w["name"] for w in effective_gold_writes("retail", t.load_task("retail", "64"))]
    assert names == ["modify_pending_order_items"]
    assert noop_tools("retail", 110) == {"modify_user_address"}
    assert all(reason for reason in {**EXCLUDED_GOLD, **NOOP_GOLD}.values())
