import pytest

pytest.importorskip("tau2")

from harness import tau2_adapter as t  # noqa: E402
from harness.episode import _resolve_user_id, select_tasks  # noqa: E402


def test_select_tasks_have_gold_writes_and_distinct_users():
    ids = select_tasks("retail", 3)
    assert len(ids) == 3
    users = set()
    for tid in ids:
        task = t.load_task("retail", tid)
        assert t.gold_writes(task, "retail")
        users.add(_resolve_user_id(task, t.fresh_environment("retail")))
    assert len(users) == 3
