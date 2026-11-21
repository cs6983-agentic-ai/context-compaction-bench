"""All 129 study tasks (spec §6.2, §6.6). Integration: τ² clone, no GPU or LLM, about a minute.
Run: uv run pytest -m integration tests/test_budgets_integration.py -v   (laptop or Delta)
"""
import pytest

pytestmark = pytest.mark.integration
pytest.importorskip("tau2")

from harness import budgets, tokens  # noqa: E402


@pytest.fixture(scope="module")
def study():
    tokens.reset()
    ids = budgets.study_task_ids()
    return ids, budgets.build_budgets(ids, "cl100k")


def test_task_list_and_step_cap(study):
    ids, b = study
    assert {d: len(v) for d, v in ids.items()} == {"airline": 26, "retail": 103}
    s = b["header"]["steps"]
    # measured 2026-11-20 on the pinned τ² reference trajectories (4 trials per task)
    assert (s["n"], s["p99"], s["max"], s["max_steps"]) == (516, 42.7, 51, 44)


def test_every_task_has_a_budget_above_its_preload(study):
    _, b = study
    for domain, rows in b["tasks"].items():
        for tid, row in rows.items():
            assert row["P"] < row["B"] < row["P"] + row["D_ref"], (domain, tid)
            assert len(row["D_trials"]) == 4, (domain, tid)
