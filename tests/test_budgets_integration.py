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


def test_replay_with_the_stateful_L1(study):
    """Needs the stateful context manager (P1b part A): later rounds depend on r."""
    from harness import replay

    _, b = study
    small = {
        "header": b["header"],
        "tasks": {d: dict(list(rows.items())[:3]) for d, rows in b["tasks"].items()},
    }
    report, rows = replay.replay_all(small)
    res = report["results"]["no_refetch"]
    assert res["0.5"]["pooled"]["episodes"] == 24
    assert res["0.3"]["pooled"]["firing_rate"] == res["0.7"]["pooled"]["firing_rate"]
    assert res["0.3"]["pooled"]["rounds_mean"] <= res["0.7"]["pooled"]["rounds_mean"]
    assert rows
