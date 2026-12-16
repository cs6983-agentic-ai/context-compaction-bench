"""run_one takes B, the target and the step cap from the budgets file (defect 5)."""

import json

import pytest

pytest.importorskip("tau2")

from harness import budgets, episode, tokens  # noqa: E402
from harness.config import RunConfig  # noqa: E402


@pytest.fixture(autouse=True)
def _default_tokenizer():
    tokens.reset()
    yield
    tokens.reset()


@pytest.fixture
def fake_episode(monkeypatch):
    seen = {}

    real_make_manager = episode.make_manager

    def fake_make_manager(policy, trigger_budget_B, r, **kwargs):
        seen.update(policy=policy, B=trigger_budget_B, r=r)
        return real_make_manager(policy, trigger_budget_B, r, **kwargs)

    def fake_run_episode(
        domain,
        task,
        model,
        user_model,
        seed,
        manager,
        trace=None,
        agent_args=None,
        user_args=None,
        max_steps=None,
    ):
        seen["max_steps"] = max_steps
        return {"messages": [], "agent_writes": [], "reward": 0.0, "termination": "agent_stop"}

    monkeypatch.setattr(episode, "make_manager", fake_make_manager)
    monkeypatch.setattr(episode.t, "run_episode", fake_run_episode)
    return seen


@pytest.fixture(scope="module")
def budgets_file(tmp_path_factory):
    tokens.reset()
    b = budgets.build_budgets({"retail": ["0"]}, "cl100k")
    b["header"]["max_steps"] = 37  # distinguishable from any default
    b["tasks"]["retail"]["0"]["B"] = 12_345  # proves B comes from the file, not a recount
    b["tasks"]["retail"]["0"]["targets"]["0.5"] = 6_172
    p = tmp_path_factory.mktemp("budgets") / "cl100k.json"
    p.write_text(json.dumps(b))
    return p


def test_run_one_reads_B_target_and_cap_from_the_file(fake_episode, budgets_file, tmp_path):
    cfg = RunConfig(
        task_id="0", policy="L1", r=0.5, budgets_file=str(budgets_file), out_dir=str(tmp_path)
    )
    summary = episode.run_one(cfg)
    assert fake_episode == {"policy": "L1", "B": 12_345, "r": 0.5, "max_steps": 37}
    assert (summary["B"], summary["target"], summary["max_steps"]) == (12_345, 6_172, 37)
    assert summary["budget_source"] == f"file:{budgets_file}"


def test_explicit_max_steps_overrides_the_file(fake_episode, budgets_file, tmp_path):
    cfg = RunConfig(
        task_id="0", budgets_file=str(budgets_file), max_steps=50, out_dir=str(tmp_path)
    )
    assert episode.run_one(cfg)["max_steps"] == 50 and fake_episode["max_steps"] == 50


def test_file_from_another_tokenizer_is_refused(fake_episode, budgets_file, tmp_path):
    b = json.loads(budgets_file.read_text())
    b["header"]["tokenizer_sha256"] = "0" * 64
    other = tmp_path / "other.json"
    other.write_text(json.dumps(b))
    with pytest.raises(budgets.BudgetMismatch, match="tokenizer"):
        episode.run_one(RunConfig(task_id="0", budgets_file=str(other), out_dir=str(tmp_path)))


def test_file_from_another_preload_is_refused(fake_episode, budgets_file, tmp_path):
    b = json.loads(budgets_file.read_text())
    b["tasks"]["retail"]["0"]["preload_sha256"] = "0" * 64
    other = tmp_path / "other.json"
    other.write_text(json.dumps(b))
    with pytest.raises(budgets.BudgetMismatch, match="preload"):
        episode.run_one(RunConfig(task_id="0", budgets_file=str(other), out_dir=str(tmp_path)))


def test_without_a_file_the_task_budget_is_computed(fake_episode, tmp_path):
    summary = episode.run_one(RunConfig(task_id="0", max_steps=40, out_dir=str(tmp_path)))
    assert summary["budget_source"] == "computed"
    assert summary["B"] == budgets.task_record("retail", "0")["B"] == fake_episode["B"]
    assert summary["max_steps"] == 40
