"""python -m harness.budgets writes budgets/<model-slug>.json from a clean tree."""

import json

import pytest

pytest.importorskip("tau2")

from harness import budgets, tokens  # noqa: E402


@pytest.fixture(autouse=True)
def _one_task(monkeypatch):
    tokens.reset()
    monkeypatch.setattr(budgets, "study_task_ids", lambda: {"retail": ["0"]})
    yield
    tokens.reset()


def test_cli_writes_the_budgets_file(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(budgets.gitstamp, "stamp", lambda: {"sha": "f" * 40, "dirty": False})
    out = tmp_path / "budgets" / "cl100k.json"
    budgets.main(["--tokenizer", "cl100k", "--out", str(out)])
    b = json.loads(out.read_text())
    assert b["header"]["model_slug"] == "cl100k" and b["header"]["git_sha"] == "f" * 40
    assert list(b["tasks"]["retail"]) == ["0"]
    assert "max_steps" in capsys.readouterr().out


def test_cli_refuses_a_dirty_tree(tmp_path, monkeypatch):
    monkeypatch.setattr(budgets.gitstamp, "stamp", lambda: {"sha": "f" * 40, "dirty": True})
    with pytest.raises(SystemExit, match="dirty"):
        budgets.main(["--tokenizer", "cl100k", "--out", str(tmp_path / "b.json")])
    budgets.main(["--tokenizer", "cl100k", "--out", str(tmp_path / "b.json"), "--allow-dirty"])
    assert json.loads((tmp_path / "b.json").read_text())["header"]["git_dirty"] is True
