"""`make reproduce` checks (spec §8): rebuilt budgets and replay equal the committed files."""

import json

from harness import reproduce


def budgets(B=100, created="2026-11-21T01:09:20+00:00"):
    return {
        "header": {
            "created_utc": created,
            "git_sha": "a" * 40,
            "git_dirty": False,
            "max_steps": 44,
            "tokenizer": "hf:Qwen/Qwen3-8B@b9",
        },
        "tasks": {"retail": {"5": {"B": B, "targets": {"0.3": 30}}}},
    }


def replay(rate=1.0, sha="a" * 40):
    return {
        "header": {"model_slug": "qwen3-8b", "git_sha": sha},
        "firing_threshold": 0.7,
        "results": {
            "no_refetch": {
                "0.3": {"pooled": {"firing_rate": rate, "request_any_before_first_fire": 0.9864}}
            }
        },
    }


def test_diff_names_the_paths_that_differ():
    assert reproduce.diff({"a": [1, {"b": 2}]}, {"a": [1, {"b": 2}]}) == []
    assert reproduce.diff({"a": [1, {"b": 2}]}, {"a": [1, {"b": 3}], "c": 0}) == [
        "/a[1]/b: 2 != 3",
        "/c: only in committed",
    ]
    assert reproduce.diff([1], [1, 2]) == [": [1] != [1, 2]"]


def test_budgets_ignore_build_time_and_commit_but_not_values():
    assert reproduce.compare_budgets(budgets(created="later"), budgets()) == []
    assert reproduce.compare_budgets(budgets(B=101), budgets()) == ["/tasks/retail/5/B: 101 != 100"]


def test_replay_ignores_the_budgets_commit_but_not_results():
    assert reproduce.compare_replay(replay(sha="b" * 40), replay()) == []
    assert reproduce.compare_replay(replay(rate=0.9), replay()) == [
        "/results/no_refetch/0.3/pooled/firing_rate: 0.9 != 1.0"
    ]


def test_cli(tmp_path, capsys):
    for name, obj in {
        "new.json": budgets(created="x"),
        "old.json": budgets(),
        "bad.json": budgets(B=7),
    }.items():
        (tmp_path / name).write_text(json.dumps(obj))
    assert reproduce.main(["budgets", str(tmp_path / "new.json"), str(tmp_path / "old.json")]) == 0
    assert reproduce.main(["budgets", str(tmp_path / "bad.json"), str(tmp_path / "old.json")]) == 1
    assert "/tasks/retail/5/B: 7 != 100" in capsys.readouterr().out
    for stem, csv_text in (("new", "a,b\n1,2\n"), ("old", "a,b\n1,2\n"), ("odd", "a,b\n1,3\n")):
        (tmp_path / f"{stem}.json").write_text(json.dumps(replay(sha=stem)))
        (tmp_path / f"{stem}.first_fire.csv").write_text(csv_text)
    assert reproduce.main(["replay", str(tmp_path / "new"), str(tmp_path / "old")]) == 0
    out = capsys.readouterr().out
    assert "firing 100.0%" in out and "request before first fire (any) 98.6%" in out
    assert reproduce.main(["replay", str(tmp_path / "odd"), str(tmp_path / "old")]) == 1
    assert "first_fire.csv differs" in capsys.readouterr().out
