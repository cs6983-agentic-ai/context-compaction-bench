"""Code-version stamp on derived outputs (review 2026-11-27, fp4-35k.4): run_eval's
eval/exclusions.json and the analysis scope.json record the git commit that produced them,
whether the tracked tree was dirty, and (short) which files were. Outside a git checkout, or
without git, every field is null and nothing crashes."""

import json
import subprocess

import pytest

from harness import gitstamp

SHA = "0123456789abcdef0123456789abcdef01234567"


def fake_git(outputs: dict):
    """A subprocess.run stand-in: outputs maps the git subcommand to stdout or an exception."""
    calls = []

    def run(cmd, **kw):
        calls.append(cmd)
        assert cmd[0] == "git"
        out = outputs[cmd[1]]
        if isinstance(out, BaseException):
            raise out
        return subprocess.CompletedProcess(cmd, 0, stdout=out, stderr="")

    run.calls = calls
    return run


def test_clean_tree():
    run = fake_git({"rev-parse": SHA + "\n", "status": ""})
    assert gitstamp.stamp(run=run) == {"sha": SHA, "dirty": False, "dirty_files": []}
    status = [c for c in run.calls if c[1] == "status"][0]
    assert "--untracked-files=no" in status  # untracked scratch files do not count


def test_dirty_tree_lists_the_files():
    run = fake_git({"rev-parse": SHA, "status": " M harness/sweep.py\nM  analysis/x.py\n"})
    assert gitstamp.stamp(run=run) == {
        "sha": SHA,
        "dirty": True,
        "dirty_files": ["harness/sweep.py", "analysis/x.py"],
    }


def test_long_dirty_list_is_cut_short():
    status = "".join(f" M f{i}.py\n" for i in range(30))
    got = gitstamp.stamp(run=fake_git({"rev-parse": SHA, "status": status}), max_files=5)
    assert got["dirty"] is True
    assert got["dirty_files"] == ["f0.py", "f1.py", "f2.py", "f3.py", "f4.py", "... +25 more"]


def test_renamed_file_keeps_the_new_path():
    got = gitstamp.stamp(run=fake_git({"rev-parse": SHA, "status": "R  old.py -> new.py\n"}))
    assert got["dirty_files"] == ["new.py"]


@pytest.mark.parametrize(
    "error",
    [
        subprocess.CalledProcessError(128, ["git"], stderr="fatal: not a git repository"),
        FileNotFoundError("git"),
    ],
)
def test_not_a_git_repo_records_null(error):
    got = gitstamp.stamp(run=fake_git({"rev-parse": error, "status": error}))
    assert got == {"sha": None, "dirty": None, "dirty_files": None}


def test_real_checkout_or_plain_directory(tmp_path):
    """No mock: this repo gives a 40-hex sha; a plain temp directory gives nulls."""
    here = gitstamp.stamp()
    assert set(here) == {"sha", "dirty", "dirty_files"}
    assert here["sha"] is None or len(here["sha"]) == 40
    assert gitstamp.stamp(root=tmp_path) == {"sha": None, "dirty": None, "dirty_files": None}


FAKE = {"sha": SHA, "dirty": False, "dirty_files": []}


def test_run_eval_stamps_exclusions_json(tmp_path, monkeypatch):
    pytest.importorskip("tau2")
    from harness import episode, tokens
    from harness.evaluation import run_eval
    from tests.run_eval_fakes import build_run
    from tests.test_run_eval import NOOP

    build_run(tmp_path)
    monkeypatch.setattr(gitstamp, "stamp", lambda **kw: FAKE)
    monkeypatch.setattr(episode, "NOOP_GOLD", NOOP)
    run_eval._TASKS.clear()
    try:
        assert run_eval.main(["--run", str(tmp_path)]) == 0
    finally:
        run_eval._TASKS.clear()
        tokens.reset()
    rec = json.loads((tmp_path / "eval" / "exclusions.json").read_text())
    assert rec["git"] == FAKE
    # the existing fields are unchanged
    assert {
        "source",
        "sha256",
        "exclusions",
        "n_excluded_episodes",
        "excluded_episodes",
        "n_excluded_gold_writes",
    } <= set(rec)


def test_analysis_stamps_scope_json(tmp_path, monkeypatch):
    from tests.test_study_scope import _run, _seed_folders, _xfile

    monkeypatch.setattr(gitstamp, "stamp", lambda **kw: FAKE)
    runs = _seed_folders(tmp_path)
    out = tmp_path / "merged"
    assert _run(runs, out, exclusions=_xfile(tmp_path, [])) == 0
    scope = json.loads((out / "scope.json").read_text())
    assert scope["git"] == FAKE
    assert scope["variant"] == "primary" and scope["seeds_used"] == [1, 2]
