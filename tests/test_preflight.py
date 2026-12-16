"""Preflight (spec §6.5): per-task checks, the overflow check, the τ² clone check and
the sweep's refusal without a passing report. Read-only τ², no LLM calls."""

import json
import subprocess

import pytest

pytest.importorskip("tau2")

from harness import preflight  # noqa: E402
from harness import tau2_adapter as t  # noqa: E402
from harness.config import TAU2_SHA  # noqa: E402


@pytest.mark.parametrize("domain,tid", [("airline", "7"), ("retail", "64"), ("retail", "110")])
def test_check_task_passes(domain, tid):
    row = preflight.check_task(domain, t.load_task(domain, tid))
    assert row["errors"] == []
    assert (row["gold_reward"], row["preload_reward"]) == (1.0, 0.0)
    assert row["P"] > 0 and row["n_preload_calls"] >= 1


def test_check_task_reports_a_failing_gold_write(monkeypatch):
    monkeypatch.setattr(preflight, "excluded_tools", lambda domain, tid: set())
    row = preflight.check_task("retail", t.load_task("retail", "64"))
    assert len(row["errors"]) == 1
    assert row["errors"][0].startswith("gold: GoldReplayError")
    assert "Non-delivered order cannot be exchanged" in row["errors"][0]


def test_overflow_check_uses_d_ref(monkeypatch):
    monkeypatch.setattr(preflight.budgets, "d_ref", lambda domain, tid: {"1": 1000, "2": 3000}[tid])
    rows = [
        {"domain": "retail", "task_id": "1", "P": 20_000},
        {"domain": "retail", "task_id": "2", "P": 10_000},
        {"domain": "retail", "task_id": "3", "errors": ["preload: failed"]},
    ]
    out = preflight.overflow_check(rows, {"retail": 5_000})
    assert [w["task_id"] for w in out["worst"]] == ["1", "2"]
    assert out["max_total"] == 20_000 + 5_000 + 2 * 1000
    assert out["max_P"]["task_id"] == "1"
    assert out["ok"] and out["decision"] is None and out["headroom"] == 40_960 - 27_000


def test_overflow_check_blocks_and_asks_the_user(monkeypatch):
    monkeypatch.setattr(preflight.budgets, "d_ref", lambda domain, tid: 8_000)
    out = preflight.overflow_check(
        [{"domain": "retail", "task_id": "1", "P": 20_000}], {"retail": 5_000}
    )
    assert not out["ok"] and "ask the user" in out["decision"]


def test_check_clone_accepts_the_pinned_clone():
    assert preflight.check_clone() == []


def test_check_clone_flags_wrong_sha_and_modified_files(tmp_path):
    def git(*args):
        subprocess.run(
            ["git", "-c", "user.email=t@t", "-c", "user.name=t", *args],
            cwd=tmp_path,
            check=True,
            capture_output=True,
        )

    git("init", "-q")
    (tmp_path / "f.txt").write_text("a")
    git("add", "f.txt")
    git("commit", "-q", "-m", "x")
    (tmp_path / "f.txt").write_text("b")
    (tmp_path / "untracked.txt").write_text("ignored")
    errors = preflight.check_clone(tmp_path)
    assert len(errors) == 2
    assert f"expected {TAU2_SHA}" in errors[0]
    assert "modified tracked files" in errors[1] and "f.txt" in errors[1]
    assert "untracked" not in errors[1]


def test_require_preflight(tmp_path):
    path = tmp_path / "preflight.json"
    with pytest.raises(SystemExit, match="not found"):
        preflight.require_preflight(path)
    path.write_text(json.dumps({"ok": False, "errors": ["retail 64 gold: boom"]}))
    with pytest.raises(SystemExit, match="boom"):
        preflight.require_preflight(path)
    path.write_text(json.dumps({"ok": True, "tau2_sha": "0" * 40, "tokenizer": "cl100k"}))
    with pytest.raises(SystemExit, match="expected"):
        preflight.require_preflight(path)
    path.write_text(json.dumps({"ok": True, "tau2_sha": TAU2_SHA, "tokenizer": "cl100k"}))
    assert preflight.require_preflight(path, tokenizer="cl100k")["ok"]
    with pytest.raises(SystemExit, match="tokenizer"):
        preflight.require_preflight(path, tokenizer="hf:Qwen/Qwen3.5-9B@abc")


def test_main_writes_the_report(monkeypatch, tmp_path):
    seen = {}
    monkeypatch.setattr(
        preflight.tokens, "configure", lambda spec: seen.setdefault("spec", spec), raising=False
    )
    monkeypatch.setattr(
        preflight,
        "run_preflight",
        lambda: {
            "ok": True,
            "seconds": 0.1,
            "counts": {},
            "errors": [],
            "overflow": {
                "max_total": 1,
                "window": 40_960,
                "headroom": 40_959,
                "worst": [{"domain": "retail", "task_id": "1"}],
            },
        },
    )
    out = tmp_path / "p.json"
    assert preflight.main(["--out", str(out)]) == 0
    assert seen["spec"] == "cl100k"
    assert json.loads(out.read_text())["tokenizer"] == "cl100k"


@pytest.mark.integration
def test_preflight_passes_on_all_129_tasks(monkeypatch):
    """~45 s: the full preflight with a fixed D_ref (the real one is checked by the CLI)."""
    monkeypatch.setattr(preflight.budgets, "d_ref", lambda domain, tid: 3_000)
    report = preflight.run_preflight()
    assert report["errors"] == []
    assert report["ok"] and len(report["tasks"]) == 129
    assert report["counts"] == preflight.EXPECTED
