"""The root scripts graders run first: score_eval.py (summary from saved records) and run_eval.py
(forwards to harness.run / harness.sweep). No GPU, no LLM, no network."""
import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PILOT = ROOT / "results/2026-11-24-pilot-qwen3.5-9b"
SEED1 = ROOT / "results/2026-11-25-core-qwen3.5-9b-seed1-dtai"


def _load(name):
    # Load by path under another name, because harness.evaluation.run_eval is a different module.
    spec = importlib.util.spec_from_file_location(f"root_{name}", ROOT / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


score_eval = _load("score_eval")


def _cells(name, s):
    f = score_eval.half_up
    return (name, s["episodes"], s["by_customer"], f(s["success"]), f(s["accuracy"]),
            f(s["missing"]), f(s["wrong_arg"]), f(s["time"]), f(s["tokens_k"]))


def test_pilot_l0_row():
    _, rows = score_eval.score(PILOT, echo=lambda *a: None)
    assert [n for n, _ in rows] == ["L0", "All"]
    assert _cells(*rows[0]) == ("L0", 20, 20, "70.0", "75.0", "8.8", "5.9", "154.1", "104.4")
    assert rows[0][1]["gold_writes"] == 34


def test_seed1_on_pilot_tasks():
    lines = []
    _, rows = score_eval.score(SEED1, tasks_from=PILOT, echo=lines.append)
    assert any("13 episodes excluded (A2 retail 5 seed 1)" in x for x in lines)
    assert any("247 episodes, 19 tasks" in x for x in lines)
    names = [n for n, _ in rows]
    assert names == ["L0"] + [f"L{p} r={r}" for p in range(1, 5) for r in (0.3, 0.5, 0.7)] + ["All"]
    by = dict(rows)
    assert {s["gold_writes"] for n, s in rows if n != "All"} == {33}
    assert _cells("L0", by["L0"])[:7] == ("L0", 19, 19, "68.4", "78.9", "9.1", "6.1")
    assert _cells("All", by["All"]) == ("All", 247, 224, "49.0", "61.7", "21.9", "17.7", "38.9",
                                        "107.3")


def test_half_up_rounding():
    assert score_eval.half_up(0.25) == "0.3"     # float format would give 0.2 (half-even)
    assert score_eval.half_up(None) == "-"


def test_out_under_results_is_refused():
    with pytest.raises(SystemExit):
        score_eval.main([str(PILOT), "--out", str(ROOT / "results/scratch")])


def test_tasks_from_missing_or_empty_exits(tmp_path, capsys):
    with pytest.raises(SystemExit) as e:
        score_eval.main([str(PILOT), "--tasks-from", str(tmp_path / "nope")])
    assert e.value.code not in (0, None)
    (tmp_path / "empty").mkdir()
    with pytest.raises(SystemExit) as e:
        score_eval.main([str(PILOT), "--tasks-from", str(tmp_path / "empty")])
    assert "has no episodes" in str(e.value.code)


def test_missing_exclusions_file_exits_cleanly(tmp_path):
    with pytest.raises(SystemExit) as e:
        score_eval.main([str(PILOT), "--exclusions", str(tmp_path / "nope.json")])
    assert "cannot read exclusions file" in str(e.value.code)


def test_regrade_into_out_matches_committed(tmp_path):
    pytest.importorskip("tau2")
    folder, rows = score_eval.score(PILOT, out=tmp_path, echo=lambda *a: None)
    assert folder == tmp_path / PILOT.name
    for name in ("episodes", "gold_writes", "leaves", "agent_writes"):
        assert (folder / "eval" / f"{name}.csv").read_bytes() == \
            (PILOT / "eval" / f"{name}.csv").read_bytes()
    assert _cells(*rows[0]) == ("L0", 20, 20, "70.0", "75.0", "8.8", "5.9", "154.1", "104.4")


# --- run_eval.py --------------------------------------------------------------------------------

@pytest.fixture
def forwarded(monkeypatch):
    pytest.importorskip("tau2")
    from harness import run, sweep

    calls = []
    monkeypatch.setattr(run, "main", lambda argv=None: calls.append(("run", argv)) or 0)
    monkeypatch.setattr(sweep, "main", lambda argv=None, **k: calls.append(("sweep", argv)) or 0)
    return _load("run_eval"), calls


def test_run_eval_one_condition_goes_to_harness_run(forwarded):
    mod, calls = forwarded
    argv = ["--study", "--domain", "airline", "--task", "7", "--policy", "L3", "--r", "0.5",
            "--seed", "2", "--model", "hosted_vllm/qwen3.5-9b",
            "--api-base", "http://127.0.0.1:8000/v1"]
    assert mod.main(argv) == 0
    assert calls == [("run", argv)]


def test_run_eval_manifest_goes_to_sweep_run(forwarded):
    mod, calls = forwarded
    argv = ["--manifest", "manifests/core-qwen3.5-9b.json", "--seeds", "1", "--out", "out/s",
            "--api-base", "http://127.0.0.1:8000/v1"]
    assert mod.main(argv) == 0
    assert calls == [("sweep", ["run", *argv])]


def test_run_eval_subcommand_passes_through(forwarded):
    mod, calls = forwarded
    argv = ["sweep", "list", "--manifest", "manifests/pilot-qwen3.5-9b.json"]
    mod.main(argv)
    assert calls == [("run", argv)]      # harness.run dispatches its own subcommands


def test_run_eval_parses_with_harness_run_parser():
    """The flags the README shows are harness.run's own (nothing is re-parsed here)."""
    pytest.importorskip("tau2")
    from harness.run import build_parser

    a = build_parser().parse_args(["--study", "--domain", "retail", "--task", "0",
                                   "--policy", "L2", "--r", "0.3", "--seed", "1"])
    assert (a.domain, a.task, a.policy, a.r, a.seed, a.study) == ("retail", "0", "L2", 0.3, 1, True)
