"""Sweep CLI (spec §6.8, §8): list, run (guards, run.json, attempts.csv, exit code), collect,
profile. Fake run_one and trace rules."""

import csv
import json
import pathlib

import pytest

pytest.importorskip("tau2")

from harness import sweep  # noqa: E402
from harness.config import TAU2_SHA  # noqa: E402
from tests.sweep_fakes import FakeRunOne, patch_trace  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
CORE = ROOT / "manifests" / "core-qwen3.5-9b.json"
SERVED = lambda base: ["qwen3.5-9b"]  # noqa: E731


@pytest.fixture
def env(tmp_path, monkeypatch):
    """A copy of core-qwen3.5-9b whose preflight report passes, fake trace rules, cl100k in
    place of the Qwen tokenizer (no HF download), and run keys k1, k2, ..."""
    patch_trace(monkeypatch)
    configured, real = [], sweep.tokens.configure
    monkeypatch.setattr(
        sweep.tokens, "configure", lambda spec: configured.append(spec) or real("cl100k")
    )
    keys = iter(f"k{i}" for i in range(1, 10))
    monkeypatch.setattr(sweep.runlog, "run_key", lambda: next(keys))
    for k in ("SLURM_JOB_PARTITION", "SLURM_ARRAY_JOB_ID", "SLURM_JOB_ID"):
        monkeypatch.delenv(k, raising=False)
    pre = tmp_path / "preflight.json"
    pre.write_text(json.dumps({"ok": True, "tau2_sha": TAU2_SHA, "tokenizer": "qwen3.5-9b"}))
    m = json.loads(CORE.read_text())
    m["preflight"] = str(pre)
    manifest = tmp_path / "m.json"
    manifest.write_text(json.dumps(m))
    server = tmp_path / "server.json"
    server.write_text(
        json.dumps(
            {
                "hf_repo": "Qwen/Qwen3.5-9B",
                "revision": m["agent"]["revision"],
                "vllm": "0.17.1",
                "gpu": "NVIDIA A40",
            }
        )
    )
    out = tmp_path / "out"
    base = [
        "run",
        "--manifest",
        str(manifest),
        "--out",
        str(out),
        "--api-base",
        "http://x/v1",
        "--seeds",
        "1",
        "--limit",
        "3",
        "--workers",
        "2",
        "--server-info",
        str(server),
    ]
    return {
        "manifest": manifest,
        "out": out,
        "base": base,
        "configured": configured,
        "preflight": pre,
    }


def test_list_prints_every_episode_id(capsys):
    assert sweep.main(["list", "--manifest", str(CORE)]) == 0
    ids = capsys.readouterr().out.split()
    assert len(ids) == 5031 and ids[0] == "airline_7_L0_r1.0_s1"
    sweep.main(["list", "--manifest", str(CORE), "--seeds", "1", "--shard", "0/10"])
    assert len(capsys.readouterr().out.split()) == 13 * 13


def test_profile(capsys):
    assert sweep.main(["profile", "--manifest", str(CORE)]) == 0
    assert capsys.readouterr().out.strip() == "qwen3.5-9b"


def test_run_writes_run_json_and_attempts(env):
    fake = FakeRunOne()
    assert sweep.main(env["base"] + ["--label", "seed1"], run_fn=fake, list_models=SERVED) == 0
    assert len(fake.calls) == 3 and env["configured"] == ["qwen3.5-9b"]
    rec = json.loads((env["out"] / "runs" / "k1" / "run.json").read_text())
    assert rec["status"] == "finished" and rec["end_utc"] and rec["label"] == "seed1"
    assert rec["counts"]["done"] == 3 and rec["counts"]["specs"] == 3
    assert rec["selection"] == {
        "seeds": [1],
        "shard": "0/1",
        "limit": 3,
        "episodes": 3,
        "first": "airline_7_L0_r1.0_s1",
        "last": "airline_7_L1_r0.5_s1",
    }
    assert rec["server"]["vllm"] == "0.17.1" and rec["versions"]["vllm"] == "0.17.1"
    assert rec["charge_factor"] == 0.0 and rec["su_used"] == 0.0
    assert rec["manifest"]["sha256"] == sweep.sha256_file(env["manifest"])
    rows = list(csv.DictReader(open(env["out"] / "runs" / "k1" / "attempts.csv")))
    assert [r["status"] for r in rows] == ["done"] * 3


def test_rerun_resumes_and_records_a_new_invocation(env):
    sweep.main(env["base"], run_fn=FakeRunOne(), list_models=SERVED)
    fake = FakeRunOne()
    assert sweep.main(env["base"], run_fn=fake, list_models=SERVED) == 0
    assert fake.calls == []
    rec = json.loads((env["out"] / "runs" / "k2" / "run.json").read_text())
    assert rec["counts"]["already_done"] == 3


def test_run_reports_timeouts(env, capsys):
    eid = "airline_7_L0_r1.0_s1"
    assert sweep.main(env["base"], run_fn=FakeRunOne({eid: ["timeout"]}), list_models=SERVED) == 0
    out = capsys.readouterr().out
    assert "1 wall-clock timeout" in out and "0 left" in out
    rec = json.loads((env["out"] / "runs" / "k1" / "run.json").read_text())
    assert rec["counts"]["timeout"] == 1 and rec["counts"]["done"] == 2


def test_run_exits_1_when_episodes_remain(env):
    eid = "airline_7_L0_r1.0_s1"
    assert sweep.main(env["base"], run_fn=FakeRunOne({eid: ["partial"]}), list_models=SERVED) == 1


def test_clean_time_limit_stop_exits_0_and_says_what_is_left(env, capsys):
    # fp4-1ey.8: a shard that stops starting episodes at --stop-after did its job; exit 1 is
    # kept for real failures (sweep.sbatch runs under `set -e`).
    argv = env["base"] + ["--billed-since", "1", "--stop-after", "10"]  # long past
    fake = FakeRunOne()
    assert sweep.main(argv, run_fn=fake, list_models=SERVED) == 0
    assert fake.calls == []
    out = capsys.readouterr().out
    assert "stopped: stop-after" in out and "3 left: 3 not started" in out
    assert "0 failed" in out


@pytest.mark.parametrize(
    "counts, code",
    [
        (
            {
                "specs": 3,
                "already_done": 1,
                "done": 2,
                "timeout": 0,
                "skipped": 0,
                "exception": 0,
                "incomplete": 0,
                "retryable": 0,
                "stop_reason": None,
            },
            0,
        ),
        (
            {
                "specs": 3,
                "already_done": 0,
                "done": 1,
                "timeout": 1,
                "skipped": 1,
                "exception": 0,
                "incomplete": 0,
                "retryable": 0,
                "stop_reason": "stop-after",
            },
            0,
        ),
        (
            {
                "specs": 3,
                "already_done": 0,
                "done": 1,
                "timeout": 0,
                "skipped": 1,
                "exception": 1,
                "incomplete": 0,
                "retryable": 0,
                "stop_reason": "stop-after",
            },
            1,
        ),
        (
            {
                "specs": 3,
                "already_done": 0,
                "done": 0,
                "timeout": 0,
                "skipped": 0,
                "exception": 0,
                "incomplete": 0,
                "retryable": 3,
                "stop_reason": None,
            },
            1,
        ),
        (
            {
                "specs": 6,
                "already_done": 0,
                "done": 0,
                "timeout": 0,
                "skipped": 1,
                "exception": 5,
                "incomplete": 0,
                "retryable": 0,
                "stop_reason": "5 consecutive failures",
            },
            1,
        ),
        # exhausted and locked episodes are not failures
        (
            {
                "specs": 3,
                "already_done": 1,
                "done": 0,
                "timeout": 0,
                "skipped": 0,
                "exception": 0,
                "incomplete": 0,
                "retryable": 0,
                "exhausted": 1,
                "locked": 1,
                "stop_reason": None,
            },
            0,
        ),
    ],
)
def test_exit_code(counts, code):
    assert sweep.exit_code(counts) == code


def test_run_refuses_without_preflight(env):
    env["preflight"].unlink()
    with pytest.raises(SystemExit, match="not found"):
        sweep.main(env["base"], run_fn=FakeRunOne(), list_models=SERVED)
    assert not env["out"].exists()


def test_run_refuses_a_server_with_another_revision(env, tmp_path):
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"hf_repo": "Qwen/Qwen3.5-9B", "revision": "f" * 40}))
    argv = env["base"][:-1] + [str(bad)]
    with pytest.raises(SystemExit, match="revision"):
        sweep.main(argv, run_fn=FakeRunOne(), list_models=SERVED)


def test_interrupt_marks_the_run_terminated(env):
    fake = FakeRunOne({"airline_7_L0_r1.0_s1": ["interrupt"]})
    with pytest.raises(KeyboardInterrupt):
        sweep.main(env["base"] + ["--workers", "1"], run_fn=fake, list_models=SERVED)
    rec = json.loads((env["out"] / "runs" / "k1" / "run.json").read_text())
    assert rec["status"] == "terminated" and rec["end_utc"]


def test_local_model_override(env):
    argv = [a for a in env["base"]] + ["--model", "hosted_vllm/qwen2.5:7b"]
    fake = FakeRunOne()
    assert sweep.main(argv, run_fn=fake, list_models=lambda b: ["qwen2.5:7b"]) == 0
    rec = json.loads((env["out"] / "runs" / "k1" / "run.json").read_text())
    assert rec["models"]["overrides"] == {
        "model": "hosted_vllm/qwen2.5:7b",
        "user_model": "hosted_vllm/qwen2.5:7b",
    }


def test_collect_merges_and_reports_progress(env, capsys):
    sweep.main(env["base"], run_fn=FakeRunOne(), list_models=SERVED)
    assert (
        sweep.main(["collect", "--out", str(env["out"]), "--manifest", str(env["manifest"])]) == 0
    )
    index = json.loads((env["out"] / "run.json").read_text())
    assert index["progress"]["1"] == {"done": 3, "total": 1677}
    assert index["progress"]["2"] == {"done": 0, "total": 1677}
    assert index["attempts"] == 3 and (env["out"] / "attempts.csv").exists()
    assert index["u14_exhausted"] == []
    assert "seed 1: 3/1677" in capsys.readouterr().out


def test_run_quiets_logs_before_the_first_episode(env, monkeypatch):
    calls = []
    monkeypatch.setattr(sweep, "quiet_logs", lambda: calls.append("quiet"))
    fake = FakeRunOne()
    real = fake.__call__
    sweep.main(
        env["base"], run_fn=lambda cfg: calls.append("episode") or real(cfg), list_models=SERVED
    )
    assert calls[0] == "quiet" and calls.count("episode") == 3


def test_workers_are_clamped_to_tau2s_connection_pool(env, monkeypatch, capsys):
    # τ²'s llm_utils gives LiteLLM one httpx client with max_connections=10: more workers
    # than that would queue on the pool, not on the server.
    seen = {}
    real = sweep.run_shard
    monkeypatch.setattr(sweep, "run_shard", lambda *a, **kw: seen.update(kw) or real(*a, **kw))
    argv = env["base"] + ["--workers", "16"]
    assert sweep.main(argv, run_fn=FakeRunOne(), list_models=SERVED) == 0
    assert seen["workers"] == sweep.TAU2_POOL_CAP == 10
    assert json.loads((env["out"] / "runs" / "k1" / "run.json").read_text())["workers"] == 10
    assert "--workers 16" in capsys.readouterr().err


def test_run_health_checks_the_served_endpoint(env, monkeypatch):
    seen, probes = {}, []
    real = sweep.run_shard
    monkeypatch.setattr(sweep, "run_shard", lambda *a, **kw: seen.update(kw) or real(*a, **kw))
    monkeypatch.setattr(
        sweep, "server_responds", lambda base, model, timeout: probes.append((base, model)) or True
    )
    sweep.main(env["base"], run_fn=FakeRunOne(), list_models=SERVED)
    assert seen["health"]() is True
    assert probes == [("http://x/v1", "hosted_vllm/qwen3.5-9b")]  # agent = user: one probe


# --------------------------------------------------------------------------- #
# fp4-1ey.9 #3 STOP_AFTER from the job's time limit, #8 check before vLLM starts, #4 U14 list
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "text, secs",
    [
        ("1-02:03:04", 93784),
        ("02:00:00", 7200),
        ("5:59:30", 21570),
        ("45:10", 2710),
        ("59", 59),
        ("UNLIMITED", None),
        ("INVALID", None),
        ("NOT_SET", None),
        ("", None),
    ],
)
def test_parse_slurm_duration(text, secs):
    assert sweep.parse_slurm_duration(text) == secs


def test_stop_after_from_the_time_left(capsys):
    assert sweep.main(["stop-after", "--time-left", "1:59:50", "--elapsed", "10"]) == 0
    assert capsys.readouterr().out.strip() == str(7200 - 2400)
    assert sweep.main(["stop-after", "--time-left", "30:00", "--margin", "2400"]) == 0
    assert capsys.readouterr().out.strip() == "1"  # never 0 ("no deadline")
    assert sweep.main(["stop-after", "--time-left", "UNLIMITED"]) == 0
    out = capsys.readouterr()
    assert out.out.strip() == str(sweep.DEFAULT_STOP_AFTER) and "warning" in out.err


def test_check_runs_the_guard_without_a_server(env, capsys):
    assert (
        sweep.main(["check", "--manifest", str(env["manifest"]), "--seeds", "1", "--shard", "0/10"])
        == 0
    )
    assert "check OK" in capsys.readouterr().out
    env["preflight"].unlink()
    with pytest.raises(SystemExit, match="not found"):
        sweep.main(["check", "--manifest", str(env["manifest"]), "--seeds", "1"])


def test_exhausted_lists_u14_block_exclusions(env, capsys, monkeypatch):
    monkeypatch.setattr(sweep, "server_responds", lambda base, model, timeout: True)
    eid = "airline_7_L0_r1.0_s1"
    argv = env["base"] + ["--retries", "2", "--backoff", "0"]
    sweep.main(argv, run_fn=FakeRunOne({eid: ["infra"]}), list_models=SERVED)
    capsys.readouterr()
    assert sweep.main(["exhausted", "--out", str(env["out"])]) == 0
    entries = json.loads(capsys.readouterr().out)
    assert [(e["domain"], e["task"], e["seed"], e["rule"], e["scope"]) for e in entries] == [
        ("airline", "7", 1, "U14", "block")
    ]
    from analysis.study import exclusions

    exclusions._validate(0, entries[0])  # pastes into exclusions.json
