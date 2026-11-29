"""Running a shard (spec §6.8): order, resume, retries, set-aside, stop rules, attempts.csv.
tests/sweep_fakes.py fakes run_one and harness.trace's path rules: no τ² run, no LLM."""
import csv
import pathlib

import pytest

pytest.importorskip("tau2")

from harness import episode, runlog, sweep  # noqa: E402
from tests.sweep_fakes import FakeRunOne, patch_trace  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def fake_trace(monkeypatch):
    patch_trace(monkeypatch)


@pytest.fixture
def setup(tmp_path):
    manifest = sweep.load_manifest(ROOT / "manifests" / "core-qwen3.5-9b.json")
    specs = sweep.select(sweep.expand(manifest), seeds=[1], limit=6)   # airline 7: L0, L1@*, L2@0.3/0.5

    def run(fake, key="k1", **kw):
        log = runlog.AttemptLog(tmp_path / "runs" / key / "attempts.csv", key)
        make_cfg = lambda s: sweep.run_config(manifest, s, tmp_path)  # noqa: E731
        kw.setdefault("sleep", lambda s: None)
        counts = sweep.run_shard(specs, make_cfg, tmp_path, log, run_fn=fake, **kw)
        return counts, list(csv.DictReader(open(log.path)))

    return manifest, specs, run, tmp_path


def test_run_config_from_manifest(setup):
    manifest, specs, _, out = setup
    cfg = sweep.run_config(manifest, specs[0], out, api_base="http://a/v1")
    assert (cfg.domain, cfg.task_id, cfg.policy, cfg.r, cfg.seed) == ("airline", "7", "L0", 1.0, 1)
    assert cfg.model == cfg.user_model == "hosted_vllm/qwen3.5-9b"
    assert cfg.api_base == "http://a/v1" and cfg.user_api_base is None
    assert cfg.tokenizer == "qwen3.5-9b" and cfg.max_steps is None and cfg.out_dir == str(out)
    assert pathlib.Path(cfg.budgets_file).resolve() == ROOT / "budgets" / "qwen3.5-9b.json"
    assert cfg.model_revision == cfg.user_model_revision == manifest["agent"]["revision"]
    assert episode.episode_id(cfg) == specs[0]["id"]       # run_one names it as the sweep does
    local = sweep.run_config(manifest, specs[0], out, models=("hosted_vllm/m", "hosted_vllm/u"))
    assert (local.model, local.user_model) == ("hosted_vllm/m", "hosted_vllm/u")
    assert local.model_revision is None and local.user_model_revision is None


def test_runs_every_episode_in_order_and_logs_each_attempt(setup):
    _, specs, run, _ = setup
    fake = FakeRunOne()
    counts, rows = run(fake, workers=1)
    assert fake.calls == [s["id"] for s in specs]
    assert counts["done"] == 6 and counts["already_done"] == 0 and counts["stop_reason"] is None
    assert counts["retryable"] == counts["exception"] == counts["skipped"] == 0
    assert [r["episode_id"] for r in rows] == fake.calls
    assert {r["status"] for r in rows} == {"done"} and {r["attempt"] for r in rows} == {"1"}


def test_resume_skips_complete_episodes(setup):
    _, specs, run, out = setup
    run(FakeRunOne({specs[2]["id"]: ["partial"]}), workers=3)
    fake = FakeRunOne()
    counts, rows = run(fake, key="k2", workers=3)
    assert fake.calls == [specs[2]["id"]]                  # only the incomplete one re-runs
    assert counts["already_done"] == 5 and counts["done"] == 1
    assert rows[0]["attempt"] == "2"                       # numbering continues across runs


def test_retryable_episode_is_retried_and_its_files_set_aside(setup):
    _, specs, run, out = setup
    eid = specs[1]["id"]
    waits = []
    counts, rows = run(FakeRunOne({eid: ["infra", "ok"]}), workers=1, retries=2, backoff=7,
                       sleep=waits.append)
    assert counts["done"] == 6 and waits == [7]
    mine = [r for r in rows if r["episode_id"] == eid]
    assert [(r["attempt"], r["status"]) for r in mine] == [("1", "retryable"), ("2", "done")]
    assert mine[0]["termination"] == "infrastructure_error"
    infra = out / "episodes" / "infra"
    assert sorted(p.name for p in infra.iterdir()) == [
        f"{eid}.a1.result.json", f"{eid}.a1.sim.json.gz", f"{eid}.a1.trace.jsonl.gz"]
    assert (out / "episodes" / f"{eid}.trace.jsonl.gz").exists()


def test_exhausted_retries_leave_the_episode_for_a_resume(setup):
    _, specs, run, out = setup
    eid = specs[0]["id"]
    counts, rows = run(FakeRunOne({eid: ["infra"]}), workers=1, retries=1)
    assert counts["retryable"] == 1 and counts["done"] == 5
    assert [r["status"] for r in rows if r["episode_id"] == eid] == ["retryable", "retryable"]
    assert not (out / "episodes" / f"{eid}.trace.jsonl.gz").exists()
    fake = FakeRunOne()
    counts, rows = run(fake, key="k2", workers=1)
    assert fake.calls == [eid] and rows[0]["attempt"] == "3"


def test_exception_and_incomplete_are_logged_not_retried(setup):
    _, specs, run, _ = setup
    plan = {specs[0]["id"]: ["raise"], specs[1]["id"]: ["partial"], specs[2]["id"]: ["wrong_id"]}
    fake = FakeRunOne(plan)
    counts, rows = run(fake, workers=1, retries=2)
    assert fake.calls.count(specs[0]["id"]) == 1
    assert (counts["exception"], counts["incomplete"], counts["done"]) == (2, 1, 3)
    by_id = {r["episode_id"]: r for r in rows}
    assert by_id[specs[0]["id"]]["error"] == "RuntimeError: user simulator crashed"
    assert "episode_id 'other'" in by_id[specs[2]["id"]]["error"]


def test_consecutive_failures_stop_the_shard(setup):
    _, specs, run, _ = setup
    fake = FakeRunOne({s["id"]: ["raise"] for s in specs})
    counts, rows = run(fake, workers=1, max_failures=3)
    assert len(fake.calls) == 3 and counts["skipped"] == 3
    assert counts["stop_reason"] == "3 consecutive failures"


def test_deadline_stops_new_episodes(setup):
    _, specs, run, _ = setup
    fake = FakeRunOne()
    counts, rows = run(fake, workers=2, deadline=0.0)
    assert fake.calls == [] and rows == []
    assert counts["skipped"] == 6 and counts["stop_reason"] == "stop-after"


def test_progress_callback_sees_running_counts(setup):
    _, _, run, _ = setup
    seen = []
    run(FakeRunOne(), workers=2, on_progress=lambda c: seen.append(c["done"]))
    assert sorted(seen) == [1, 2, 3, 4, 5, 6]


def test_wall_clock_timeout_is_a_final_recorded_outcome(setup):
    # fp4-1ey.8 #3: τ²'s 1200 s wall clock ends the episode with termination "timeout",
    # reward 0. It is a property of the episode: never re-run, but counted on its own so
    # the pilot can measure the rate.
    _, specs, run, out = setup
    eid = specs[1]["id"]
    fake = FakeRunOne({eid: ["timeout", "ok"]})
    counts, rows = run(fake, workers=1, retries=2)
    assert fake.calls.count(eid) == 1
    assert counts["timeout"] == 1 and counts["done"] == 5
    mine = [r for r in rows if r["episode_id"] == eid]
    assert [(r["status"], r["termination"], r["reward"]) for r in mine] == [
        ("timeout", "timeout", "0.0")]
    counts2, _ = run(FakeRunOne(), key="k2", workers=1)     # resume: the timeout is done
    assert counts2["already_done"] == 6


def test_timeouts_do_not_count_as_consecutive_failures(setup):
    _, specs, run, _ = setup
    fake = FakeRunOne({s["id"]: ["timeout"] for s in specs})
    counts, _ = run(fake, workers=1, max_failures=2)
    assert counts["timeout"] == 6 and counts["stop_reason"] is None


# --------------------------------------------------------------------------- #
# Hung server (fp4-1ey.8 risk): after a failed attempt, a short health check decides
# whether to keep going. A server that does not answer stops the shard at once instead of
# after max_failures failures, each of which can take timeout x (num_retries + 1).
# --------------------------------------------------------------------------- #
def test_failed_health_check_after_a_failure_stops_the_shard(setup):
    _, specs, run, _ = setup
    probes = []
    fake = FakeRunOne({s["id"]: ["infra"] for s in specs})
    counts, rows = run(fake, workers=1, retries=2, health=lambda: probes.append(1) or False)
    assert fake.calls == [specs[0]["id"]]                  # not retried, nothing else started
    assert counts["stop_reason"].startswith("server not responding")
    assert counts["retryable"] == 1 and counts["skipped"] == 5 and probes == [1]


def test_healthy_server_keeps_the_normal_failure_rules(setup):
    _, specs, run, _ = setup
    probes = []
    fake = FakeRunOne({specs[0]["id"]: ["raise"], specs[1]["id"]: ["infra", "ok"]})
    counts, _ = run(fake, workers=1, retries=2, health=lambda: probes.append(1) or True)
    assert counts["stop_reason"] is None and counts["done"] == 5 and counts["exception"] == 1
    assert len(probes) == 2                                 # one per failed attempt
    counts, _ = run(FakeRunOne(), key="k2", workers=1, health=lambda: 1 / 0)   # no failures,
    assert counts["stop_reason"] is None                                       # no probe


# --------------------------------------------------------------------------- #
# PREREG U14 (fp4-1ey.9 #4): 3 retryable attempts across resubmissions, then the episode
# is skipped and logged `exhausted`; its (task, seed) block is excluded.
# --------------------------------------------------------------------------- #
def test_u14_caps_retryable_attempts_across_resubmissions(setup):
    _, specs, run, out = setup
    eid = specs[0]["id"]
    counts, _ = run(FakeRunOne({eid: ["infra"]}), workers=1, retries=1)       # attempts 1, 2
    fake = FakeRunOne({eid: ["infra"]})
    counts, rows = run(fake, key="k2", workers=1, retries=2)                   # only attempt 3
    assert fake.calls == [eid] and counts["retryable"] == 1
    assert [(r["attempt"], r["status"]) for r in rows] == [("3", "retryable")]
    fake = FakeRunOne()
    counts, rows = run(fake, key="k3", workers=1)
    assert fake.calls == [] and counts["exhausted"] == 1
    assert [(r["episode_id"], r["status"]) for r in rows] == [(eid, "exhausted")]
    entries = sweep.u14_exhausted(out)
    assert [(e["domain"], e["task"], e["seed"], e["rule"], e["scope"]) for e in entries] == [
        (specs[0]["domain"], specs[0]["task_id"], 1, "U14", "block")]
    assert eid in entries[0]["reason"] and "3 retryable attempts" in entries[0]["reason"]


def test_u14_counts_only_retryable_attempts(setup):
    _, specs, run, out = setup
    eid = specs[0]["id"]
    run(FakeRunOne({eid: ["raise"]}), workers=1)
    run(FakeRunOne({eid: ["raise"]}), key="k2", workers=1)
    run(FakeRunOne({eid: ["partial"]}), key="k3", workers=1)
    fake = FakeRunOne()
    counts, _ = run(fake, key="k4", workers=1)
    assert fake.calls == [eid] and counts["done"] == 1 and sweep.u14_exhausted(out) == []


# --------------------------------------------------------------------------- #
# One writer per episode (fp4-1ey.9 #5): an O_EXCL lock file per episode.
# --------------------------------------------------------------------------- #
def test_lock_is_exclusive_and_released(tmp_path):
    a = sweep.EpisodeLocks(tmp_path, owner={"job": "1", "host": "h", "pid": 1})
    b = sweep.EpisodeLocks(tmp_path, owner={"job": "2", "host": "h", "pid": 2},
                           job_running=lambda job: True)
    assert a.acquire("e1") is True
    assert b.acquire("e1") is False                    # held by a running job
    a.release("e1")
    assert b.acquire("e1") is True
    assert not (tmp_path / "locks" / "e2.lock").exists()


def test_stale_lock_of_a_finished_job_is_taken_over(tmp_path):
    a = sweep.EpisodeLocks(tmp_path, owner={"job": "1", "host": "h", "pid": 1})
    a.acquire("e1")
    b = sweep.EpisodeLocks(tmp_path, owner={"job": "2", "host": "h", "pid": 2},
                           job_running=lambda job: job != "1")
    assert b.acquire("e1") is True
    import json as _json
    assert _json.loads((tmp_path / "locks" / "e1.lock").read_text())["job"] == "2"


def test_old_lock_is_taken_over(tmp_path):
    import os

    a = sweep.EpisodeLocks(tmp_path, owner={"job": "1", "host": "h", "pid": 1})
    a.acquire("e1")
    old = tmp_path / "locks" / "e1.lock"
    t = old.stat().st_mtime - 4 * 3600
    os.utime(old, (t, t))
    b = sweep.EpisodeLocks(tmp_path, owner={"job": "2", "host": "h", "pid": 2},
                           job_running=lambda job: True)
    assert b.acquire("e1") is True


def test_requeued_job_takes_over_its_own_lock(tmp_path):
    # a preempted job is requeued with the same job id on another node
    sweep.EpisodeLocks(tmp_path, owner={"job": "7", "host": "n1", "pid": 1}).acquire("e1")
    b = sweep.EpisodeLocks(tmp_path, owner={"job": "7", "host": "n2", "pid": 1},
                           job_running=lambda job: True)
    assert b.acquire("e1") is True


def test_local_lock_of_a_dead_process_is_taken_over(tmp_path):
    import socket

    host = socket.gethostname()
    sweep.EpisodeLocks(tmp_path, owner={"job": None, "host": host,
                                        "pid": 2 ** 22 + 12345}).acquire("e1")
    assert sweep.EpisodeLocks(tmp_path, owner={"job": None, "host": host,
                                               "pid": 1}).acquire("e1") is True


def test_episode_locked_by_another_job_is_not_run(setup):
    _, specs, run, out = setup
    other = sweep.EpisodeLocks(out, owner={"job": "99", "host": "h", "pid": 1})
    other.acquire(specs[2]["id"])
    fake = FakeRunOne()
    locks = sweep.EpisodeLocks(out, owner={"job": "100", "host": "h", "pid": 2},
                               job_running=lambda job: True)
    counts, rows = run(fake, workers=2, locks=locks)
    assert specs[2]["id"] not in fake.calls and counts["locked"] == 1 and counts["done"] == 5
    assert not any(p.name != f"{specs[2]['id']}.lock" for p in (out / "locks").iterdir())


def test_episode_finished_by_another_job_meanwhile_is_not_rerun(setup):
    _, specs, run, out = setup
    eid = specs[0]["id"]
    from tests.sweep_fakes import episode_paths

    class FinishFirst:
        """another job completes the episode between this job's resume scan and its lock"""
        def __init__(self, inner):
            self.inner = inner

        def acquire(self, e):
            if e == eid:
                FakeRunOne()(sweep.run_config(sweep.load_manifest(
                    ROOT / "manifests" / "core-qwen3.5-9b.json"), specs[0], out))
                assert episode_paths(out, eid)[1].exists()
            return self.inner.acquire(e)

        def release(self, e):
            self.inner.release(e)

    fake = FakeRunOne()
    counts, _ = run(fake, workers=1, locks=FinishFirst(sweep.EpisodeLocks(out)))
    assert eid not in fake.calls and counts["locked"] == 1


# --------------------------------------------------------------------------- #
# Progress (fp4-1ey.9 #11): one line per finished episode
# --------------------------------------------------------------------------- #
def test_progress_line_per_episode(setup):
    _, specs, run, _ = setup
    lines = []
    run(FakeRunOne({specs[1]["id"]: ["timeout"]}), workers=2, echo=lines.append)
    assert len(lines) == 6
    assert any(specs[1]["id"] in x and " timeout " in x for x in lines)
    assert lines[-1].endswith("| 6/6 finished (5 done, 1 timeout, 0 failed, 0 left)")
