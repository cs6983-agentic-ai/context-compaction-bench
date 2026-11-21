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
    manifest = sweep.load_manifest(ROOT / "manifests" / "core-qwen3-8b.json")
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
    assert cfg.model == cfg.user_model == "hosted_vllm/qwen3-8b"
    assert cfg.api_base == "http://a/v1" and cfg.user_api_base is None
    assert cfg.tokenizer == "qwen3-8b" and cfg.max_steps is None and cfg.out_dir == str(out)
    assert pathlib.Path(cfg.budgets_file).resolve() == ROOT / "budgets" / "qwen3-8b.json"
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
