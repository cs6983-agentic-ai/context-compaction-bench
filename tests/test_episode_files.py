"""run_one writes the frozen per-episode files (spec §6.7): <id>.sim.json.gz and
<id>.trace.jsonl.gz under <out>/episodes/, each renamed from *.partial only when the
episode ends. τ²'s run_episode is a fake here; tests/test_trace_reconstruction.py runs
the real one."""

import json
import os
import re

import pytest

pytest.importorskip("tau2")

from tau2.data_model.simulation import SimulationRun, TerminationReason  # noqa: E402

from harness import budgets, episode, sweep  # noqa: E402
from harness import tau2_adapter as t  # noqa: E402
from harness.config import TAU2_SHA, RunConfig  # noqa: E402
from harness.trace import SCHEMA_VERSION, episode_paths, is_complete, read_trace  # noqa: E402

SHA = re.compile(r"^[0-9a-f]{64}$")


def fake_sim():
    return SimulationRun(
        id="sim-1",
        task_id="0",
        timestamp="2026-11-20T00:00:00",
        start_time="2026-11-20T00:00:00",
        end_time="2026-11-20T00:00:01",
        duration=1.0,
        termination_reason=TerminationReason.USER_STOP,
        messages=[],
    )


@pytest.fixture
def fake_run(monkeypatch):
    def run_episode(
        domain,
        task,
        model,
        user_model,
        seed,
        manager,
        trace=None,
        agent_args=None,
        user_args=None,
        max_steps=30,
    ):
        trace.model_call(history_len=20, view_sha256="0" * 64)
        return {
            "sim": fake_sim(),
            "messages": [],
            "agent_writes": [],
            "reward": 1.0,
            "termination": "user_stop",
            "retryable": False,
        }

    monkeypatch.setattr(episode.t, "run_episode", run_episode)


def cfg(tmp_path, **kw):
    return RunConfig(
        domain="retail",
        task_id="0",
        policy="L1",
        r=0.5,
        seed=3,
        max_steps=40,
        out_dir=str(tmp_path),
        **kw,
    )


@pytest.mark.parametrize(
    "domain,task,policy,r,seed,eid",
    [
        ("airline", "7", "L2", 0.25, 2, "airline_7_L2_r0.25_s2"),
        ("retail", "5", "L2", 0.5, 1, "retail_5_L2_r0.5_s1"),
        ("retail", "5", "L0", 1, 1, "retail_5_L0_r1.0_s1"),  # r is always a float (L0: r = 1.0)
    ],
)
def test_episode_id_names_every_condition(domain, task, policy, r, seed, eid):
    assert sweep.episode_id(domain, task, policy, r, seed) == eid
    assert (
        episode.episode_id(RunConfig(domain=domain, task_id=task, policy=policy, r=r, seed=seed))
        == eid
    )


def test_run_one_writes_complete_sim_trace_and_result(fake_run, tmp_path):
    summary = episode.run_one(cfg(tmp_path))
    eid = "retail_0_L1_r0.5_s3"
    sim_path, trace_path = episode_paths(str(tmp_path), eid)
    assert summary["episode_id"] == eid
    assert (summary["sim"], summary["trace"]) == (sim_path, trace_path)
    assert is_complete(trace_path)
    files = sorted(os.listdir(tmp_path / "episodes"))
    assert files == [f"{eid}.result.json", f"{eid}.sim.json.gz", f"{eid}.trace.jsonl.gz"]
    assert t.load_simulation(sim_path).id == "sim-1"
    saved = json.loads((tmp_path / "episodes" / f"{eid}.result.json").read_text())
    assert saved == summary
    assert summary["reward"] == 1.0 and summary["labels"]  # summary keys kept


def test_meta_and_end_records(fake_run, tmp_path):
    summary = episode.run_one(cfg(tmp_path))
    records = read_trace(summary["trace"])
    meta, end = records[0], records[-1]
    assert [r["kind"] for r in records] == ["meta", "model_call", "end"]
    assert meta["schema"] == SCHEMA_VERSION and meta["episode_id"] == summary["episode_id"]
    assert meta["config"]["policy"] == "L1" and meta["config"]["out_dir"] == str(tmp_path)
    assert (meta["B"], meta["target"], meta["max_steps"]) == (summary["B"], summary["target"], 40)
    assert meta["seed"] == 3
    assert meta["models"] == {"agent": summary["model"], "user": summary["user_model"]}
    assert set(meta["prompt_sha256"]) == {"agent_system", "tools"}
    assert all(SHA.match(h) for h in meta["prompt_sha256"].values())
    task = t.load_task("retail", "0")
    preload = episode.build_preload("retail", task, t.fresh_environment("retail"))
    assert meta["preload_sha256"] == budgets.preload_sha256(preload)
    assert meta["preload_msgs"] == len(preload)
    assert SHA.match(meta["tokenizer_sha256"]) and meta["tokenizer"]
    assert meta["tau2_sha"] == TAU2_SHA and "git_sha" in meta and "git_dirty" in meta
    assert end["reward"] == 1.0 and end["termination"] == "user_stop"
    assert end["retryable"] is False and end["model_calls"] == 1
    assert end["rounds"] == 0 and end["stub_inserts"] == 0


def test_meta_records_the_model_revisions(fake_run, tmp_path):
    summary = episode.run_one(cfg(tmp_path, model_revision="a" * 40, user_model_revision="b" * 40))
    meta = read_trace(summary["trace"])[0]
    assert meta["config"]["model_revision"] == "a" * 40
    assert meta["config"]["user_model_revision"] == "b" * 40


def test_an_episode_that_crashes_leaves_only_partial_files(monkeypatch, tmp_path):
    def crash(*args, **kwargs):
        raise RuntimeError("simulator bug")

    monkeypatch.setattr(episode.t, "run_episode", crash)
    with pytest.raises(RuntimeError):
        episode.run_one(cfg(tmp_path))
    sim_path, trace_path = episode_paths(str(tmp_path), "retail_0_L1_r0.5_s3")
    assert not os.path.exists(trace_path) and not os.path.exists(sim_path)
    assert os.path.exists(trace_path + ".partial")
    assert not is_complete(trace_path)
