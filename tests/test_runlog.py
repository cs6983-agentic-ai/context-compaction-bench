"""Sweep bookkeeping (spec §6.8, §11): run keys, SU, run.json, attempts.csv, collect."""

import csv
import json

import pytest

from harness import runlog
from harness.config import TAU2_SHA

SPEC = {
    "id": "retail_5_L1_r0.3_s1",
    "domain": "retail",
    "task_id": "5",
    "policy": "L1",
    "r": 0.3,
    "seed": 1,
    "block": "retail_5_s1",
}


def test_run_key_names_the_slurm_job_and_sorts_by_time():
    t = 1_795_000_000
    assert (
        runlog.run_key(
            {"SLURM_ARRAY_JOB_ID": "77", "SLURM_ARRAY_TASK_ID": "3", "SLURM_JOB_ID": "80"}, now=t
        )
        == "20261118T110640Z-j77_3"
    )
    assert runlog.run_key({"SLURM_JOB_ID": "80"}, now=t).endswith("-j80")
    assert runlog.run_key({}, now=t).startswith("20261118T110640Z-local")
    assert runlog.run_key({}, now=t) < runlog.run_key({}, now=t + 1)


@pytest.mark.parametrize(
    "partition,factor",
    [
        ("gpuA100x4", 1.0),
        ("gpuA40x4", 0.5),
        ("gpuA100x4-preempt", 0.5),
        ("gpuA40x4-preempt", 0.5),
        ("gpuA40x4-interactive", 2.0),
        ("gpuH200x8", 3.0),
        (None, 0.0),
        ("", 0.0),
        ("cpu", None),
    ],
)
def test_charge_factor_follows_the_delta_table(partition, factor):
    assert runlog.charge_factor(partition) == factor


def test_su_used():
    assert runlog.su_used(0, 5400, gpus=1, factor=1.0) == 1.5
    assert runlog.su_used(0, 3600, gpus=2, factor=0.5) == 1.0
    assert runlog.su_used(0, 3600, gpus=1, factor=None) is None


def test_attempt_log_appends_rows_and_counts_prior_attempts(tmp_path):
    run_dir = tmp_path / "runs" / "k1"
    log = runlog.AttemptLog(run_dir / "attempts.csv", "k1")
    log.write(
        SPEC,
        1,
        0.0,
        "retryable",
        summary={"termination": "infrastructure_error", "retryable": True, "reward": None},
    )
    log.write(
        SPEC,
        2,
        0.0,
        "done",
        summary={"termination": "user_stop", "retryable": False, "reward": 1.0},
    )
    log2 = runlog.AttemptLog(tmp_path / "runs" / "k2" / "attempts.csv", "k2")
    log2.write({**SPEC, "id": "x"}, 1, 0.0, "exception", error="ValueError: boom")
    rows = list(csv.DictReader(open(run_dir / "attempts.csv")))
    assert [r["status"] for r in rows] == ["retryable", "done"]
    assert rows[0]["termination"] == "infrastructure_error" and rows[1]["reward"] == "1.0"
    assert list(rows[0]) == runlog.ATTEMPT_FIELDS
    assert runlog.prior_attempts(tmp_path) == {SPEC["id"]: 2, "x": 1}
    assert runlog.prior_attempts(tmp_path / "nothing") == {}


def test_run_record_is_written_at_start_and_updated(tmp_path):
    rec = runlog.RunRecord(
        tmp_path, "k1", {"command": "x"}, billed_since=0.0, factor=1.0, gpus=1, clock=lambda: 1800.0
    )
    first = json.loads((tmp_path / "runs" / "k1" / "run.json").read_text())
    assert first["status"] == "running" and first["end_utc"] is None
    assert first["command"] == "x" and first["su_used"] == 0.5
    rec.update(status="finished", end=True)
    last = json.loads(rec.path.read_text())
    assert last["status"] == "finished" and last["end_utc"] is not None
    assert not list(rec.dir.glob("*.tmp"))


def test_provenance_records_the_spec_fields(tmp_path):
    budgets, pre = tmp_path / "b.json", tmp_path / "p.json"
    budgets.write_text("{}")
    pre.write_text("{}")
    manifest = {
        "_path": "manifests/m.json",
        "_sha256": "ab",
        "name": "m",
        "agent": {"model": "hosted_vllm/a", "revision": "r1"},
        "user": {"model": "hosted_vllm/a", "revision": "r1"},
        "tokenizer": "cl100k",
    }
    server = {
        "vllm": "0.17.1",
        "torch": "2.9.0",
        "cuda_driver": "570.1",
        "gpu": "NVIDIA A40",
        "serve_cmd": ["vllm", "serve", "Qwen/Qwen3-8B"],
        "chat_template_sha256": "cd",
    }
    p = runlog.provenance(
        manifest,
        ["run", "--manifest", "m.json"],
        budgets_path=budgets,
        preflight_path=pre,
        server=server,
        env={"SLURM_JOB_ID": "9"},
    )
    assert p["command"].endswith("-m harness.sweep run --manifest m.json")
    assert p["manifest"] == {"path": "manifests/m.json", "sha256": "ab", "name": "m"}
    # outside a git checkout (the zip) gitstamp records None
    assert p["git"]["sha"] is None or (
        len(p["git"]["sha"]) == 40 and isinstance(p["git"]["dirty"], bool)
    )
    assert p["tau2_sha"] == TAU2_SHA
    assert set(p["versions"]) >= {"python", "litellm", "tau2", "vllm", "torch", "cuda_driver"}
    assert p["versions"]["vllm"] == "0.17.1"
    assert p["models"]["agent"]["revision"] == "r1"
    assert p["server"]["serve_cmd"][1] == "serve"
    assert len(p["budgets"]["sha256"]) == 64 and len(p["preflight"]["sha256"]) == 64
    assert p["tokenizer"]["spec"] and len(p["tokenizer"]["sha256"]) == 64
    assert p["slurm"]["SLURM_JOB_ID"] == "9"


def test_collect_merges_every_invocation(tmp_path):
    for key, su in (("k1", 1.25), ("k2", 0.5)):
        rec = runlog.RunRecord(
            tmp_path,
            key,
            {"label": "seed1"},
            billed_since=0.0,
            factor=1.0,
            gpus=1,
            clock=lambda: 3600.0 * su,
        )
        rec.update(status="finished", end=True)
        log = runlog.AttemptLog(rec.dir / "attempts.csv", key)
        log.write(
            {**SPEC, "id": f"e-{key}"},
            1,
            0.0,
            "done",
            summary={"termination": "user_stop", "retryable": False, "reward": 0.0},
        )
    merged = runlog.collect(tmp_path, extra={"progress": {"1": {"done": 2}}})
    assert [r["run_key"] for r in merged["runs"]] == ["k1", "k2"]
    assert merged["su_used_total"] == 1.75 and merged["su_by_label"] == {"seed1": 1.75}
    assert merged["attempts"] == 2 and merged["attempt_status"] == {"done": 2}
    index = json.loads((tmp_path / "run.json").read_text())
    assert index["su_used_total"] == 1.75 and index["progress"] == {"1": {"done": 2}}
    rows = list(csv.DictReader(open(tmp_path / "attempts.csv")))
    assert [r["episode_id"] for r in rows] == ["e-k1", "e-k2"]
