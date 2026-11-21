"""Trace format (spec §6.7): gzipped JSONL written as *.partial, renamed on `end`;
canonical view hash shared by the agent and measures.reconstruct_view."""
import gzip
import json
import os

import pytest

from harness import trace
from harness.trace import (
    SCHEMA_VERSION, TraceWriter, episode_paths, is_complete, model_view, read_trace,
    view_sha256, write_gz_atomic,
)


def _write_episode(path, end=True):
    w = TraceWriter(path)
    w.meta({"episode_id": "retail_0_L1_r0.5_s1", "B": 1000})
    w.compaction({"round": 1, "rule": "truncate"}, {"view_idx": [3, 4], "masked": {},
                                                   "summary": None, "history_len": 5})
    w.model_call(history_len=5, view_sha256="ab" * 32, retries=0)
    w.summarizer_call(input="x", output="y", usage=None, latency_s=0.1,
                      finish_reason="stop", round=2, ok=True)
    w.model_call(history_len=7, view_sha256="cd" * 32, retries=1)
    if end:
        w.end(reward=1.0, termination="user_stop")
    w.close()
    return w


def test_episode_paths_live_under_episodes(tmp_path):
    sim, tr = episode_paths(str(tmp_path), "retail_0_L1_r0.5_s1")
    assert sim == os.path.join(str(tmp_path), "episodes", "retail_0_L1_r0.5_s1.sim.json.gz")
    assert tr == os.path.join(str(tmp_path), "episodes", "retail_0_L1_r0.5_s1.trace.jsonl.gz")


def test_records_are_stamped_and_renamed_on_end(tmp_path):
    _, path = episode_paths(str(tmp_path), "ep")
    _write_episode(path)
    assert os.path.exists(path) and not os.path.exists(path + ".partial")
    with gzip.open(path, "rt") as f:                       # really gzipped JSONL
        lines = [json.loads(line) for line in f]
    recs = read_trace(path)
    assert recs == lines
    assert [r["kind"] for r in recs] == [
        "meta", "compaction", "model_call", "summarizer_call", "model_call", "end"]
    assert recs[0]["schema"] == SCHEMA_VERSION
    # compaction and summarizer records carry the number of the model call they precede
    assert [r["call"] for r in recs[1:5]] == [1, 1, 2, 2]
    assert recs[1]["event"]["rule"] == "truncate" and recs[1]["snapshot"]["view_idx"] == [3, 4]
    assert recs[-1]["model_calls"] == 2
    assert is_complete(path)


def test_without_end_the_trace_stays_partial(tmp_path):
    _, path = episode_paths(str(tmp_path), "ep")
    _write_episode(path, end=False)
    assert not os.path.exists(path)
    assert os.path.exists(path + ".partial")
    assert not is_complete(path)
    assert [r["kind"] for r in read_trace(path + ".partial")][-1] == "model_call"


def test_a_retryable_end_is_not_complete(tmp_path):
    # fp4-1ey.8 #5: run_one writes `end` (retryable: true) before the sweep moves the files
    # to episodes/infra/. A crash in between must not leave an infra failure looking done.
    _, path = episode_paths(str(tmp_path), "ep")
    w = TraceWriter(path)
    w.meta({"episode_id": "ep"})
    w.early_end(label="infrastructure_error", retryable=True, error="refused")
    w.end(reward=0.0, termination="infrastructure_error", retryable=True)
    w.close()
    assert os.path.exists(path) and not is_complete(path)
    _, ok = episode_paths(str(tmp_path), "ok")
    w = TraceWriter(ok)
    w.meta({"episode_id": "ok"})
    w.end(reward=0.0, termination="agent_error", retryable=False)
    w.close()
    assert is_complete(ok)


def test_end_fields_providers_are_merged_into_end(tmp_path):
    _, path = episode_paths(str(tmp_path), "ep")
    w = TraceWriter(path)
    w.meta({})
    w.add_end_fields(lambda: {"rounds": 1, "noop_rounds": 2})
    w.end(rounds=3, reward=1.0)                # explicit fields win
    w.close()
    end = read_trace(path)[-1]
    assert (end["rounds"], end["noop_rounds"], end["reward"]) == (3, 2, 1.0)


def test_is_complete_is_false_for_missing_or_corrupt_files(tmp_path):
    assert not is_complete(str(tmp_path / "nope.trace.jsonl.gz"))
    bad = tmp_path / "bad.trace.jsonl.gz"
    bad.write_bytes(b"\x1f\x8b not really gzip")
    assert not is_complete(str(bad))


def test_meta_must_come_first_and_end_only_once(tmp_path):
    w = TraceWriter(str(tmp_path / "t.trace.jsonl.gz"))
    with pytest.raises(RuntimeError, match="before meta"):
        w.model_call(history_len=1)
    w.meta({})
    w.end()
    with pytest.raises(RuntimeError, match="after end"):
        w.end()
    w.close()
    w.close()                                               # idempotent


def test_view_hash_ignores_private_keys_and_key_order():
    a = [{"role": "user", "content": "hi", "_idx": 3}]
    b = [{"content": "hi", "role": "user", "_idx": 99, "_stub": False}]
    assert view_sha256(a) == view_sha256(b)
    assert view_sha256(a) != view_sha256([{"role": "user", "content": "hi!"}])
    assert len(view_sha256(a)) == 64


def test_model_view_prepends_the_summary_block():
    view = [{"role": "user", "content": "hi", "_idx": 0}]
    assert model_view(view, None) == view
    with_summary = model_view(view, "Order #W1 was cancelled.")
    assert with_summary[0] == {"role": "system", "content": "Order #W1 was cancelled.",
                               "_summary": True}
    assert with_summary[1:] == view
    assert view_sha256(with_summary) != view_sha256(view)


def test_canonical_json_is_stable():
    # The serialization is part of the frozen format: compact separators, sorted keys, UTF-8.
    view = [{"b": 1, "a": "é", "_x": 2}]
    assert trace.canonical_json(trace.canonical_view(view)) == '[{"a":"é","b":1}]'


def test_write_gz_atomic_leaves_no_partial(tmp_path):
    path = tmp_path / "episodes" / "ep.sim.json.gz"
    write_gz_atomic(str(path), '{"id": "sim-1"}')
    with gzip.open(path, "rt") as f:
        assert f.read() == '{"id": "sim-1"}'
    assert not os.path.exists(str(path) + ".partial")
