"""`collect` integrity check (D52, blind review m8): every trace has exactly one `meta`
record (first) and one `end` record (last), and attempts.csv has at most one `done` row per
episode; a violation fails `collect` loudly and writes nothing. Synthetic traces only."""

import gzip
import json
import pathlib

import pytest

from harness import runlog, sweep, trace

SPEC = {"domain": "retail", "task_id": "5", "policy": "L1", "r": 0.5, "seed": 1}


def eid(task="5"):
    return f"retail_{task}_L1_r0.5_s1"


def good_trace(out, episode, sub=""):
    """A trace as run_one writes it: meta, a model call, end (TraceWriter)."""
    path = pathlib.Path(out) / "episodes" / sub / f"{episode}.trace.jsonl.gz"
    w = trace.TraceWriter(str(path))
    w.meta({"episode_id": episode})
    w.model_call(prompt_tokens=1, completion_tokens=1)
    w.end(termination="user_stop", retryable=False)
    w.close()
    return path


def raw_trace(out, episode, kinds):
    """A trace whose records have the given kinds, written directly (bypassing TraceWriter's
    own guards, as a race between two jobs could)."""
    path = pathlib.Path(out) / "episodes" / f"{episode}.trace.jsonl.gz"
    trace.write_gz_atomic(str(path), "".join(json.dumps({"kind": k}) + "\n" for k in kinds))
    return path


def attempts(out, key, rows):
    log = runlog.AttemptLog(pathlib.Path(out) / "runs" / key / "attempts.csv", key)
    for episode, status in rows:
        log.write({**SPEC, "id": episode}, 1, 0.0, status)


def collect(out, capsys):
    code = sweep.main(["collect", "--out", str(out)])
    cap = capsys.readouterr()
    return code, cap.out, cap.err


# --------------------------------------------------------------------------- #
# The record-sequence rule
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "kinds, expected",
    [
        (["meta", "end"], []),
        (["meta", "compaction", "summarizer_call", "model_call", "early_end", "end"], []),
        (["model_call", "end"], ["0 meta records (expected 1)"]),
        (["meta", "meta", "end"], ["2 meta records (expected 1)"]),
        (["model_call", "meta", "end"], ["meta is not the first record"]),
        (["meta", "model_call"], ["0 end records (expected 1)"]),
        (["meta", "end", "model_call", "end"], ["2 end records (expected 1)"]),
        (["meta", "end", "model_call"], ["end is not the last record"]),
        ([], ["0 meta records (expected 1)", "0 end records (expected 1)"]),
    ],
)
def test_structure_problems(kinds, expected):
    assert trace.structure_problems(kinds) == expected


def test_record_kinds_reads_a_written_trace(tmp_path):
    p = good_trace(tmp_path, eid())
    assert trace.record_kinds(str(p)) == ["meta", "model_call", "end"]


# --------------------------------------------------------------------------- #
# collect
# --------------------------------------------------------------------------- #
def test_clean_run_passes_and_is_collected(tmp_path, capsys):
    good_trace(tmp_path, eid("5"))
    good_trace(tmp_path, eid("6"))
    good_trace(tmp_path, eid("7") + ".a1", sub="infra")  # set-aside attempt
    attempts(tmp_path, "k1", [(eid("7"), "retryable"), (eid("5"), "done")])
    attempts(tmp_path, "k2", [(eid("7"), "done"), (eid("6"), "done"), (eid("6"), "exception")])
    code, out, err = collect(tmp_path, capsys)
    assert code == 0, err
    assert "integrity OK: 3 traces" in out
    assert json.loads((tmp_path / "run.json").read_text())["attempts"] == 5
    assert (tmp_path / "attempts.csv").exists()


def test_empty_run_passes(tmp_path, capsys):
    code, out, _ = collect(tmp_path, capsys)
    assert code == 0 and "integrity OK: 0 traces" in out


@pytest.mark.parametrize(
    "kinds, message",
    [
        (["meta", "model_call", "end", "model_call", "end"], "2 end records (expected 1)"),
        (["meta", "meta", "model_call", "end"], "2 meta records (expected 1)"),
        (["model_call", "end"], "0 meta records (expected 1)"),
        (["meta", "end", "model_call"], "end is not the last record"),
    ],
)
def test_bad_trace_fails_loudly_and_writes_nothing(tmp_path, capsys, kinds, message):
    good_trace(tmp_path, eid("5"))
    raw_trace(tmp_path, eid("6"), kinds)
    code, out, err = collect(tmp_path, capsys)
    assert code == 1
    assert f"integrity: {eid('6')}.trace.jsonl.gz: {message}" in err
    assert "collect FAILED: 1 integrity problem in" in err and "2 traces checked" in err
    assert eid("5") not in err and "integrity OK" not in out
    assert not (tmp_path / "run.json").exists() and not (tmp_path / "attempts.csv").exists()


def test_unreadable_trace_fails(tmp_path, capsys):
    p = pathlib.Path(tmp_path) / "episodes" / f"{eid()}.trace.jsonl.gz"
    p.parent.mkdir(parents=True)
    p.write_bytes(gzip.compress(b'{"kind": "meta"}\n')[:-12])  # truncated gzip
    code, _, err = collect(tmp_path, capsys)
    assert code == 1 and f"{eid()}.trace.jsonl.gz: unreadable" in err


def test_bad_set_aside_trace_is_checked_too(tmp_path, capsys):
    path = pathlib.Path(tmp_path) / "episodes" / "infra" / f"{eid()}.a1.trace.jsonl.gz"
    trace.write_gz_atomic(str(path), json.dumps({"kind": "meta"}) + "\n")
    code, _, err = collect(tmp_path, capsys)
    assert code == 1 and f"infra/{eid()}.a1.trace.jsonl.gz: 0 end records" in err


@pytest.mark.parametrize("second", ["done", "timeout"])
@pytest.mark.parametrize("first", ["done", "timeout"])
def test_two_terminal_rows_fail_loudly(tmp_path, capsys, first, second):
    good_trace(tmp_path, eid("5"))
    attempts(tmp_path, "k1", [(eid("5"), first), (eid("6"), "retryable")])
    attempts(tmp_path, "k2", [(eid("5"), second), (eid("6"), "retryable"), (eid("6"), "done")])
    code, _, err = collect(tmp_path, capsys)
    assert code == 1
    assert (
        f"integrity: attempts.csv: {eid('5')} has 2 terminal (`done`/`timeout`) rows "
        "(expected at most 1)"
    ) in err
    assert eid("6") not in err  # retryable rows and one terminal row are fine
    assert not (tmp_path / "run.json").exists()


def test_one_timeout_row_per_episode_passes(tmp_path, capsys):
    attempts(tmp_path, "k1", [(eid("5"), "timeout"), (eid("6"), "done"), (eid("7"), "exception")])
    attempts(tmp_path, "k2", [(eid("7"), "timeout")])
    code, out, err = collect(tmp_path, capsys)
    assert code == 0, err
    assert "no episode has two terminal (done/timeout) rows" in out


def test_long_problem_lists_are_cut(tmp_path, capsys):
    for i in range(sweep.MAX_LISTED + 3):
        raw_trace(tmp_path, eid(str(i)), ["meta"])
    code, _, err = collect(tmp_path, capsys)
    assert code == 1
    assert err.count("integrity: retail_") == sweep.MAX_LISTED
    assert "... and 3 more" in err and f"{sweep.MAX_LISTED + 3} integrity problems" in err
