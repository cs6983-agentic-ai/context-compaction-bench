"""Firing replay of real L0 runs (`harness.replay --traces`; spec §11 G2, PREREG.draft §9.3).

Scripted fake runs (tests/run_eval_fakes.run_episode: the real run_one, orchestrator,
CompactingAgent and TraceWriter with a fake `generate`) stand in for the pilot. The replay
reads each L0 trace (meta B, preload size, model-call history lengths) and its sim dump,
and sends the history at every model call through the same L1 manager and request
lexicon as the reference replay."""
import csv
import gzip
import json
import shutil

import pytest

pytest.importorskip("tau2")

from harness import budgets, replay, tokens, trace  # noqa: E402
from tests.run_eval_fakes import eid, keep, run_episode  # noqa: E402

REQUEST = "I want to change the items in my order, please."
HELLO = "Hi, I need help."
# (domain, task, policy, r, B in the trace meta, user's first turn)
FAKE = [
    ("retail", "20", "L0", 1.0, 1000, REQUEST),      # fires at call 1, request stated
    ("retail", "88", "L0", 1.0, 1000, HELLO),        # fires at call 1, no request yet
    ("airline", "19", "L0", 1.0, 10**9, HELLO),      # never fires
    ("airline", "7", "L0", 1.0, 2500, HELLO),        # fires later in the episode
    ("retail", "20", "L1", 0.5, 1000, REQUEST),      # not L0: ignored
]


def _run(out_dir, episodes):
    tokens.reset()
    with pytest.MonkeyPatch.context() as mp:
        for domain, tid, pol, r, B, first in episodes:
            run_episode(mp, out_dir, domain, tid, pol, r, B, keep, first, "All done.")
    tokens.reset()


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    out = tmp_path_factory.mktemp("pilot")
    _run(out, FAKE)
    # an episode whose trace has no `end` record (not complete)
    sim, tr = trace.episode_paths(str(out), eid("retail", "5", "L0", 1.0))
    with gzip.open(tr, "wt") as f:
        f.write(json.dumps({"kind": "meta"}) + "\n")
    return out


def test_report_counts_l0_episodes_only(run):
    report, rows = replay.replay_traces(run)
    assert report["source"] == "traces" and report["policy"] == "L0"
    assert report["episodes"] == 4
    assert report["ignored"] == {"not_l0": 1, "incomplete": 1}
    pooled = report["results"]["traces"]["0.3"]["pooled"]
    assert (pooled["episodes"], pooled["fired"], pooled["firing_rate"]) == (4, 3, 0.75)
    assert pooled["firing_gate_pass"] is True
    assert pooled["request_any_before_first_fire"] == round(1 / 3, 4)
    assert set(report["results"]["traces"]) == {str(r) for r in budgets.RS}
    assert report["results"]["traces"]["0.3"]["airline"]["fired"] == 1


def test_first_fire_rows(run):
    _report, rows = replay.replay_traces(run)
    by_id = {row["episode_id"]: row for row in rows}
    assert set(by_id) == {eid("retail", "20", "L0", 1.0), eid("retail", "88", "L0", 1.0),
                          eid("airline", "7", "L0", 1.0)}
    req = by_id[eid("retail", "20", "L0", 1.0)]
    assert (req["call"], req["user_turns"], req["live_msgs"]) == (1, 1, 1)
    assert req["request_any"] == "chang" and req["user_text"] == REQUEST
    assert req["B"] == 1000 and req["history_tokens"] > 1000
    assert by_id[eid("retail", "88", "L0", 1.0)]["request_any"] is None
    assert by_id[eid("airline", "7", "L0", 1.0)]["call"] > 1


def test_replay_fires_where_the_live_l1_agent_fired(tmp_path):
    """The replayed first firing is the call at which a real L1 run of the same scripted
    episode, with the same B, wrote its first compaction record."""
    _run(tmp_path, [("airline", "7", "L0", 1.0, 2500, HELLO),
                    ("airline", "7", "L1", 0.5, 2500, HELLO)])
    _report, rows = replay.replay_traces(tmp_path)
    l1 = trace.read_trace(trace.episode_paths(str(tmp_path), eid("airline", "7", "L1", 0.5))[1])
    first_compaction = next(r["call"] for r in l1 if r["kind"] == "compaction")
    assert rows[0]["call"] == first_compaction


def test_budgets_file_overrides_the_trace_B(run, tmp_path):
    """Remedy path (PREREG.draft §9.3): replay the same traces under a rebuilt budgets file."""
    b = budgets.build_budgets({"retail": ["20", "88"], "airline": ["7", "19"]}, "cl100k")
    for dom in b["tasks"].values():
        for row in dom.values():
            row["B"] = 10**9
    bf = tmp_path / "big.json"
    bf.write_text(json.dumps(b))
    report, rows = replay.replay_traces(run, budgets_file=bf)
    assert report["budgets"] == str(bf)
    assert report["results"]["traces"]["0.5"]["pooled"]["fired"] == 0 and rows == []


def test_budgets_file_must_match_the_trace_preload(run, tmp_path):
    b = budgets.build_budgets({"retail": ["20", "88"], "airline": ["7", "19"]}, "cl100k")
    b["tasks"]["retail"]["20"]["preload_sha256"] = "0" * 64
    bf = tmp_path / "bad.json"
    bf.write_text(json.dumps(b))
    with pytest.raises(budgets.BudgetMismatch, match="retail 20"):
        replay.replay_traces(run, budgets_file=bf)


def test_no_l0_episode_is_an_error(tmp_path):
    (tmp_path / "episodes").mkdir()
    with pytest.raises(SystemExit, match="no complete L0"):
        replay.replay_traces(tmp_path)


def test_cli_writes_report_and_csv_under_the_run(run, tmp_path, capsys):
    copy = tmp_path / "run"
    shutil.copytree(run, copy)
    replay.main(["--traces", str(copy)])
    rep = json.loads((copy / "replay" / "l0.json").read_text())
    assert rep["results"]["traces"]["0.3"]["pooled"]["fired"] == 3
    rows = list(csv.DictReader(open(copy / "replay" / "l0.first_fire.csv")))
    assert len(rows) == 3 and rows[0]["episode_id"]
    out = capsys.readouterr().out
    assert "firing 75.0% (gate PASS)" in out and "3 of 4 L0 episodes" in out


def test_cli_needs_budgets_or_traces():
    with pytest.raises(SystemExit):
        replay.main([])
