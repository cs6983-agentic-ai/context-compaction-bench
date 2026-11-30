"""Re-run the context manager over committed seed-2 traces (fp4-35k.43).

For each episode, a fresh `make_manager` (policy, B, r from the trace meta) is called at
every logged model call with the sim's history cut to that call's `history_len`, exactly
as `CompactingAgent` called it. The test then checks, call by call, that the manager

  * fires at exactly the calls that have a `compaction` record, with the same event and
    snapshot (rule, dropped/masked/summarized, tokens, overshoot, stub, ...);
  * yields the logged view: `view_sha256`, `view_len`, `view_tokens`, `summary_tokens`;
  * ends with the logged round counts and `stub_inserts`.

Unlike `tests/test_trace_reconstruction.py` (which rebuilds views from the logged
snapshots via `measures.reconstruct_view`), nothing here is read back from a snapshot:
the views come from the manager's own decisions. L3/L4 get a replay summarizer that
asserts each request (input text, token limit) matches the logged `summarizer_call` and
returns the logged reply, so `summarize()`'s cleaning and cutting run again too.

The episodes cover the airline regime where the protected units exceed B (review R1-5:
truncation fallback, overshoot, a view still above B after the round, a round on the
very next call) and a retail control for L2 and L3.

Integration: needs the pinned Qwen3.5-9B tokenizer.json in the Hugging Face cache
(uv run python -m harness.tokens fetch) and the τ² clone.
Run: uv run pytest -m integration tests/test_replay_committed_traces.py -v
"""
from pathlib import Path

import pytest

pytestmark = pytest.mark.integration
pytest.importorskip("tau2")

from harness import tau2_adapter as t  # noqa: E402
from harness import tokens, trace  # noqa: E402
from harness.context_manager import make_manager  # noqa: E402
from harness.summarizer import Reply, prompt_sha256  # noqa: E402
from harness.trace import model_view, view_sha256  # noqa: E402

RUN = Path(__file__).resolve().parent.parent / "results" / "2026-11-25-core-qwen3.5-9b-seed2"

# episode id: features the trace must show (so the case keeps testing what it is for)
#   overshoot   a round missed r·B
#   above_B     a round left the view (plus summary) above B: protected units > B
#   refire      rounds on two consecutive calls
#   truncate    the truncation fallback ran (L2 / L3 / L4) or truncation (L1)
#   mask, summarize, stub
EPISODES = {
    "airline_25_L2_r0.7_s2": {"overshoot", "above_B", "refire", "truncate", "mask", "stub"},
    "airline_15_L1_r0.5_s2": {"overshoot", "above_B", "refire", "truncate"},
    "airline_15_L4_r0.7_s2": {"overshoot", "above_B", "refire", "truncate", "summarize",
                              "stub"},
    "retail_13_L2_r0.5_s2": {"mask", "truncate"},
    "retail_13_L3_r0.7_s2": {"summarize"},
}


def _cached_tokenizer(spec: str) -> None:
    from huggingface_hub import hf_hub_download

    repo, rev = spec[len("hf:"):].split("@")
    try:
        hf_hub_download(repo_id=repo, filename="tokenizer.json", revision=rev,
                        local_files_only=True)
    except Exception:
        pytest.skip(f"{repo}@{rev[:7]} tokenizer.json not cached; "
                    "run: uv run python -m harness.tokens fetch")


class ReplaySummarizer:
    """Answers each summarizer request with the logged reply, in order, after checking
    the request is the one the live run sent."""

    def __init__(self, records):
        self.calls = [r for r in records if r["kind"] == "summarizer_call"]
        self.n = 0

    def complete(self, system, user, max_tokens):
        assert self.n < len(self.calls), "more summarizer requests than the trace logged"
        rec = self.calls[self.n]
        self.n += 1
        assert user == rec["input"], f"summarizer input differs at round {rec['round']}"
        assert max_tokens == rec["limit"]
        assert rec["ok"], "a failed summarizer call is not replayed here"
        return Reply(rec["output"], rec["finish_reason"], rec["usage"], rec["latency_s"])

    def describe(self):
        return {"kind": "replay"}


@pytest.fixture(autouse=True)
def _reset_tokens():
    tokens.reset()
    yield
    tokens.reset()


@pytest.mark.parametrize("episode_id", list(EPISODES))
def test_manager_reproduces_every_logged_round_and_view(episode_id):
    sim_path, trace_path = trace.episode_paths(str(RUN), episode_id)
    records = trace.read_trace(trace_path)
    assert trace.is_complete(trace_path)
    meta, end = records[0], records[-1]
    cfg = meta["config"]

    _cached_tokenizer(meta["tokenizer"])
    tokens.configure(meta["tokenizer"])
    assert tokens.tokenizer_sha256() == meta["tokenizer_sha256"]

    summarizer = ReplaySummarizer(records)
    mgr = make_manager(cfg["policy"], meta["B"], cfg["r"], summarizer=summarizer)
    assert mgr.target == meta["target"]
    want = {k: v for k, v in meta["manager"].items() if k != "summarizer"}
    assert {k: v for k, v in mgr.describe().items() if k != "summarizer"} == want
    if "summary_prompt_sha256" in want:
        assert want["summary_prompt_sha256"] == prompt_sha256(cfg["policy"])

    history = t.to_dicts(t.load_simulation(sim_path).messages)
    logged = {r["call"]: r for r in records if r["kind"] == "compaction"}
    calls = [r for r in records if r["kind"] == "model_call"]
    assert len(calls) == end["model_calls"] > 0

    seen, fired = set(), []
    for rec in calls:
        h = history[:rec["history_len"]]
        view, event = mgr.compact(h)
        where = f"{episode_id} call {rec['call']}"
        if event is None:
            assert rec["call"] not in logged, f"{where}: logged a round, replay did not fire"
        else:
            assert rec["call"] in logged, f"{where}: replay fired, no round logged"
            got = {k: v for k, v in event.items() if k != "view_idx"}
            assert got == logged[rec["call"]]["event"], where
            assert mgr.snapshot(h) == logged[rec["call"]]["snapshot"], where
            fired.append(rec["call"])
            seen |= {a for a in ("mask", "truncate", "summarize") if a in event["rule"]}
            if event["overshoot"]:
                seen.add("overshoot")
            if event["tokens_after"] > event["B"]:
                seen.add("above_B")
        assert view_sha256(model_view(view, mgr.summary_block())) == rec["view_sha256"], where
        assert len(view) == rec["view_len"], where
        assert tokens.count_tokens(view) == rec["view_tokens"], where
        assert mgr.summary_tokens() == rec["summary_tokens"], where
        if view and view[0].get("_stub"):
            seen.add("stub")

    assert fired == sorted(logged)
    if any(b == a + 1 for a, b in zip(fired, fired[1:])):
        seen.add("refire")
    assert summarizer.n == len(summarizer.calls)
    counts = mgr.round_counts()
    assert counts == {k: end[k] for k in counts}
    assert mgr.stub_inserts == end["stub_inserts"]
    missing = EPISODES[episode_id] - seen
    assert not missing, f"{episode_id} no longer shows {missing}"
