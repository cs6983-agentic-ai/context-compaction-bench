"""Spec §14: view reconstruction equals the logged hash. Scripted-LLM episodes (a fake
`generate` replays the gold calls) run through the real run_one, orchestrator,
CompactingAgent and TraceWriter with a small B so L1/L2 fire several rounds; then, from
the files alone, measures.reconstruct_view must give the logged view_sha256 at every
model call. No LLM calls."""
import pytest

pytest.importorskip("tau2")

import tau2.user.user_simulator as user_simulator  # noqa: E402
from tau2.data_model.message import AssistantMessage, ToolCall  # noqa: E402

import harness.agent  # noqa: E402
from harness import budgets, episode, tokens  # noqa: E402
from harness import tau2_adapter as t  # noqa: E402
from harness.config import RunConfig  # noqa: E402
from harness.evaluation.measures import reconstruct_view  # noqa: E402
from harness.trace import episode_paths, is_complete, read_trace, view_sha256  # noqa: E402

# Unroutable local endpoint: if a fake were ever bypassed, the call fails fast, offline.
NOWHERE = "http://127.0.0.1:9/v1"


def _scripted(replies):
    """Fake generate. A reply is a text, or a list of (name, args, id) tool calls (several
    = parallel calls). Built at call time: τ² orders messages by timestamp."""
    replies = iter(replies)

    def generate(**kwargs):
        reply = next(replies)
        if isinstance(reply, str):
            return AssistantMessage(role="assistant", content=reply)
        return AssistantMessage(role="assistant", content=None, tool_calls=[
            ToolCall(id=i, name=n, arguments=a, requestor="assistant") for n, a, i in reply])
    return generate


def run_scripted(monkeypatch, tmp_path, domain, tid, policy, B, r=0.5, parallel=False):
    """One gold-replay episode via run_one with trigger budget B; returns (summary, trace
    records, SimulationRun loaded back from the .sim.json.gz)."""
    task = t.load_task(domain, tid)
    calls = [[(a.name, dict(a.arguments), f"gold_{i}")]
             for i, a in enumerate(task.evaluation_criteria.actions)]
    if parallel:                                    # first two gold calls in one message
        calls = [calls[0] + calls[1]] + calls[2:]
    monkeypatch.setattr(harness.agent, "generate", _scripted(calls + ["All done."]))
    monkeypatch.setattr(user_simulator, "generate", _scripted(["Hi, I need help.", "###STOP###"]))
    monkeypatch.setattr(episode.budgets, "episode_budget", lambda cfg, preload: {
        "B": B, "target": int(r * B), "P": 0, "D_ref": 0, "max_steps": 200,
        "budget_source": "test", "preload_sha256": budgets.preload_sha256(preload),
        "tokenizer_sha256": tokens.tokenizer_sha256()})
    summary = episode.run_one(RunConfig(
        domain=domain, task_id=tid, policy=policy, r=r, seed=0,
        model="hosted_vllm/scripted", user_model="hosted_vllm/scripted",
        api_base=NOWHERE, num_retries=0, max_steps=200, out_dir=str(tmp_path)))
    sim_path, trace_path = episode_paths(str(tmp_path), summary["episode_id"])
    assert is_complete(trace_path)
    return summary, read_trace(trace_path), t.load_simulation(sim_path)


CASES = [  # domain, task, policy, B, parallel, min rounds, the case must exercise
    ("retail", "64", "L0", 2000, False, 0, set()),
    ("retail", "64", "L1", 2000, False, 2, {"stub"}),
    ("retail", "64", "L2", 2000, False, 2, {"stub", "masked"}),
    ("retail", "64", "L2", 1500, True, 2, {"masked"}),
    ("airline", "7", "L1", 1200, False, 2, {"stub"}),
    ("airline", "7", "L2", 1200, False, 2, {"stub", "masked"}),
]


@pytest.fixture(autouse=True)
def _cl100k():
    tokens.reset()
    yield
    tokens.reset()


@pytest.mark.parametrize("domain,tid,policy,B,parallel,min_rounds,features", CASES,
                         ids=[f"{c[0]}{c[1]}-{c[2]}-B{c[3]}{'-parallel' if c[4] else ''}"
                              for c in CASES])
def test_reconstructed_view_hash_equals_logged_hash_at_every_call(
        monkeypatch, tmp_path, domain, tid, policy, B, parallel, min_rounds, features):
    summary, records, sim = run_scripted(monkeypatch, tmp_path, domain, tid, policy, B,
                                         parallel=parallel)
    assert summary["reward"] == 1.0 and summary["termination"] == "user_stop"
    calls = [r for r in records if r["kind"] == "model_call"]
    rounds = [r for r in records if r["kind"] == "compaction"]
    end = records[-1]
    compacted = [r for r in rounds if r.get("compacted", True)]
    assert len(compacted) == end["rounds"] >= min_rounds
    assert len(rounds) == end["rounds"] + end.get("noop_rounds", 0) + end.get("cut_rounds", 0)
    assert len(calls) == records[-1]["model_calls"] > 0
    seen = set()
    for rec in calls:
        view = reconstruct_view(records, sim, rec["call"])
        assert view_sha256(view) == rec["view_sha256"], f"call {rec['call']}"
        assert len(view) == rec["view_len"]
        if view[0].get("_stub"):
            seen.add("stub")
        if any(str(m.get("content")).startswith("[output hidden:") for m in view):
            seen.add("masked")
    assert features <= seen


def test_a_missing_snapshot_breaks_reconstruction(monkeypatch, tmp_path):
    """Negative control: without the last compaction record some call no longer matches."""
    _, records, sim = run_scripted(monkeypatch, tmp_path, "retail", "64", "L2", 2000)
    last = max(i for i, r in enumerate(records) if r["kind"] == "compaction")
    pruned = records[:last] + records[last + 1:]
    calls = [r for r in pruned if r["kind"] == "model_call"]
    assert any(view_sha256(reconstruct_view(pruned, sim, r["call"])) != r["view_sha256"]
               for r in calls)


@pytest.mark.parametrize("domain,tid,policy,B", [
    ("retail", "64", "L3", 2000), ("retail", "64", "L4", 2000),
    ("airline", "7", "L3", 1200), ("airline", "7", "L4", 1200),
])
def test_l3_l4_reconstruction_includes_the_summary_block(monkeypatch, tmp_path, domain, tid,
                                                         policy, B):
    from harness.summarizer import FakeSummarizer

    monkeypatch.setattr(episode, "build_summarizer", lambda cfg: FakeSummarizer())
    summary, records, sim = run_scripted(monkeypatch, tmp_path, domain, tid, policy, B)
    assert summary["reward"] == 1.0 and summary["termination"] == "user_stop"
    asks = [r for r in records if r["kind"] == "summarizer_call"]
    assert asks and all(a["ok"] for a in asks)
    with_summary = 0
    for rec in (r for r in records if r["kind"] == "model_call"):
        view = reconstruct_view(records, sim, rec["call"])
        assert view_sha256(view) == rec["view_sha256"], f"call {rec['call']}"
        with_summary += bool(view[0].get("_summary"))
    assert with_summary > 0
