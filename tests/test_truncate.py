"""Truncation re-scorer (harness/evaluation/truncate.py; ROADMAP Step 0, CRITIQUE F1).

The oracle: τ²'s real Orchestrator, driven by scripted agent and user replies, run with
max_steps=N must give the same messages, termination, reward, trace and evaluation rows as
truncate_episode(full episode, N). No LLM calls."""

import json
import os

import pytest

pytest.importorskip("tau2")

import tau2.user.user_simulator as user_simulator  # noqa: E402
from tau2.data_model.message import AssistantMessage, ToolCall  # noqa: E402
from tau2.data_model.tasks import InitialState  # noqa: E402

import harness.agent  # noqa: E402
from harness import tau2_adapter as t  # noqa: E402
from harness.context_manager import make_manager  # noqa: E402
from harness.episode import build_preload  # noqa: E402
from harness.evaluation.run_eval import evaluate_episode  # noqa: E402
from harness.evaluation.truncate import cut_point, truncate_episode  # noqa: E402
from harness.trace import TraceWriter, read_trace  # noqa: E402

NOWHERE = "http://127.0.0.1:9/v1"
SEED1 = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "results/2026-11-25-core-qwen3.5-9b-seed1-dtai/episodes",
)
# (episode, its step count S): max_steps ending at 45 (step 44 a tool call; 8 tool errors),
# max_steps ending at 44 (L0), and two natural user stops with reward 1.0
SAVED = [
    ("airline_32_L2_r0.5_s1", 45),
    ("airline_44_L0_r1.0_s1", 44),
    ("airline_23_L0_r1.0_s1", 35),
    ("airline_7_L2_r0.5_s1", 37),
]


def _saved(eid):
    path = os.path.join(SEED1, eid)
    return read_trace(path + ".trace.jsonl.gz"), t.load_simulation(path + ".sim.json.gz")


def _scripted(replies):
    """Next reply, built at call time (τ² orders the trajectory by timestamp). A reply is a
    text, a list of (name, arguments, call id) tool calls, or a (text, calls) pair."""
    replies = iter(replies)

    def generate(**kwargs):
        reply = next(replies)
        text, calls = (
            (reply, None)
            if isinstance(reply, str)
            else reply
            if isinstance(reply, tuple)
            else (None, reply)
        )
        return AssistantMessage(
            role="assistant",
            content=text,
            tool_calls=calls
            and [ToolCall(id=i, name=n, arguments=a, requestor="assistant") for n, a, i in calls],
        )

    return generate


def _script_of(messages, preload_msgs):
    """Agent and user replies that replay a saved trajectory."""
    agent, user = [], []
    for m in messages[preload_msgs:]:
        if m.role == "assistant":
            agent.append(
                (
                    m.content,
                    m.tool_calls and [(c.name, dict(c.arguments), c.id) for c in m.tool_calls],
                )
            )
        elif m.role == "user":
            user.append(m.content)
    return agent, user


def _run(monkeypatch, tmp_path, cfg, agent, user, max_steps):
    """Run the real orchestrator; returns (trace records, sim) like run_one writes them."""
    task = t.load_task(cfg["domain"], cfg["task_id"])
    preload = build_preload(cfg["domain"], task, t.fresh_environment(cfg["domain"]))
    task.initial_state = InitialState(message_history=preload)
    monkeypatch.setattr(harness.agent, "generate", _scripted(agent))
    monkeypatch.setattr(user_simulator, "generate", _scripted(user))
    path = str(tmp_path / f"cap{max_steps}.trace.jsonl.gz")
    trace = TraceWriter(path)
    trace.meta({"episode_id": "e", "config": cfg, "preload_msgs": len(preload)})
    res = t.run_episode(
        cfg["domain"],
        task,
        "hosted_vllm/scripted",
        "hosted_vllm/scripted",
        seed=0,
        trace=trace,
        manager=make_manager(cfg["policy"], trigger_budget_B=cfg["B"], r=cfg["r"]),
        agent_args={"temperature": 0.0, "api_base": NOWHERE, "num_retries": 0},
        user_args={"temperature": 0.7, "api_base": NOWHERE, "num_retries": 0},
        max_steps=max_steps,
    )
    trace.end(termination=res["termination"])
    trace.close()
    return read_trace(path), res["sim"]


def _msgs(messages):
    return [
        (
            m.role,
            m.content,
            [(c.name, c.arguments, c.id) for c in getattr(m, "tool_calls", None) or []],
            getattr(m, "error", None),
        )
        for m in messages
    ]


def _calls(records):
    return [
        {k: v for k, v in r.items() if k != "latency_s"}
        for r in records
        if r["kind"] in ("model_call", "compaction", "summarizer_call")
    ]


def _rows(records, sim):
    res = evaluate_episode(records, sim)
    return json.dumps(res, sort_keys=True, default=str)


def _assert_same(cut, oracle):
    (rec, sim), (orec, osim) = cut, oracle
    assert _msgs(sim.messages) == _msgs(osim.messages)
    assert sim.termination_reason == osim.termination_reason
    assert sim.reward_info.reward == osim.reward_info.reward
    assert rec[-1]["termination"] == orec[-1]["termination"]
    assert _calls(rec) == _calls(orec)
    assert [r["kind"] for r in rec] == [r["kind"] for r in orec]
    assert _rows(rec, sim) == _rows(orec, osim)


def _cfg(domain, task_id, policy="L0", B=10**9, r=1.0):
    return {"domain": domain, "task_id": task_id, "seed": 0, "policy": policy, "r": r, "B": B}


# --------------------------------------------------------------------------- #
# The τ² oracle
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("eid,S", SAVED)
def test_saved_episode_matches_real_orchestrator(monkeypatch, tmp_path, eid, S):
    records, saved = _saved(eid)
    meta = records[0]
    c = meta["config"]
    cfg = _cfg(c["domain"], c["task_id"], c["policy"], meta["B"], c["r"])
    agent, user = _script_of(saved.messages, meta["preload_msgs"])
    # the replay reproduces the saved trajectory (a cap above S never binds)
    cap = meta["max_steps"] if records[-1]["termination"] == "max_steps" else 200
    full = _run(monkeypatch, tmp_path, cfg, agent, user, max_steps=cap)
    assert _msgs(full[1].messages) == _msgs(saved.messages)
    assert full[1].reward_info.reward == saved.reward_info.reward
    # the script ends where the saved run did: no oracle beyond its cap
    for n in sorted({n for n in (10, 25, 43, 44, S, S + 1) if n <= cap}):
        oracle = _run(monkeypatch, tmp_path, cfg, agent, user, max_steps=n)
        _assert_same(truncate_episode(*full, n), oracle)
        # the saved files cut the same way (their trace has real usage, so no rows check)
        rec, sim = truncate_episode(records, saved, n)
        assert _msgs(sim.messages) == _msgs(oracle[1].messages)
        orec, osim = oracle
        assert (sim.termination_reason, sim.reward_info.reward, rec[-1]["termination"]) == (
            osim.termination_reason,
            osim.reward_info.reward,
            orec[-1]["termination"],
        )
        assert [(r["call"], r["history_len"]) for r in rec if r["kind"] == "model_call"] == [
            (r["call"], r["history_len"]) for r in oracle[0] if r["kind"] == "model_call"
        ]


def test_natural_stop_at_n_is_max_steps(monkeypatch, tmp_path):
    # τ² checks termination after the step; MAX_STEPS overwrites a same-step user stop
    records, saved = _saved("airline_23_L0_r1.0_s1")
    cut = truncate_episode(records, saved, 35)
    assert cut[1].messages == saved.messages
    assert cut[1].termination_reason.value == "max_steps" and cut[1].reward_info.reward == 0.0
    assert truncate_episode(records, saved, 36) == (records, saved)


def _user_id(task_id):
    task = t.load_task("airline", task_id)
    return (
        next(
            m
            for m in build_preload("airline", task, t.fresh_environment("airline"))
            if m.tool_calls and m.tool_calls[0].name == "get_user_details"
        )
        .tool_calls[0]
        .arguments["user_id"]
    )


def test_multi_tool_call_step(monkeypatch, tmp_path):
    uid = _user_id("7")
    agent = [
        "Let me look.",
        [
            ("get_user_details", {"user_id": uid}, "a1"),
            ("get_reservation_details", {"reservation_id": "NOPE00"}, "a2"),
            ("list_all_airports", {}, "a3"),
        ],
        "Found it. Anything else?",
        "Bye.",
    ]
    user = ["Hi, I need help.", "My id is " + uid, "No.", "###STOP###"]
    cfg = _cfg("airline", "7")
    full = _run(monkeypatch, tmp_path, cfg, agent, user, max_steps=200)
    assert full[1].termination_reason.value == "user_stop"
    for n in range(1, 10):
        oracle = _run(monkeypatch, tmp_path, cfg, agent, user, max_steps=n)
        cut = truncate_episode(*full, n)
        _assert_same(cut, oracle)
    # step 4 is the 3-call message: τ² skips the check (to_role ENV) and runs the batch
    m, reason = cut_point(full[1].messages, full[0][0]["preload_msgs"], 4)
    assert [x.role for x in full[1].messages[m - 4 : m]] == ["assistant", "tool", "tool", "tool"]
    assert reason == "max_steps"


def test_too_many_errors_overrides_max_steps(monkeypatch, tmp_path):
    bad = [
        ("get_reservation_details", {"reservation_id": f"NOPE{i:02d}"}, f"b{i}") for i in range(10)
    ]
    agent = ["Hello.", bad[:4], bad[4:8], bad[8:], "Sorry.", "Bye."]
    user = ["Hi.", "Thanks.", "###STOP###"]
    cfg = _cfg("airline", "7")
    full = _run(monkeypatch, tmp_path, cfg, agent, user, max_steps=200)
    assert full[1].termination_reason.value == "too_many_errors"
    for n in range(1, 10):
        oracle = _run(monkeypatch, tmp_path, cfg, agent, user, max_steps=n)
        _assert_same(truncate_episode(*full, n), oracle)


def test_harness_ending_after_the_cap(monkeypatch, tmp_path):
    # the agent's empty replies end the run (agent_empty, early_end) at step 4; a cap at
    # step 3 stops τ² before that model call, so the failed call and early_end go
    agent = ["Sure."] + [""] * (harness.agent.EMPTY_RETRIES + 1)
    user = ["Hi.", "Thanks."]
    cfg = _cfg("airline", "7")
    full = _run(monkeypatch, tmp_path, cfg, agent, user, max_steps=200)
    assert full[0][-1]["termination"] == "agent_empty"
    assert any(r["kind"] == "early_end" for r in full[0])
    for n in range(1, 6):
        oracle = _run(monkeypatch, tmp_path, cfg, agent, user, max_steps=n)
        _assert_same(truncate_episode(*full, n), oracle)


# --------------------------------------------------------------------------- #
# Composition and identity
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("eid,S", SAVED)
def test_composition_and_identity(eid, S):
    records, saved = _saved(eid)
    for a in (5, 17, 30, 44):
        for b in (3, 17, 29, 44):
            once = truncate_episode(records, saved, min(a, b))
            twice = truncate_episode(*truncate_episode(records, saved, a), b)
            assert _msgs(twice[1].messages) == _msgs(once[1].messages)
            assert twice[0] == once[0]
            assert (twice[1].termination_reason, twice[1].reward_info) == (
                once[1].termination_reason,
                once[1].reward_info,
            )
    if records[-1]["termination"] == "max_steps":  # the run's cap stopped it: no extending
        with pytest.raises(ValueError):
            truncate_episode(records, saved, records[0]["max_steps"] + 1)
    else:
        assert truncate_episode(records, saved, S + 1) == (records, saved)
        assert truncate_episode(records, saved, 1000) == (records, saved)


def test_cap_44_is_identity_on_cap_44_runs():
    for eid, _ in SAVED:
        records, saved = _saved(eid)
        assert truncate_episode(records, saved, 44) == (records, saved)


def test_cut_trace_drops_usage_and_early_end():
    records, saved = _saved("airline_32_L2_r0.5_s1")
    rec, sim = truncate_episode(records, saved, 20)
    assert rec[0] is records[0]
    assert rec[-1] == {"kind": "end", "termination": "max_steps", "cut_rounds": 0, "max_steps": 20}
    assert all(r["history_len"] < len(sim.messages) for r in rec if r["kind"] == "model_call")
    assert not any(r["kind"] == "early_end" for r in rec)


def test_rejects_nonpositive_cap_and_user_tool_messages():
    records, saved = _saved("airline_23_L0_r1.0_s1")
    with pytest.raises(ValueError):
        truncate_episode(records, saved, 0)
    msgs = list(saved.messages)
    i = next(k for k, m in enumerate(msgs) if m.role == "tool")
    msgs[i] = msgs[i].model_copy(update={"requestor": "user"})
    with pytest.raises(ValueError, match="user-side tool"):
        truncate_episode(records, saved.model_copy(update={"messages": msgs}), 10)
