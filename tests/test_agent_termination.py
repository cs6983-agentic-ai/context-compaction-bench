"""Integration (τ² venv, no LLM): an episode ended by an exception is closed with the
mapped termination and keeps its trajectory (spec §6.6; defect 8).

Agent cases: the task's history is one customer message, so τ² calls the agent first and
never reaches the simulator. Simulator case: the history ends with the agent's greeting,
so τ² calls the simulator first. τ²'s `generate` is replaced where each side imports it.
"""
import copy

import pytest

pytest.importorskip("tau2")

from litellm import exceptions as llm_exc  # noqa: E402
from tau2.data_model.message import AssistantMessage, UserMessage  # noqa: E402
from tau2.data_model.simulation import TerminationReason  # noqa: E402
from tau2.data_model.tasks import InitialState  # noqa: E402
from tau2.user import user_simulator as user_mod  # noqa: E402

from harness import agent as agent_mod  # noqa: E402
from harness import tau2_adapter as t  # noqa: E402
from harness.context_manager import make_manager  # noqa: E402

OPENING = "Hi, I want to return an item from my last order."


def _task(first=None):
    task = copy.deepcopy(t.all_tasks("retail")[0])
    first = first or UserMessage(role="user", content=OPENING)
    task.initial_state = InitialState(message_history=[first])
    return task


class Trace:
    """Stands in for harness.trace.TraceWriter: each call becomes {"kind": <method>, ...}."""

    def __init__(self):
        self.records = []

    def compaction(self, event, snapshot):
        self.records.append({"kind": "compaction", "event": event, "snapshot": snapshot})

    def model_call(self, **fields):
        self.records.append({"kind": "model_call", **fields})

    def early_end(self, **fields):
        self.records.append({"kind": "early_end", **fields})


# Unroutable local endpoint: if a test ever reached a real LLM call it fails fast, offline.
NOWHERE = "http://127.0.0.1:9/v1"


def _run(monkeypatch, outcome, max_steps=10, first=None):
    def fake_generate(model, messages, tools=None, call_name=None, **kwargs):
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    monkeypatch.setattr(agent_mod, "generate", fake_generate)
    trace = Trace()
    res = t.run_episode("retail", _task(first), "hosted_vllm/agent", "hosted_vllm/user", seed=1,
                        manager=make_manager("L0", 100_000, 0.5), trace=trace,
                        agent_args={"temperature": 0.0, "api_base": NOWHERE, "num_retries": 0},
                        user_args={"temperature": 0.7, "api_base": NOWHERE, "num_retries": 0},
                        max_steps=max_steps)
    return res, trace


def test_empty_replies_end_the_episode_as_agent_empty(monkeypatch):
    res, trace = _run(monkeypatch, AssistantMessage(role="assistant", content=None))
    assert res["termination"] == "agent_empty"
    assert res["reward"] == 0.0
    assert res["retryable"] is False
    assert [m.content for m in res["messages"]] == [OPENING]     # trajectory kept
    assert trace.records[-1]["kind"] == "early_end"
    assert trace.records[-1]["label"] == "agent_empty"


def test_context_overflow_ends_as_context_window_exceeded(monkeypatch):
    err = llm_exc.ContextWindowExceededError(message="too long", model="m",
                                             llm_provider="hosted_vllm")
    res, _ = _run(monkeypatch, err)
    assert res["termination"] == "context_window_exceeded"
    assert res["retryable"] is False


def test_infrastructure_error_is_marked_retryable(monkeypatch):
    err = llm_exc.APIConnectionError(message="refused", model="m", llm_provider="hosted_vllm")
    res, _ = _run(monkeypatch, err)
    assert res["termination"] == "infrastructure_error"
    assert res["retryable"] is True


def test_close_early_sets_the_tau2_termination_reason(monkeypatch):
    seen = {}
    real = t.close_early

    def spy(orch, exc):
        sim = real(orch, exc)
        seen["reason"] = sim.termination_reason
        return sim

    monkeypatch.setattr(t, "close_early", spy)
    err = llm_exc.ContextWindowExceededError(message="too long", model="m",
                                             llm_provider="hosted_vllm")
    _run(monkeypatch, err)
    assert seen["reason"] == TerminationReason.CONTEXT_WINDOW_EXCEEDED


def test_normal_termination_is_the_plain_tau2_value(monkeypatch):
    # max_steps=1 ends the run right after the agent's reply, before the simulator is called.
    res, _ = _run(monkeypatch, AssistantMessage(role="assistant", content="How can I help?"),
                  max_steps=1)
    assert res["termination"] == "max_steps"
    assert res["retryable"] is False


def _user_fails(monkeypatch, err):
    def broken(*args, **kwargs):
        raise err

    monkeypatch.setattr(user_mod, "generate", broken)
    greeting = AssistantMessage(role="assistant", content="Hi! How can I help you today?")
    return _run(monkeypatch, AssistantMessage(role="assistant", content="unused"), first=greeting)


def test_simulator_connection_error_is_retryable_infra(monkeypatch):
    err = llm_exc.APIConnectionError(message="refused", model="m", llm_provider="hosted_vllm")
    res, _ = _user_fails(monkeypatch, err)
    assert res["termination"] == "infrastructure_error"
    assert res["retryable"] is True


def test_other_simulator_errors_propagate(monkeypatch):
    err = llm_exc.BadRequestError(message="bad request", model="m", llm_provider="hosted_vllm")
    with pytest.raises(llm_exc.BadRequestError):
        _user_fails(monkeypatch, err)
