"""CompactingAgent: empty-reply retry and error mapping (spec §6.6; defect 8).
τ²'s `generate` is replaced by a scripted fake: no LLM, no network."""
import pytest

pytest.importorskip("tau2")

from litellm import exceptions as llm_exc  # noqa: E402
from tau2.data_model.message import AssistantMessage, UserMessage  # noqa: E402

from harness import agent as agent_mod  # noqa: E402
from harness.agent import CompactingAgent  # noqa: E402
from harness.context_manager import make_manager  # noqa: E402
from harness.errors import ContextOverflow, EmptyAgentResponse, InfraError  # noqa: E402


class Script:
    """Fake `generate`: returns (or raises) the scripted items in order; records calls."""

    def __init__(self, *items):
        self.items = list(items)
        self.calls = []

    def __call__(self, model, messages, tools=None, call_name=None, **kwargs):
        self.calls.append({"messages": messages, **kwargs})
        item = self.items.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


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


def empty():
    return AssistantMessage(role="assistant", content=None)


def text(s):
    return AssistantMessage(role="assistant", content=s)


def make_agent(trace=None):
    a = CompactingAgent(tools=[], domain_policy="Be helpful.", llm="hosted_vllm/fake",
                        llm_args={"temperature": 0.0, "max_tokens": 2048})
    a.set_seed(7)
    return a.configure_compaction(make_manager("L0", 10_000, 0.5), trace)


def ask(agent, content="Hi, I need help with an order."):
    state = agent.get_init_state()
    return agent.generate_next_message(UserMessage(role="user", content=content), state)


def test_empty_reply_is_retried_with_seed_plus_k(monkeypatch):
    fake = Script(empty(), empty(), text("How can I help?"))
    monkeypatch.setattr(agent_mod, "generate", fake)
    trace = Trace()
    reply, _ = ask(make_agent(trace))
    assert reply.content == "How can I help?"
    assert [c["seed"] for c in fake.calls] == [7, 8, 9]
    assert all(c["max_tokens"] == 2048 for c in fake.calls)
    assert trace.records[-1]["kind"] == "model_call" and trace.records[-1]["retries"] == 2


def test_three_empty_replies_raise_agent_empty(monkeypatch):
    fake = Script(empty(), empty(), AssistantMessage(role="assistant", content="   "))
    monkeypatch.setattr(agent_mod, "generate", fake)
    trace = Trace()
    with pytest.raises(EmptyAgentResponse) as info:
        ask(make_agent(trace))
    assert info.value.label == "agent_empty"
    assert len(fake.calls) == 3
    assert trace.records[-1]["retries"] == 2          # logged even though the call failed


def test_seed_is_not_mutated_by_retries(monkeypatch):
    fake = Script(empty(), text("ok"))
    monkeypatch.setattr(agent_mod, "generate", fake)
    agent = make_agent()
    ask(agent)
    assert agent.llm_args["seed"] == 7


def test_context_overflow_maps_to_context_window_exceeded(monkeypatch):
    fake = Script(llm_exc.ContextWindowExceededError(message="too long", model="m",
                                                     llm_provider="hosted_vllm"))
    monkeypatch.setattr(agent_mod, "generate", fake)
    with pytest.raises(ContextOverflow) as info:
        ask(make_agent())
    assert info.value.reason == "CONTEXT_WINDOW_EXCEEDED"
    assert len(fake.calls) == 1                         # never retried


def test_connection_error_is_retryable_infra(monkeypatch):
    fake = Script(llm_exc.APIConnectionError(message="refused", model="m",
                                             llm_provider="hosted_vllm"))
    monkeypatch.setattr(agent_mod, "generate", fake)
    with pytest.raises(InfraError) as info:
        ask(make_agent())
    assert info.value.retryable is True


def test_unknown_errors_propagate(monkeypatch):
    monkeypatch.setattr(agent_mod, "generate", Script(KeyError("bug")))
    with pytest.raises(KeyError):
        ask(make_agent())
