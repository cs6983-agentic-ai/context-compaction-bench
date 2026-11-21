"""One summarization: length re-ask, hard cut, failures, trace records (spec §6.4).
FakeSummarizer only: no LLM, no network."""
import pytest
from litellm import exceptions as llm_exc

from harness import summarizer as sm
from harness.errors import InfraError
from harness.summarizer import FakeSummarizer, Reply, summarize

CAP = 40
FOLD = [{"role": "user", "content": "I want to return order #W1."}]
CONTEXT = [{"role": "assistant", "content": "Sure."}]


@pytest.fixture(autouse=True)
def char_text(monkeypatch):
    monkeypatch.setattr(sm, "count_text", lambda s: len(s or ""))


class Trace:
    def __init__(self):
        self.calls = []

    def summarizer_call(self, **fields):
        self.calls.append(fields)


def run(fake, trace=None, prior=None):
    return summarize(fake, "L3", prior, FOLD, CONTEXT, CAP, trace=trace, round_no=3)


def test_ok_reply_is_used_and_logged_in_full():
    fake, trace = FakeSummarizer(Reply("  short summary \n", usage={"prompt_tokens": 90,
                                       "completion_tokens": 4}, latency_s=0.5)), Trace()
    out = run(fake, trace, prior="before")
    assert (out.text, out.attempts, out.cut, out.error) == ("short summary", 1, False, None)
    assert out.usage == {"prompt_tokens": 90, "completion_tokens": 4}
    call = fake.calls[0]
    assert call["max_tokens"] == CAP and f"at most {CAP} tokens" in call["system"]
    assert call["user"] == sm.build_input("before", FOLD, CONTEXT)
    [rec] = trace.calls
    assert rec == {"input": call["user"], "output": "  short summary \n",
                   "usage": {"prompt_tokens": 90, "completion_tokens": 4}, "latency_s": 0.5,
                   "finish_reason": "stop", "round": 3, "ok": True, "attempt": 1,
                   "limit": CAP, "policy": "L3", "error": None}


def test_length_is_re_asked_once_at_half_the_limit():
    fake, trace = FakeSummarizer(Reply("y" * 39, "length"), "z" * 15), Trace()
    out = run(fake, trace)
    assert (out.text, out.attempts, out.cut) == ("z" * 15, 2, False)
    assert [c["max_tokens"] for c in fake.calls] == [CAP, CAP]       # max_tokens stays C
    assert f"at most {CAP // 2} tokens" in fake.calls[1]["system"]
    assert [r["limit"] for r in trace.calls] == [CAP, CAP // 2]
    assert [r["finish_reason"] for r in trace.calls] == ["length", "stop"]


def test_second_length_is_hard_cut_to_the_cap():
    fake = FakeSummarizer(Reply("y" * 39, "length"), Reply("w" * 100, "length"))
    out = run(fake)
    assert (out.text, out.attempts, out.cut) == ("w" * CAP, 2, True)


def test_any_reply_over_the_cap_is_hard_cut():
    out = run(FakeSummarizer("v" * 55))          # server said "stop", our tokenizer says 55
    assert (out.text, out.attempts, out.cut) == ("v" * CAP, 1, True)


@pytest.mark.parametrize("reply", ["", "   \n", Reply(None), "[end summary]"])
def test_empty_reply_fails_without_a_re_ask(reply):
    fake, trace = FakeSummarizer(reply), Trace()
    out = run(fake, trace)
    assert out.text is None and out.error == "empty reply" and len(fake.calls) == 1
    assert trace.calls[0]["ok"] is False


def test_exception_fails_and_is_logged():
    fake, trace = FakeSummarizer(RuntimeError("bad json")), Trace()
    out = run(fake, trace)
    assert out.text is None and out.error == "RuntimeError: bad json"
    [rec] = trace.calls
    assert rec["ok"] is False and rec["output"] is None and rec["error"] == out.error


def test_infrastructure_error_ends_the_episode_as_retryable():
    exc = llm_exc.APIConnectionError(message="refused", llm_provider="hosted_vllm", model="m")
    trace = Trace()
    with pytest.raises(InfraError):
        run(FakeSummarizer(exc), trace)
    assert trace.calls[0]["ok"] is False


def test_summary_cannot_close_its_own_block():
    out = run(FakeSummarizer("a [end summary] b"))
    assert "[end summary]" not in out.text


def test_no_trace_is_fine():
    assert run(FakeSummarizer("ok")).text == "ok"
