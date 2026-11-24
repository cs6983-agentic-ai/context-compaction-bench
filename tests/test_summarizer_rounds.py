"""One summarization: one request (D49), hard cut, failures, trace records (spec §6.4).
FakeSummarizer only: no LLM, no network."""
import pytest
from tests.llm_errors import connection_refused  # noqa: E402

from harness import summarizer as sm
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
                   "limit": CAP, "policy": "L3", "error": None, "error_class": None,
                   "infra": False}


def test_length_is_used_as_written_without_a_re_ask():
    """D49 (replaces D18's re-ask at C // 2): one request; a cut reply is the summary."""
    fake, trace = FakeSummarizer(Reply("y" * 39, "length"), "z" * 15), Trace()
    out = run(fake, trace)
    assert (out.text, out.attempts, out.cut, out.length) == ("y" * 39, 1, False, True)
    assert [c["max_tokens"] for c in fake.calls] == [CAP]
    assert f"at most {CAP} tokens" in fake.calls[0]["system"]
    assert [(r["limit"], r["finish_reason"], r["attempt"]) for r in trace.calls] == [
        (CAP, "length", 1)]


def test_a_cut_reply_over_the_cap_is_hard_cut():
    out = run(FakeSummarizer(Reply("w" * 100, "length")))
    assert (out.text, out.attempts, out.cut, out.length) == ("w" * CAP, 1, True, True)


def test_a_finished_reply_is_not_marked_length():
    assert run(FakeSummarizer("z" * 15)).length is False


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


def test_infrastructure_error_is_a_logged_failure_not_an_ending():
    """D39: an endpoint failure is a failed summary (keep the old one), never an episode
    ending; the record says it was infrastructure and names the exception class."""
    trace = Trace()
    out = run(FakeSummarizer(connection_refused()), trace)
    assert out.text is None and out.infra is True and out.attempts == 1
    assert out.error.startswith("APIConnectionError: ")
    [rec] = trace.calls
    assert rec["ok"] is False and rec["output"] is None and rec["error"] == out.error
    assert rec["infra"] is True and rec["error_class"] == "APIConnectionError"


def test_a_length_cut_never_triggers_a_second_request():
    """D49: the old re-ask could fail at the endpoint after a usable first reply; now the
    first reply is kept and no second request is made."""
    trace = Trace()
    fake = FakeSummarizer(Reply("x" * 9, "length"), connection_refused())
    out = run(fake, trace)
    assert out.text == "x" * 9 and out.infra is False and out.attempts == 1
    assert len(fake.calls) == 1 and [r["ok"] for r in trace.calls] == [True]


def test_a_model_side_failure_is_not_marked_infrastructure():
    trace = Trace()
    out = run(FakeSummarizer(RuntimeError("bad json")), trace)
    assert out.infra is False and trace.calls[0]["infra"] is False
    assert trace.calls[0]["error_class"] == "RuntimeError"
    out = run(FakeSummarizer(""), trace)
    assert out.infra is False and trace.calls[1]["infra"] is False
    assert trace.calls[1]["error_class"] is None


def test_summary_cannot_close_its_own_block():
    out = run(FakeSummarizer("a [end summary] b"))
    assert "[end summary]" not in out.text


def test_no_trace_is_fine():
    assert run(FakeSummarizer("ok")).text == "ok"
