"""Summarizer for L3/L4: protocol, offline fake, LiteLLM client, input format (spec §6.4).

FP2 §2.3: "a running summary of at most min(512, 0.25·r·B) tokens, written by the same
model ... role-typed input ... sees the recent dialogue as read-only context".

Input:  `summarize(summarizer, policy, prior, fold, context, cap, ...)` gets the previous
        summary (or None), the messages being folded now and the messages that stay
        visible, as OpenAI-style dicts (`tau2_adapter.to_dicts`).
Output: an `Outcome`: the new summary text, or text=None when the call failed (the
        caller then keeps the old summary and drops what it would have folded; D39).

Request: system = harness/prompts/summarize_<policy>.txt (body only, "{limit}" filled in);
user = role-typed, escaped events:
    <EVENT role=PRIOR_SUMMARY>...</EVENT>                    (if there is one)
    <EVENT role=CUSTOMER|AGENT|AGENT_TOOL_CALL|TOOL_RESULT>  (the folded messages, in order)
    <CONTEXT> ...the visible messages as events, read-only... </CONTEXT>
Message text is escaped (&, <, >), so a customer turn or a tool result can never close an
event or open a forged one.

Length and failures (spec §6.4). Every request has max_tokens = cap C.
  * finish_reason == "length": ask once more with the prompt's limit halved (C // 2);
    if that is cut off too, its text is used, hard-cut to C.
  * Any accepted text is hard-cut to C with the configured tokenizer (`cut_to`), since the
    server's count and ours can differ by a few tokens.
  * Empty text, or an exception from the request: text=None (caller: keep the old
    summary, drop the units it would have folded; D39).
  * Infrastructure errors (connection, timeout, 5xx after LiteLLM's retries) are a
    summary failure like any other (D39, user decision 2026-11-20; this replaces D19,
    which ended the episode as retryable): `infra` is set, nothing is raised, and the
    episode goes on. Exceptions outside the request (e.g. a broken prompt template)
    still escape.
Each request is logged with `trace.summarizer_call(...)` when a trace is given; a failed
one has ok=false, `error` ("<ExceptionClass>: <message>" or "empty reply"), `error_class`
(the exception's class name, None for an empty reply) and `infra` (bool).
"""
import hashlib
import html
import os
import time
from dataclasses import dataclass, field
from typing import Protocol

from harness.tokens import count_text

PROMPT_DIR = os.path.join(os.path.dirname(__file__), "prompts")
PROMPT_MARK = "=== PROMPT ==="     # everything above this line is a header, never sent
MAX_CAP = 512                      # FP2 §2.3
CAP_FRACTION = 0.25


def summary_cap(B: int, r: float) -> int:
    """C = min(512, floor(0.25 · r · B)) (spec §6.4). The epsilon keeps 0.25·0.3·2000
    from flooring to 149 through float error."""
    return min(MAX_CAP, int(CAP_FRACTION * r * B + 1e-9))


# --------------------------------------------------------------------------- #
# Prompts
# --------------------------------------------------------------------------- #
def prompt_path(policy: str) -> str:
    return os.path.join(PROMPT_DIR, f"summarize_{policy}.txt")


def load_prompt(policy: str) -> tuple[str, str]:
    """(header, body) of the policy's prompt file. Only the body is sent."""
    with open(prompt_path(policy), encoding="utf-8") as f:
        lines = f.read().splitlines(keepends=True)
    marks = [i for i, line in enumerate(lines) if line.rstrip("\n") == PROMPT_MARK]
    if not marks:
        raise ValueError(f"{prompt_path(policy)}: no '{PROMPT_MARK}' line")
    return "".join(lines[:marks[0]]), "".join(lines[marks[0] + 1:])


def prompt_sha256(policy: str) -> str:
    """Hash of the whole prompt file, header included (for trace meta and run.json)."""
    with open(prompt_path(policy), "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def system_prompt(policy: str, limit: int) -> str:
    return load_prompt(policy)[1].replace("{limit}", str(limit))


# --------------------------------------------------------------------------- #
# Role-typed input
# --------------------------------------------------------------------------- #
def escape(text) -> str:
    return html.escape(text if isinstance(text, str) else "", quote=False)


def _event(role: str, text: str, tool: str | None = None) -> str:
    attr = f" tool={tool}" if tool else ""
    return f"<EVENT role={role}{attr}>{escape(text)}</EVENT>"


def render_events(messages: list[dict]) -> list[str]:
    """One <EVENT> per message part. System messages and the user-query stub are skipped."""
    out = []
    for m in messages:
        role = m.get("role")
        if m.get("_stub") or role == "system":
            continue
        if role == "user":
            out.append(_event("CUSTOMER", m.get("content")))
        elif role == "assistant":
            if m.get("content"):
                out.append(_event("AGENT", m["content"]))
            for tc in m.get("tool_calls") or []:
                fn = tc.get("function", {})
                out.append(_event("AGENT_TOOL_CALL",
                                  f"{fn.get('name', '')}({fn.get('arguments', '')})"))
        elif role == "tool":
            out.append(_event("TOOL_RESULT", m.get("content"), tool=m.get("name") or "tool"))
    return out


def build_input(prior: str | None, fold: list[dict], context: list[dict]) -> str:
    parts = [_event("PRIOR_SUMMARY", prior)] if prior else []
    parts += render_events(fold)
    parts += ["<CONTEXT>"] + render_events(context) + ["</CONTEXT>"]
    return "\n".join(parts)


def cut_to(text: str, cap: int) -> str:
    """Longest prefix of `text` with at most `cap` tokens (configured tokenizer)."""
    if count_text(text) <= cap:
        return text
    lo, hi = 0, len(text)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if count_text(text[:mid]) <= cap:
            lo = mid
        else:
            hi = mid - 1
    return text[:lo]


# --------------------------------------------------------------------------- #
# Summarizers
# --------------------------------------------------------------------------- #
@dataclass
class Reply:
    text: str | None
    finish_reason: str | None = "stop"
    usage: dict | None = None
    latency_s: float = 0.0


class Summarizer(Protocol):
    def complete(self, system: str, user: str, max_tokens: int) -> Reply: ...


class FakeSummarizer:
    """Deterministic and offline (tests, dry runs).

    Each scripted item answers one request, in order: a str -> that text with
    finish_reason "stop"; a Reply -> as given (e.g. Reply("x" * 5000, "length") runs long);
    an exception -> raised. After the script: "fake summary <n>: <k> events", where k
    counts the events outside <CONTEXT>.
    """

    def __init__(self, *script):
        self.script = list(script)
        self.calls: list[dict] = []

    def complete(self, system: str, user: str, max_tokens: int) -> Reply:
        self.calls.append({"system": system, "user": user, "max_tokens": max_tokens})
        if self.script:
            item = self.script.pop(0)
            if isinstance(item, BaseException):
                raise item
            return item if isinstance(item, Reply) else Reply(item)
        k = user.split("<CONTEXT>")[0].count("<EVENT ")
        return Reply(f"fake summary {len(self.calls)}: {k} events",
                     usage={"prompt_tokens": 0, "completion_tokens": 0})

    def describe(self) -> dict:
        return {"kind": "fake"}


# --------------------------------------------------------------------------- #
# One summarization (with the length re-ask and the failure rules)
# --------------------------------------------------------------------------- #
@dataclass
class Outcome:
    text: str | None                 # None: failed; keep the old summary, drop the fold
    attempts: int = 0
    cut: bool = False                # hard-cut to the cap
    error: str | None = None
    infra: bool = False              # the failure was the endpoint's (errors.InfraError)
    usage: dict = field(default_factory=lambda: {"prompt_tokens": 0, "completion_tokens": 0})


def _clean(text: str | None, footer: str) -> str:
    """Strip, and remove the block's own end marker so a summary cannot close its block."""
    return (text or "").replace(footer, "").strip()


def summarize(summarizer, policy: str, prior: str | None, fold: list[dict],
              context: list[dict], cap: int, trace=None, round_no: int | None = None,
              footer: str = "[end summary]") -> Outcome:
    user = build_input(prior, fold, context)
    out = Outcome(text=None)
    for attempt, limit in ((1, cap), (2, max(1, cap // 2))):
        out.attempts = attempt
        system = system_prompt(policy, limit)
        try:
            reply = summarizer.complete(system, user, cap)
        except Exception as exc:
            from harness.errors import InfraError, classify_llm_error

            out.infra = isinstance(classify_llm_error(exc), InfraError)
            out.error = f"{type(exc).__name__}: {exc}"[:500]
            _log(trace, user, None, None, 0.0, None, round_no, False, attempt, limit, policy,
                 out.error, error_class=type(exc).__name__, infra=out.infra)
            return out
        for k in out.usage:
            out.usage[k] += (reply.usage or {}).get(k) or 0
        text = _clean(reply.text, footer)
        ok = bool(text)
        _log(trace, user, reply.text, reply.usage, reply.latency_s, reply.finish_reason,
             round_no, ok, attempt, limit, policy, None if ok else "empty reply",
             error_class=None, infra=False)
        if not ok:
            out.error = "empty reply"
            return out
        if reply.finish_reason == "length" and attempt == 1:
            continue                              # re-ask once at half the limit
        cut = cut_to(text, cap)
        out.text, out.cut = cut.strip() or None, cut != text
        if out.text is None:
            out.error = "empty after cut"
        return out
    return out   # unreachable: attempt 2 always returns


def _log(trace, user, output, usage, latency_s, finish_reason, round_no, ok, attempt, limit,
         policy, error, error_class, infra):
    if trace is None:
        return
    trace.summarizer_call(
        input=user, output=output, usage=usage, latency_s=latency_s,
        finish_reason=finish_reason, round=round_no, ok=ok,
        attempt=attempt, limit=limit, policy=policy, error=error,
        error_class=error_class, infra=infra,
    )


# --------------------------------------------------------------------------- #
# The real summarizer
# --------------------------------------------------------------------------- #
class LiteLLMSummarizer:
    """The agent's own model and endpoint, temperature 0, the episode seed (spec §6.4, §8)."""

    def __init__(self, model: str, api_base: str | None = None, seed: int | None = None,
                 temperature: float = 0.0, num_retries: int = 3, timeout: int = 300):
        self.model = model
        self.api_base = api_base
        self.seed = seed
        self.temperature = temperature
        self.num_retries = num_retries
        self.timeout = timeout

    def complete(self, system: str, user: str, max_tokens: int) -> Reply:
        import litellm   # lazy: pure context-manager tests never load LiteLLM

        kwargs = {"temperature": self.temperature, "max_tokens": max_tokens,
                  "num_retries": self.num_retries, "timeout": self.timeout}
        if self.seed is not None:
            kwargs["seed"] = self.seed
        if self.api_base:
            kwargs["api_base"] = self.api_base
        t0 = time.perf_counter()
        resp = litellm.completion(
            model=self.model,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
            **kwargs,
        )
        latency = time.perf_counter() - t0
        choice = resp.choices[0]
        u = getattr(resp, "usage", None)
        usage = None if u is None else {
            "prompt_tokens": getattr(u, "prompt_tokens", None),
            "completion_tokens": getattr(u, "completion_tokens", None),
        }
        return Reply(choice.message.content, choice.finish_reason, usage, latency)

    def describe(self) -> dict:
        return {"kind": "litellm", "model": self.model, "api_base": self.api_base,
                "seed": self.seed, "temperature": self.temperature}
