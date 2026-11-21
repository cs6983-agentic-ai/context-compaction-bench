"""Summarizer for L3/L4: protocol, offline fake, LiteLLM client, input format (spec §6.4).

FP2 §2.3: "a running summary of at most min(512, 0.25·r·B) tokens, written by the same
model ... role-typed input ... sees the recent dialogue as read-only context".

Input:  `summarize(summarizer, policy, prior, fold, context, cap, ...)` gets the previous
        summary (or None), the messages being folded now and the messages that stay
        visible, as OpenAI-style dicts (`tau2_adapter.to_dicts`).
Output: an `Outcome`: the new summary text, or text=None when the call failed (the
        caller then keeps the old summary and truncates this round).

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
  * Empty text, or an exception: text=None (caller: keep old summary, truncate).
  * Infrastructure errors (connection, timeout, 5xx after LiteLLM's retries) are NOT a
    summary failure: they raise `errors.InfraError`, so the episode ends as retryable,
    exactly like a failed agent call (spec §6.6).
Each request is logged with `trace.summarizer_call(...)` when a trace is given.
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
