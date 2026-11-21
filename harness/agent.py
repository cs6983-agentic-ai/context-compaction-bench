"""CompactingAgent: τ²'s LLMAgent with a stateful ContextManager over the history view.

Overrides the single method that builds the model's message list
(`_generate_next_message`, agent/llm_agent.py:115). The pinned system prompt
(`state.system_messages`) is never compacted and is the only system message sent; the
view of `state.messages` comes from the episode's manager (spec §6.3). Under L3/L4 the
manager's summary block is appended to that one system message, after the pinned text,
which stays byte-identical (spec §6.4); the summary never enters `state.messages`.
`state.messages` itself stays the complete trajectory.

Robustness (spec §6.6, defect 8). LiteLLM's `num_retries` retries exceptions only, so:
  * an empty reply (no text, no tool calls) is retried up to EMPTY_RETRIES times with
    seed + k, then `EmptyAgentResponse` ends the episode as `agent_empty`;
  * errors from `generate` go through `errors.classify_llm_error`: context overflow,
    infrastructure (retryable; judged by the cause chain), malformed model output and other
    API errors end the episode as recorded outcomes; endpoint misconfiguration (401/403/404)
    and non-API exceptions propagate unchanged.

Trace (spec §6.7, harness/trace.py): a round that fires writes a `compaction` record (the
event and the manager's snapshot); every call then writes a `model_call` record, also
when the call fails. Its `view_sha256` hashes the view sent after the pinned prompt, with
the manager's summary block prepended when there is one (`trace.model_view`). Its
`retry_usage` lists the usage of each empty reply that was discarded and re-asked, so those
tokens are counted too (the end record's `agent_usage`).
"""
import time

from tau2.agent.llm_agent import LLMAgent
from tau2.data_model.message import MultiToolMessage, UserMessage
from tau2.utils.llm_utils import generate

from harness.context_manager import SUMMARY_SEP
from harness.errors import AgentTermination, EmptyAgentResponse, classify_llm_error
from harness.tau2_adapter import from_dicts, to_dicts
from harness.tokens import count_tokens
from harness.trace import model_view, view_sha256

EMPTY_RETRIES = 2   # spec §6.6


class CompactingAgent(LLMAgent):
    def configure_compaction(self, manager, trace=None):
        """Attach the episode's ContextManager (and optional TraceWriter) after construction."""
        self._mgr = manager
        self._trace = trace
        register = getattr(trace, "add_end_fields", None)   # test fakes may lack it
        if register is not None and hasattr(manager, "round_counts"):
            register(manager.round_counts)
        return self

    def _generate_next_message(self, message, state):
        if isinstance(message, UserMessage) and message.is_audio:
            raise ValueError("User message cannot be audio. Use VoiceLLMAgent instead.")
        if isinstance(message, MultiToolMessage):
            state.messages.extend(message.tool_messages)
        else:
            state.messages.append(message)

        history = to_dicts(state.messages)
        view_dicts, event = self._mgr.compact(history)
        if event is not None and self._trace is not None:
            self._trace.compaction({k: v for k, v in event.items() if k != "view_idx"},
                                   self._mgr.snapshot(history))
        view = from_dicts(view_dicts, state.messages)
        self._retries = 0
        self._retry_usage = []
        reply, error = None, None
        t0 = time.perf_counter()
        try:
            reply = self._generate_with_retries(self._system_messages(state) + view)
            return reply
        except AgentTermination as e:
            error = e.label
            raise
        except Exception as e:
            error = type(e).__name__
            raise
        finally:
            if self._trace is not None:
                usage = (reply.usage if reply is not None else None) or {}
                raw = (reply.raw_data if reply is not None else None) or {}
                self._trace.model_call(
                    history_len=len(history),
                    view_len=len(view_dicts),
                    view_tokens=count_tokens(view_dicts),
                    summary_tokens=self._mgr.summary_tokens(),
                    prompt_tokens=usage.get("prompt_tokens"),
                    completion_tokens=usage.get("completion_tokens"),
                    latency_s=round(time.perf_counter() - t0, 3),
                    retries=self._retries,
                    retry_usage=self._retry_usage,
                    finish_reason=(raw.get("choices") or [{}])[0].get("finish_reason"),
                    view_sha256=view_sha256(model_view(view_dicts, self._mgr.summary_block())),
                    stub=bool(view_dicts and view_dicts[0].get("_stub")),
                    error=error,
                )

    def _system_messages(self, state):
        """The pinned system message, plus the summary block when the manager has one.
        Called after compaction, so it carries this round's summary. `state` is not changed."""
        block = self._mgr.summary_block()
        if not block:
            return state.system_messages
        first, *rest = state.system_messages
        return [first.model_copy(update={"content": first.content + SUMMARY_SEP + block})] + rest

    def _generate_with_retries(self, messages):
        base_seed = self.llm_args.get("seed")
        for k in range(EMPTY_RETRIES + 1):
            self._retries = k
            args = dict(self.llm_args)
            if k:
                args["seed"] = (base_seed or 0) + k
            try:
                reply = generate(
                    model=self.llm,
                    tools=self.tools,
                    messages=messages,
                    call_name="agent_response",
                    **args,
                )
            except Exception as e:
                ending = classify_llm_error(e)
                if ending is None:
                    raise
                raise ending from e
            if reply.has_content() or reply.is_tool_call():
                return reply
            usage = reply.usage or {}
            self._retry_usage.append({k: usage.get(k) or 0
                                      for k in ("prompt_tokens", "completion_tokens")})
        raise EmptyAgentResponse(f"empty assistant reply on all {EMPTY_RETRIES + 1} attempts")
