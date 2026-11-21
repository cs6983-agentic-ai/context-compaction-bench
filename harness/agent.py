"""CompactingAgent: τ²'s LLMAgent with a stateful ContextManager over the history view.

Overrides the single method that builds the model's message list
(`_generate_next_message`, agent/llm_agent.py:115). The pinned system prompt
(`state.system_messages`) is never compacted and is the only system message sent; the
view of `state.messages` comes from the episode's manager (spec §6.3).
`state.messages` itself stays the complete trajectory.

Robustness (spec §6.6, defect 8). LiteLLM's `num_retries` retries exceptions only, so:
  * an empty reply (no text, no tool calls) is retried up to EMPTY_RETRIES times with
    seed + k, then `EmptyAgentResponse` ends the episode as `agent_empty`;
  * errors from `generate` go through `errors.classify_llm_error`: context overflow,
    infrastructure (retryable) and malformed model output end the episode as recorded
    outcomes; anything else propagates unchanged.
"""
from tau2.agent.llm_agent import LLMAgent
from tau2.data_model.message import MultiToolMessage, UserMessage
from tau2.utils.llm_utils import generate

from harness.errors import EmptyAgentResponse, classify_llm_error
from harness.tau2_adapter import compact_view

EMPTY_RETRIES = 2   # spec §6.6


class CompactingAgent(LLMAgent):
    def configure_compaction(self, manager, trace=None):
        """Attach the episode's ContextManager (and optional TraceLogger) after construction."""
        self._mgr = manager
        self._trace = trace
        self._calls = 0
        return self

    def _generate_next_message(self, message, state):
        if isinstance(message, UserMessage) and message.is_audio:
            raise ValueError("User message cannot be audio. Use VoiceLLMAgent instead.")
        if isinstance(message, MultiToolMessage):
            state.messages.extend(message.tool_messages)
        else:
            state.messages.append(message)

        stubs_before = self._mgr.stub_inserts
        view, event = compact_view(self._mgr, state.messages)
        self._calls += 1
        self._retries = 0
        try:
            return self._generate_with_retries(state.system_messages + view)
        finally:
            if self._trace is not None:
                self._trace.step(
                    kind="model_call",
                    call=self._calls,
                    history_len=len(state.messages),
                    view_len=len(view),
                    compaction=event,
                    stub=self._mgr.stub_inserts > stubs_before,
                    retries=self._retries,
                )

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
        raise EmptyAgentResponse(f"empty assistant reply on all {EMPTY_RETRIES + 1} attempts")
