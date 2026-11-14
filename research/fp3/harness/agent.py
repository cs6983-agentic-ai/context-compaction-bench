"""CompactingAgent: tau2's LLMAgent with a ContextManager over the history view.

Overrides the single method that builds the model's message list
(`_generate_next_message`, agent/llm_agent.py:115). The pinned system prompt
(`state.system_messages`) is never compacted; only the view of `state.messages`
sent to the model is. `state.messages` itself stays the complete trajectory.
"""
from tau2.agent.llm_agent import LLMAgent
from tau2.data_model.message import MultiToolMessage, UserMessage
from tau2.utils.llm_utils import generate

from harness.tau2_adapter import compact_view


class CompactingAgent(LLMAgent):
    def configure_compaction(self, manager, trace=None):
        """Attach the ContextManager (and optional TraceLogger) after construction."""
        self._mgr = manager
        self._trace = trace
        return self

    def _generate_next_message(self, message, state):
        if isinstance(message, UserMessage) and message.is_audio:
            raise ValueError("User message cannot be audio. Use VoiceLLMAgent instead.")
        if isinstance(message, MultiToolMessage):
            state.messages.extend(message.tool_messages)
        else:
            state.messages.append(message)

        view, event = compact_view(self._mgr, state.messages)
        if self._trace is not None:
            self._trace.step(
                kind="model_call",
                history_len=len(state.messages),
                view_len=len(view),
                compaction=event,
            )
        messages = state.system_messages + view
        return generate(
            model=self.llm,
            tools=self.tools,
            messages=messages,
            call_name="agent_response",
            **self.llm_args,
        )
