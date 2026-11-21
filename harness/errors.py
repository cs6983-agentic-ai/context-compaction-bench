"""How an agent-side failure ends an episode (spec §6.6; defect 8).

At the pinned τ² SHA an exception raised inside the agent escapes `Orchestrator.run()`:
no SimulationRun is built, so the trajectory is lost, and τ² itself never sets
`TerminationReason.CONTEXT_WINDOW_EXCEEDED`. The agent therefore raises an
`AgentTermination` subclass. `tau2_adapter.run_episode` catches it, closes the τ² run
with the named TerminationReason (`reason`), keeps the trajectory, and reports our
own `label` as the episode's termination.

`retryable` tells the sweep whether re-running the episode could change the outcome:
True only for infrastructure failures (connection, timeout, 5xx after LiteLLM's own
retries). Model failures and the context cap are recorded outcomes, never retried.
"""
import json
import re

import pydantic
from litellm import exceptions as llm_exc


class AgentTermination(Exception):
    label = "agent_error"
    reason = "AGENT_ERROR"          # tau2.data_model.simulation.TerminationReason member
    retryable = False


class EmptyAgentResponse(AgentTermination):
    """No text and no tool calls, after every retry."""
    label = "agent_empty"


class ContextOverflow(AgentTermination):
    """The request did not fit the served context window."""
    label = "context_window_exceeded"
    reason = "CONTEXT_WINDOW_EXCEEDED"


class InfraError(AgentTermination):
    """The endpoint failed; the episode may be re-run."""
    label = "infrastructure_error"
    reason = "INFRASTRUCTURE_ERROR"
    retryable = True


class ModelError(AgentTermination):
    """The model's reply could not be turned into a τ² message (e.g. malformed tool args)."""


# vLLM words this differently across versions; LiteLLM maps only some phrasings to
# ContextWindowExceededError, so a 400 that matches is treated the same way.
_OVERFLOW = re.compile(
    r"maximum context length|maximum model length|max_model_len|context window|"
    r"is longer than the model's context length",
    re.IGNORECASE,
)

_INFRA = (
    llm_exc.APIConnectionError,
    llm_exc.Timeout,
    llm_exc.InternalServerError,
    llm_exc.ServiceUnavailableError,
    llm_exc.BadGatewayError,
    llm_exc.RateLimitError,
    ConnectionError,
    TimeoutError,
)


def classify_llm_error(exc: BaseException) -> AgentTermination | None:
    """Map an exception from τ²'s `generate` to an episode ending, or None to re-raise it.

    Unrecognized errors (authentication, unknown model, other 400s, harness bugs) return
    None so they surface loudly instead of being recorded as an agent outcome.
    """
    msg = str(exc)
    if isinstance(exc, llm_exc.ContextWindowExceededError) or (
        isinstance(exc, llm_exc.BadRequestError) and _OVERFLOW.search(msg)
    ):
        return ContextOverflow(msg)
    status = getattr(exc, "status_code", None)
    if isinstance(exc, _INFRA) or (isinstance(status, int) and status >= 500):
        return InfraError(msg)
    if isinstance(exc, (json.JSONDecodeError, pydantic.ValidationError)):
        return ModelError(msg)
    return None
