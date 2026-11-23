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

Infrastructure is judged by the exception's CAUSE CHAIN, not LiteLLM's wrapper class
(fp4-1ey.8): LiteLLM labels "connection refused" and any exception it does not recognise
alike as InternalServerError(500), with a made-up 500 response. A failure is
infrastructure only if the chain holds a network-level error (httpx transport error,
ConnectionError, TimeoutError), a timeout class, or a real HTTP 5xx/429 response from the
server (httpx.HTTPStatusError, or an openai-SDK status error that LiteLLM did not build).
"""
import json
import re

import httpx
import openai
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
    """A final agent_error: the model's reply could not be turned into a τ² message (e.g.
    malformed tool args), or the endpoint failed the request for a non-infrastructure reason."""


# vLLM words this differently across versions; LiteLLM maps only some phrasings to
# ContextWindowExceededError, so a 400 that matches is treated the same way.
_OVERFLOW = re.compile(
    r"maximum context length|maximum model length|max_model_len|context window|"
    r"is longer than the model's context length",
    re.IGNORECASE,
)

# Network-level causes: the request never got a real answer from the server.
_NETWORK = (
    httpx.TimeoutException,       # connect / read / write / pool timeouts
    httpx.NetworkError,           # ConnectError, ReadError, WriteError, CloseError
    httpx.RemoteProtocolError,    # the server dropped the connection mid-response
    openai.APITimeoutError,       # incl. litellm.Timeout (LiteLLM's own timeout)
    ConnectionError,              # ConnectionRefusedError, ConnectionResetError, ...
    TimeoutError,
)
# Statuses a real server answered with that are worth re-running the episode for.
_RETRY_STATUS = 429
# Endpoint configuration errors (bad key, wrong model name): surface them, never record them
# as an agent outcome.
_CONFIG_STATUS = (401, 403, 404)


def _chain(exc: BaseException) -> list[BaseException]:
    """exc, then its __cause__ (or __context__), and so on."""
    out, seen = [], set()
    while exc is not None and id(exc) not in seen:
        seen.add(id(exc))
        out.append(exc)
        exc = exc.__cause__ or (None if exc.__suppress_context__ else exc.__context__)
    return out


def _real_status(e: BaseException) -> int | None:
    """HTTP status of a response the server really sent, else None. LiteLLM's own
    exception classes (litellm.exceptions.*) carry invented statuses and are skipped."""
    if isinstance(e, httpx.HTTPStatusError):
        return e.response.status_code
    if isinstance(e, openai.APIStatusError) and not type(e).__module__.startswith("litellm"):
        return e.status_code
    return None


def _is_infra(chain: list[BaseException]) -> bool:
    for e in chain:
        if isinstance(e, _NETWORK):
            return True
        status = _real_status(e)
        if status is not None and (status >= 500 or status == _RETRY_STATUS):
            return True
    return False


def _is_config(chain: list[BaseException]) -> bool:
    statuses = {_real_status(e) for e in chain}
    for e in chain:
        if isinstance(e, (llm_exc.AuthenticationError, llm_exc.PermissionDeniedError,
                          llm_exc.NotFoundError)):
            statuses.add(e.status_code)
    return bool(statuses & set(_CONFIG_STATUS))


def classify_llm_error(exc: BaseException) -> AgentTermination | None:
    """Map an exception from τ²'s `generate` to an episode ending, or None to re-raise it.

    context overflow                      -> ContextOverflow (final)
    network failure, timeout, real 5xx/429 -> InfraError (retryable)
    malformed model output                 -> ModelError (final agent_error)
    any other LiteLLM/OpenAI API error,    -> ModelError (final agent_error)
      incl. unknown exceptions LiteLLM wraps as 500
    401/403/404 (endpoint misconfigured), non-API exceptions (harness bugs) -> None, so they
      surface loudly instead of being recorded as an agent outcome.
    """
    msg = str(exc)
    if isinstance(exc, llm_exc.ContextWindowExceededError) or (
        isinstance(exc, llm_exc.BadRequestError) and _OVERFLOW.search(msg)
    ):
        return ContextOverflow(msg)
    chain = _chain(exc)
    if _is_infra(chain):
        return InfraError(msg)
    if isinstance(exc, (json.JSONDecodeError, pydantic.ValidationError)):
        return ModelError(msg)
    if _is_config(chain):
        return None
    if isinstance(exc, openai.APIError):     # every litellm.exceptions API error
        return ModelError(msg)
    return None
