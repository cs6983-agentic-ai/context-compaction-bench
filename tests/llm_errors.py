"""Realistic LiteLLM errors for tests: the wrapper class alone no longer counts as
infrastructure (harness/errors.py classifies by the cause chain)."""

import httpx
from litellm import exceptions as llm_exc


def connection_refused(model: str = "m"):
    """What LiteLLM raises when the endpoint refuses the connection."""
    exc = llm_exc.APIConnectionError(message="refused", model=model, llm_provider="hosted_vllm")
    exc.__cause__ = httpx.ConnectError("[Errno 61] Connection refused")
    return exc
