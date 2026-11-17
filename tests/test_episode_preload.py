"""Integration test (requires the tau2 venv): the retail preload reproduces the
live read-tool outputs exactly. Read-only, no LLM calls."""
import pytest

tau2 = pytest.importorskip("tau2")  # skip if run without the tau2 environment

from harness import tau2_adapter as t          # noqa: E402
from harness.episode import build_preload, assert_preload_matches, budget_B  # noqa: E402
from harness.tokens import count_tokens          # noqa: E402


def test_preload_outputs_match_read_tools():
    task = t.load_task("retail", "0")
    env = t.fresh_environment("retail")
    preload = build_preload("retail", task, env)
    assert_preload_matches(preload, env)                 # raises on any mismatch
    from tau2.data_model.message import ToolMessage
    assert any(isinstance(m, ToolMessage) for m in preload)
    assert budget_B(preload, 1900) == count_tokens(t.to_dicts(preload)) + 475
