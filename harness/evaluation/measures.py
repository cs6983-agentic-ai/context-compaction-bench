"""Per-episode measures from a trace and its SimulationRun (spec §5, §6.10).

This module starts with view reconstruction (spec §6.7); the measures of §6.10
(value-in-context, under-pressure, tokens-since-visible, ...) build on it in P5.

Compaction is stateful, so the view at model call k is the last compaction snapshot
written before call k plus every message appended since, rendered by the manager's own
`render_view` (masked placeholders, user-query stub) and with the snapshot's summary
block in front (`trace.model_view`). `trace.view_sha256` of the result equals the
model_call record's `view_sha256`.
"""
from harness.context_manager import render_view
from harness.trace import model_view

_NO_SNAPSHOT = {"history_len": 0, "view_idx": [], "masked": {}, "summary": None}


def history_dicts(sim) -> list[dict]:
    """The episode's full history as bridge dicts: from a τ² SimulationRun (its
    `.messages`), or a list that already holds bridge dicts."""
    if isinstance(sim, list):
        return sim
    from harness.tau2_adapter import to_dicts

    return to_dicts(sim.messages)


def reconstruct_view(trace_records: list[dict], sim, call: int) -> list[dict]:
    """The view the agent sent at model call `call` (1-based), after the pinned prompt.

    Returns bridge dicts (with `_idx`; a `_stub` user message when the guard fired; a
    leading `{"role": "system", "_summary": True}` block for L3/L4).
    Raises KeyError if the trace has no such call, ValueError if `sim` is too short.
    """
    snap, rec = _NO_SNAPSHOT, None
    for r in trace_records:
        if r.get("kind") == "compaction" and r["call"] <= call:
            snap = r["snapshot"]
        elif r.get("kind") == "model_call" and r["call"] == call:
            rec = r
            break
    if rec is None:
        raise KeyError(f"trace has no model_call {call}")
    history = history_dicts(sim)
    n = rec["history_len"]
    if n > len(history):
        raise ValueError(f"call {call} saw {n} history messages; the history has {len(history)}")
    history = history[:n]
    appended = [i for i in range(snap["history_len"], n) if history[i].get("role") != "system"]
    masked = {int(k): v for k, v in snap["masked"].items()}
    return model_view(render_view(history, snap["view_idx"] + appended, masked), snap["summary"])
