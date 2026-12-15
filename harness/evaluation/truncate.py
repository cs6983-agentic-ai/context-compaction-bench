"""Re-score an episode as if τ² had run it with max_steps=N (ROADMAP Step 0, CRITIQUE F1).

max_steps is read only by τ²'s termination check, so the first N steps of a longer run
are distributed exactly like a cap-N run; cutting the saved files gives what τ² and the
harness would have recorded had the episode stopped there. tests/test_truncate.py checks
this against τ²'s real Orchestrator. Line numbers: tau2bench/src/tau2/orchestrator/
orchestrator.py and evaluator/evaluator.py at the pinned τ² SHA.

τ² rules mirrored:
- step_count starts at 0 after the preload (initial_state.message_history, :529-543): the
  first meta["preload_msgs"] messages are no step.
- one step() appends one user message, one agent message, or the whole batch of tool
  results of one tool-call message (`extend`, :883); step_count += 1 (:895).
- after each step, _check_termination (:741-748) is skipped while a tool call waits for the
  environment (to_role ENV, :741); else step_count >= max_steps sets MAX_STEPS, which
  overwrites a user/agent stop of the same step (:744-746), and num_errors >= max_errors
  (10, :98; one per tool result with error, :326) sets TOO_MANY_ERRORS, which overwrites
  MAX_STEPS (:747).
- the evaluator gives reward 0.0 to every reason but agent/user stop (evaluator.py:119-129).

A cut episode keeps the meta record, the model calls whose reply lies inside the cut
(history_len < cut length; history_len is the reply's message index), and the compaction
and summarizer records of those calls; early_end is dropped, and the end record is
synthesized without agent_usage, so measures.usage() sums the kept calls. In run_eval the
L0 join then uses the cut L0 run, which is right for a cap-N world.
"""

MAX_ERRORS = 10  # Orchestrator(max_errors=10), :98
_HARNESS_INFO = ("harness_termination", "retryable", "error")  # tau2_adapter.close_early


def cut_point(messages, preload_msgs: int, n: int):
    """(message count, "max_steps" | "too_many_errors") where τ² with max_steps=n stops
    this trajectory, or None if it ends first (n above its step count)."""
    i, step, errors = preload_msgs, 0, 0
    while i < len(messages):
        to_env = False
        if messages[i].role == "tool":  # one step: the batch of tool results, :883
            while i < len(messages) and messages[i].role == "tool":
                errors += bool(messages[i].error)  # :326
                i += 1
        else:
            to_env = messages[i].is_tool_call()
            i += 1
        step += 1  # :895
        if to_env:  # :741
            continue
        if errors >= MAX_ERRORS:  # :747 overwrites :744
            return i, "too_many_errors"
        if step >= n:  # :744
            return i, "max_steps"
    return None


def truncate_episode(records: list, sim, n: int):
    """(records, sim) as τ² and the harness would have written them with max_steps=n; the
    inputs themselves when nothing would change."""
    cap = records[0].get("max_steps")  # harness episodes log it; bare τ² test runs do not
    if cap is not None and n > cap and records[-1].get("termination") == "max_steps":
        # a cut cannot extend an episode the run's own cap stopped
        raise ValueError(f"max_steps {n} > the run's cap {cap}")
    if n < 1:
        raise ValueError(f"max_steps {n} < 1")
    cut = cut_point(sim.messages, records[0]["preload_msgs"], n)
    if cut is None:
        return records, sim
    m, reason = cut
    if m == len(sim.messages) and records[-1].get("termination") == reason:
        return records, sim
    from tau2.data_model.simulation import RewardInfo, TerminationReason

    # history_len == message index holds only when every message is agent history (airline,
    # retail); user device-tool traffic (telecom) breaks it, as in branch.branch_point
    if any(
        x.role == "tool" and getattr(x, "requestor", "assistant") != "assistant"
        for x in sim.messages
    ):
        raise ValueError("user-side tool messages: history_len is not a message index here")
    calls = [r for r in records if r.get("kind") == "model_call" and r["history_len"] < m]
    last = calls[-1]["call"] if calls else 0
    kept = [
        r
        for r in records
        if r.get("kind") == "meta"
        or (
            r.get("kind") in ("model_call", "compaction", "summarizer_call")
            and r["call"] <= last
            and (r["kind"] != "model_call" or r["history_len"] < m)
        )
    ]
    end = {"kind": "end", "termination": reason, "cut_rounds": 0, "max_steps": n}
    info = {k: v for k, v in (sim.info or {}).items() if k not in _HARNESS_INFO} or None
    reward = RewardInfo(
        reward=0.0,
        reward_basis=None,
        info={  # evaluator.py:119-129
            "note": f"Simulation terminated prematurely. Termination reason: {reason}"
        },
    )
    return kept + [end], sim.model_copy(
        update={
            "messages": sim.messages[:m],
            "termination_reason": TerminationReason(reason),
            "reward_info": reward,
            "info": info,
        }
    )
