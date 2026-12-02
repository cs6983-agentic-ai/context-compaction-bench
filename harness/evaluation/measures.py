"""Per-episode measures from a trace and its SimulationRun (spec §5, §6.10; FP2 §2.5;
PREREG §3). All of them read the logged trace and the canonical trajectory; nothing
is re-simulated.

EpisodeMeasures(trace_records, sim):
  decision_call(message_index)  the model call that produced the write at message_index
                                (the last call whose history_len <= it); None = the
                                episode's last call (a missing write, PREREG §3)
  in_context(call, values)      value-in-context: each value occurs in the view sent at that
                                call (reconstruct_view; the summary block and masking
                                placeholders count, FP2 §2.5)
  lost_before(call, values)     a compaction round at a call <= `call` dropped, masked or
                                summarized a history message holding the value (the leaf
                                part of "under pressure", PREREG §3)
  tokens_since_visible(call, values)
                                history tokens after the value's newest occurrence before
                                the call's view ends: count_tokens(h[:n]) - count_tokens(
                                h[:occ+1]) over non-system messages, n = the call's
                                history_len; None if it never occurs. Meaningful on the L0
                                run, whose view is the full history (spec §6.10).
  usage()                       agent (empty-reply retries included) and summarizer token
                                sums; summarizer requests, failed ones and those the
                                endpoint failed (D39); rounds (compacting only),
                                noop_rounds, cut_rounds; stub calls
"Occurs" is provenance.MessageValues (JSON tool outputs leaf-wise, text with paraphrases,
tool-call arguments leaf-wise). Token counts use the configured tokenizer (harness.tokens).

task_success(domain, task, sim): τ²'s DB reward and COMMUNICATE check (spec §6.10).

SHOULD (FP2 §2.5 recovery and diagnostics; spec §6.10):
  relookups(em, write_tools)    live read calls repeating an earlier successful read with
                                the same tool and arguments (preload included); after_write:
                                a successful write came between; prev_hidden: the earlier
                                result had been dropped/masked/summarized before the call
  reasks(history, values)       user restatements: user turns restating a value an earlier
                                user turn gave (whether or not the agent asked; not agent
                                re-asks, despite the name; fp4-35k.27)
  auth_compliant(domain, history, user_id, write_tools)
                                before the first write call: airline, a user turn holds the
                                user id; retail, a successful find_user_id_by_* call returned
                                it. None if the agent never called a write tool

Compaction is stateful, so the view at model call k is the last compaction snapshot
written before call k plus every message appended since, rendered by the manager's own
`render_view` (masked placeholders, user-query stub) and with the snapshot's summary
block in front (`trace.model_view`). `trace.view_sha256` of the result equals the
model_call record's `view_sha256`.
"""

from harness.context_manager import render_view
from harness.tokens import count_tokens
from harness.trace import model_view

_NO_SNAPSHOT = {"history_len": 0, "view_idx": [], "masked": {}, "summary": None}


def history_dicts(sim) -> list[dict]:
    """The episode's full history as bridge dicts: from a τ² SimulationRun (its
    `.messages`; tool results carry `_error`, τ²'s ToolMessage.error), or a list that
    already holds bridge dicts."""
    if isinstance(sim, list):
        return sim
    from harness.tau2_adapter import to_dicts

    out = to_dicts(sim.messages)
    for d, m in zip(out, sim.messages):
        if d.get("role") == "tool":
            d["_error"] = bool(getattr(m, "error", False))
    return out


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


# --------------------------------------------------------------------------- #
# Episode measures
# --------------------------------------------------------------------------- #
class EpisodeMeasures:
    """Measures of one episode; see the module docstring."""

    def __init__(self, trace_records: list[dict], sim):
        from harness.evaluation.provenance import MessageValues

        self.records = trace_records
        self.history = history_dicts(sim)
        self._mv = MessageValues
        self.mvs = [MessageValues(m) for m in self.history]
        self.calls = {r["call"]: r for r in trace_records if r.get("kind") == "model_call"}
        self.rounds = [r for r in trace_records if r.get("kind") == "compaction"]
        self._views: dict = {}
        self._prefix: dict = {}

    def decision_call(self, message_index):
        if not self.calls:
            return None
        if message_index is None:
            return max(self.calls)
        before = [k for k, r in self.calls.items() if r["history_len"] <= message_index]
        return max(before) if before else None

    def history_len(self, call: int) -> int:
        return self.calls[call]["history_len"]

    def in_context(self, call: int, values: list) -> list[bool]:
        if call not in self._views:
            view = reconstruct_view(self.records, self.history, call)
            self._views[call] = [self._mv(m) for m in view]
        mvs = self._views[call]
        return [any(mv.holds(v) for mv in mvs) for v in values]

    def lost_indices(self, call: int) -> set:
        """History indices dropped, masked or summarized by rounds at calls <= `call`."""
        lost = set()
        for r in self.rounds:
            if r["call"] <= call:
                ev = r["event"]
                for key in ("dropped", "masked", "summarized"):
                    lost.update(ev.get(key) or [])
        return lost

    def lost_before(self, call: int, values: list) -> list[bool]:
        lost = self.lost_indices(call)
        mvs = [self.mvs[i] for i in sorted(lost) if i < len(self.mvs)]
        return [any(mv.holds(v) for mv in mvs) for v in values]

    def _tokens_upto(self, j: int) -> int:
        if j not in self._prefix:
            self._prefix[j] = count_tokens(
                [m for m in self.history[:j] if m.get("role") != "system"]
            )
        return self._prefix[j]

    def tokens_since_visible(self, call: int, values: list) -> list:
        n = self.history_len(call)
        out = []
        for v in values:
            occ = next(
                (
                    i
                    for i in range(n - 1, -1, -1)
                    if self.history[i].get("role") != "system" and self.mvs[i].holds(v)
                ),
                None,
            )
            out.append(None if occ is None else self._tokens_upto(n) - self._tokens_upto(occ + 1))
        return out

    def usage(self) -> dict:
        """Token sums and round counts. Agent tokens include the empty replies that were
        discarded and re-asked: the `end` record's agent_usage when present, else Σ over
        model_call records of usage + retry_usage. A compaction round is a `compaction`
        record whose event has compacted true (missing = true: traces written before the
        field); noop_rounds are the others; cut_rounds come from `end` (0 if absent; 0 in
        every complete trace since D39). agent_length_cuts counts model calls whose reply
        stopped at the agent completion cap (finish_reason "length", D48);
        summary_length_cuts counts summarizer replies cut at the cap C (D49). A summarizer
        request failed if its record has ok false; it failed at the endpoint if `infra` is
        true (missing = false)."""

        def total(recs, key, field):
            return sum(((r.get(key) if key else r) or {}).get(field) or 0 for r in recs)

        calls = list(self.calls.values())
        summ = [r for r in self.records if r.get("kind") == "summarizer_call"]
        end = next((r for r in reversed(self.records) if r.get("kind") == "end"), {})
        agent = end.get("agent_usage")
        if agent is None:
            agent = {
                k: total(calls, None, k)
                + sum(total(r.get("retry_usage") or [], None, k) for r in calls)
                for k in ("prompt_tokens", "completion_tokens")
            }
        u = {
            "n_model_calls": len(calls),
            "agent_prompt_tokens": agent.get("prompt_tokens") or 0,
            "agent_completion_tokens": agent.get("completion_tokens") or 0,
            "summarizer_calls": len(summ),
            "summarizer_failures": sum(not r.get("ok") for r in summ),
            # D39: older traces have no `infra` field; their endpoint failures ended the
            # episode as retryable, so it never reached evaluation: 0 is right for them.
            "summarizer_infra_failures": sum(bool(r.get("infra")) for r in summ),
            "summarizer_prompt_tokens": total(summ, "usage", "prompt_tokens"),
            "summarizer_completion_tokens": total(summ, "usage", "completion_tokens"),
        }
        u["agent_tokens"] = (
            u["agent_prompt_tokens"]
            + u["agent_completion_tokens"]
            + u["summarizer_prompt_tokens"]
            + u["summarizer_completion_tokens"]
        )
        compacting = [r for r in self.rounds if r["event"].get("compacted", True)]
        u["rounds"] = len(compacting)
        u["noop_rounds"] = len(self.rounds) - len(compacting)
        u["cut_rounds"] = end.get("cut_rounds") or 0
        u["first_round_call"] = compacting[0]["call"] if compacting else None
        u["stub_calls"] = sum(bool(r.get("stub")) for r in calls)
        # D48: agent replies that stopped at the completion cap (agent_max_tokens)
        u["agent_length_cuts"] = sum(r.get("finish_reason") == "length" for r in calls)
        # D49: accepted summaries that stopped at the summary cap C (older traces with
        # D18's re-ask also count a cut first attempt that was re-asked)
        u["summary_length_cuts"] = sum(
            r.get("finish_reason") == "length" and bool(r.get("ok")) for r in summ
        )
        return u


# --------------------------------------------------------------------------- #
# Task success (τ²)
# --------------------------------------------------------------------------- #
def task_success(domain: str, task, sim) -> dict:
    """Task success (spec §6.10, PREREG §3): db_reward is τ²'s reward_info.reward logged in
    the sim (EvaluationType.ENV: the DB match; no study task has env assertions; 0 for a
    premature end); communicate_reward is τ²'s CommunicateEvaluator on the sim's messages
    (string match, no LLM). success = db × communicate (airline), db (retail)."""
    from tau2.evaluator.evaluator_communicate import CommunicateEvaluator

    info = sim.reward_info
    db = float(info.reward) if info is not None and info.reward is not None else 0.0
    comm = float(
        CommunicateEvaluator.calculate_reward(task=task, full_trajectory=sim.messages).reward
    )
    success = db * comm if domain == "airline" else db
    return {"db_reward": db, "communicate_reward": comm, "success": int(success == 1.0)}


# --------------------------------------------------------------------------- #
# SHOULD: recovery and authentication (fp4-5e8.6)
# --------------------------------------------------------------------------- #
def _tool_calls(history: list[dict]):
    """(message index, call id, name, canonical arguments) of every assistant tool call."""
    import json

    for i, m in enumerate(history):
        if m.get("role") != "assistant":
            continue
        for tc in m.get("tool_calls") or []:
            fn = tc.get("function") or {}
            args = fn.get("arguments", "{}")
            try:
                args = json.loads(args) if isinstance(args, str) else args
            except ValueError:
                pass
            yield i, tc.get("id"), fn.get("name"), json.dumps(args, sort_keys=True)


def _results(history: list[dict]) -> dict:
    """call id -> (index, ok) of its tool result."""
    return {
        m.get("tool_call_id"): (i, not m.get("_error", False))
        for i, m in enumerate(history)
        if m.get("role") == "tool"
    }


def relookups(em: "EpisodeMeasures", write_tools) -> dict:
    """Re-lookups among the agent's live read calls (preload calls have ids "pre_<n>")."""
    history, results = em.history, _results(em.history)
    seen: dict = {}  # (name, args) -> result index of the newest successful fetch
    writes: list = []  # result indices of successful writes
    n = after = hidden = 0
    for i, cid, name, args in _tool_calls(history):
        res = results.get(cid)
        if name in write_tools:
            if res and res[1]:
                writes.append(res[0])
            continue
        key = (name, args)
        if key in seen and not str(cid).startswith("pre_"):
            prev = seen[key]
            n += 1
            after += any(prev < w < i for w in writes)
            call = em.decision_call(i)
            hidden += bool(call) and prev in em.lost_indices(call)
        if res and res[1]:
            seen[key] = res[0]
    return {"n_relookups": n, "n_relookups_after_write": after, "n_relookups_prev_hidden": hidden}


def reasks(history: list[dict], values: list) -> int:
    """User turns that restate at least one of `values` an earlier user turn already gave.

    A user restatement, not an agent re-ask: the turn counts whether or not the agent asked
    for the value, so it is common without compaction (L0) and is read as policy minus L0
    (fp4-35k.27). The name and the n_reasks column are kept for output compatibility.
    """
    from harness.evaluation.provenance import MessageValues

    given, n = set(), 0
    for m in history:
        if m.get("role") != "user":
            continue
        mv = MessageValues(m)
        held = {k for k, v in enumerate(values) if mv.holds(v)}
        n += bool(held & given)
        given |= held
    return n


IDENTITY_TOOLS = ("find_user_id_by_email", "find_user_id_by_name_zip")


def auth_compliant(domain: str, history: list[dict], user_id: str, write_tools):
    from harness.evaluation.provenance import MessageValues

    first = next((i for i, _, name, _ in _tool_calls(history) if name in write_tools), None)
    if first is None:
        return None
    before = history[:first]
    if domain == "airline":
        return any(m.get("role") == "user" and MessageValues(m).holds(user_id) for m in before)
    return any(
        m.get("role") == "tool"
        and m.get("name") in IDENTITY_TOOLS
        and not m.get("_error", False)
        and str(m.get("content", "")).strip() == user_id
        for m in before
    )
