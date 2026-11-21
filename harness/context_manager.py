"""Stateful per-episode context manager: L0 full history, L1 truncation, L2 masking.

Spec §6.3 (defects 1, 2, 6, 7); FP2 method §2.3 "Context policies".

Input:  `compact(history)` is called before every model call with the FULL history so far,
        as OpenAI-style dicts (`tau2_adapter.to_dicts`), never the pinned system prompt.
        History only grows by appending, so a message's position is its permanent index.
Output: `(view, event | None)`: the visible history the model gets after the pinned prompt,
        and the compaction event if this call fired a round.

One trigger for every level: when the VISIBLE history (not the full one) exceeds the
task's budget B, the manager compacts it to at most r·B and counts one round. Between
rounds the visible history grows back from <= r·B to B: the FP2 sawtooth (defect 1).

State, kept for the whole episode and keyed by message index:
  dropped     indices removed from the view (L1, and the L2 fallback)
  masked      index -> placeholder text for hidden tool results (L2)
  summarized  indices folded into a summary; always empty here, filled by L3/L4 (P2)
  rounds, stub_inserts

Rules shared by every level:
  * Units (defect 6): an assistant message with tool calls plus all of its results is one
    atomic unit; every other message is a unit of its own. Units are dropped whole, so a
    view never holds an orphan result or a call without its results.
  * Never compacted: the newest unit, and the newest tool unit (FP2: "the newest tool call
    and its result"), which differ when the agent is called after a customer turn. If the
    protected units alone exceed r·B, the target is overshot and `overshoot` is logged.
  * No system message is ever in the view (defect 7): the pinned prompt is sent separately.
  * User-query guard (defect 7): if a view would hold no user turn, one stub user message
    (STUB_USER_TEXT, identical under every policy, never a real customer turn) is put
    first. `stub_inserts` counts the calls whose view needed it.
  * Token counts are taken on the view as sent, stub included.

Extension point for P2: an L3/L4 subclass sets `policy`, overrides `_compact_round` to fold
units into `self.summarized`, and overrides `summary_block()`.
"""
from harness.tokens import count_tokens

STUB_USER_TEXT = "[Earlier messages in this conversation are not shown.]"


def units(history: list[dict]) -> list[list[int]]:
    """Message indices grouped into atomic units, oldest first. System messages are never
    visible, so they belong to no unit."""
    out: list[list[int]] = []
    open_ids: set = set()
    for i, m in enumerate(history):
        role = m.get("role")
        if role == "system":
            continue
        if role == "tool" and m.get("tool_call_id") in open_ids:
            out[-1].append(i)
            continue
        out.append([i])
        open_ids = (
            {tc.get("id") for tc in m.get("tool_calls") or []} if role == "assistant" else set()
        )
    return out


def protected(history: list[dict], all_units: list[list[int]]) -> set[int]:
    """Indices no policy may compact: the newest unit and the newest tool unit."""
    if not all_units:
        return set()
    keep = set(all_units[-1])
    for unit in reversed(all_units):
        if history[unit[0]].get("tool_calls"):
            keep.update(unit)
            break
    return keep


def _args_for(history: list[dict], tool_call_id) -> str:
    for m in history:
        for tc in m.get("tool_calls") or []:
            if tc.get("id") == tool_call_id:
                return tc["function"].get("arguments", "")
    return ""


def placeholder(history: list[dict], i: int) -> str:
    """L2's one-line stand-in for tool result i: keeps the tool name and arguments."""
    m = history[i]
    args = _args_for(history, m.get("tool_call_id"))
    return f"[output hidden: {m.get('name') or 'tool'}({args})]"


def render_view(history: list[dict], indices: list[int], masked: dict[int, str]) -> list[dict]:
    """The view of `history` showing `indices` in order, with masked tool results replaced by
    their placeholder and the user-query guard applied. Shared by `ContextManager.view` and
    `harness.evaluation.measures.reconstruct_view`."""
    out = []
    for i in indices:
        m = history[i]
        if i in masked:
            m = {**m, "content": masked[i]}
        out.append(m)
    if not any(m.get("role") == "user" for m in out):
        out.insert(0, {"role": "user", "content": STUB_USER_TEXT, "_stub": True})
    return out


class ContextManager:
    """Shared state, trigger and view. `L0` is this class with compaction off."""

    policy = "L0"
    compacts = False

    def __init__(self, trigger_budget_B: int, r: float):
        self.B = trigger_budget_B
        self.r = r
        self.target = int(r * trigger_budget_B)
        self.dropped: set[int] = set()
        self.masked: dict[int, str] = {}
        self.summarized: set[int] = set()
        self.rounds = 0
        self.stub_inserts = 0
        self._seen = 0

    # -- public ------------------------------------------------------------- #
    def compact(self, history: list[dict]) -> tuple[list[dict], dict | None]:
        if len(history) < self._seen:
            raise ValueError("history shrank; use one manager per episode (append-only history)")
        self._seen = len(history)
        view = self.view(history)
        event = None
        if self.compacts:
            before = count_tokens(view)
            if before > self.B:
                event = self._fire(history, before)
                view = self.view(history)
        if view and view[0].get("_stub"):
            self.stub_inserts += 1
        return view, event

    def view(self, history: list[dict]) -> list[dict]:
        """The visible history under the current state, with the user-query guard."""
        return render_view(history, self.visible_indices(history), self.masked)

    def snapshot(self, history: list[dict]) -> dict:
        """The state that determines the view, for the trace's compaction record (spec §6.7).
        `render_view(history, view_idx + indices appended since, masked)` rebuilds the view
        until the next round. `masked` keys are strings (JSON object keys)."""
        idx = self.visible_indices(history)
        return {
            "history_len": len(history),
            "view_idx": idx,
            "masked": {str(i): self.masked[i] for i in idx if i in self.masked},
            "summary": self.summary_block(),
        }

    def visible_indices(self, history: list[dict]) -> list[int]:
        return [
            i for i, m in enumerate(history)
            if m.get("role") != "system" and not self._gone(i)
        ]

    def summary_block(self) -> str | None:
        """Text P2's L3/L4 append to the pinned system message; None for L0-L2."""
        return None

    # -- one compaction round ------------------------------------------------ #
    def _compact_round(self, history: list[dict], all_units: list[list[int]]) -> str:
        """Update dropped/masked/summarized so the view fits the target; return the rule."""
        raise NotImplementedError

    def _fire(self, history: list[dict], tokens_before: int) -> dict:
        self.rounds += 1
        dropped, masked, summarized = set(self.dropped), set(self.masked), set(self.summarized)
        rule = self._compact_round(history, units(history))
        view = self.view(history)
        after = count_tokens(view)
        return {
            "round": self.rounds,
            "policy": self.policy,
            "rule": rule,
            "B": self.B,
            "target": self.target,
            "tokens_before": tokens_before,
            "tokens_after": after,
            "overshoot": after > self.target,
            "dropped": sorted(self.dropped - dropped),
            "masked": sorted(set(self.masked) - masked),
            "summarized": sorted(self.summarized - summarized),
            "view_idx": self.visible_indices(history),
            "stub": bool(view and view[0].get("_stub")),
            "history_len": len(history),
        }

    def _gone(self, i: int) -> bool:
        return i in self.dropped or i in self.summarized

    def _fits(self, history: list[dict]) -> bool:
        return count_tokens(self.view(history)) <= self.target

    def _truncate_oldest(self, history: list[dict], all_units: list[list[int]]) -> bool:
        """Drop whole units, oldest first and never a protected one, until the view fits.
        Returns True if anything was dropped."""
        keep = protected(history, all_units)
        did = False
        for unit in all_units:
            if self._fits(history):
                break
            if unit[0] in keep or self._gone(unit[0]):
                continue
            self.dropped.update(unit)
            did = True
        return did


class L0(ContextManager):
    """Full history: the reference condition. Never fires."""


class L1(ContextManager):
    """Truncation: drop the oldest units."""

    policy = "L1"
    compacts = True

    def _compact_round(self, history, all_units):
        return "truncate" if self._truncate_oldest(history, all_units) else "none"


class L2(ContextManager):
    """Observation masking: hide the oldest tool results behind a placeholder; if that is
    not enough, truncate the oldest units to <= r·B (defect 2: unconditional)."""

    policy = "L2"
    compacts = True

    def _compact_round(self, history, all_units):
        keep = protected(history, all_units)
        actions = []
        for i, m in enumerate(history):
            if self._fits(history):
                break
            if m.get("role") != "tool" or i in keep or i in self.masked or self._gone(i):
                continue
            self.masked[i] = placeholder(history, i)
            if not actions:
                actions.append("mask")
        if not self._fits(history) and self._truncate_oldest(history, all_units):
            actions.append("truncate")
        return "+".join(actions) or "none"


POLICIES = {"L0": L0, "L1": L1, "L2": L2}


def make_manager(policy: str, trigger_budget_B: int, r: float) -> ContextManager:
    """A NEW stateful manager. Make one per episode; never share one across episodes."""
    return POLICIES[policy](trigger_budget_B, r)
