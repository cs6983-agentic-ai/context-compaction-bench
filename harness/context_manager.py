"""Stateful per-episode context manager: L0 full history, L1 truncation, L2 masking,
L3 summarization, L4 mask-and-summarize hybrid.

Spec §6.3 (defects 1, 2, 6, 7), §6.4 (L3, L4); FP2 method §2.3 "Context policies".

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
  summarized  indices folded into the running summary (L3, L4)
  summary     the running summary text (L3, L4); None until the first successful fold
  rounds, stub_inserts
Round counts (fp4-1ey.8 #7). The trigger "fires" a round; `fired` numbers them (the
event's `round`, the summarizer records' `round`). Each fired round lands in exactly one of:
  rounds       it compacted: something was dropped, masked or summarized (event compacted)
  noop_rounds  nothing was compactable (rule "none"): the view is unchanged (event
               compacted: false)
  cut_rounds   an exception escaped the round and no event was returned. Since D39 a
               summarizer failure (endpoint errors included) no longer escapes: the round
               drops what it would have folded and counts in `rounds`. What can still
               escape is a harness bug, which crashes the episode, so a complete trace has
               cut_rounds 0 (field kept for schema v1 and older traces)
`round_counts()` gives the three for the trace's `end` record.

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
  * Token counts are taken on the view as sent, stub included, plus the summary block
    (FP2 §2.3: "the summary counts toward the budget"); see `history_tokens`.

L3/L4 (spec §6.4). The summary is not a history message: `summary_block()` is appended to
the single leading system message by the agent (harness/agent.py), after the pinned prompt,
which stays byte-identical. It is never a user message and the user simulator never sees
it. The summarizer is injected (`make_manager(..., summarizer=...)`), so tests use
`summarizer.FakeSummarizer` and episodes use `summarizer.LiteLLMSummarizer`.
"""
from harness.summarizer import summarize, summary_cap
from harness.tokens import count_text, count_tokens

STUB_USER_TEXT = "[Earlier messages in this conversation are not shown.]"
SUMMARY_HEADER = "[System-generated context summary — not said by the customer]"
SUMMARY_FOOTER = "[end summary]"
SUMMARY_SEP = "\n\n"   # between the pinned prompt and the summary block
SEAM_SLACK = 2          # tokens: BPE merges at the block's two seams can shift the count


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
        self.fired = 0
        self.rounds = 0
        self.noop_rounds = 0
        self.cut_rounds = 0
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
            before = self.history_tokens(view)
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
        """Text appended to the pinned system message (after SUMMARY_SEP); None for L0-L2
        and before L3/L4's first successful fold."""
        return None

    def summary_tokens(self) -> int:
        block = self.summary_block()
        return count_text(SUMMARY_SEP + block) if block else 0

    def history_tokens(self, view: list[dict]) -> int:
        """What the trigger and the target count: the view plus the summary block."""
        return count_tokens(view) + self.summary_tokens()

    def describe(self) -> dict:
        """Static settings, for the trace meta and the result summary."""
        return {"policy": self.policy, "B": self.B, "target": self.target}

    def round_counts(self) -> dict:
        """Fired rounds by result (module docstring), for the trace's `end` record."""
        return {"rounds": self.rounds, "noop_rounds": self.noop_rounds,
                "cut_rounds": self.cut_rounds}

    # -- one compaction round ------------------------------------------------ #
    def _compact_round(self, history: list[dict], all_units: list[list[int]]) -> str:
        """Update dropped/masked/summarized so the view fits the target; return the rule."""
        raise NotImplementedError

    def _fire(self, history: list[dict], tokens_before: int) -> dict:
        self.fired += 1
        dropped, masked, summarized = set(self.dropped), set(self.masked), set(self.summarized)
        try:
            rule = self._compact_round(history, units(history))
        except BaseException:
            self.cut_rounds += 1
            raise
        compacted = (self.dropped != dropped or set(self.masked) != masked
                     or self.summarized != summarized)
        if compacted:
            self.rounds += 1
        else:
            self.noop_rounds += 1
        view = self.view(history)
        after = self.history_tokens(view)
        return {
            "round": self.fired,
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
            "compacted": compacted,
        }

    def _gone(self, i: int) -> bool:
        return i in self.dropped or i in self.summarized

    def _fits(self, history: list[dict]) -> bool:
        return self.history_tokens(self.view(history)) <= self.target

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


class SummarizingManager(ContextManager):
    """Shared L3/L4 round (spec §6.4): fold the oldest eligible units into a running summary.

    The cap C = min(512, floor(0.25·r·B)) is reserved BEFORE the call: units are folded,
    oldest first, until the rest of the view plus `reserve` (C plus the block's wrapper)
    fits r·B. The summarizer then rewrites the old summary plus the folded units, seeing the
    rest of the view as read-only context. If the view still does not fit, the oldest
    units are truncated. If the call fails (empty reply, model error, or an endpoint
    failure after LiteLLM's retries), the old summary stays (or there is none yet) and the
    chosen units are dropped instead of folded, so the round cuts at the same point as a
    successful one (D39): rule `summarize_failed`, `+truncate` only if the view still
    misses r·B. The episode goes on; nothing is re-run. `summary_usage` counts failed
    rounds (`failures`) and those the endpoint caused (`infra_failures`); the event says
    which (`summary_ok` false, `summary_infra`).
    Rules: summarize | summarize+truncate | truncate | summarize_failed[+truncate] | none.
    """

    compacts = True
    summarizes = True

    def __init__(self, trigger_budget_B: int, r: float, summarizer, trace=None):
        super().__init__(trigger_budget_B, r)
        self.summarizer = summarizer
        self.trace = trace
        self.summary: str | None = None
        self.cap = summary_cap(trigger_budget_B, r)
        wrapper = count_text(SUMMARY_SEP + SUMMARY_HEADER + "\n" + "\n" + SUMMARY_FOOTER)
        self.reserve = self.cap + wrapper + SEAM_SLACK
        self.summary_usage = {"calls": 0, "failures": 0, "infra_failures": 0,
                              "prompt_tokens": 0, "completion_tokens": 0}
        self._round_info: dict = {}

    def summary_block(self) -> str | None:
        if not self.summary:
            return None
        return f"{SUMMARY_HEADER}\n{self.summary}\n{SUMMARY_FOOTER}"

    def describe(self) -> dict:
        from harness.summarizer import prompt_sha256

        describe = getattr(self.summarizer, "describe", lambda: {})
        return {**super().describe(), "summary_cap": self.cap, "summary_reserve": self.reserve,
                "summary_prompt_sha256": prompt_sha256(self.policy), "summarizer": describe()}

    def _eligible(self, history: list[dict], unit: list[int]) -> bool:
        raise NotImplementedError

    def _rest_tokens(self, history: list[dict], fold: set[int]) -> int:
        """Tokens of the view (stub included) if `fold` were folded too, without a summary."""
        saved = self.summarized
        self.summarized = saved | fold
        try:
            return count_tokens(self.view(history))
        finally:
            self.summarized = saved

    def _choose_fold(self, history, all_units, keep) -> set[int]:
        fold: set[int] = set()
        for unit in all_units:
            if self._rest_tokens(history, fold) + self.reserve <= self.target:
                break
            if unit[0] in keep or self._gone(unit[0]) or not self._eligible(history, unit):
                continue
            fold.update(unit)
        return fold

    def _compact_round(self, history, all_units):
        keep = protected(history, all_units)
        fold = self._choose_fold(history, all_units, keep)
        actions = []
        self._round_info = {"summary_attempts": 0, "summary_cut": False, "summary_ok": None,
                            "summary_infra": False, "summary_length": False}
        if fold:
            folded = [history[i] for i in sorted(fold)]
            saved = self.summarized
            self.summarized = saved | fold
            context = self.view(history)          # what stays visible: read-only context
            self.summarized = saved
            out = summarize(self.summarizer, self.policy, self.summary, folded, context,
                            self.cap, trace=self.trace, round_no=self.fired,
                            footer=SUMMARY_FOOTER)
            self.summary_usage["calls"] += out.attempts
            for k in ("prompt_tokens", "completion_tokens"):
                self.summary_usage[k] += out.usage.get(k, 0)
            self._round_info = {"summary_attempts": out.attempts, "summary_cut": out.cut,
                                "summary_ok": out.text is not None,
                                "summary_infra": out.infra, "summary_length": out.length}
            if out.text is None:
                # D39: keep the old summary; the fold leaves the view as it would have.
                self.summary_usage["failures"] += 1
                self.summary_usage["infra_failures"] += out.infra
                self.dropped |= fold
                actions.append("summarize_failed")
            else:
                self.summary = out.text
                self.summarized |= fold
                actions.append("summarize")
        if not self._fits(history) and self._truncate_oldest(history, all_units):
            actions.append("truncate")
        return "+".join(actions) or "none"

    def _fire(self, history, tokens_before):
        event = super()._fire(history, tokens_before)
        event.update(cap=self.cap, summary_tokens=self.summary_tokens(), **self._round_info)
        return event


class L3(SummarizingManager):
    """LLM summarization: fold the oldest units of any role into a running summary."""

    policy = "L3"

    def _eligible(self, history, unit):
        return True


class L4(SummarizingManager):
    """Mask-and-summarize hybrid: customer and agent text stay verbatim; the oldest tool
    units (a call plus its results, including any text the agent wrote with the call) are
    folded into a running record summary instead of placeholders. If folding every
    eligible unit still misses r·B, the oldest units of any role are truncated."""

    policy = "L4"

    def _eligible(self, history, unit):
        return bool(history[unit[0]].get("tool_calls"))


POLICIES = {"L0": L0, "L1": L1, "L2": L2, "L3": L3, "L4": L4}


def needs_summarizer(policy: str) -> bool:
    return getattr(POLICIES[policy], "summarizes", False)


def make_manager(policy: str, trigger_budget_B: int, r: float, summarizer=None,
                 trace=None) -> ContextManager:
    """A NEW stateful manager. Make one per episode; never share one across episodes.
    L3/L4 need a summarizer (and log its calls to `trace` if given); L0-L2 ignore both."""
    if needs_summarizer(policy):
        if summarizer is None:
            raise ValueError(f"{policy} needs a summarizer (make_manager(..., summarizer=...))")
        return POLICIES[policy](trigger_budget_B, r, summarizer=summarizer, trace=trace)
    return POLICIES[policy](trigger_budget_B, r)
