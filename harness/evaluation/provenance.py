"""Provenance labels for gold-write leaves (FP2 §2.5 "Argument error by provenance"; spec
§6.10 Provenance, Same-customer confusion; §14 regression).

Ported from the FP2 feasibility labeler (analysis/feasibility, removed; see git history):
instruction_labels + domain_report reproduce the FP2 feasibility reference
(tests/fixtures/provenance_fp2.json) exactly (every domain block; the Q4
tool_output_tokens_cl100k block is token sizes, not provenance, and is not ported).

Leaves are matching.compare_args leaves: same order, count (1,173 over all gold writes) and
`arg` join key as leaves.csv. Each row carries gold_index (position in the `gold` list passed,
i.e. effective gold order in the evaluator), leaf_index and leaf (path), so rows join
leaves.csv 1:1 on (gold_index, leaf_index).

Instruction-level label (method names), per leaf:
  user     the value occurs in the user-scenario instructions (in_text; `user_fuzzy` if only
           after paraphrase expansion: "May 26", "5/26", "tomorrow", enum "one_way"→"one way")
  tool     it occurs as a key or leaf of a read-tool output (leaf_values) reachable in the
           episode: the gold-trajectory reads, executed in order with the writes interleaved;
           the customer's records on the initial DB (= the harness preload); airline direct
           and one-stop searches on the gold legs' airports and dates
  both     user and tool;  derived  neither (computed amounts, ...)
  tool_source  preload (in a preload output) | fetched (only in other outputs) | None
  low_info     bool, enum (cabin, flight_type, insurance, reason) or integer |x| ≤ 10 not an
               amount; excluded from the provenance analysis
Text matching keeps the reference's normalization (lower-case, whitespace collapsed, "#"
stripped, numbers canonicalized to ≤ 2 dp, word boundaries). It is containment in free text,
not leaf equality, so it does not use matching.norm_scalar; CustomerIndex, which compares leaf
values, does.

τ² is imported lazily: the text-matching functions and CustomerIndex.build are pure.
"""

import itertools
import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import date

MONTHS = [
    "january",
    "february",
    "march",
    "april",
    "may",
    "june",
    "july",
    "august",
    "september",
    "october",
    "november",
    "december",
]
ENUM_ARGS = {"cabin", "flight_type", "insurance", "reason"}
TODAY = date(2024, 5, 15)  # τ²'s simulated "today" (airline policy); "tomorrow" = +1
INSTRUCTION_LABELS = ("user", "tool", "both", "derived")
_NUMERIC = re.compile(r"-?\d+(\.\d+)?")
_NUMBER_IN_TEXT = re.compile(r"\$?\d[\d,]*(?:\.\d+)?")


# --------------------------------------------------------------------------- #
# Text matching (pure)
# --------------------------------------------------------------------------- #
def norm_text(s) -> str:
    """Lower-case, strip, collapse whitespace."""
    return re.sub(r"\s+", " ", str(s).strip().lower())


def norm_num(x):
    """Canonical number string ("1,250.50" → "1250.5", "$500.00" → "500"), or None."""
    try:
        f = float(str(x).replace(",", "").replace("$", ""))
    except ValueError:
        return None
    return f"{f:.2f}".rstrip("0").rstrip(".")


def text_index(text: str) -> tuple:
    """(normalized text, set of canonical numbers in it) for in_text."""
    t = norm_text(text)
    nums = {norm_num(m) for m in _NUMBER_IN_TEXT.findall(t)}
    nums.discard(None)
    return t, nums


def _key(value) -> str:
    return norm_text(value).lstrip("#")


def _is_number(value) -> bool:
    return (
        not isinstance(value, bool)
        and norm_num(value) is not None
        and bool(_NUMERIC.fullmatch(_key(value)))
    )


def _date_variants(s: str) -> set:
    m = re.fullmatch(r"(\d{4})-(\d{2})-(\d{2})", s)
    if not m:
        return set()
    y, mo, d = int(m.group(1)), int(m.group(2)), int(m.group(3))
    mn = MONTHS[mo - 1]
    out = {
        f"{mn} {d}",
        f"{mn} {d}th",
        f"{mn} {d}st",
        f"{mn} {d}nd",
        f"{mn} {d}rd",
        f"{d} {mn}",
        f"{mo}/{d}",
    }
    if (date(y, mo, d) - TODAY).days == 1:
        out.add("tomorrow")
    return out


def in_text(value, index: tuple, fuzzy: bool = False) -> bool:
    """Does `value` occur in the indexed text? Numbers match whole numbers only; strings
    match on word boundaries ("#" optional); booleans never match. fuzzy also accepts
    paraphrases (_date_variants, "_" → " " / "-" / "")."""
    t, nums = index
    if isinstance(value, bool):
        return False
    s = _key(value)
    if not s:
        return False
    if _NUMERIC.fullmatch(s):
        return norm_num(s) in nums
    if re.search(r"(?<![a-z0-9])#?" + re.escape(s) + r"(?![a-z0-9])", t):
        return True
    if not fuzzy:
        return False
    variants = {s.replace("_", " "), s.replace("_", "-"), s.replace("_", "")} | _date_variants(s)
    return any(
        re.search(r"(?<![a-z0-9])" + re.escape(v) + r"(?![a-z0-9])", t) for v in variants if v
    )


def leaf_values(obj, out: set = None) -> set:
    """Keys and scalar leaves of a parsed tool output, normalized; numbers also as "num:<n>"."""
    out = set() if out is None else out
    if isinstance(obj, dict):
        for k, v in obj.items():
            out.add(_key(k))
            leaf_values(v, out)
    elif isinstance(obj, list):
        for v in obj:
            leaf_values(v, out)
    elif obj is not None:
        out.add(_key(obj))
        n = norm_num(obj) if not isinstance(obj, bool) else None
        if n is not None:
            out.add("num:" + n)
    return out


def in_values(value, values: set) -> bool:
    """Does `value` occur in a leaf_values set (numbers compared as numbers)?"""
    return (("num:" + norm_num(value)) if _is_number(value) else _key(value)) in values


def _short_key(arg: str) -> str:
    return arg.split(".")[-1].rstrip("[]")


def is_low_info(arg: str, value) -> bool:
    """bool, enum argument, or integer |x| ≤ 10 that is not an amount (arg = join key)."""
    key = _short_key(arg)
    if isinstance(value, bool) or key in ENUM_ARGS:
        return True
    if not _is_number(value):
        return False
    f = float(_key(value))
    return f.is_integer() and abs(f) <= 10 and key != "amount"


def label_leaf(arg: str, value, text: tuple, *, preload: set, gold_reads: set, other: set) -> dict:
    """Instruction-level label of one leaf. text: text_index of the instructions; preload,
    gold_reads, other: leaf_values of the preload outputs, the gold-trajectory reads, and
    every other reachable output (flight searches)."""
    in_pre = in_values(value, preload)
    in_gold = in_values(value, gold_reads)
    in_tool = in_pre or in_gold or in_values(value, other)
    exact = in_text(value, text)
    fuzzy = (not exact) and in_text(value, text, fuzzy=True)
    user = exact or fuzzy
    label = "both" if user and in_tool else "user" if user else "tool" if in_tool else "derived"
    return {
        "label": label,
        "user_exact": exact,
        "user_fuzzy": fuzzy,
        "in_tool_gold_reads": in_gold,
        "in_tool": in_tool,
        "low_info": is_low_info(arg, value),
        "tool_source": "preload" if in_pre else "fetched" if in_tool else None,
    }


# --------------------------------------------------------------------------- #
# Instruction-level labeler (τ²)
# --------------------------------------------------------------------------- #
# Row fields of the FP2 feasibility reference (tests/fixtures/provenance_fp2.json), in its order.
REFERENCE_FIELDS = (
    "task",
    "tool",
    "arg",
    "value",
    "label",
    "user_exact",
    "user_fuzzy",
    "in_tool_gold_reads",
    "in_tool",
    "low_info",
)
NOT_READS = ("calculate", "transfer_to_human_agents")  # gold actions that read no record
FLIGHT_WRITES = ("book_reservation", "update_reservation_flights")


def instructions_text(task) -> str:
    """The user-scenario text: reason_for_call, known_info, unknown_info, task_instructions,
    persona (a plain-string instruction is used as is)."""
    us = json.loads(task.model_dump_json()).get("user_scenario") or {}
    ins = us.get("instructions")
    if isinstance(ins, str):
        return ins
    if not ins:
        return ""
    parts = [
        str(ins[k])
        for k in ("reason_for_call", "known_info", "unknown_info", "task_instructions")
        if ins.get(k)
    ]
    if us.get("persona"):
        parts.append(str(us["persona"]))
    return "\n".join(parts)


def _read(env, name: str, arguments: dict, out: set):
    """Run a read tool; add its output's leaf_values to `out`. Errors add nothing."""
    from harness import tau2_adapter as t

    try:
        content = t.read_tool_output(env, name, arguments)
    except ValueError:
        return None
    try:
        obj = json.loads(content)
    except json.JSONDecodeError:
        obj = content
    leaf_values(obj, out)
    return obj


def _search_calls(task, db) -> list:
    """Airline searches the agent may need for the gold flight writes: direct flights between
    every ordered pair of the legs' airports (plus the trip's origin and destination) and
    one-stop flights origin↔destination, on every gold leg date. db: the initial FlightDB."""
    calls = []
    for a in task.evaluation_criteria.actions or []:
        if a.name not in FLIGHT_WRITES:
            continue
        airports, dates = set(), set()
        for leg in a.arguments.get("flights", []):
            flight = db.flights.get(leg["flight_number"])
            if flight:
                airports |= {flight.origin, flight.destination}
            dates.add(leg["date"])
        if a.name == "book_reservation":
            od = (a.arguments["origin"], a.arguments["destination"])
        else:
            r = db.reservations[a.arguments["reservation_id"]]
            od = (r.origin, r.destination)
        airports |= set(od)
        for dt in sorted(dates):
            calls += [
                ("search_direct_flight", {"origin": o, "destination": d, "date": dt})
                for o, d in itertools.permutations(sorted(airports), 2)
            ]
            calls += [
                ("search_onestop_flight", {"origin": o, "destination": d, "date": dt})
                for o, d in (od, od[::-1])
            ]
    return calls


def tool_outputs(domain: str, task, user_id: str = None) -> dict:
    """leaf_values of the read-tool outputs reachable in the task's episode:
    gold_reads  the gold trajectory's reads, run in order with the writes interleaved;
    preload     the harness preload (episode.preload_calls) on the initial DB;
    other       airline flight searches on the initial DB (_search_calls)."""
    from tau2.data_model.message import ToolCall

    from harness import tau2_adapter as t
    from harness.episode import _resolve_user_id, preload_calls

    writes = t.WRITE_TOOLS[domain]
    env = t.fresh_environment(domain)
    gold_reads = set()
    for a in task.evaluation_criteria.actions or []:
        if a.name in writes:
            env.get_response(
                ToolCall(id="w", name=a.name, arguments=a.arguments, requestor="assistant")
            )
        elif a.name not in NOT_READS:
            _read(env, a.name, a.arguments, gold_reads)
    env = t.fresh_environment(domain)
    user_id = user_id or _resolve_user_id(task, env)
    preload, other = set(), set()
    for name, args in preload_calls(domain, user_id, env):
        _read(env, name, args, preload)
    if domain == "airline":
        for name, args in _search_calls(task, env.tools.db):
            _read(env, name, args, other)
    return {"preload": preload, "gold_reads": gold_reads, "other": other}


def instruction_labels(domain: str, task, gold: list = None) -> list[dict]:
    """One row per leaf of `gold` (default: every gold write; the evaluator passes
    episode.effective_gold_writes): task, gold_index, tool, leaf_index, leaf, arg, value,
    then label_leaf's fields. The tool outputs always replay the task's full gold
    trajectory, so a write's labels do not depend on which writes are passed."""
    from harness import tau2_adapter as t
    from harness.evaluation.matching import compare_args

    gold = t.gold_writes(task, domain) if gold is None else gold
    if not gold:
        return []
    text = text_index(instructions_text(task))
    outputs = tool_outputs(domain, task)
    rows = []
    for g, w in enumerate(gold):
        for k, leaf in enumerate(compare_args(w["arguments"], None)[0]):
            rows.append(
                {
                    "task": str(task.id),
                    "gold_index": g,
                    "tool": w["name"],
                    "leaf_index": k,
                    "leaf": leaf.path,
                    "arg": leaf.arg,
                    "value": leaf.gold,
                    **label_leaf(leaf.arg, leaf.gold, text, **outputs),
                }
            )
    return rows


def _counts(rows: list) -> dict:
    c = Counter(r["label"] for r in rows)
    n = len(rows)
    return {
        "n": n,
        **{k: c.get(k, 0) for k in INSTRUCTION_LABELS},
        "pct_any_user": round(
            100 * sum(r["label"] in ("user", "both") for r in rows) / max(n, 1), 1
        ),
        "pct_user_exact": round(100 * sum(r["user_exact"] for r in rows) / max(n, 1), 1),
        "user_fuzzy_only": sum(r["user_fuzzy"] for r in rows),
    }


def domain_report(rows: list) -> dict:
    """A domain's block of provenance.json: label counts (all, high-info only, per arg),
    up to 12 examples per label, 15 paraphrase examples, rows (REFERENCE_FIELDS only)."""
    by_arg = defaultdict(list)
    for r in rows:
        by_arg[r["arg"]].append(r)
    pick = lambda r, keys: {k: r[k] for k in keys}  # noqa: E731
    return {
        "all": _counts(rows),
        "high_info_only": _counts([r for r in rows if not r["low_info"]]),
        "by_arg": {k: _counts(v) for k, v in sorted(by_arg.items())},
        "examples": {
            lab: [
                pick(r, ("task", "tool", "arg", "value", "user_fuzzy"))
                for r in rows
                if r["label"] == lab
            ][:12]
            for lab in INSTRUCTION_LABELS
        },
        "fuzzy_examples": [
            pick(r, ("task", "tool", "arg", "value", "label")) for r in rows if r["user_fuzzy"]
        ][:15],
        "rows": [pick(r, REFERENCE_FIELDS) for r in rows],
    }


# --------------------------------------------------------------------------- #
# Where a value occurs in a message; per-episode labels
# --------------------------------------------------------------------------- #
class MessageValues:
    """Where values occur in one bridge-dict message (spec §6.10; shared by the per-episode
    label, value-in-context, under-pressure and tokens-since-visible).

    A tool result that parses as a JSON object, list or number is compared leaf-wise
    (leaf_values / in_values: keys and scalar leaves, numbers as numbers). Any other text
    (user and agent text, the summary block, a masking placeholder, a non-JSON tool output)
    is matched with in_text, paraphrases included. An assistant message's tool-call
    arguments are compared leaf-wise too.
    """

    def __init__(self, m: dict):
        self.role = m.get("role")
        self.values: set = set()
        content = m.get("content")
        text = content if isinstance(content, str) else ""
        if self.role == "tool" and text:
            try:
                obj = json.loads(text)
            except ValueError:
                obj = None
            if isinstance(obj, (dict, list, int, float)) and not isinstance(obj, bool):
                leaf_values(obj, self.values)
                text = ""
        for tc in m.get("tool_calls") or []:
            args = (tc.get("function") or {}).get("arguments", tc.get("arguments"))
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except ValueError:
                    text += " " + args
                    args = None
            if args is not None:
                leaf_values(args, self.values)
        self.text = text_index(text) if text else None

    def match(self, value):
        """ "exact" | "fuzzy" (only after paraphrase expansion) | None."""
        if self.values and in_values(value, self.values):
            return "exact"
        if self.text is None:
            return None
        if in_text(value, self.text):
            return "exact"
        return "fuzzy" if in_text(value, self.text, fuzzy=True) else None

    def holds(self, value) -> bool:
        return self.match(value) is not None


def history_of(sim) -> list[dict]:
    """Bridge dicts of a SimulationRun (measures.history_dicts) or a list of them."""
    if isinstance(sim, list):
        return sim
    from harness.evaluation.measures import history_dicts

    return history_dicts(sim)


def _all_write_tools() -> set:
    from harness.tau2_adapter import WRITE_TOOLS

    return set().union(*WRITE_TOOLS.values())


def episode_labels(sim, gold: list, cutoffs: list, write_tools=None) -> list[dict]:
    """Per-episode provenance (FP2 "Per-episode label"; spec §6.10: the primary H2 label is
    this function on the L0 run of the same task and seed; each policy's own run is a
    sensitivity check).

    sim:     τ² SimulationRun of the episode (preload included), or its bridge dicts
             (tool results may carry `_error`, as measures.history_dicts sets it)
    gold:    the effective gold writes, as passed to matching (gold_index = position)
    cutoffs: per gold write, the message index of its matched agent call (agent_writes.csv
             message_index); None for a missing write, meaning the episode end
    write_tools: tool names whose outputs are not records (default: every τ² write tool)
    Returns one row per leaf, in matching.compare_args order: gold_index, leaf_index, leaf,
    arg, value, episode_label ∈ {dialogue, record-only, derived}, user_fuzzy. "dialogue" if the value or a
    paraphrase (in_text, fuzzy) occurs in a user turn before the cutoff (user_fuzzy: only
    as a paraphrase); else "record-only" if it occurs in a successful read-tool output
    before the cutoff, preloaded or fetched (in_values over leaf_values); else "derived".
    """
    from harness.evaluation.matching import compare_args

    history = history_of(sim)
    writes = _all_write_tools() if write_tools is None else set(write_tools)
    users = [(i, MessageValues(m)) for i, m in enumerate(history) if m.get("role") == "user"]
    records = [
        (i, MessageValues(m))
        for i, m in enumerate(history)
        if m.get("role") == "tool"
        and m.get("name") not in writes
        and not m.get("_error", m.get("error", False))
    ]
    rows = []
    for g, w in enumerate(gold):
        cut = len(history) if cutoffs[g] is None else cutoffs[g]
        for k, leaf in enumerate(compare_args(w["arguments"], None)[0]):
            said = {mv.match(leaf.gold) for i, mv in users if i < cut} - {None}
            if said:
                label = "dialogue"
            elif any(mv.holds(leaf.gold) for i, mv in records if i < cut):
                label = "record-only"
            else:
                label = "derived"
            rows.append(
                {
                    "gold_index": g,
                    "leaf_index": k,
                    "leaf": leaf.path,
                    "arg": leaf.arg,
                    "value": leaf.gold,
                    "episode_label": label,
                    "user_fuzzy": said == {"fuzzy"},
                }
            )
    return rows


# --------------------------------------------------------------------------- #
# Same-customer records (spec §6.10 Same-customer confusion)
# --------------------------------------------------------------------------- #
def _scalars(obj):
    if isinstance(obj, dict):
        for v in obj.values():
            yield from _scalars(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from _scalars(v)
    elif obj is not None:
        yield obj


@dataclass(frozen=True)
class CustomerIndex:
    """The task customer's records in the initial DB, for same-customer confusion.

    records: (kind, id) → frozenset of the record's normalized scalar leaves
             (matching.norm_scalar; dict keys are not leaves). Kinds:
             reservation (airline) / order (retail): every record the user owns;
             payment_method: every entry of the user's payment_methods;
             item (retail): every variant of every product in the user's orders.
    leaf_confusion and record_confusions below use it.
    """

    domain: str
    user_id: str
    records: dict
    _by_value: dict = field(repr=False, compare=False)

    @classmethod
    def build(cls, domain: str, db: dict, user_id: str) -> "CustomerIndex":
        """db: the initial DB as plain dicts (τ² `env.tools.db.model_dump()`)."""
        from harness.evaluation.matching import norm_scalar

        user = db["users"][user_id]
        raw = {}
        kind, table = {"airline": ("reservation", "reservations"), "retail": ("order", "orders")}[
            domain
        ]
        own = user.get(table, [])
        for rid in own:
            raw[(kind, rid)] = db[table][rid]
        for pid, pm in user.get("payment_methods", {}).items():
            raw[("payment_method", pid)] = pm
        if domain == "retail":
            products = dict.fromkeys(
                it["product_id"] for oid in own for it in db["orders"][oid].get("items", [])
            )
            for p in products:
                for item_id, variant in db["products"][p]["variants"].items():
                    raw[("item", item_id)] = variant
        records = {k: frozenset(norm_scalar(v) for v in _scalars(rec)) for k, rec in raw.items()}
        by_value = defaultdict(set)
        for k, values in records.items():
            for v in values:
                by_value[v].add(k)
        return cls(domain, user_id, records, {v: frozenset(ks) for v, ks in by_value.items()})

    def records_with(self, value) -> frozenset:
        """The customer's records holding `value` (normalized as in matching)."""
        from harness.evaluation.matching import norm_scalar

        return self._by_value.get(norm_scalar(value), frozenset())


def customer_index(domain: str, task) -> CustomerIndex:
    """CustomerIndex of the task's customer (episode._resolve_user_id) on the initial DB."""
    from harness import tau2_adapter as t
    from harness.episode import _resolve_user_id

    env = t.fresh_environment(domain)
    return CustomerIndex.build(domain, env.tools.db.model_dump(), _resolve_user_id(task, env))


RECORD_KINDS = {"order_id": "order", "reservation_id": "reservation"}


def _record_name(key) -> str:
    return f"{key[0]}:{key[1]}"


def leaf_confusion(index: CustomerIndex, arg: str, gold_value, agent_value) -> list[str]:
    """Leaf confusion (spec §6.10, PREREG §3): the agent's wrong value belongs to another of
    the customer's records. Returns the sorted "kind:id" names of the records that hold the
    agent's value but not the gold value; [] if the leaf is right, the agent passed nothing
    (None, or a missing write: pass None), the leaf is low-information (is_low_info on the
    gold value), or no customer record holds the agent's value."""
    from harness.evaluation.matching import MISSING, norm_scalar

    if agent_value is None or agent_value is MISSING or is_low_info(arg, gold_value):
        return []
    if norm_scalar(agent_value) == norm_scalar(gold_value):
        return []
    other = index.records_with(agent_value) - index.records_with(gold_value)
    return sorted(_record_name(k) for k in other)


def record_confusions(index: CustomerIndex, gold_rows: list, call_rows: list) -> dict:
    """Record confusion (spec §6.10, PREREG §3): a missing gold write paired with an extra
    write of the same tool to another of the customer's records (order / reservation).

    gold_rows: gold_writes.csv-like dicts (gold_index, tool, primary_key, primary_value, label)
    call_rows: agent_writes.csv-like dicts (call_index, tool, primary_key, primary_value, label)
    Returns {gold_index: call_index}; each missing write, in gold order, takes the earliest
    unused extra call that targets a different record the customer owns. Error and
    unanswered calls changed nothing and never count; user-keyed writes have no record.
    """
    from harness.evaluation.matching import norm_scalar

    out, used = {}, set()
    for g in gold_rows:
        kind = RECORD_KINDS.get(g["primary_key"])
        if g["label"] != "missing" or kind is None:
            continue
        for c in call_rows:
            if (
                c["label"] != "extra"
                or c["tool"] != g["tool"]
                or c["call_index"] in used
                or c["primary_key"] != g["primary_key"]
                or norm_scalar(c["primary_value"]) == norm_scalar(g["primary_value"])
            ):
                continue
            if any(
                k[0] == kind and norm_scalar(k[1]) == norm_scalar(c["primary_value"])
                for k in index.records
            ):
                out[g["gold_index"]] = c["call_index"]
                used.add(c["call_index"])
                break
    return out
