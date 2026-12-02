"""Gold-write matching, labels and leaf scoring (FP2 §2.5 "Gold-write outcome", "Argument
error by provenance"; spec §6.10 Matching + Leaf scoring).

Input:  one episode's τ² SimulationRun messages (objects or dicts) and the task's effective
        gold writes (harness.episode.effective_gold_writes). Pure Python: only
        evaluate_task_episode imports the harness/τ².
Output: episode_rows() → rows for gold_writes.csv, leaves.csv, agent_writes.csv and the
        write fields of episodes.csv (columns below).

Matching. Per write tool, gold writes are matched to the agent's successful calls of that
tool by exact assignment (assign): cost = disagreeing gold leaves + agent leaves with no gold
counterpart; forbidden (∞) when the primary record differs (order_id / reservation_id;
user_id for modify_user_address, book_reservation, send_certificate). The objective is most
matched pairs, then least cost, then earlier gold ↔ earlier call (scipy is not installed;
sizes are ≤ 5 per tool per task, so a DP over subsets is exact). Labels: correct (cost 0),
wrong-argument (matched, cost > 0), missing (unmatched); unmatched successful calls are
extra writes. Calls whose ToolMessage.error is true (label "error") or that got no result
("unanswered") changed nothing: they are listed in agent_writes but never matched.

Normalization (norm_scalar). bool stays bool; numbers and numeric strings without a leading
zero compare as numbers rounded to 2 dp (500 = 500.0 = "500"); other strings are stripped,
case kept (τ² stores them verbatim); None equals an absent argument. Every list is a list of
units matched inside the write by the same solver: scalar lists are one-leaf units (a
multiset comparison), item_ids/new_item_ids are positional two-leaf pairs, lists of dicts are
one unit per dict. A non-scalar inside a unit compares as one leaf (none occur in τ²).

Leaves. One per gold scalar, in the order and count of the FP2 feasibility
labeler's flatten_args (1,173 over all gold writes; the FP2 feasibility reference,
tests/fixtures/provenance_fp2.json), each with a positional path
("flights[1].date") and the provenance join key ("flights[].date"). Agent leaves with no gold
counterpart (extra list units or keys) make a write wrong-argument but are not leaves.
Primary scoring counts every leaf of a missing write as wrong; matched-only scoring drops
missing writes.

New IDs. book_reservation and send_certificate create IDs that later calls may name. Both
sides' IDs become "new:<tool>:<k>", k = gold index of the creating write: gold IDs follow
τ²'s deterministic generator in gold order (HATHAT, HATHAU, HATHAV; certificate_3221322… per
user); an agent ID (read from its call's result) takes the token of the gold write its
creating call matched, else "new:<tool>:agent<call_index>". Creating tools are matched
first. No current gold write names a new ID, so this only shapes extra writes today.

CSV columns (values JSON-encoded where marked; "" = agent passed nothing):
  gold_writes.csv  episode_id, gold_index (in effective gold order), tool, primary_key,
                   primary_value, label, agent_call_index, cost (None if missing), n_leaves,
                   n_wrong_leaves (all leaves if missing), n_extra_leaves
  leaves.csv       episode_id, gold_index, tool, write_label, leaf_index, leaf (path), arg
                   (provenance key), gold_value (JSON), agent_value (JSON), matched,
                   right_primary (False for a missing write), right_matched (None if missing)
  agent_writes.csv episode_id, call_index (among write calls), message_index (in messages),
                   tool_call_id, tool, primary_key, primary_value (canonical), arguments
                   (JSON), canonical_arguments (JSON), created_id, error (True/False/None),
                   label (matched|extra|error|unanswered), gold_index
  episodes.csv     n_gold_writes, n_correct, n_wrong_argument, n_missing, n_extra_writes,
                   n_error_writes, n_leaves, n_wrong_leaves_primary, n_matched_leaves,
                   n_wrong_leaves_matched
"""

import json
import re
from dataclasses import dataclass
from functools import cache
from itertools import zip_longest

MAX_GOLD = 16  # the DP is exponential in the gold side; the study needs ≤ 5


# --------------------------------------------------------------------------- #
# Exact assignment
# --------------------------------------------------------------------------- #
def assign(n_gold: int, n_agent: int, cost) -> list:
    """Exact assignment of gold items to agent items; `cost(i, j)` is an int or None
    (forbidden). Returns, per gold item, the matched agent index or None.

    Objective, in order: most matched pairs; least total cost; lexicographically smallest
    list of agent indices per gold item (earlier gold takes earlier agent calls). This is
    Hungarian matching with ∞ replaced by a constant larger than any total cost. scipy is
    not installed and sizes are tiny, so a DP over (agent index, set of matched gold) does it.
    """
    if n_gold > MAX_GOLD:
        raise ValueError(f"{n_gold} gold items exceed the exact solver's limit {MAX_GOLD}")
    costs = [[cost(i, j) for j in range(n_agent)] for i in range(n_gold)]
    full = (1 << n_gold) - 1

    @cache
    def best(j: int, mask: int):
        # Best completion using agent items j.. for gold items not in mask:
        # (n unmatched, cost, assignment tuple with -1 at positions in mask).
        if j == n_agent:
            free = [i for i in range(n_gold) if not mask >> i & 1]
            tup = tuple(n_agent if not mask >> i & 1 else -1 for i in range(n_gold))
            return len(free), 0, tup
        options = [best(j + 1, mask)]  # agent j stays unmatched
        if mask != full:
            for i in range(n_gold):
                c = costs[i][j]
                if mask >> i & 1 or c is None:
                    continue
                un, tot, tup = best(j + 1, mask | 1 << i)
                options.append((un, tot + c, tup[:i] + (j,) + tup[i + 1 :]))
        return min(options)

    _, _, tup = best(0, 0)
    return [None if j == n_agent else j for j in tup]


# --------------------------------------------------------------------------- #
# Normalization and leaves
# --------------------------------------------------------------------------- #
class _Missing:
    """An argument the agent did not pass (or a leaf of a write it never made)."""

    def __repr__(self):
        return "MISSING"


MISSING = _Missing()
# Lists paired element by element: item_ids[k] is exchanged for new_item_ids[k].
PAIRED = {"item_ids": "new_item_ids"}
_NUMBER = re.compile(r"-?(0|[1-9]\d*)(\.\d+)?")


def norm_scalar(v):
    """Normalized form of one leaf value (decision 2 in the module docstring)."""
    if v is None or v is MISSING:
        return None
    if isinstance(v, bool):
        return ("bool", v)
    if isinstance(v, (int, float)):
        return ("num", round(float(v), 2))
    if isinstance(v, str):
        s = v.strip()
        return ("num", round(float(s), 2)) if _NUMBER.fullmatch(s) else ("str", s)
    return ("json", json.dumps(v, sort_keys=True))


def _eq(a, b) -> bool:
    return norm_scalar(a) == norm_scalar(b)


def _n_leaves(v) -> int:
    if v is None or v is MISSING:
        return 0
    if isinstance(v, dict):
        return sum(_n_leaves(x) for x in v.values())
    if isinstance(v, list):
        return sum(_n_leaves(x) for x in v)
    return 1


@dataclass(frozen=True)
class Leaf:
    """One gold argument leaf compared with the agent's value.

    path:  position in the gold arguments, e.g. "flights[1].date", "item_ids[0]"
    arg:   provenance join key (provenance.py's flatten_args), e.g. "flights[].date"
    gold:  the gold value; agent: the agent's value at the matched position, or MISSING
    """

    path: str
    arg: str
    gold: object
    agent: object
    right: bool


def _arg_key(path: str) -> str:
    return re.sub(r"\[\d+\]", "[]", path)


def _leaf(path, gold, agent) -> Leaf:
    return Leaf(path, _arg_key(path), gold, agent, _eq(gold, agent))


def _unit_cost(g: dict, a: dict) -> int:
    wrong = sum(not _eq(v, a.get(k, MISSING)) for k, v in g.items())
    return wrong + sum(_n_leaves(v) for k, v in a.items() if k not in g)


def _match_units(g_units: list, a_units: list):
    """Inner matching of list units (dicts). Returns (the agent unit matched to each gold
    unit, {} if none; leaves of agent units or fields with no gold counterpart)."""
    m = assign(len(g_units), len(a_units), lambda i, j: _unit_cost(g_units[i], a_units[j]))
    used = {j for j in m if j is not None}
    extra = sum(_n_leaves(u) for j, u in enumerate(a_units) if j not in used)
    for i, j in enumerate(m):
        if j is not None:
            extra += sum(_n_leaves(v) for k, v in a_units[j].items() if k not in g_units[i])
    return [a_units[j] if j is not None else {} for j in m], extra


def _pair_units(args: dict, key: str, partner: str) -> list:
    left, right = args.get(key), args.get(partner)
    left = left if isinstance(left, list) else []
    right = right if isinstance(right, list) else []
    return [
        {k: v for k, v in ((key, x), (partner, y)) if v is not MISSING}
        for x, y in zip_longest(left, right, fillvalue=MISSING)
    ]


def _compare(gold: dict, agent, prefix: str, leaves: list) -> int:
    """Append gold leaves of `gold` (provenance flatten order) to `leaves`; return the
    number of agent leaves with no gold counterpart."""
    agent = agent if isinstance(agent, dict) else {}
    extra, pending = 0, {}
    for key, gv in gold.items():
        av, path = agent.get(key, MISSING), prefix + key
        if key in pending:  # second half of a pair
            leaves.extend(pending.pop(key))
        elif key in PAIRED and PAIRED[key] in gold and isinstance(gv, list):
            partner = PAIRED[key]
            g_units = _pair_units(gold, key, partner)
            a_units, n = _match_units(g_units, _pair_units(agent, key, partner))
            extra += n
            for field, out in ((key, leaves), (partner, pending.setdefault(partner, []))):
                out.extend(
                    _leaf(f"{prefix}{field}[{k}]", g[field], a.get(field, MISSING))
                    for k, (g, a) in enumerate(zip(g_units, a_units))
                )
        elif isinstance(gv, list):
            dicts = any(isinstance(x, dict) for x in gv)
            wrap = (lambda x: x if isinstance(x, dict) else {}) if dicts else (lambda x: {"": x})
            a_list = av if isinstance(av, list) else []
            extra += 0 if isinstance(av, list) else _n_leaves(av)
            g_units = [wrap(x) for x in gv]
            a_units, n = _match_units(g_units, [wrap(x) for x in a_list])
            extra += n
            for k, (g, a) in enumerate(zip(g_units, a_units)):
                for field, v in g.items():
                    sub = f"{path}[{k}]" + (f".{field}" if dicts else "")
                    leaves.append(_leaf(sub, v, a.get(field, MISSING)))
        elif isinstance(gv, dict):
            extra += _compare(gv, av, path + ".", leaves)
        else:
            leaves.append(_leaf(path, gv, av))
    return extra + sum(_n_leaves(v) for k, v in agent.items() if k not in gold)


def compare_args(gold_args: dict, agent_args) -> tuple:
    """Compare one gold write's arguments with an agent call's (None = no call).

    Returns (leaves, n_extra): one Leaf per gold leaf, in provenance flatten order, and the
    number of agent leaves with no gold counterpart. Pair cost = wrong leaves + n_extra.
    """
    leaves = []
    extra = _compare(gold_args, agent_args, "", leaves)
    return leaves, extra


# --------------------------------------------------------------------------- #
# Write matching and labels
# --------------------------------------------------------------------------- #
# The record a write acts on; a pair on different records costs ∞ (spec §6.10).
USER_KEYED = {"modify_user_address", "book_reservation", "send_certificate"}
RECORD_KEYS = ("order_id", "reservation_id")
# Write tools that create an ID later calls can name, matched first, in this order.
# τ²'s airline generator (tools.py _get_new_reservation_id / _get_new_payment_id) hands out
# these IDs in sequence: reservations per episode, certificates per user.
CREATORS = ("send_certificate", "book_reservation")
NEW_RESERVATION_IDS = ("HATHAT", "HATHAU", "HATHAV")
FIRST_CERTIFICATE = 3221322


def primary_key(tool: str, args: dict):
    if tool in USER_KEYED:
        return "user_id"
    return next((k for k in RECORD_KEYS if k in args), None)


def gold_created_ids(gold: list) -> dict:
    """{created ID: gold index} for gold writes that create an ID, following τ²'s
    deterministic generator in gold order (gold writes are known to succeed)."""
    out, n_res, n_cert = {}, 0, {}
    for i, w in enumerate(gold):
        if w["name"] == "book_reservation" and n_res < len(NEW_RESERVATION_IDS):
            out[NEW_RESERVATION_IDS[n_res]] = i
            n_res += 1
        elif w["name"] == "send_certificate":
            uid = w["arguments"].get("user_id")
            k = n_cert[uid] = n_cert.get(uid, -1) + 1
            out[f"certificate_{FIRST_CERTIFICATE + k}"] = i
    return out


def _substitute(v, ids: dict):
    if isinstance(v, dict):
        return {k: _substitute(x, ids) for k, x in v.items()}
    if isinstance(v, list):
        return [_substitute(x, ids) for x in v]
    return ids.get(v, v) if isinstance(v, str) else v


@dataclass
class GoldResult:
    """One gold write's outcome. call_index indexes the `calls` given to match_writes."""

    gold_index: int
    tool: str
    primary_key: object
    primary_value: object
    label: str  # correct | wrong-argument | missing
    call_index: object  # int or None
    cost: object  # disagreeing leaves + extra agent leaves; None if missing
    leaves: list
    n_extra_leaves: int


@dataclass
class CallResult:
    """One agent write call's outcome (`calls` order)."""

    call_index: int
    tool: str
    primary_key: object
    primary_value: object
    label: str  # matched | extra | error | unanswered
    gold_index: object  # int or None
    canonical_arguments: dict


def match_writes(gold: list, calls: list) -> tuple:
    """Match an episode's agent write calls to its gold writes, per tool (FP2 §2.5).

    gold:  [{"name", "arguments"}] in gold order (the effective gold writes).
    calls: [{"name", "arguments", "error", "created_id"}] in call order; error is True
           (the tool returned an error), False, or None (no result: never executed).
    Returns ([GoldResult] in gold order, [CallResult] in call order).
    """
    gold_ids = {gid: f"new:{gold[i]['name']}:{i}" for gid, i in gold_created_ids(gold).items()}
    g_args = [_substitute(w["arguments"], gold_ids) for w in gold]
    agent_ids, c_args = {}, [dict(c["arguments"]) for c in calls]
    g_out, c_out = [None] * len(gold), [None] * len(calls)
    for j, c in enumerate(calls):
        if c.get("error") is not False:
            label = "error" if c.get("error") else "unanswered"
            key = primary_key(c["name"], c["arguments"])
            c_out[j] = CallResult(
                j, c["name"], key, c["arguments"].get(key) if key else None, label, None, c_args[j]
            )
    tools = sorted(
        {w["name"] for w in gold} | {c["name"] for c in calls},
        key=lambda n: (CREATORS.index(n) if n in CREATORS else len(CREATORS), n),
    )
    for tool in tools:
        gi = [i for i, w in enumerate(gold) if w["name"] == tool]
        cj = [j for j, c in enumerate(calls) if c["name"] == tool and c_out[j] is None]
        for j in cj:
            c_args[j] = _substitute(calls[j]["arguments"], agent_ids)

        def pair(i, j):
            key = primary_key(tool, g_args[i])
            if key is not None and not _eq(g_args[i].get(key), c_args[j].get(key, MISSING)):
                return None
            leaves, extra = compare_args(g_args[i], c_args[j])
            return leaves, extra, sum(not l.right for l in leaves) + extra

        pairs = {(a, b): pair(i, j) for a, i in enumerate(gi) for b, j in enumerate(cj)}
        m = assign(len(gi), len(cj), lambda a, b: None if pairs[a, b] is None else pairs[a, b][2])
        matched = {}
        for a, b in enumerate(m):
            i = gi[a]
            key = primary_key(tool, g_args[i])
            pv = g_args[i].get(key) if key else None
            if b is None:
                leaves, _ = compare_args(g_args[i], None)
                g_out[i] = GoldResult(i, tool, key, pv, "missing", None, None, leaves, 0)
                continue
            j = cj[b]
            leaves, extra, cost = pairs[a, b]
            matched[j] = i
            g_out[i] = GoldResult(
                i,
                tool,
                key,
                pv,
                "correct" if cost == 0 else "wrong-argument",
                j,
                cost,
                leaves,
                extra,
            )
        for j in cj:
            key = primary_key(tool, c_args[j])
            c_out[j] = CallResult(
                j,
                tool,
                key,
                c_args[j].get(key) if key else None,
                "matched" if j in matched else "extra",
                matched.get(j),
                c_args[j],
            )
            created = calls[j].get("created_id")
            if created:
                agent_ids[created] = (
                    f"new:{tool}:{matched[j]}" if j in matched else f"new:{tool}:agent{j}"
                )
    for r in c_out:  # error calls: canonical form for the log only
        if r.label in ("error", "unanswered"):
            r.canonical_arguments = _substitute(calls[r.call_index]["arguments"], agent_ids)
    return g_out, c_out


# --------------------------------------------------------------------------- #
# From a SimulationRun's messages to CSV rows
# --------------------------------------------------------------------------- #
GOLD_WRITE_COLUMNS = [
    "episode_id",
    "gold_index",
    "tool",
    "primary_key",
    "primary_value",
    "label",
    "agent_call_index",
    "cost",
    "n_leaves",
    "n_wrong_leaves",
    "n_extra_leaves",
]
LEAF_COLUMNS = [
    "episode_id",
    "gold_index",
    "tool",
    "write_label",
    "leaf_index",
    "leaf",
    "arg",
    "gold_value",
    "agent_value",
    "matched",
    "right_primary",
    "right_matched",
]
AGENT_WRITE_COLUMNS = [
    "episode_id",
    "call_index",
    "message_index",
    "tool_call_id",
    "tool",
    "primary_key",
    "primary_value",
    "arguments",
    "canonical_arguments",
    "created_id",
    "error",
    "label",
    "gold_index",
]
SUMMARY_COLUMNS = [
    "n_gold_writes",
    "n_correct",
    "n_wrong_argument",
    "n_missing",
    "n_extra_writes",
    "n_error_writes",
    "n_leaves",
    "n_wrong_leaves_primary",
    "n_matched_leaves",
    "n_wrong_leaves_matched",
]

_CERTIFICATE = re.compile(r"\b(certificate_\d+) added\b")


def _get(m, attr, default=None):
    return m.get(attr, default) if isinstance(m, dict) else getattr(m, attr, default)


def _role(m):
    role = _get(m, "role")
    return getattr(role, "value", role)


def created_id(tool: str, content) -> object:
    """The ID a successful creating call made, read from its tool result."""
    if not content:
        return None
    if tool == "book_reservation":
        try:
            return json.loads(content).get("reservation_id")
        except (ValueError, AttributeError):
            return None
    if tool == "send_certificate":
        m = _CERTIFICATE.search(content)
        return m.group(1) if m else None
    return None


def agent_write_calls(messages, write_tools) -> list:
    """The agent's write calls in trajectory order, each paired with its result.

    messages: τ² message objects or their dicts (a SimulationRun's `messages`).
    Returns [{"call_index", "message_index", "tool_call_id", "name", "arguments", "error",
    "created_id"}]; error is the ToolMessage's flag, or None if the call got no result.
    """
    calls, used = [], set()
    for mi, m in enumerate(messages):
        if _role(m) != "assistant":
            continue
        for tc in _get(m, "tool_calls") or []:
            name = _get(tc, "name")
            if name not in write_tools or (_get(tc, "requestor") or "assistant") != "assistant":
                continue
            tid, error, content = _get(tc, "id"), None, None
            for ri in range(mi + 1, len(messages)):
                r = messages[ri]
                if ri not in used and _role(r) == "tool" and _get(r, "id") == tid:
                    used.add(ri)
                    error, content = bool(_get(r, "error", False)), _get(r, "content")
                    break
            calls.append(
                {
                    "call_index": len(calls),
                    "message_index": mi,
                    "tool_call_id": tid,
                    "name": name,
                    "arguments": dict(_get(tc, "arguments") or {}),
                    "error": error,
                    "created_id": created_id(name, content) if error is False else None,
                }
            )
    return calls


def _json(v) -> str:
    return "" if v is MISSING else json.dumps(v, sort_keys=True)


def episode_rows(episode_id: str, gold: list, messages, write_tools) -> dict:
    """Rows for gold_writes.csv, leaves.csv, agent_writes.csv and the write fields of
    episodes.csv (`summary`). Columns are the *_COLUMNS lists above."""
    calls = agent_write_calls(messages, write_tools)
    g_res, c_res = match_writes(gold, calls)
    gold_rows, leaf_rows = [], []
    for g in g_res:
        n_wrong = sum(not l.right for l in g.leaves) if g.label != "missing" else len(g.leaves)
        gold_rows.append(
            dict(
                zip(
                    GOLD_WRITE_COLUMNS,
                    [
                        episode_id,
                        g.gold_index,
                        g.tool,
                        g.primary_key,
                        g.primary_value,
                        g.label,
                        g.call_index,
                        g.cost,
                        len(g.leaves),
                        n_wrong,
                        g.n_extra_leaves,
                    ],
                )
            )
        )
        matched = g.label != "missing"
        for k, l in enumerate(g.leaves):
            right = matched and l.right
            leaf_rows.append(
                dict(
                    zip(
                        LEAF_COLUMNS,
                        [
                            episode_id,
                            g.gold_index,
                            g.tool,
                            g.label,
                            k,
                            l.path,
                            l.arg,
                            _json(l.gold),
                            _json(l.agent),
                            matched,
                            right,
                            right if matched else None,
                        ],
                    )
                )
            )
    agent_rows = [
        dict(
            zip(
                AGENT_WRITE_COLUMNS,
                [
                    episode_id,
                    c["call_index"],
                    c["message_index"],
                    c["tool_call_id"],
                    c["name"],
                    r.primary_key,
                    r.primary_value,
                    _json(c["arguments"]),
                    _json(r.canonical_arguments),
                    c["created_id"],
                    c["error"],
                    r.label,
                    r.gold_index,
                ],
            )
        )
        for c, r in zip(calls, c_res)
    ]
    labels = [g.label for g in g_res]
    m_leaves = [l for l in leaf_rows if l["matched"]]
    summary = dict(
        zip(
            SUMMARY_COLUMNS,
            [
                len(g_res),
                labels.count("correct"),
                labels.count("wrong-argument"),
                labels.count("missing"),
                sum(r.label == "extra" for r in c_res),
                sum(r.label in ("error", "unanswered") for r in c_res),
                len(leaf_rows),
                sum(not l["right_primary"] for l in leaf_rows),
                len(m_leaves),
                sum(not l["right_matched"] for l in m_leaves),
            ],
        )
    )
    return {
        "gold_writes": gold_rows,
        "leaves": leaf_rows,
        "agent_writes": agent_rows,
        "summary": summary,
    }


def evaluate_task_episode(episode_id: str, domain: str, task, messages) -> dict:
    """episode_rows against the task's effective gold writes (EXCLUDED_GOLD removed)."""
    from harness.episode import effective_gold_writes
    from harness.tau2_adapter import WRITE_TOOLS

    return episode_rows(
        episode_id, effective_gold_writes(domain, task), messages, WRITE_TOOLS[domain]
    )
