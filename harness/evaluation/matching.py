"""Gold-write matching, labels and leaf scoring (FP2 §2.5, spec §6.10).

(Full contract in the module docstring is filled in as the module grows.)
"""
import json
import re
from dataclasses import dataclass
from functools import lru_cache
from itertools import zip_longest

MAX_GOLD = 16   # the DP is exponential in the gold side; the study needs ≤ 5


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

    @lru_cache(maxsize=None)
    def best(j: int, mask: int):
        # Best completion using agent items j.. for gold items not in mask:
        # (n unmatched, cost, assignment tuple with -1 at positions in mask).
        if j == n_agent:
            free = [i for i in range(n_gold) if not mask >> i & 1]
            tup = tuple(n_agent if not mask >> i & 1 else -1 for i in range(n_gold))
            return len(free), 0, tup
        options = [best(j + 1, mask)]                       # agent j stays unmatched
        if mask != full:
            for i in range(n_gold):
                c = costs[i][j]
                if mask >> i & 1 or c is None:
                    continue
                un, tot, tup = best(j + 1, mask | 1 << i)
                options.append((un, tot + c, tup[:i] + (j,) + tup[i + 1:]))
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
    return [{k: v for k, v in ((key, x), (partner, y)) if v is not MISSING}
            for x, y in zip_longest(left, right, fillvalue=MISSING)]


def _compare(gold: dict, agent, prefix: str, leaves: list) -> int:
    """Append gold leaves of `gold` (provenance flatten order) to `leaves`; return the
    number of agent leaves with no gold counterpart."""
    agent = agent if isinstance(agent, dict) else {}
    extra, pending = 0, {}
    for key, gv in gold.items():
        av, path = agent.get(key, MISSING), prefix + key
        if key in pending:                                  # second half of a pair
            leaves.extend(pending.pop(key))
        elif key in PAIRED and PAIRED[key] in gold and isinstance(gv, list):
            partner = PAIRED[key]
            g_units = _pair_units(gold, key, partner)
            a_units, n = _match_units(g_units, _pair_units(agent, key, partner))
            extra += n
            for field, out in ((key, leaves), (partner, pending.setdefault(partner, []))):
                out.extend(_leaf(f"{prefix}{field}[{k}]", g[field], a.get(field, MISSING))
                           for k, (g, a) in enumerate(zip(g_units, a_units)))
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
