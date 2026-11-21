"""Gold-write matching, labels and leaf scoring (FP2 §2.5, spec §6.10).

(Full contract in the module docstring is filled in as the module grows.)
"""
from functools import lru_cache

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
