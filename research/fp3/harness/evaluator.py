def _norm(v):
    if isinstance(v, list):
        return sorted((_norm(x) for x in v), key=repr)
    if isinstance(v, dict):
        return {k: _norm(v[k]) for k in sorted(v)}
    return v

def _args_equal(a: dict, b: dict) -> bool:
    return _norm(a) == _norm(b)

def label_writes(gold: list[dict], agent: list[dict]) -> list[dict]:
    """Greedy match agent writes to gold writes of the same tool."""
    remaining = list(agent)
    out = []
    for g in gold:
        exact = next((a for a in remaining
                      if a["name"] == g["name"] and _args_equal(a["arguments"], g["arguments"])), None)
        if exact is not None:
            remaining.remove(exact)
            out.append({"gold": g, "matched": exact, "label": "correct"})
            continue
        same_tool = next((a for a in remaining if a["name"] == g["name"]), None)
        if same_tool is not None:
            remaining.remove(same_tool)
            out.append({"gold": g, "matched": same_tool, "label": "wrong-argument"})
        else:
            out.append({"gold": g, "matched": None, "label": "missing"})
    return out
