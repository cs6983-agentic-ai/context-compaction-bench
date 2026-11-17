import copy
from harness.tokens import count_tokens

class ContextManager:
    def __init__(self, trigger_budget_B: int, r: float):
        self.B = trigger_budget_B
        self.r = r
        self.target = int(r * trigger_budget_B)

    def compact(self, messages: list[dict]):
        """Return (compacted_messages, event|None)."""
        raise NotImplementedError

    def _should_fire(self, messages):
        return count_tokens(messages) > self.B

class L0(ContextManager):
    def compact(self, messages):
        return messages, None

def _strip_leading_orphan_tools(msgs):
    """Drop leading tool-result messages whose assistant tool_call was truncated
    away. An OpenAI-compatible endpoint rejects a 'tool' message that is not
    preceded by the matching 'tool_calls' assistant message."""
    i = 0
    while i < len(msgs) and msgs[i].get("role") == "tool":
        i += 1
    return msgs[i:]


class L1(ContextManager):
    def compact(self, messages):
        if not self._should_fire(messages):
            return messages, None
        before = count_tokens(messages)
        protected = messages[-2:] if len(messages) >= 2 else messages[:]
        head = messages[:len(messages) - len(protected)]
        while head and count_tokens(head + protected) > self.target:
            head = head[1:]
        head = _strip_leading_orphan_tools(head)
        out = head + protected
        event = {"policy": "L1", "rule": "truncate",
                 "tokens_before": before, "tokens_after": count_tokens(out),
                 "overshoot": count_tokens(out) > self.target}
        return out, event

def _args_for(messages, tool_call_id):
    for m in messages:
        for tc in m.get("tool_calls") or []:
            if tc.get("id") == tool_call_id:
                return tc["function"].get("arguments", "")
    return ""

class L2(ContextManager):
    def compact(self, messages):
        if not self._should_fire(messages):
            return messages, None
        before = count_tokens(messages)
        out = copy.deepcopy(messages)
        tool_idx = [i for i, m in enumerate(out[:-2]) if m["role"] == "tool"]
        for i in tool_idx:
            if count_tokens(out) <= self.target:
                break
            name = out[i].get("name", "tool")
            args = _args_for(out, out[i].get("tool_call_id"))
            out[i]["content"] = f"[output hidden: {name}({args})]"
        rule = "mask"
        if count_tokens(out) > self.target:          # fall back to truncation
            out, _ = L1(self.B, self.r).compact(out)
            rule = "mask+truncate"
        event = {"policy": "L2", "rule": rule,
                 "tokens_before": before, "tokens_after": count_tokens(out),
                 "overshoot": count_tokens(out) > self.target}
        return out, event

def make_manager(policy, trigger_budget_B, r):
    return {"L0": L0, "L1": L1, "L2": L2}[policy](trigger_budget_B, r)
