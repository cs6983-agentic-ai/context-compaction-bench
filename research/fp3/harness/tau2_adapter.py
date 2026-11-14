"""All tau2-bench-specific access lives here. See docs/tau2-api-notes.md.

Two responsibilities:
  1. Load tasks / gold writes / environments and run an episode (tau2 objects).
  2. Bridge tau2 Pydantic messages <-> the plain OpenAI dicts the ContextManager
     uses, so our tested compaction logic drives the real agent unchanged.
"""
import json

from tau2.registry import registry
from tau2.data_model.message import (
    AssistantMessage,
    SystemMessage,
    ToolCall,
    ToolMessage,
    UserMessage,
)
from tau2.evaluator.evaluator import EvaluationType
from tau2.orchestrator.orchestrator import Orchestrator
from tau2.runner import build_user, get_tasks, run_simulation

# Retail WRITE tools (verified against domains/retail/tools.py @is_tool(ToolType.WRITE)).
WRITE_TOOLS = {
    "retail": {
        "cancel_pending_order",
        "exchange_delivered_order_items",
        "modify_pending_order_address",
        "modify_pending_order_items",
        "modify_pending_order_payment",
        "modify_user_address",
        "return_delivered_order_items",
    },
}


# --------------------------------------------------------------------------- #
# Tasks, gold writes, environment
# --------------------------------------------------------------------------- #
def all_tasks(domain: str):
    return get_tasks(domain, task_split_name="base")


def load_task(domain: str, task_id: str):
    for t in all_tasks(domain):
        if str(t.id) == str(task_id):
            return t
    raise KeyError(f"task {task_id} not found in domain {domain}")


def gold_writes(task, domain: str = "retail") -> list[dict]:
    """Gold WRITE actions as [{'name','arguments'}] (assistant requestor only)."""
    ec = task.evaluation_criteria
    if not ec or not ec.actions:
        return []
    writes = WRITE_TOOLS[domain]
    return [
        {"name": a.name, "arguments": a.arguments}
        for a in ec.actions
        if a.requestor == "assistant" and a.name in writes
    ]


def fresh_environment(domain: str):
    return registry.get_env_constructor(domain)()


def read_tool_output(env, name: str, arguments: dict) -> str:
    """Serialized output of a READ tool on the current env (JSON string)."""
    tc = ToolCall(id=f"read_{name}", name=name, arguments=arguments, requestor="assistant")
    return env.get_response(tc).content


def read_tool_object(env, name: str, **arguments):
    """Raw pydantic object from a READ tool (for structured introspection)."""
    return env.make_tool_call(name, requestor="assistant", **arguments)


# --------------------------------------------------------------------------- #
# Bridge: tau2 Message objects <-> OpenAI dicts (carrying a back-index)
# --------------------------------------------------------------------------- #
def _tool_name_by_id(messages, call_id: str) -> str:
    for m in messages:
        if isinstance(m, AssistantMessage) and m.tool_calls:
            for tc in m.tool_calls:
                if tc.id == call_id:
                    return tc.name
    return "tool"


def to_dicts(messages) -> list[dict]:
    out = []
    for i, m in enumerate(messages):
        if isinstance(m, AssistantMessage):
            d = {"role": "assistant", "content": m.content, "_idx": i}
            if m.tool_calls:
                d["tool_calls"] = [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {"name": tc.name, "arguments": json.dumps(tc.arguments)},
                    }
                    for tc in m.tool_calls
                ]
            out.append(d)
        elif isinstance(m, ToolMessage):
            out.append(
                {
                    "role": "tool",
                    "tool_call_id": m.id,
                    "name": _tool_name_by_id(messages, m.id),
                    "content": m.content,
                    "_idx": i,
                }
            )
        elif isinstance(m, UserMessage):
            out.append({"role": "user", "content": m.content, "_idx": i})
        elif isinstance(m, SystemMessage):
            out.append({"role": "system", "content": m.content, "_idx": i})
        else:
            out.append(
                {"role": getattr(m, "role", "?"), "content": getattr(m, "content", None), "_idx": i}
            )
    return out


def from_dicts(compacted: list[dict], original) -> list:
    """Map compacted dicts back to tau2 Messages by _idx; deep-copy masked tools."""
    out = []
    for d in compacted:
        orig = original[d["_idx"]]
        is_masked = (
            d.get("role") == "tool"
            and isinstance(d.get("content"), str)
            and d["content"].startswith("[output hidden:")
            and d["content"] != getattr(orig, "content", None)
        )
        if is_masked:
            masked = orig.model_copy(deep=True)
            masked.content = d["content"]
            out.append(masked)
        else:
            out.append(orig)
    return out


def compact_view(manager, messages):
    """Return (compacted tau2 Messages, event|None)."""
    compacted, event = manager.compact(to_dicts(messages))
    return from_dicts(compacted, messages), event


# --------------------------------------------------------------------------- #
# Episode
# --------------------------------------------------------------------------- #
def extract_agent_writes(messages, domain: str = "retail") -> list[dict]:
    writes = WRITE_TOOLS[domain]
    out = []
    for m in messages:
        if isinstance(m, AssistantMessage) and m.tool_calls:
            for tc in m.tool_calls:
                if tc.name in writes and tc.requestor == "assistant":
                    out.append({"name": tc.name, "arguments": tc.arguments})
    return out


def run_episode(
    domain,
    task,
    model,
    user_model,
    seed,
    manager,
    trace=None,
    agent_args=None,
    user_args=None,
    max_steps=30,
) -> dict:
    """Hand-wire an Orchestrator with our CompactingAgent and run one episode."""
    from harness.agent import CompactingAgent

    env = fresh_environment(domain)
    agent = CompactingAgent(
        tools=env.get_tools(),
        domain_policy=env.get_policy(),
        llm=model,
        llm_args=agent_args or {"temperature": 0.0},
    )
    agent.configure_compaction(manager, trace)
    user = build_user(
        "user_simulator",
        env,
        task,
        llm=user_model,
        llm_args=user_args or {"temperature": 0.7},
    )
    orch = Orchestrator(
        domain=domain,
        agent=agent,
        user=user,
        environment=env,
        task=task,
        max_steps=max_steps,
        seed=seed,
    )
    sim = run_simulation(orch, evaluation_type=EvaluationType.ENV)
    msgs = sim.messages or []
    return {
        "messages": msgs,
        "agent_writes": extract_agent_writes(msgs, domain),
        "reward": sim.reward_info.reward if getattr(sim, "reward_info", None) else None,
        "termination": str(getattr(sim, "termination_reason", None)),
    }
