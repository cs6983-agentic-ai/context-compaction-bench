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
from tau2.data_model.simulation import TerminationReason
from tau2.evaluator.evaluator import EvaluationType, evaluate_simulation
from tau2.orchestrator.orchestrator import Orchestrator
from tau2.runner import build_user, get_tasks, run_simulation

from harness.errors import AgentTermination, InfraError, classify_llm_error

ORCHESTRATOR_TIMEOUT_S = 1200   # wall clock per episode (spec §6.6)

# WRITE tools per domain, copied from @is_tool(ToolType.WRITE) in
# tau2/domains/{airline,retail}/tools.py. tests/test_adapter_tools.py checks them against τ².
WRITE_TOOLS = {
    "airline": {
        "book_reservation",
        "cancel_reservation",
        "send_certificate",
        "update_reservation_baggages",
        "update_reservation_flights",
        "update_reservation_passengers",
    },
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


def tool_type(env, name: str) -> str:
    """τ²'s ToolType of an agent tool, as a string: "read", "write", "think" or "generic"."""
    return env.tools.tool_type(name).value


def read_tool_output(env, name: str, arguments: dict) -> str:
    """Serialized output of a READ tool on the current env (JSON string).

    Raises ValueError if the call errors, so a preload can never contain an error message.
    """
    tc = ToolCall(id=f"read_{name}", name=name, arguments=arguments, requestor="assistant")
    msg = env.get_response(tc)
    if msg.error:
        raise ValueError(f"{name}({arguments}) failed: {msg.content}")
    return msg.content


def read_tool_object(env, name: str, **arguments):
    """Raw pydantic object from a READ tool (for structured introspection)."""
    return env.make_tool_call(name, requestor="assistant", **arguments)


def pinned_prompt_dicts(domain: str) -> list[dict]:
    """The agent's never-compacted prefix as message dicts, for size estimates: τ²'s
    system prompt (agent instruction + domain policy) and the tool schemas as JSON, which
    the chat template renders into the system turn."""
    from tau2.agent.llm_agent import AGENT_INSTRUCTION, SYSTEM_PROMPT

    env = fresh_environment(domain)
    system = SYSTEM_PROMPT.format(domain_policy=env.get_policy(),
                                  agent_instruction=AGENT_INSTRUCTION)
    tools = json.dumps([tool.openai_schema for tool in env.get_tools()])
    return [{"role": "system", "content": system}, {"role": "system", "content": tools}]


# --------------------------------------------------------------------------- #
# Gold replay that fails loudly (defect 4)
# --------------------------------------------------------------------------- #
class GoldReplayError(AssertionError):
    """A gold write did not behave as the study assumes (spec §4 defect 4, §6.5)."""


def replay_gold(domain: str, task, prefix: list, expect_error=frozenset(),
                expect_noop=frozenset()) -> dict:
    """Replay the task's gold actions, in order, on a fresh env after `prefix` (the preload).

    τ²'s evaluator (evaluator_env.py:104-113) logs and swallows gold-action exceptions,
    so a gold write that fails leaves both DBs unchanged and the episode still scores 1.0.
    This replay raises GoldReplayError instead, listing every gold write where:
      - a write not named in expect_error/expect_noop errors or leaves the DB hash unchanged;
      - a write named in expect_noop errors or changes the DB hash;
      - a write named in expect_error succeeds or changes the DB hash.
    Gold reads are replayed into the trajectory but not checked: some fail on purpose
    (retail 46 looks up an order that doesn't exist).

    Returns {"trajectory": prefix + one call/result pair per gold action,
             "writes": [{"index", "name", "arguments", "error", "changed", "content"}]}.
    """
    init = task.initial_state
    env = fresh_environment(domain)
    env.set_state(
        initialization_data=init.initialization_data if init else None,
        initialization_actions=init.initialization_actions if init else None,
        message_history=list(prefix),
    )
    actions = (task.evaluation_criteria.actions if task.evaluation_criteria else None) or []
    trajectory, writes, problems = list(prefix), [], []
    for i, a in enumerate(actions):
        call = ToolCall(id=f"gold_{i}", name=a.name, arguments=a.arguments, requestor=a.requestor)
        before = env.get_db_hash()
        result = env.get_response(call)
        changed = env.get_db_hash() != before
        trajectory += [AssistantMessage(role="assistant", content=None, tool_calls=[call]), result]
        if a.name not in WRITE_TOOLS[domain]:
            continue
        writes.append({"index": i, "name": a.name, "arguments": a.arguments,
                       "error": result.error, "changed": changed, "content": result.content})
        if a.name in expect_error:
            ok, want = result.error and not changed, "an error and no DB change"
        elif a.name in expect_noop:
            ok, want = not result.error and not changed, "success and no DB change"
        else:
            ok, want = not result.error and changed, "success and a DB change"
        if not ok:
            problems.append(f"{domain} task {task.id} gold action {i} {a.name}: expected {want}, "
                            f"got error={result.error} changed={changed}: {result.content[:200]}")
    if problems:
        raise GoldReplayError("\n".join(problems))
    return {"trajectory": trajectory, "writes": writes}


def env_reward(domain: str, task, trajectory: list, prefix: list) -> float:
    """τ²'s DB + env-assertion reward for `trajectory`, with `prefix` as the task's initial
    message history and strict replay (the same evaluator the episodes use)."""
    from tau2.data_model.tasks import InitialState
    from tau2.evaluator.evaluator_env import EnvironmentEvaluator

    scored = task.model_copy(deep=True)
    if scored.initial_state is None:
        scored.initial_state = InitialState(message_history=list(prefix))
    else:
        scored.initial_state.message_history = list(prefix)
    info = EnvironmentEvaluator.calculate_reward(
        environment_constructor=registry.get_env_constructor(domain),
        task=scored,
        full_trajectory=list(trajectory),
        strict_replay=True,
    )
    return info.reward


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
    """Map compacted dicts back to tau2 Messages by _idx; deep-copy masked tools.

    The user-query stub (spec §6.3) has no _idx: it becomes a fresh UserMessage that is
    sent to the model only and never enters the trajectory."""
    out = []
    for d in compacted:
        if d.get("_stub"):
            out.append(UserMessage(role="user", content=d["content"]))
            continue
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
def load_simulation(path: str):
    """A SimulationRun from run_one's <id>.sim.json.gz (spec §6.7)."""
    import gzip

    from tau2.data_model.simulation import SimulationRun

    with gzip.open(path, "rt", encoding="utf-8") as f:
        return SimulationRun.model_validate_json(f.read())


def extract_agent_writes(messages, domain: str = "retail") -> list[dict]:
    writes = WRITE_TOOLS[domain]
    out = []
    for m in messages:
        if isinstance(m, AssistantMessage) and m.tool_calls:
            for tc in m.tool_calls:
                if tc.name in writes and tc.requestor == "assistant":
                    out.append({"name": tc.name, "arguments": tc.arguments})
    return out


# Text the model emitted as a tool call that vLLM's parser did not turn into tool_calls
# (Qwen3 hermes format and Qwen3.5 qwen3_coder XML format).
TOOL_CALL_MARKERS = ("<tool_call>", "</tool_call>", "<function=")


def message_stats(messages) -> dict:
    """Per-episode call counts and token usage for LLM-generated messages.

    Scripted preload messages carry no `usage` and are skipped. A generated assistant
    message with no tool_calls whose text contains a tool-call marker is counted as a
    suspected tool-call parse failure (spec §10 smoke metric).
    """
    s = {
        "agent_calls": 0, "agent_tool_calls": 0, "suspected_parse_failures": 0,
        "agent_prompt_tokens": 0, "agent_completion_tokens": 0, "agent_generation_s": 0.0,
        "user_prompt_tokens": 0, "user_completion_tokens": 0,
    }
    for m in messages:
        usage = getattr(m, "usage", None)
        if usage is None:
            continue
        if isinstance(m, AssistantMessage):
            s["agent_calls"] += 1
            s["agent_tool_calls"] += len(m.tool_calls or [])
            if not m.tool_calls and m.content and any(k in m.content for k in TOOL_CALL_MARKERS):
                s["suspected_parse_failures"] += 1
            s["agent_prompt_tokens"] += usage.get("prompt_tokens") or 0
            s["agent_completion_tokens"] += usage.get("completion_tokens") or 0
            s["agent_generation_s"] += m.generation_time_seconds or 0.0
        elif isinstance(m, UserMessage):
            s["user_prompt_tokens"] += usage.get("prompt_tokens") or 0
            s["user_completion_tokens"] += usage.get("completion_tokens") or 0
    return s


def close_early(orch, exc: AgentTermination):
    """Close a τ² run that ended with an exception (spec §6.6, defect 8).

    At the pinned SHA an exception escapes `Orchestrator.run()` before `_finalize()`, so
    τ² builds no SimulationRun. We finalize it here with the mapped TerminationReason, so
    the trajectory up to the failed call is kept and scored like any premature end (τ²'s
    evaluator gives 0.0 to every reason other than agent_stop/user_stop). `_finalize` is
    private τ² API; tests/test_agent_termination.py pins its behaviour.
    """
    orch.done = True
    orch.termination_reason = TerminationReason[exc.reason]
    sim = orch._finalize()
    sim.info = {
        **(sim.info or {}),
        "harness_termination": exc.label,
        "retryable": exc.retryable,
        "error": str(exc)[:2000],
    }
    sim.reward_info = evaluate_simulation(
        simulation=sim,
        task=orch.task,
        evaluation_type=EvaluationType.ENV,
        solo_mode=False,
        domain=orch.environment.get_domain_name(),
    )
    return sim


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
    timeout=ORCHESTRATOR_TIMEOUT_S,
) -> dict:
    """Hand-wire an Orchestrator with our CompactingAgent and run one episode.

    `termination` is τ²'s reason value (e.g. "user_stop", "max_steps"), or our label when
    the agent ended the episode ("agent_empty", "context_window_exceeded", "agent_error")
    or either endpoint failed ("infrastructure_error", the only `retryable` ending).
    The user simulator's other errors are not the agent's outcome and propagate.
    `sim` is τ²'s SimulationRun (run_one dumps it as the episode's canonical trajectory).
    """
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
        timeout=timeout,
    )
    try:
        sim = run_simulation(orch, evaluation_type=EvaluationType.ENV)
    except Exception as exc:
        ending = exc if isinstance(exc, AgentTermination) else classify_llm_error(exc)
        if not isinstance(exc, AgentTermination) and not isinstance(ending, InfraError):
            raise
        if trace is not None:
            trace.early_end(label=ending.label, retryable=ending.retryable, error=str(exc)[:500])
        sim = close_early(orch, ending)
    info = sim.info or {}
    msgs = sim.messages or []
    return {
        "sim": sim,
        "messages": msgs,
        "agent_writes": extract_agent_writes(msgs, domain),
        "reward": sim.reward_info.reward if sim.reward_info else None,
        "termination": info.get("harness_termination") or sim.termination_reason.value,
        "retryable": bool(info.get("retryable", False)),
    }
