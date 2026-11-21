"""Account-preload episode builder and single-episode runner (retail).

The preload is a scripted prefix of READ-only lookups injected via
`task.initial_state.message_history`: the user's profile, then each order followed
by its products' details, ending with an agent greeting. Every preloaded tool
output equals the live read-tool output on the initial DB (asserted).
"""
import json
import os

from tau2.data_model.message import AssistantMessage, ToolCall, ToolMessage

from harness import tau2_adapter as t
from harness.agent import CompactingAgent  # noqa: F401  (ensures import graph is valid)
from harness.config import RunConfig, llm_args
from harness.context_manager import make_manager
from harness.evaluator import label_writes
from harness.tokens import count_tokens
from harness.trace import TraceLogger

GREETING = "Hi, thank you for calling our support line. How can I help you today?"

# Gold writes that fail even under gold replay (FP2 §2.2), keyed (domain, task id, tool);
# "*" means every write of the task. Preflight checks that each one really errors.
EXCLUDED_GOLD = {
    ("retail", "105", "*"):
        "exchange paid by gift_card_7245904 fails: insufficient gift card balance",
    ("retail", "64", "exchange_delivered_order_items"):
        "order #W7464385 is pending, so the exchange fails; modify_pending_order_items stays",
}

# Gold writes that succeed but leave the DB unchanged. They stay effective writes;
# preflight checks they succeed and change nothing (docs/DEVIATIONS.md).
NOOP_GOLD = {
    ("retail", "110", "modify_user_address"):
        "sets the default address the user already has (760 Elm Avenue, Houston TX 77034)",
}


def _listed_tools(table: dict, domain: str, task_id) -> set[str]:
    names = {tool for (d, tid, tool) in table if d == domain and tid == str(task_id)}
    return set(t.WRITE_TOOLS[domain]) if "*" in names else names


def excluded_tools(domain: str, task_id) -> set[str]:
    """Write tools whose gold calls in this task are excluded (they error under replay)."""
    return _listed_tools(EXCLUDED_GOLD, domain, task_id)


def noop_tools(domain: str, task_id) -> set[str]:
    """Write tools whose gold calls in this task succeed without changing the DB."""
    return _listed_tools(NOOP_GOLD, domain, task_id)


def effective_gold_writes(domain: str, task) -> list[dict]:
    """The task's gold writes minus EXCLUDED_GOLD, in gold order."""
    excluded = excluded_tools(domain, task.id)
    return [w for w in t.gold_writes(task, domain) if w["name"] not in excluded]


def study_tasks(domain: str) -> list:
    """τ² task objects with at least one effective gold write, in τ² order (FP2 §2.2)."""
    return [task for task in t.all_tasks(domain) if effective_gold_writes(domain, task)]


def task_ids(domain: str) -> list[str]:
    """The study's task ids: 26 airline, 103 retail (spec §6.5)."""
    return [str(task.id) for task in study_tasks(domain)]


def _resolve_user_id(task, env) -> str:
    actions = (task.evaluation_criteria.actions if task.evaluation_criteria else None) or []
    for a in actions:
        if a.arguments and "user_id" in a.arguments:
            return a.arguments["user_id"]
    for a in actions:
        if a.arguments and "order_id" in a.arguments:
            return t.read_tool_object(env, "get_order_details", order_id=a.arguments["order_id"]).user_id
    for a in actions:
        if a.name == "find_user_id_by_name_zip":
            return t.read_tool_object(env, "find_user_id_by_name_zip", **a.arguments)
        if a.name == "find_user_id_by_email":
            return t.read_tool_object(env, "find_user_id_by_email", **a.arguments)
    raise ValueError(f"cannot resolve user_id for task {task.id}")


def build_preload(domain: str, task, env) -> list:
    """Retail: profile -> each order -> each order's (deduped) product details."""
    assert domain == "retail", "preload builder is retail-only for FP3"
    user_id = _resolve_user_id(task, env)
    msgs: list = []
    counter = {"n": 0}

    def pair(name: str, args: dict) -> list:
        counter["n"] += 1
        call_id = f"pre_{counter['n']}"
        content = t.read_tool_output(env, name, args)
        return [
            AssistantMessage(
                role="assistant",
                content=None,
                tool_calls=[ToolCall(id=call_id, name=name, arguments=args, requestor="assistant")],
            ),
            ToolMessage(id=call_id, role="tool", content=content, requestor="assistant"),
        ]

    msgs += pair("get_user_details", {"user_id": user_id})
    user = t.read_tool_object(env, "get_user_details", user_id=user_id)
    seen_products = set()
    for order_id in user.orders:
        msgs += pair("get_order_details", {"order_id": order_id})
        order = t.read_tool_object(env, "get_order_details", order_id=order_id)
        for item in order.items:
            pid = item.product_id
            if pid in seen_products:
                continue
            seen_products.add(pid)
            msgs += pair("get_product_details", {"product_id": pid})

    msgs.append(AssistantMessage(role="assistant", content=GREETING))
    return msgs


def assert_preload_matches(preload: list, env) -> None:
    for i, m in enumerate(preload):
        if isinstance(m, ToolMessage):
            call = preload[i - 1].tool_calls[0]
            live = t.read_tool_output(env, call.name, call.arguments)
            assert m.content == live, f"preload mismatch at {i}: {call.name}"


def budget_B(preload: list, d_ref_tokens: int) -> int:
    """B = P + 0.25 * D_ref (tokens), per the FP2 method."""
    return count_tokens(t.to_dicts(preload)) + int(0.25 * d_ref_tokens)


def run_one(cfg: RunConfig, d_ref_tokens: int = 1900) -> dict:
    task = t.load_task(cfg.domain, cfg.task_id)
    env = t.fresh_environment(cfg.domain)
    preload = build_preload(cfg.domain, task, env)
    assert_preload_matches(preload, env)

    # Inject the preload at session start.
    from tau2.data_model.tasks import InitialState

    if task.initial_state is None:
        task.initial_state = InitialState(message_history=preload)
    else:
        task.initial_state.message_history = preload

    B = budget_B(preload, d_ref_tokens)
    os.makedirs(cfg.out_dir, exist_ok=True)
    stem = f"{cfg.domain}_{cfg.task_id}_{cfg.policy}_r{cfg.r}_s{cfg.seed}"
    trace_path = os.path.join(cfg.out_dir, stem + ".jsonl")
    log = TraceLogger(trace_path, meta={**cfg.__dict__, "B": B, "preload_msgs": len(preload)})

    mgr = make_manager(cfg.policy, trigger_budget_B=B, r=cfg.r)
    agent_args, user_args = llm_args(cfg)
    res = t.run_episode(
        cfg.domain, task, cfg.model, cfg.user_model, cfg.seed,
        manager=mgr, trace=log,
        agent_args=agent_args, user_args=user_args, max_steps=cfg.max_steps,
    )
    log.close(reward=res["reward"])

    labels = label_writes(t.gold_writes(task, cfg.domain), res["agent_writes"])
    summary = {
        **cfg.__dict__,
        "B": B,
        "reward": res["reward"],
        "termination": res["termination"],
        "labels": [l["label"] for l in labels],
        "n_agent_writes": len(res["agent_writes"]),
        "stats": t.message_stats(res["messages"]),
        "trace": trace_path,
    }
    with open(os.path.join(cfg.out_dir, stem + ".result.json"), "w") as f:
        json.dump(summary, f, indent=2)
    return summary


def select_tasks(domain: str, n: int, distinct_users: bool = True) -> list[str]:
    """First n tasks with a gold write and a resolvable preload, in τ² order.

    With distinct_users=True, at most one task per customer, so a small sample spans
    different account sizes (and therefore different budgets B).
    """
    chosen, seen_users = [], set()
    for task in t.all_tasks(domain):
        if not t.gold_writes(task, domain):
            continue
        try:
            uid = _resolve_user_id(task, t.fresh_environment(domain))
        except Exception:
            continue
        if distinct_users and uid in seen_users:
            continue
        seen_users.add(uid)
        chosen.append(str(task.id))
        if len(chosen) >= n:
            break
    return chosen
