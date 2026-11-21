"""Study tasks, account preloads and the single-episode runner (FP2 §2.2, spec §6.5).

The preload is a scripted prefix of READ-only lookups injected via
`task.initial_state.message_history`, ending with an agent greeting:
  airline: the user's profile, then every reservation;
  retail:  the profile, then each order followed by that order's product details.
Every preloaded output equals the live read-tool output on the initial DB (asserted).
The study uses every task with an effective gold write (task_ids); EXCLUDED_GOLD lists
the gold writes that fail even under gold replay.
"""
import dataclasses
import hashlib
import json
import os
import subprocess
from datetime import datetime, timezone

from tau2.data_model.message import AssistantMessage, ToolCall, ToolMessage

from harness import budgets, tokens
from harness import tau2_adapter as t
from harness.agent import CompactingAgent  # noqa: F401  (ensures import graph is valid)
from harness.config import TAU2_SHA, RunConfig, llm_args, summarizer_args
from harness.context_manager import make_manager, needs_summarizer
from harness.evaluation import matching
from harness.summarizer import LiteLLMSummarizer, prompt_sha256
from harness.trace import TraceWriter, episode_paths, write_gz_atomic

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


# Per domain: the gold-action argument naming the customer's record, and the READ tool
# whose result carries that record's user_id (spec §6.5 "finding the customer").
RECORD_OWNER = {
    "airline": ("reservation_id", "get_reservation_details"),
    "retail": ("order_id", "get_order_details"),
}
# Identity lookups stay live (FP2 §2.2): never in a preload.
IDENTITY_LOOKUPS = {"find_user_id_by_name_zip", "find_user_id_by_email"}


def _resolve_user_id(task, env) -> str:
    """The task's customer, from its gold actions. All sources must agree:

    1. any `user_id` argument;
    2. the owner of every reservation (airline) or order (retail) named in an argument.
       Lookups that fail are skipped: retail 46 and 47 deliberately name orders that
       don't exist;
    3. only if 1-2 found nothing: a gold find_user_id_by_* lookup (retail).
    """
    key, owner_tool = RECORD_OWNER[env.get_domain_name()]
    actions = (task.evaluation_criteria.actions if task.evaluation_criteria else None) or []
    found = set()
    for a in actions:
        args = a.arguments or {}
        if "user_id" in args:
            found.add(args["user_id"])
        if key in args:
            try:
                found.add(t.read_tool_object(env, owner_tool, **{key: args[key]}).user_id)
            except ValueError:
                pass
    if not found:
        for a in actions:
            if a.name in IDENTITY_LOOKUPS:
                try:
                    found.add(t.read_tool_object(env, a.name, **a.arguments))
                except ValueError:
                    pass
    if len(found) != 1:
        raise ValueError(f"task {task.id}: expected one user_id, found {sorted(found)}")
    return found.pop()


def preload_calls(domain: str, user_id: str, env) -> list[tuple[str, dict]]:
    """The preload's READ calls, in order (FP2 §2.2, spec §6.5).

    airline: the profile, then every reservation, in profile order.
    retail:  the profile, then each order followed by the details of that order's
             products, each product once per order (a product in two orders is
             fetched after each of them).
    """
    user = t.read_tool_object(env, "get_user_details", user_id=user_id)
    calls = [("get_user_details", {"user_id": user_id})]
    if domain == "airline":
        calls += [("get_reservation_details", {"reservation_id": r}) for r in user.reservations]
    elif domain == "retail":
        for order_id in user.orders:
            calls.append(("get_order_details", {"order_id": order_id}))
            order = t.read_tool_object(env, "get_order_details", order_id=order_id)
            for product_id in dict.fromkeys(item.product_id for item in order.items):
                calls.append(("get_product_details", {"product_id": product_id}))
    else:
        raise ValueError(f"no preload recipe for domain {domain!r}")
    return calls


def build_preload(domain: str, task, env) -> list:
    """Scripted prefix: one READ call + its output per assistant turn, then the greeting."""
    user_id = _resolve_user_id(task, env)
    msgs: list = []
    for n, (name, args) in enumerate(preload_calls(domain, user_id, env), start=1):
        call_id = f"pre_{n}"
        msgs += [
            AssistantMessage(
                role="assistant",
                content=None,
                tool_calls=[ToolCall(id=call_id, name=name, arguments=args, requestor="assistant")],
            ),
            ToolMessage(id=call_id, role="tool", content=t.read_tool_output(env, name, args),
                        requestor="assistant"),
        ]
    msgs.append(AssistantMessage(role="assistant", content=GREETING))
    return msgs


def assert_preload_matches(preload: list, env) -> None:
    """Every preloaded call is a READ tool other than an identity lookup, and its output
    equals the live output on `env`, which must hold the initial DB. Raises AssertionError."""
    for i, m in enumerate(preload):
        if isinstance(m, AssistantMessage) and m.tool_calls:
            for call in m.tool_calls:
                assert t.tool_type(env, call.name) == "read", f"preload {i}: {call.name} is not READ"
                assert call.name not in IDENTITY_LOOKUPS, f"preload {i}: identity lookup {call.name}"
        if isinstance(m, ToolMessage):
            call = preload[i - 1].tool_calls[0]
            live = t.read_tool_output(env, call.name, call.arguments)
            assert m.content == live, f"preload mismatch at {i}: {call.name}"


def episode_id(cfg: RunConfig) -> str:
    """`{domain}_{task}_{policy}_r{r}_s{seed}` (spec §6.8): names the episode's files. r is
    printed as a float, exactly as `sweep.episode_id` does (L0 runs with r = 1.0)."""
    return f"{cfg.domain}_{cfg.task_id}_{cfg.policy}_r{float(cfg.r)}_s{cfg.seed}"


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _git_state() -> tuple[str | None, bool | None]:
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    try:
        def git(*a):
            return subprocess.run(["git", *a], cwd=root, capture_output=True, text=True,
                                  check=True).stdout.strip()
        return git("rev-parse", "HEAD"), bool(git("status", "--porcelain", "--untracked-files=no"))
    except (OSError, subprocess.CalledProcessError):
        return None, None


def build_summarizer(cfg: RunConfig):
    """L3/L4: the agent's own model and endpoint, T=0, the episode seed (spec §6.4); None
    for L0-L2."""
    return LiteLLMSummarizer(**summarizer_args(cfg)) if needs_summarizer(cfg.policy) else None


def episode_meta(cfg: RunConfig, eid: str, bud: dict, preload: list, mgr=None) -> dict:
    """The trace's `meta` record (spec §6.7; the P2 plan's "Trace schema v1 (FROZEN)").
    With the manager: its settings, and for L3/L4 the summarizer's model and prompt hash."""
    system, tools = (d["content"] for d in t.pinned_prompt_dicts(cfg.domain))
    git_sha, git_dirty = _git_state()
    tok = tokens.current()
    meta = {
        "episode_id": eid,
        "config": dataclasses.asdict(cfg),
        "B": bud["B"], "target": bud["target"], "max_steps": bud["max_steps"],
        "P": bud["P"], "D_ref": bud["D_ref"], "budget_source": bud["budget_source"],
        "seed": cfg.seed,
        "models": {"agent": cfg.model, "user": cfg.user_model},
        "tokenizer": tok["spec"], "tokenizer_sha256": tok["sha256"],
        "prompt_sha256": {"agent_system": _sha256(system), "tools": _sha256(tools)},
        "preload_sha256": budgets.preload_sha256(preload), "preload_msgs": len(preload),
        "git_sha": git_sha, "git_dirty": git_dirty, "tau2_sha": TAU2_SHA,
        "started_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    if mgr is not None:
        meta["manager"] = mgr.describe()
        summarizer = getattr(mgr, "summarizer", None)
        if summarizer is not None:     # the keys part T reserved for L3/L4
            meta["models"]["summarizer"] = getattr(summarizer, "model", type(summarizer).__name__)
            meta["prompt_sha256"]["summarizer"] = prompt_sha256(cfg.policy)
    return meta


def run_one(cfg: RunConfig) -> dict:
    """Run one episode and write its files under <out_dir>/episodes/ (spec §6.7):
    <id>.sim.json.gz, <id>.result.json, then <id>.trace.jsonl.gz, whose `end` record
    marks the episode complete. If the episode raises, only the trace's .partial is left.
    Returns the result summary (also saved as <id>.result.json)."""
    tokens.configure(cfg.tokenizer)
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

    bud = budgets.episode_budget(cfg, preload)   # B, target, max_steps (defect 5)
    eid = episode_id(cfg)
    sim_path, trace_path = episode_paths(cfg.out_dir, eid)
    result_path = os.path.join(os.path.dirname(trace_path), eid + ".result.json")
    log = TraceWriter(trace_path)
    try:
        # L3/L4 log each summarizer request through the trace (summarizer_call records).
        mgr = make_manager(cfg.policy, trigger_budget_B=bud["B"], r=cfg.r,
                           summarizer=build_summarizer(cfg), trace=log)
        log.meta(episode_meta(cfg, eid, bud, preload, mgr))
        agent_args, user_args = llm_args(cfg)
        res = t.run_episode(
            cfg.domain, task, cfg.model, cfg.user_model, cfg.seed,
            manager=mgr, trace=log,
            agent_args=agent_args, user_args=user_args, max_steps=bud["max_steps"],
        )
        sim = res.get("sim")             # None only from test fakes of run_episode
        write_gz_atomic(sim_path, sim.model_dump_json() if sim is not None else "null")

        # Quick labels for result.json, from the study's matcher (the CSVs re-derive them).
        writes = matching.episode_rows(eid, effective_gold_writes(cfg.domain, task),
                                       res["messages"], t.WRITE_TOOLS[cfg.domain])
        summary = {
            **cfg.__dict__,
            **bud,
            "episode_id": eid,
            "reward": res["reward"],
            "termination": res["termination"],
            "retryable": res.get("retryable", False),
            "labels": [g["label"] for g in writes["gold_writes"]],
            "writes": writes["summary"],
            "n_agent_writes": len(res["agent_writes"]),
            "stats": t.message_stats(res["messages"]),
            "manager": mgr.describe(),
            "summarizer_usage": getattr(mgr, "summary_usage", None),
            "sim": sim_path,
            "trace": trace_path,
        }
        with open(result_path + ".partial", "w") as f:
            json.dump(summary, f, indent=2)
        os.replace(result_path + ".partial", result_path)
        log.end(
            reward=res["reward"], termination=res["termination"],
            retryable=res.get("retryable", False),
            rounds=getattr(mgr, "rounds", None), stub_inserts=getattr(mgr, "stub_inserts", None),
            sim_messages=len(res["messages"]),
            summarizer_usage=getattr(mgr, "summary_usage", None),
            ended_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        )
    finally:
        log.close()
    return summary


def select_tasks(domain: str, n: int, distinct_users: bool = True) -> list[str]:
    """First n study tasks (task_ids order).

    With distinct_users=True, at most one task per customer, so a small sample spans
    different account sizes (and therefore different budgets B).
    """
    env = t.fresh_environment(domain)
    chosen, seen_users = [], set()
    for task in study_tasks(domain):
        uid = _resolve_user_id(task, env)
        if distinct_users and uid in seen_users:
            continue
        seen_users.add(uid)
        chosen.append(str(task.id))
        if len(chosen) >= n:
            break
    return chosen
