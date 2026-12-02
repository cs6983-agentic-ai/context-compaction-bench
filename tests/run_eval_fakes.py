"""A small fake run directory for run_eval tests: scripted-LLM episodes (a fake `generate`
replays gold or mutated gold calls) through the real run_one, orchestrator, CompactingAgent
and TraceWriter. No LLM calls. Spec §14: gold replays plus the three mutated replays
(dropped write, swapped payment, wrong order)."""

import pytest
import tau2.user.user_simulator as user_simulator
from tau2.data_model.message import AssistantMessage, ToolCall

import harness.agent
from harness import budgets, episode, tokens
from harness import tau2_adapter as t
from harness.config import RunConfig

NOWHERE = "http://127.0.0.1:9/v1"
SEED = 1
USAGE = {"prompt_tokens": 100, "completion_tokens": 10}  # every scripted reply


def scripted(replies):
    """Fake generate: a reply is a text, one (name, args, id) tool call or a list of them,
    with USAGE. Messages are built at call time: τ² orders the trajectory by timestamp."""
    replies = iter(replies)

    def generate(**kwargs):
        reply = next(replies)
        if isinstance(reply, str):
            return AssistantMessage(role="assistant", content=reply, usage=dict(USAGE))
        if isinstance(reply, tuple):
            reply = [reply]
        return AssistantMessage(
            role="assistant",
            content=None,
            usage=dict(USAGE),
            tool_calls=[
                ToolCall(id=i, name=n, arguments=a, requestor="assistant") for n, a, i in reply
            ],
        )

    return generate


def drop_first_write(calls, domain):
    i = next(i for i, c in enumerate(calls) if c[0][0] in t.WRITE_TOOLS[domain])
    return calls[:i] + calls[i + 1 :]


def swap_payment(calls, domain):  # retail 20: the customer's other payment method
    return [
        [
            (
                n,
                {**a, "payment_method_id": "paypal_3798357"}
                if n == "modify_pending_order_items"
                else a,
                i,
            )
            for n, a, i in c
        ]
        for c in calls
    ]


def wrong_order(calls, domain):  # retail 88: the customer's other pending order
    return [
        [
            (n, {**a, "order_id": "#W7999678"} if n == "cancel_pending_order" else a, i)
            for n, a, i in c
        ]
        for c in calls
    ]


def keep(calls, domain):
    return calls


# Every task runs the same three conditions (L0, L1 and L2 at r = 0.5), so the run forms
# complete paired task blocks for layer 3, with a success in every domain x condition cell
# (airline 19) so tokens per success is finite everywhere.
# (domain, task, policy, r, B, mutation, user's first turn, agent's last text)
EPISODES = [
    (
        "airline",
        "7",
        "L0",
        1.0,
        10**9,
        keep,
        "Hi, I need help with reservation XEHM4B.",
        "Done. Your refund is 1628 dollars.",
    ),
    ("airline", "7", "L1", 0.5, 1200, drop_first_write, "Hi, I need help.", "All done."),
    ("airline", "7", "L2", 0.5, 1200, keep, "Hi, I need help.", "All done."),
    ("airline", "19", "L0", 1.0, 10**9, keep, "Hi, I need help.", "All done."),
    ("airline", "19", "L1", 0.5, 10**9, keep, "Hi, I need help.", "All done."),
    ("airline", "19", "L2", 0.5, 1000, keep, "Hi, I need help.", "All done."),
    ("retail", "20", "L0", 1.0, 10**9, keep, "Hi, I need help.", "All done."),
    ("retail", "20", "L1", 0.5, 2000, keep, "Hi, I need help.", "All done."),
    ("retail", "20", "L2", 0.5, 2000, swap_payment, "Hi, I need help.", "All done."),
    ("retail", "88", "L0", 1.0, 10**9, keep, "Hi, I need help.", "All done."),
    ("retail", "88", "L1", 0.5, 10**9, wrong_order, "Hi, I need help.", "All done."),
    ("retail", "88", "L2", 0.5, 1500, keep, "Hi, I need help.", "All done."),
]


def eid(domain, tid, policy, r):
    return f"{domain}_{tid}_{policy}_r{float(r)}_s{SEED}"


def run_episode(mp, out_dir, domain, tid, policy, r, B, mutate, first_turn, last_text):
    task = t.load_task(domain, tid)
    calls = mutate(
        [
            [(a.name, dict(a.arguments), f"gold_{i}")]
            for i, a in enumerate(task.evaluation_criteria.actions)
        ],
        domain,
    )
    mp.setattr(harness.agent, "generate", scripted(calls + [last_text]))
    mp.setattr(user_simulator, "generate", scripted([first_turn, "###STOP###"]))
    mp.setattr(
        episode.budgets,
        "episode_budget",
        lambda cfg, preload: {
            "B": B,
            "target": int(r * B),
            "P": 0,
            "D_ref": 0,
            "max_steps": 200,
            "budget_source": "test",
            "preload_sha256": budgets.preload_sha256(preload),
            "tokenizer_sha256": tokens.tokenizer_sha256(),
        },
    )
    return episode.run_one(
        RunConfig(
            domain=domain,
            task_id=tid,
            policy=policy,
            r=r,
            seed=SEED,
            model="hosted_vllm/scripted",
            user_model="hosted_vllm/scripted",
            api_base=NOWHERE,
            num_retries=0,
            max_steps=200,
            out_dir=str(out_dir),
        )
    )


def build_run(out_dir) -> None:
    tokens.reset()
    with pytest.MonkeyPatch.context() as mp:
        for spec in EPISODES:
            run_episode(mp, out_dir, *spec)
    tokens.reset()


# The full 13-condition grid (L0 + L1-L4 at r = 0.3, 0.5, 0.7) on the same four tasks, for
# the end-to-end test: every planned contrast and verdict has its cells. L3/L4 use
# FakeSummarizer. Airline 19 succeeds in every cell, so tokens per success is finite.
# (domain, task, B when compacting, {policy: mutation}, user's first turn, agent's last text)
GRID_TASKS = [
    (
        "airline",
        "7",
        1200,
        {"L1": drop_first_write},
        "Hi, I need help with reservation XEHM4B.",
        "Done. Your refund is 1628 dollars.",
    ),
    ("airline", "19", 1000, {}, "Hi, I need help.", "All done."),
    (
        "retail",
        "20",
        2000,
        {"L2": swap_payment, "L3": swap_payment},
        "Hi, I need help.",
        "All done.",
    ),
    ("retail", "88", 1500, {"L1": wrong_order, "L4": wrong_order}, "Hi, I need help.", "All done."),
]
GRID_RS = (0.3, 0.5, 0.7)
GRID = [(d, tid, "L0", 1.0, 10**9, keep, first, last) for d, tid, _, _, first, last in GRID_TASKS]
GRID += [
    (d, tid, pol, r, B, muts.get(pol, keep), first, last)
    for d, tid, B, muts, first, last in GRID_TASKS
    for pol in ("L1", "L2", "L3", "L4")
    for r in GRID_RS
]


def build_grid_run(out_dir) -> None:
    from harness.context_manager import needs_summarizer
    from harness.summarizer import FakeSummarizer

    tokens.reset()
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(
            episode,
            "build_summarizer",
            lambda cfg: FakeSummarizer() if needs_summarizer(cfg.policy) else None,
        )
        for spec in GRID:
            run_episode(mp, out_dir, *spec)
    tokens.reset()
