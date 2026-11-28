"""Budget and quality gates G1, G2, G3 (spec §10, §11; PREREG §9).

Pure functions decide each gate from numbers; small loaders read those numbers from the
files the harness writes; the CLI prints a markdown decision record for docs/DEVIATIONS.md
and the PREREG (and, with --out STEM, writes STEM.md and STEM.json).

  G1  after the smoke test: model choice by the spec §10 decision tree from the
      smoke_summary.json of each candidate (harness/smoke.py) and the `accounts` balance;
      the empty-reply rate (PREREG §9.1, per agent call) is read from the traces in
      episodes/ next to each summary (`empty_reply_stats`)
  G2  after the pilot (L0, seed 0, 20 episodes; manifests/pilot-*.json): L0 accuracy
      floor, firing rate and request-before-first-fire from the replay of the pilot's L0
      traces (`python -m harness.replay --traces`), crashes and overflows, episodes
      complete, cost per episode -> projected sweep SU (the G1 rule), 0 wall-clock
      timeouts (reported per condition); and the canary in <run>/canary/ (the pilot job
      with CANARY=1 runs one task block, all 13 conditions, of the core manifest's seed 1
      into that scratch dir; never used for results): 13 complete episodes, 0 crashes,
      0 summarizer infrastructure failures (D39 keeps them out of the episode outcome, so
      only the traces show them; L1/L3/L4 never run on the GPU before the sweep otherwise)
  G3  before seed 2: remaining SU >= 1.5 x seed 2's cost, estimated from seed 1's
      measured cost per episode (PREREG §9.4). PREREG A2 (2026-11-26) waived G3: seed 2
      ran first, on DeltaAI, so G3 was never run; the code is kept for the record.

Every threshold is a field of G1Params / G2Params / G3Params. Each default cites its
source (spec, FP2, or the approved PREREG.md, frozen 2026-11-20). Sources marked DRAFT are
values this module proposes where neither the spec nor PREREG.md gives one (the 3x
32B-simulator cost multiplier, the partial-smoke minimum, 0 pilot timeouts and the canary
checks of the fp4-1ey.9 audit); the record marks those checks with a dagger.

Results: PASS, FAIL, WARN (an advisory check, never blocking) and MISSING (no value,
counted as FAIL). A gate passes when no check fails.

CLI (no GPU, no network):
  python -m harness.gates g1 SMOKE_SUMMARY.json [SMOKE_SUMMARY.json ...] --balance 84
  python -m harness.gates g2 --run results/pilot/pilot-qwen3-8b --balance 80
  python -m harness.gates g3 --run results/sweep/core-qwen3-8b --balance 40
Common options: --out STEM (write STEM.md and STEM.json), --param name=value (override a
threshold; the record lists every override).
"""
import argparse
import csv
import dataclasses
import datetime
import json
import pathlib
import sys
from collections import Counter
from dataclasses import dataclass, field

from harness.trace import read_trace   # stdlib only: the CLI stays GPU- and tau2-free

SWEEP_EPISODES = 3354     # 13 conditions x 129 tasks x 2 seeds (spec §2): the 2-seed count the
                          # G1/G2 projections used; PREREG A2 later added seed 3 (5,031 episodes)
SEED_EPISODES = 1677      # one seed of the core tier
PILOT_EPISODES = 20       # 10 airline + 10 retail (spec §10)
CORE_CELLS = 3            # L0, L2@0.5, L3@0.5 (spec §11 G3, PREREG §9.4)
CONDITIONS = 13
TREE = ("qwen3.5-9b", "qwen3-8b", "qwen3-14b")   # spec §10 agent-model order
PASS, FAIL, WARN, MISSING = "PASS", "FAIL", "WARN", "MISSING"


# --------------------------------------------------------------------------- #
# Parameters (thresholds) and their sources
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class G1Params:
    max_parse_failure_rate: float = 0.02   # spec §10 step 1; PREREG §9.1
    max_agent_error_rate: float = 0.03     # spec §10 step 1 ("<= 3% empty"); PREREG §9.1:
    #   gates agent_empty_rate, per agent call before retry (empty_reply_counts)
    margin: float = 1.25                   # spec §11 G1 ("plus a 25% margin")
    balance_fraction: float = 0.8          # spec §11 G1 ("<= 0.8 x the current balance")
    sim_cost_multiplier: float = 3.0       # DRAFT (this module): spec §10 32B-FP8 simulator
    #   uses "2 extra GPUs", so 3 GPUs per episode at the smoke's throughput
    min_smoke_episodes: int = 10           # DRAFT (this module): a partial smoke summary
    #   (run stopped by `timeout`; "partial": true) still yields rates and a projection when
    #   at least half of the planned 20 episodes completed; fewer fails that model's checks


@dataclass(frozen=True)
class G2Params:
    min_accuracy: float = 0.40             # spec §10 step 1; PREREG §9.1, §9.3
    min_firing_rate: float = 0.70          # FP2 §2.7; spec §11 G2; PREREG §9.3
    min_request_share: float = 0.80        # PREREG §9.3 [U11]
    max_crashes: int = 0                   # PREREG §9.3 [U13]
    max_overflows: int = 0                 # PREREG §9.3 [U13]
    expected_episodes: int = PILOT_EPISODES   # spec §10 (10 airline + 10 retail)
    max_timeouts: int = 0                  # DRAFT (fp4-1ey.9 #6): D35 measures the 1200 s
    #   wall-clock timeout rate in the pilot but sets no threshold; any pilot timeout blocks
    require_canary: bool = True            # DRAFT (fp4-1ey.9 #2): the canary must have run
    canary_episodes: int = CONDITIONS      # one task block: all 13 conditions
    max_canary_summarizer_infra: int = 0   # DRAFT (fp4-1ey.9 #2)
    max_canary_crashes: int = 0            # PREREG §9.3 [U13] applied to the canary
    margin: float = 1.25                   # spec §11 G2 "cost per episode confirms G1"
    balance_fraction: float = 0.8          # spec §11 G1 rule
    sweep_episodes: int = SWEEP_EPISODES   # spec §2


@dataclass(frozen=True)
class G3Params:
    factor: float = 1.5                    # spec §11 G3; PREREG §9.4
    seed_episodes: int = SEED_EPISODES     # spec §2: 13 x 129
    core_cells: int = CORE_CELLS           # spec §11 G3 fallback cells
    conditions: int = CONDITIONS


DRAFT_PARAMS = {"sim_cost_multiplier", "max_timeouts", "min_smoke_episodes",
                "require_canary", "canary_episodes", "max_canary_summarizer_infra",
                "max_canary_crashes"}   # not fixed by PREREG.md
SOURCES = {
    "max_parse_failure_rate": "spec §10; PREREG §9.1",
    "max_agent_error_rate": "spec §10; PREREG §9.1",
    "margin": "spec §11",
    "balance_fraction": "spec §11",
    "sim_cost_multiplier": "DRAFT: proposed here (spec §10 '2 extra GPUs')",
    "min_smoke_episodes": "DRAFT: proposed here (partial smoke run)",
    "min_accuracy": "spec §10; PREREG §9.1/§9.3",
    "min_firing_rate": "FP2 §2.7; spec §11; PREREG §9.3",
    "min_request_share": "PREREG §9.3 [U11]",
    "max_crashes": "PREREG §9.3 [U13]",
    "max_overflows": "PREREG §9.3 [U13]",
    "expected_episodes": "spec §10",
    "max_timeouts": "DRAFT: fp4-1ey.9 audit (D35 sets no threshold)",
    "canary": "DRAFT: fp4-1ey.9 audit (canary block)",
    "sweep_episodes": "spec §2",
    "factor": "spec §11; PREREG §9.4",
    "seed_episodes": "spec §2",
    "core_cells": "spec §11; PREREG §9.4",
    "conditions": "spec §2",
}


# --------------------------------------------------------------------------- #
# Records
# --------------------------------------------------------------------------- #
@dataclass
class Check:
    name: str
    value: object             # the measured number (None: missing)
    rule: str                 # e.g. "<= 2.0%"
    result: str               # PASS | FAIL | WARN | MISSING
    source: str
    draft: bool = False
    note: str = ""


@dataclass
class Decision:
    gate: str
    outcome: str              # PASS | FAIL (G1: PASS when a smoke-tested model is chosen)
    decision: str             # one line: what the rules decide
    actions: list = field(default_factory=list)
    checks: list = field(default_factory=list)
    inputs: dict = field(default_factory=dict)
    params: dict = field(default_factory=dict)
    overrides: dict = field(default_factory=dict)

    @property
    def passed(self) -> bool:
        return self.outcome == PASS

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)


def pct(x) -> str:
    return "—" if x is None else f"{100 * x:.1f}%"


def _cmp(name: str, value, limit, op: str, source: str, *, fmt=pct, draft=False,
         advisory=False, note="") -> Check:
    """value op limit, op in {"<=", ">="}; None -> MISSING; a failing advisory -> WARN."""
    rule = f"{'≤' if op == '<=' else '≥'} {fmt(limit)}"
    if value is None:
        return Check(name, None, rule, MISSING, source, draft, note or "no value")
    ok = value <= limit if op == "<=" else value >= limit
    result = PASS if ok else (WARN if advisory else FAIL)
    return Check(name, value, rule, result, source, draft, note)


def _failed(checks) -> list:
    return [c for c in checks if c.result in (FAIL, MISSING)]


def budget_fits(projected_su, balance, margin=1.25, fraction=0.8) -> bool:
    """Spec §11 G1: projected SU x margin <= fraction x balance."""
    return projected_su * margin <= fraction * balance


def _budget_check(name, projected_su, balance, margin, fraction, source, draft=False) -> Check:
    rule = f"× {margin:g} ≤ {fraction:g} × balance ({fraction * balance:.1f} SU)"
    if projected_su is None or balance is None:
        return Check(name, projected_su, rule, MISSING, source, draft, "no value")
    ok = budget_fits(projected_su, balance, margin, fraction)
    return Check(name, round(projected_su, 2), rule, PASS if ok else FAIL, source, draft,
                 f"{projected_su * margin:.1f} SU with margin")


# --------------------------------------------------------------------------- #
# G1: model choice (spec §10 tree; spec §11 G1)
# --------------------------------------------------------------------------- #
def empty_reply_counts(records) -> dict:
    """Empty-reply counts of one trace's records (PREREG §9.1 empty rate).

    An agent call is one `model_call` record: one agent turn, i.e. the request plus the
    empty-reply retries the agent made for it (harness/agent.py `_generate_with_retries`).
    The call "returned an empty AssistantMessage before retry" iff its first reply had no
    text and no tool call. agent.py retries only after an empty reply and appends the usage
    of every empty reply to `retry_usage`, the last one of a call that stays empty on all
    EMPTY_RETRIES + 1 attempts (ending agent_empty) included; so the first reply was empty
    iff `retry_usage` is non-empty. A trace without `retry_usage` (before D37) falls back
    to `retries` > 0 (`retries` is the attempt index of the last request) or
    error == "agent_empty".

    Returns agent_calls_traced (model_call records), agent_empty_calls (calls whose first
    reply was empty; each call counts once, however many of its replies were empty) and
    agent_empty_replies (every empty reply, Σ len(retry_usage); None when a record lacks
    retry_usage), the last reported only."""
    calls = empty_calls = 0
    replies = 0
    for r in records:
        if r.get("kind") != "model_call":
            continue
        calls += 1
        if "retry_usage" in r:
            n = len(r.get("retry_usage") or [])
            empty = n > 0
            if replies is not None:
                replies += n
        else:
            empty = (r.get("retries") or 0) > 0 or r.get("error") == "agent_empty"
            replies = None
        empty_calls += empty
    return {"agent_calls_traced": calls, "agent_empty_calls": empty_calls,
            "agent_empty_replies": replies}


def empty_reply_stats(episodes_dir):
    """PREREG §9.1 empty rate over the complete traces `<episodes_dir>/*.trace.jsonl.gz`
    (the smoke's `<out>/episodes/`): agent_empty_calls ÷ agent_calls_traced (see
    `empty_reply_counts`). `.partial` traces and set-aside subfolders (episodes/infra/) are
    skipped. None if there is no trace or no model call."""
    d = pathlib.Path(episodes_dir)
    paths = sorted(d.glob("*.trace.jsonl.gz")) if d.is_dir() else []
    total = {"agent_calls_traced": 0, "agent_empty_calls": 0, "agent_empty_replies": 0}
    for path in paths:
        c = empty_reply_counts(read_trace(str(path)))
        for k in total:
            total[k] = None if total[k] is None or c[k] is None else total[k] + c[k]
    if not total["agent_calls_traced"]:
        return None
    return {**total, "agent_empty_rate": total["agent_empty_calls"] / total["agent_calls_traced"],
            "traced_episodes": len(paths)}


def agent_error_episode_rate(smoke: dict):
    """Episodes that ended agent_error or agent_empty ÷ episodes (reported, not gated: the
    PREREG §9.1 empty rate is per agent call, `agent_empty_rate`); falls back to
    smoke_summary's agent_error_rate when terminations are absent."""
    terms, n = smoke.get("terminations"), smoke.get("n_episodes")
    if terms is not None and n:
        return (terms.get("agent_error", 0) + terms.get("agent_empty", 0)) / n
    return smoke.get("agent_error_rate")


def _empty_note(smoke: dict) -> str:
    calls, empty = smoke.get("agent_calls_traced"), smoke.get("agent_empty_calls")
    if not calls:
        return ""
    note = f"{empty}/{calls} calls"
    if smoke.get("agent_empty_replies") is not None:
        note += f", {smoke['agent_empty_replies']} empty replies"
    return note


def _partial_note(smoke: dict) -> str:
    """'' for a complete smoke run; else e.g. 'partial: 14/20 episodes, stopped by SIGTERM'."""
    if not smoke.get("partial"):
        return ""
    done = smoke.get("n_completed", smoke.get("n_episodes"))
    note = f"partial: {done}/{smoke.get('n_planned', '?')} episodes"
    return note + (f", stopped by {smoke['stopped_by']}" if smoke.get("stopped_by") else "")


def g1_model_checks(model: str, smoke: dict, balance: float, p: G1Params) -> list:
    """A partial summary (harness/smoke.py stopped early) adds a completeness check: its
    rates and projection count only the completed episodes, and are used when at least
    `min_smoke_episodes` completed."""
    partial = _partial_note(smoke)
    checks = []
    if partial:
        checks.append(_cmp(f"{model}: smoke completed episodes (partial run)",
                           smoke.get("n_completed", smoke.get("n_episodes")),
                           p.min_smoke_episodes, ">=", SOURCES["min_smoke_episodes"],
                           fmt=lambda x: f"{x:g}", draft=True, note=partial))
    budget = _budget_check(f"{model}: projected sweep SU (agent = simulator)",
                           smoke.get("projected_sweep_su"), balance, p.margin,
                           p.balance_fraction, SOURCES["margin"])
    if partial:
        budget.note = "; ".join(x for x in (budget.note, partial) if x)
    return checks + [
        _cmp(f"{model}: parse-failure rate", smoke.get("parse_failure_rate"),
             p.max_parse_failure_rate, "<=", SOURCES["max_parse_failure_rate"]),
        _cmp(f"{model}: empty-reply rate (per agent call, before retry)",
             smoke.get("agent_empty_rate"), p.max_agent_error_rate, "<=",
             SOURCES["max_agent_error_rate"], note=_empty_note(smoke)),
        budget,
    ]


def gate_g1(smokes: dict, balance: float, p: G1Params = G1Params(), tree=TREE) -> Decision:
    """smokes: {model slug: smoke_summary dict}. Walks the spec §10 tree in `tree` order and
    picks the first smoke-tested model whose parse, error and budget checks all pass. The
    choice is provisional until G2 confirms the pilot L0 accuracy floor."""
    checks, chosen = [], None
    order = [m for m in tree if m in smokes] + [m for m in smokes if m not in tree]
    for model in order:
        mc = g1_model_checks(model, smokes[model], balance, p)
        checks += mc
        if chosen is None and not _failed(mc):
            chosen = model
    actions = []
    if chosen:
        proj = smokes[chosen]["projected_sweep_su"]
        sim = _budget_check(f"{chosen}: projected sweep SU with Qwen3-32B-FP8 simulator",
                            proj * p.sim_cost_multiplier, balance, p.margin,
                            p.balance_fraction, SOURCES["sim_cost_multiplier"], draft=True,
                            )
        checks.append(sim)
        simulator = ("Qwen3-32B-FP8 user simulator (FP2 §2.3)" if sim.result == PASS else
                     f"{chosen} also serves as the user simulator (same server, T = 0.7; "
                     "record in DEVIATIONS, spec §10)")
        decision = (f"agent model {chosen} (spec §10 step {tree.index(chosen) + 1}"
                    if chosen in tree else f"agent model {chosen} (not in the spec §10 tree")
        decision += f"), provisional until G2's L0 accuracy floor; {simulator}"
        actions = [f"Run the pilot with manifests/pilot-{chosen}.json (gate G2).",
                   "Record this decision in docs/DEVIATIONS.md."]
        if sim.result == PASS:
            actions.append("A 32B simulator needs its own serve profile and a manifest with "
                           "a separate user endpoint; the committed manifests use the agent "
                           "as simulator.")
        outcome = PASS
    else:
        untested = [m for m in tree if m not in smokes]
        nxt = untested[0] if untested else None
        decision = ("no smoke-tested model passes G1; " +
                    (f"next branch of spec §10: smoke-test {nxt}" if nxt else
                     "spec §10 step 4: run the best affordable model and declare H1a and H4 "
                     "untestable (inconclusive)"))
        actions = ([f"Smoke-test {nxt} (spec §10 step {tree.index(nxt) + 1}) and re-run G1."]
                   if nxt else ["User decides (spec §10 step 4; spec §11 budget options)."])
        outcome = FAIL
    return Decision("G1", outcome, decision, actions, checks,
                    inputs={"balance_su": balance, "candidates": order,
                            "smoke": {m: {**{k: smokes[m].get(k) for k in (
                                "n_episodes", "partial", "n_completed", "n_planned",
                                "stopped_by", "agent_calls", "parse_failure_rate",
                                "agent_calls_traced", "agent_empty_calls",
                                "agent_empty_replies", "agent_empty_rate",
                                "agent_empty_rate_source", "agent_error_rate",
                                "terminations", "episodes_per_gpu_hour",
                                "charge_factor", "projected_sweep_su")},
                                "agent_error_episode_rate": agent_error_episode_rate(smokes[m])}
                                for m in order}},
                    params=dataclasses.asdict(p))


# --------------------------------------------------------------------------- #
# G2: pilot (spec §11 G2; PREREG §9.3)
# --------------------------------------------------------------------------- #
@dataclass
class PilotResult:
    model: str
    n_done: int                  # complete L0 episodes
    accuracy: float | None       # mean per-episode gold-write accuracy (PREREG §9.1)
    firing_rate: float | None    # pilot L0 replay, pooled
    request_share: float | None  # request_any before first fire, among firing episodes
    pilot_su: float | None       # SU the pilot used (run.json su_used_total)
    terminations: dict = field(default_factory=dict)
    crashes: int = 0             # attempts that raised or left no complete trace
    balance: float | None = None
    timeouts_by_condition: dict = field(default_factory=dict)   # "L0" / "L3@0.3" -> count
    canary: dict | None = None   # load_canary(<run>/canary); None: no canary ran


def by_condition(counts: dict) -> str:
    """{"L0": 2, "L3@0.3": 1} -> 'L0: 2, L3@0.3: 1' ('none' when empty)."""
    return ", ".join(f"{k}: {v}" for k, v in sorted(counts.items()) if v) or "none"


def canary_checks(c: dict | None, p: G2Params) -> list:
    """The canary block (fp4-1ey.9 #2); [] when it is waived (require_canary False)."""
    count = lambda x: f"{x:g}"  # noqa: E731
    src = SOURCES["canary"]
    if c is None:
        if not p.require_canary:
            return []
        return [Check("canary: episodes complete", None, f"≥ {p.canary_episodes}", MISSING,
                      src, True, "no <run>/canary: the pilot ran without CANARY=1")]
    timeouts = c.get("timeouts_by_condition") or {}
    return [
        _cmp("canary: episodes complete", c.get("n_done"), p.canary_episodes, ">=", src,
             fmt=count, draft=True),
        _cmp("canary: summarizer infrastructure failures", c.get("summarizer_infra_failures"),
             p.max_canary_summarizer_infra, "<=", src, fmt=count, draft=True),
        _cmp("canary: crashes (exception / incomplete attempts)", c.get("crashes"),
             p.max_canary_crashes, "<=", src, fmt=count, draft=True),
        _cmp("canary: summarizer failures (all, model-side included)",
             c.get("summarizer_failures"), 0, "<=", src, fmt=count, draft=True,
             advisory=True),
        _cmp("canary: wall-clock timeouts", sum(timeouts.values()), 0, "<=", src,
             fmt=count, draft=True, advisory=True, note=by_condition(timeouts)),
    ]


def gate_g2(r: PilotResult, p: G2Params = G2Params()) -> Decision:
    n = r.n_done
    su_ep = r.pilot_su / n if r.pilot_su is not None and n else None
    projected = su_ep * p.sweep_episodes if su_ep is not None else None
    overflows = r.terminations.get("context_window_exceeded", 0)
    timeouts = r.terminations.get("timeout", 0)
    count = lambda x: f"{x:g}"  # noqa: E731
    per_cond = r.timeouts_by_condition or ({"L0": timeouts} if timeouts else {})
    checks = [
        _cmp("episodes complete", n, p.expected_episodes, ">=", SOURCES["expected_episodes"],
             fmt=count),
        _cmp("L0 accuracy (mean per episode)", r.accuracy, p.min_accuracy, ">=",
             SOURCES["min_accuracy"]),
        _cmp("firing rate (pilot L0 replay)", r.firing_rate, p.min_firing_rate, ">=",
             SOURCES["min_firing_rate"]),
        _cmp("request before first fire (request_any)", r.request_share,
             p.min_request_share, ">=", SOURCES["min_request_share"]),
        _cmp("crashes (exception / incomplete attempts)", r.crashes, p.max_crashes, "<=",
             SOURCES["max_crashes"], fmt=count),
        _cmp("context overflows", overflows, p.max_overflows, "<=", SOURCES["max_overflows"],
             fmt=count),
        _budget_check("projected sweep SU (pilot SU per episode × "
                      f"{p.sweep_episodes})", projected, r.balance, p.margin,
                      p.balance_fraction, SOURCES["margin"]),
        _cmp("wall-clock timeouts (1200 s)", timeouts, p.max_timeouts, "<=",
             SOURCES["max_timeouts"], fmt=count, draft=True,
             note=f"rate {pct(timeouts / n if n else None)}; by condition: "
                  f"{by_condition(per_cond)}"),
        *canary_checks(r.canary, p),
    ]
    remedies = {
        "episodes complete": "Resubmit the pilot (finished episodes are skipped), then re-run G2.",
        "L0 accuracy (mean per episode)": "Next branch of spec §10: pilot the next model "
                                          "(PREREG §9.1).",
        "firing rate (pilot L0 replay)": "Lower the 0.25 factor, rebuild budgets as a new file, "
                                         "re-run `harness.replay --traces ... --budgets NEW` "
                                         "(spec §11).",
        "request before first fire (request_any)": "Stop; the user decides. Recommended: raise "
                                                    "the factor to 0.35, rebuild budgets as a "
                                                    "new file, re-run both replays (PREREG §9.3 "
                                                    "[U11]).",
        "crashes (exception / incomplete attempts)": "Sweep blocked until diagnosed and fixed "
                                                     "(PREREG §9.3 [U13]).",
        "context overflows": "Sweep blocked until diagnosed and fixed (PREREG §9.3 [U13]).",
        "wall-clock timeouts": "Sweep blocked: read the timed-out traces and report the "
                               "timeouts per condition (D35) to the user, who decides.",
        "canary: episodes complete": "Resubmit the pilot with CANARY=1 (finished pilot and "
                                     "canary episodes are skipped), then re-run G2.",
        "canary: summarizer infrastructure failures": "Sweep blocked: read the summarizer_call "
                                                      "errors in <run>/canary traces and fix "
                                                      "the summarizer path (D39).",
        "canary: crashes": "Sweep blocked until diagnosed and fixed (PREREG §9.3 [U13]).",
    }
    failed = _failed(checks)
    actions = []
    for c in failed:
        key = next((k for k in remedies if c.name.startswith(k)), None)
        actions.append(remedies.get(key, "Cheaper branch of spec §10 or the spec §11 cut "
                                         "order; the user decides."))
    for c in checks:
        if c.result == WARN:
            actions.append(f"Advisory: {c.name} is {_fmt_value(c)} ({c.note or 'no detail'}); "
                           "tell the user.")
    if not failed:
        actions = [f"Submit seed 1 (manifests/core-{r.model}.json); analysis/study/PREREG.md "
                   "is already frozen."] + actions
    decision = (f"{r.model}: pilot passes G2" if not failed else
                f"{r.model}: pilot fails G2 on " + ", ".join(c.name for c in failed))
    return Decision("G2", FAIL if failed else PASS, decision, actions, checks,
                    inputs={**dataclasses.asdict(r), "su_per_episode": su_ep,
                            "projected_sweep_su": projected,
                            "timeouts_by_condition": per_cond},
                    params=dataclasses.asdict(p))


# --------------------------------------------------------------------------- #
# G3: before seed 2 (spec §11 G3; PREREG §9.4; waived by PREREG A2, never run)
# --------------------------------------------------------------------------- #
def gate_g3(remaining_su: float, seed1_su: float, seed1_done: int,
            p: G3Params = G3Params()) -> Decision:
    """Seed 2's cost is estimated by seed 1's measured cost per episode x one seed's
    episodes (seed 2 has not run yet; PREREG §9.4)."""
    per_ep = seed1_su / seed1_done if seed1_done else None
    full = per_ep * p.seed_episodes if per_ep is not None else None
    core = full * p.core_cells / p.conditions if full is not None else None
    su = lambda x: f"{x:.1f} SU"  # noqa: E731

    def need(name, cost, advisory=False):
        if cost is None:
            return Check(name, remaining_su, f"≥ {p.factor:g} × cost", MISSING,
                         SOURCES["factor"], note="no seed-1 cost")
        return _cmp(name, remaining_su, p.factor * cost, ">=", SOURCES["factor"], fmt=su,
                    advisory=advisory, note=f"cost {cost:.1f} SU")

    full_c = need("remaining SU vs full seed 2", full)
    core_c = need("remaining SU vs seed 2 on core cells (L0, L2@0.5, L3@0.5)", core,
                  advisory=True)
    if full_c.result == PASS:
        outcome, decision = PASS, "run seed 2 on all 13 conditions"
        actions = ["Submit seed 2: SEEDS=2 (docs/setup/delta.md step 9)."]
        checks = [full_c]
    elif full_c.result == MISSING:
        outcome, decision, actions, checks = FAIL, "no seed-1 cost: run `make collect` first", \
            ["make collect RUN=... and re-run G3."], [full_c]
    else:
        outcome = FAIL
        decision = "seed 2 only on the core cells L0, L2@0.5, L3@0.5 (spec §11 G3)"
        actions = ["Run seed 2 with a core-cells manifest (PREREG §4.6 seed rule)."]
        if core_c.result != PASS:
            actions.append("Even the core cells exceed 1.5 × cost: the user chooses between a "
                           "supplement request, other compute, or the spec §11 cut order.")
        checks = [full_c, core_c]
    return Decision("G3", outcome, decision, actions, checks,
                    inputs={"remaining_su": remaining_su, "seed1_su": seed1_su,
                            "seed1_done": seed1_done, "su_per_episode": per_ep,
                            "seed2_full_su": full, "seed2_core_su": core},
                    params=dataclasses.asdict(p))


# --------------------------------------------------------------------------- #
# Markdown decision record
# --------------------------------------------------------------------------- #
def _fmt_value(c: Check) -> str:
    v = c.value
    if v is None:
        return "—"
    if isinstance(v, float) and "%" in c.rule:
        return pct(v)
    if isinstance(v, float):
        return f"{v:.2f}"
    return str(v)


def to_markdown(d: Decision, date: str | None = None) -> str:
    date = date or datetime.date.today().isoformat()
    lines = [f"### Gate {d.gate} ({date}): {d.outcome}", "",
             f"**Decision:** {d.decision}.", "",
             "| Check | Value | Rule | Result | Source |", "|---|---|---|---|---|"]
    for c in d.checks:
        mark = " †" if c.draft else ""
        note = f" ({c.note})" if c.note else ""
        lines.append(f"| {c.name}{mark} | {_fmt_value(c)}{note} | {c.rule} | {c.result} | "
                     f"{c.source} |")
    lines += ["", "**Next:**"] + [f"- {a}" for a in d.actions]
    if any(c.draft for c in d.checks):
        lines += ["", "† Threshold not fixed by the approved PREREG.md: a value proposed by "
                      "`harness/gates.py`. Approve it before relying on this record."]
    if d.overrides:
        lines += ["", "Overridden thresholds: " +
                  ", ".join(f"`{k}` = {v}" for k, v in sorted(d.overrides.items())) + "."]
    lines += ["", "<details><summary>Inputs</summary>", "", "```json",
              json.dumps(d.inputs, indent=1, default=str), "```", "</details>", ""]
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# Loaders (files the harness writes -> numbers)
# --------------------------------------------------------------------------- #
def model_slug(smoke: dict, path) -> str:
    model = (smoke.get("config") or {}).get("model")
    return model.split("/")[-1] if model else pathlib.Path(path).parent.name


def load_smokes(paths) -> dict:
    """{model slug: smoke_summary dict}. The PREREG §9.1 empty rate is computed from the
    traces in `<summary dir>/episodes/` when they are there (agent_empty_rate_source
    "traces"); otherwise the summary's own `agent_empty_rate` is used ("summary"; written by
    harness/smoke.py since this field was added), else the check is MISSING. A partial
    summary ("partial": true: the smoke run was stopped by `timeout`) is accepted as is;
    G1 shows it as partial and checks n_completed >= min_smoke_episodes."""
    out = {}
    for path in paths:
        s = json.loads(pathlib.Path(path).read_text())
        traced = empty_reply_stats(pathlib.Path(path).parent / "episodes")
        if traced is not None:
            s.update(traced, agent_empty_rate_source="traces")
        elif s.get("agent_empty_rate") is not None:
            s["agent_empty_rate_source"] = "summary"
        out[model_slug(s, path)] = s
    return out


def _rows(path) -> list:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def condition_key(policy: str, r) -> str:
    """'L0' for L0 (it runs as r = 1.0), else e.g. 'L3@0.3'."""
    return policy if policy == "L0" or r in (None, "") else f"{policy}@{float(r):g}"


def _attempt_rows(run: pathlib.Path) -> list:
    """<run>/attempts.csv (`make collect`), else every runs/*/attempts.csv."""
    if (run / "attempts.csv").exists():
        return _rows(run / "attempts.csv")
    return [row for p in sorted(run.glob("runs/*/attempts.csv")) for row in _rows(p)]


def load_canary(d) -> dict | None:
    """The canary run (fp4-1ey.9 #2) in `d` (default <pilot run>/canary): complete traces,
    summarizer failures from their summarizer_call records (D39: `ok` false; `infra` true for
    endpoint failures), crashes and wall-clock timeouts per condition from attempts.csv.
    None if `d` has no episodes/."""
    from harness.trace import is_complete

    d = pathlib.Path(d)
    if not (d / "episodes").is_dir():
        return None
    traces = [p for p in sorted((d / "episodes").glob("*.trace.jsonl.gz"))
              if is_complete(str(p))]
    summ = [rec for p in traces for rec in read_trace(str(p))
            if rec.get("kind") == "summarizer_call"]
    attempts = _attempt_rows(d)
    return {"dir": str(d), "n_done": len(traces),
            "episodes": [p.name.removesuffix(".trace.jsonl.gz") for p in traces],
            "summarizer_calls": len(summ),
            "summarizer_failures": sum(not rec.get("ok") for rec in summ),
            "summarizer_infra_failures": sum(bool(rec.get("infra")) for rec in summ),
            "crashes": sum(a["status"] in ("exception", "incomplete") for a in attempts),
            "timeouts_by_condition": dict(Counter(condition_key(a["policy"], a.get("r"))
                                                  for a in attempts
                                                  if a["status"] == "timeout"))}


def load_pilot(run, balance: float, *, replay=None, pilot_su=None, canary=None) -> PilotResult:
    """Numbers for G2 from results/<run>: eval/episodes.csv (`make eval`), replay/l0.json
    (`harness.replay --traces`), run.json and attempts.csv (`make collect`), and the canary
    in `canary` (default <run>/canary)."""
    run = pathlib.Path(run)
    eps = [e for e in _rows(run / "eval" / "episodes.csv") if e["policy"] == "L0"]
    acc = [float(e["accuracy"]) for e in eps if e["accuracy"] != ""]
    rep = json.loads(pathlib.Path(replay or run / "replay" / "l0.json").read_text())
    by_r = rep["results"]["traces"]
    pooled = by_r[sorted(by_r)[0]]["pooled"]
    index = json.loads((run / "run.json").read_text()) if (run / "run.json").exists() else {}
    if pilot_su is None:
        pilot_su = index.get("su_used_total")
    attempts = _rows(run / "attempts.csv") if (run / "attempts.csv").exists() else []
    crashes = sum(a["status"] in ("exception", "incomplete") for a in attempts)
    model = ((index.get("runs") or [{}])[0].get("manifest", {}).get("name", "")
             .removeprefix("pilot-")) or run.name.removeprefix("pilot-")
    return PilotResult(model=model, n_done=len(eps),
                       accuracy=sum(acc) / len(acc) if acc else None,
                       firing_rate=pooled["firing_rate"],
                       request_share=pooled["request_any_before_first_fire"],
                       pilot_su=pilot_su, terminations=dict(Counter(e["termination"]
                                                                    for e in eps)),
                       crashes=crashes, balance=balance,
                       timeouts_by_condition=dict(Counter(
                           condition_key(e["policy"], e.get("r")) for e in eps
                           if e["termination"] == "timeout")),
                       canary=load_canary(canary or run / "canary"))


def load_seed1(run, label: str = "seed1", seed: str = "1") -> tuple:
    """(seed-1 SU, seed-1 episodes done) from a collected run.json (`make collect` with the
    manifest, so it holds progress per seed)."""
    index = json.loads((pathlib.Path(run) / "run.json").read_text())
    su = index.get("su_by_label", {}).get(label)
    done = (index.get("progress", {}).get(seed) or {}).get("done")
    if su is None or done is None:
        raise SystemExit(f"{run}/run.json has no SU for label {label!r} or no progress for "
                         f"seed {seed}: run `make collect RUN={run} MANIFEST=...` first")
    return su, done


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def apply_overrides(params, pairs) -> tuple:
    """params with `name=value` overrides (typed like the default)."""
    over = {}
    for pair in pairs or []:
        name, sep, value = pair.partition("=")
        if not sep or name not in {f.name for f in dataclasses.fields(params)}:
            raise SystemExit(f"--param {pair!r}: expected one of "
                             f"{[f.name for f in dataclasses.fields(params)]} as name=value")
        over[name] = type(getattr(params, name))(float(value))
    return dataclasses.replace(params, **over), over


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m harness.gates",
                                description="Gates G1/G2/G3 (spec §10, §11) -> decision record.")
    sub = p.add_subparsers(dest="gate", required=True)

    def common(sp):
        sp.add_argument("--balance", type=float, required=True,
                        help="SU left on bjff-delta-gpu today (`accounts`)")
        sp.add_argument("--param", action="append", default=[], metavar="NAME=VALUE",
                        help="override a threshold (listed in the record)")
        sp.add_argument("--out", default=None, help="write STEM.md and STEM.json")

    g1 = sub.add_parser("g1", help="model choice from smoke summaries")
    g1.add_argument("smoke", nargs="+", help="smoke_summary.json of each candidate model")
    common(g1)
    g2 = sub.add_parser("g2", help="pilot gate")
    g2.add_argument("--run", required=True, help="results/pilot/<name> (eval/, replay/, run.json)")
    g2.add_argument("--replay", default=None, help="replay report (default <run>/replay/l0.json)")
    g2.add_argument("--pilot-su", type=float, default=None,
                    help="SU the pilot used (default: <run>/run.json su_used_total)")
    g2.add_argument("--canary", default=None,
                    help="canary run dir (default <run>/canary; CANARY=1 in sweep.sbatch)")
    common(g2)
    g3 = sub.add_parser("g3", help="before seed 2")
    g3.add_argument("--run", required=True, help="collected sweep run (run.json with progress)")
    g3.add_argument("--seed1-su", type=float, default=None, help="override run.json's seed1 SU")
    g3.add_argument("--seed1-done", type=int, default=None,
                    help="override run.json's seed-1 episodes done")
    common(g3)
    return p


def main(argv=None) -> int:
    a = build_parser().parse_args(argv)
    if a.gate == "g1":
        params, over = apply_overrides(G1Params(), a.param)
        d = gate_g1(load_smokes(a.smoke), a.balance, params)
    elif a.gate == "g2":
        params, over = apply_overrides(G2Params(), a.param)
        d = gate_g2(load_pilot(a.run, a.balance, replay=a.replay, pilot_su=a.pilot_su,
                               canary=a.canary), params)
    else:
        params, over = apply_overrides(G3Params(), a.param)
        su, done = (a.seed1_su, a.seed1_done)
        if su is None or done is None:
            su0, done0 = load_seed1(a.run)
            su, done = (su0 if su is None else su), (done0 if done is None else done)
        d = gate_g3(a.balance, su, done, params)
    d.overrides = over
    md = to_markdown(d)
    print(md)
    if a.out:
        stem = pathlib.Path(a.out)
        stem.parent.mkdir(parents=True, exist_ok=True)
        stem.with_name(stem.name + ".md").write_text(md)
        stem.with_name(stem.name + ".json").write_text(json.dumps(d.to_dict(), indent=1,
                                                                  default=str) + "\n")
        print(f"wrote {stem}.md and {stem}.json", file=sys.stderr)
    return 0 if d.passed else 1


if __name__ == "__main__":
    sys.exit(main())
