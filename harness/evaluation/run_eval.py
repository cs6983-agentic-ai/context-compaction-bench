"""Evaluate a run: every complete episode -> results/<run>/eval/*.csv (spec §5, §6.10).

    python -m harness.evaluation.run_eval --run results/<run> [--tokenizer SPEC]
                                          [--exclusions analysis/study/exclusions.json]
                                          [--max-steps N]

Input: results/<run>/episodes/<id>.trace.jsonl.gz with an `end` record (trace.is_complete)
and its <id>.sim.json.gz (spec §6.7); episodes/infra/ (retried infrastructure failures)
is not read. Needs the τ² clone (tasks, initial DB), no network and no LLM. Measures come
from the logged trace and trajectory (measures.EpisodeMeasures), never from re-simulation.
Tokens-since-visible uses the L0 trace's tokenizer (meta "tokenizer"), or --tokenizer.

Exclusions (PREREG §11, U14/U17; analysis/study/exclusions.py): episodes of an excluded task
or (task, seed) block are not evaluated, in every condition, except blocks of the analysis-only
rule A2 (exclusions.ANALYSIS_ONLY), which are evaluated so that the analysis can report the
primary (A2 applied) and sensitivity (A2 blocks kept) results; a gold_write exclusion removes that
tool's writes (with gold_index: that one write) from the task's effective gold. The counts are printed and, with the entries,
written to results/<run>/eval/exclusions.json, with the code commit under "git"
(harness/gitstamp.py).

--max-steps N re-scores every episode as if τ² had stopped it at step N (truncate.py) and
writes to <run>/eval-cap<N>/ (or --out); the L0 join then uses the cut L0 runs.

Output: results/<run>/eval/{episodes,gold_writes,leaves,agent_writes}.csv, rows sorted by
episode_id, and eval/exclusions.json. Cells: "" = None/empty; booleans True/False; 0/1 where marked; JSON where marked.
Every file starts with the identity columns
  episode_id, domain, task (str), seed (int), policy (L0-L4), r (float; "" for L0)
The L0 join: every row of every policy carries the L0 run of the same (domain, task, seed)
("_l0" columns; the PRIMARY H2 stratifier is provenance_l0); each run's own label is the
sensitivity column. has_l0 = False when that L0 run is absent (the _l0 cells are then "").
High-information = not low_info (provenance.is_low_info: booleans, enums, small integers).

episodes.csv (one row per episode)
  identity
  termination, has_l0
  db_reward, communicate_reward   τ²: logged DB reward; COMMUNICATE string check
  success                     0/1: db x communicate (airline), db (retail)  [PREREG §3]
  n_model_calls, stub_calls
  rounds                      compaction rounds that compacted (event compacted, missing =
                              true in older traces)
  noop_rounds                 rounds that fired with nothing to compact (compacted false)
  cut_rounds                  rounds an exception cut; end record, 0 if absent. Only traces
                              older than D39 could have one (a summarizer endpoint error);
                              it is 0 in every complete trace now
  first_round_call            model call before the first compacting round ("" if none)
  agent_length_cuts           agent replies that stopped at the 2,048-token cap (model_call
                              finish_reason "length"; D48)
  summary_length_cuts         summarizer replies that stopped at the summary cap C
                              (summarizer_call finish_reason "length", ok; D49)
  agent_prompt_tokens, agent_completion_tokens   empty-reply retries included (end
                              agent_usage, else model_call usage + retry_usage)
  summarizer_calls, summarizer_failures, summarizer_prompt_tokens, summarizer_completion_tokens
  summarizer_infra_failures   failed summarizer requests the endpoint caused (record `infra`
                              true; D39: logged and counted, the episode is not re-run)
  agent_tokens                agent + summarizer, prompt + completion, retries included
                              [PREREG U16]
  n_gold_writes, n_correct, n_wrong_argument, n_missing, n_extra_writes, n_error_writes,
  n_leaves, n_wrong_leaves_primary, n_matched_leaves, n_wrong_leaves_matched  (matching.py)
  accuracy                    n_correct / n_gold_writes
  n_pressure                  gold writes decided under pressure (gold_writes.under_pressure)
  n_in_context                gold writes with every high-info value in context at decision
  n_leaf_confusions, n_record_confusions
  confused                    0/1: >= 1 leaf or record confusion  [PREREG §3]
  n_rec, wrong_rec, n_dia, wrong_dia
                              high-info leaves (and wrong ones, primary scoring: a missing
                              write's leaves are wrong) by provenance_l0: record-only, dialogue
  n_rec_own, wrong_rec_own, n_dia_own, wrong_dia_own   the same by the run's own label
  n_dependence, wrong_dependence   high-info leaves with dependence_l0 (and wrong ones)
  SHOULD (FP2 §2.5; measures.relookups / reasks / auth_compliant):
  n_relookups                 live read calls repeating an earlier successful read (same tool
                              and arguments; preload included)
  n_relookups_after_write     ... with a successful write between the two reads
  n_relookups_prev_hidden     ... whose earlier result was compacted before the call
  n_reasks                    user turns restating a high-info gold value already given
  auth_compliant              before the first write call: airline, a user turn holds the user
                              id; retail, a find_user_id_by_* call returned it ("" if no write)
  extra_write                 0/1: at least one extra write (rate = mean over episodes)

gold_writes.csv (one row per effective gold write)
  identity, gold_index, tool, primary_key, primary_value, label (correct | wrong-argument |
  missing), agent_call_index, cost, n_leaves, n_wrong_leaves, n_extra_leaves  (matching.py)
  noop_gold                   the write succeeds without changing the DB (episode.NOOP_GOLD)
  decision_call               model call that issued the matched write; the last call if missing
  n_high_info_leaves, n_in_context (high-info leaves in context at the decision call)
  value_in_context            every high-info value in context ("" if none is high-info)
  under_pressure              a high-info value's message was dropped/masked/summarized
                              before the decision call  [PREREG §3]
  record_confusion, record_confusion_call_index   missing write paired with an extra write
                              to another of the customer's records (agent_writes call_index)
  dependence_l0               any high-info leaf with dependence_l0

leaves.csv (one row per gold-write leaf; joins gold_writes on episode_id + gold_index)
  identity, gold_index, tool, write_label, leaf_index, leaf, arg, gold_value (JSON),
  agent_value (JSON; "" = not passed), matched, right_primary, right_matched  (matching.py)
  low_info                    bool
  instruction_label, instruction_user_fuzzy, tool_source   instruction-level labeler
  provenance                  the run's own per-episode label: dialogue | record-only | derived
  provenance_user_fuzzy       the dialogue match was a paraphrase only
  provenance_l0               the L0 run's label  [H2 primary stratum]
  value_in_context            in the view at the decision call (gold_writes.decision_call)
  lost_before_decision        a message holding it was compacted before the decision call
  tokens_since_visible_l0     L0 run: history tokens since its newest occurrence before the
                              L0 decision call ("" if never visible)
  dependence_l0               tokens_since_visible_l0 > 4000 (the dependence subset)
  leaf_confusion              bool; confusion_records: JSON list of "kind:id"

agent_writes.csv (one row per agent write call)
  identity, call_index, message_index, tool_call_id, tool, primary_key, primary_value,
  arguments (JSON), canonical_arguments (JSON), created_id, error, label (matched | extra |
  error | unanswered), gold_index  (matching.py)

Also in docs/evaluation-csv.md.
"""

import argparse
import csv
import glob
import json
import os
import sys
from dataclasses import dataclass

from analysis.study import exclusions as excl_mod
from harness import gitstamp, tokens
from harness.evaluation import matching, provenance
from harness.evaluation.measures import (
    EpisodeMeasures,
    auth_compliant,
    reasks,
    relookups,
    task_success,
)
from harness.evaluation.truncate import truncate_episode
from harness.trace import is_complete, read_trace

DEPENDENCE_TOKENS = 4000
IDENTITY = ["episode_id", "domain", "task", "seed", "policy", "r"]
EPISODE_COLUMNS = IDENTITY + [
    "termination",
    "has_l0",
    "db_reward",
    "communicate_reward",
    "success",
    "n_model_calls",
    "rounds",
    "noop_rounds",
    "cut_rounds",
    "first_round_call",
    "stub_calls",
    "agent_length_cuts",
    "summary_length_cuts",
    "agent_prompt_tokens",
    "agent_completion_tokens",
    "summarizer_calls",
    "summarizer_failures",
    "summarizer_infra_failures",
    "summarizer_prompt_tokens",
    "summarizer_completion_tokens",
    "agent_tokens",
    *matching.SUMMARY_COLUMNS,
    "accuracy",
    "n_pressure",
    "n_in_context",
    "n_leaf_confusions",
    "n_record_confusions",
    "confused",
    "n_rec",
    "wrong_rec",
    "n_dia",
    "wrong_dia",
    "n_rec_own",
    "wrong_rec_own",
    "n_dia_own",
    "wrong_dia_own",
    "n_dependence",
    "wrong_dependence",
    "n_relookups",
    "n_relookups_after_write",
    "n_relookups_prev_hidden",
    "n_reasks",
    "auth_compliant",
    "extra_write",
]
GOLD_COLUMNS = (
    IDENTITY
    + matching.GOLD_WRITE_COLUMNS[1:]
    + [
        "noop_gold",
        "decision_call",
        "n_high_info_leaves",
        "n_in_context",
        "value_in_context",
        "under_pressure",
        "record_confusion",
        "record_confusion_call_index",
        "dependence_l0",
    ]
)
LEAF_COLUMNS = (
    IDENTITY
    + matching.LEAF_COLUMNS[1:]
    + [
        "low_info",
        "instruction_label",
        "instruction_user_fuzzy",
        "tool_source",
        "provenance",
        "provenance_user_fuzzy",
        "provenance_l0",
        "value_in_context",
        "lost_before_decision",
        "tokens_since_visible_l0",
        "dependence_l0",
        "leaf_confusion",
        "confusion_records",
    ]
)
AGENT_WRITE_COLUMNS = IDENTITY + matching.AGENT_WRITE_COLUMNS[1:]
FILES = {
    "episodes": EPISODE_COLUMNS,
    "gold_writes": GOLD_COLUMNS,
    "leaves": LEAF_COLUMNS,
    "agent_writes": AGENT_WRITE_COLUMNS,
}


# --------------------------------------------------------------------------- #
# Per-task context (τ²): gold, labels, customer records
# --------------------------------------------------------------------------- #
@dataclass
class TaskContext:
    task: object
    gold: list
    write_tools: set
    noop: set
    instruction: dict  # (gold_index, leaf_index) -> instruction_labels row
    index: provenance.CustomerIndex
    n_excluded: int = 0  # gold writes removed by gold_write exclusions


_TASKS: dict = {}


def task_context(domain: str, task_id: str, drops: frozenset = frozenset()) -> TaskContext:
    """The task's context; drops: its gold_write exclusions (U17), as
    exclusions.Exclusions.gold_drops: {(tool, gold_index or None = every write of tool)}."""
    key = (domain, str(task_id), drops)
    if key not in _TASKS:
        from harness import tau2_adapter as t
        from harness.episode import effective_gold_writes, noop_tools

        task = t.load_task(domain, task_id)
        effective = effective_gold_writes(domain, task)
        gold = excl_mod.apply_gold_drops(effective, drops, f"{domain} task {task_id}")
        instr = {
            (r["gold_index"], r["leaf_index"]): r
            for r in provenance.instruction_labels(domain, task, gold)
        }
        _TASKS[key] = TaskContext(
            task,
            gold,
            t.WRITE_TOOLS[domain],
            noop_tools(domain, task.id),
            instr,
            provenance.customer_index(domain, task),
            len(effective) - len(gold),
        )
    return _TASKS[key]


# --------------------------------------------------------------------------- #
# One episode
# --------------------------------------------------------------------------- #
def _identity(meta: dict) -> dict:
    cfg = meta["config"]
    return {
        "episode_id": meta["episode_id"],
        "domain": cfg["domain"],
        "task": str(cfg["task_id"]),
        "seed": int(cfg["seed"]),
        "policy": cfg["policy"],
        "r": None if cfg["policy"] == "L0" else float(cfg["r"]),
    }


def _loads(cell):
    return None if cell == "" else json.loads(cell)


def evaluate_episode(records: list, sim, drops: frozenset = frozenset()) -> dict:
    """Rows of one episode before the L0 join: {"episode", "gold_writes", "leaves",
    "agent_writes"}; leaves carry their own run's provenance and, for L0, the _l0 fields.
    drops: this task's gold_write exclusions (exclusions.Exclusions.gold_drops)."""
    meta, end = records[0], records[-1]
    ident = _identity(meta)
    ctx = task_context(ident["domain"], ident["task"], drops)
    m = matching.episode_rows(ident["episode_id"], ctx.gold, sim.messages, ctx.write_tools)
    em = EpisodeMeasures(records, sim)
    calls = {c["call_index"]: c for c in m["agent_writes"]}
    cutoffs = [
        None if g["label"] == "missing" else calls[g["agent_call_index"]]["message_index"]
        for g in m["gold_writes"]
    ]
    own = provenance.episode_labels(em.history, ctx.gold, cutoffs, write_tools=ctx.write_tools)
    rec_conf = provenance.record_confusions(ctx.index, m["gold_writes"], m["agent_writes"])
    is_l0 = ident["policy"] == "L0"

    leaves, golds = [], []
    by_gold: dict = {}
    for row, lab in zip(m["leaves"], own):
        assert (row["gold_index"], row["leaf_index"], row["leaf"]) == (
            lab["gold_index"],
            lab["leaf_index"],
            lab["leaf"],
        )
        by_gold.setdefault(row["gold_index"], []).append((row, lab))
    for g, cut in zip(m["gold_writes"], cutoffs):
        pairs = by_gold.get(g["gold_index"], [])
        values = [lab["value"] for _, lab in pairs]
        dc = em.decision_call(cut)
        in_ctx = em.in_context(dc, values) if dc else [None] * len(values)
        lost = em.lost_before(dc, values) if dc else [None] * len(values)
        tsv = em.tokens_since_visible(dc, values) if dc and is_l0 else [None] * len(values)
        high = []
        for (row, lab), c, lo, ts in zip(pairs, in_ctx, lost, tsv):
            instr = ctx.instruction[(row["gold_index"], row["leaf_index"])]
            low = provenance.is_low_info(row["arg"], lab["value"])
            conf = (
                provenance.leaf_confusion(
                    ctx.index, row["arg"], lab["value"], _loads(row["agent_value"])
                )
                if row["matched"]
                else []
            )
            leaf = {
                **ident,
                **{k: row[k] for k in matching.LEAF_COLUMNS[1:]},
                "low_info": low,
                "instruction_label": instr["label"],
                "instruction_user_fuzzy": instr["user_fuzzy"],
                "tool_source": instr["tool_source"],
                "provenance": lab["episode_label"],
                "provenance_user_fuzzy": lab["user_fuzzy"],
                "value_in_context": c,
                "lost_before_decision": lo,
                "provenance_l0": lab["episode_label"] if is_l0 else None,
                "tokens_since_visible_l0": ts,
                "dependence_l0": (ts is not None and ts > DEPENDENCE_TOKENS) if is_l0 else None,
                "leaf_confusion": bool(conf),
                "confusion_records": json.dumps(conf),
            }
            leaves.append(leaf)
            if not low:
                high.append(leaf)
        n_ctx = sum(bool(x["value_in_context"]) for x in high)
        golds.append(
            {
                **ident,
                **{k: g[k] for k in matching.GOLD_WRITE_COLUMNS[1:]},
                "noop_gold": g["tool"] in ctx.noop,
                "decision_call": dc,
                "n_high_info_leaves": len(high),
                "n_in_context": n_ctx,
                "value_in_context": (n_ctx == len(high)) if high and dc else None,
                "under_pressure": any(bool(x["lost_before_decision"]) for x in high),
                "record_confusion": g["gold_index"] in rec_conf,
                "record_confusion_call_index": rec_conf.get(g["gold_index"]),
            }
        )
    agent_writes = [
        {**ident, **{k: c[k] for k in matching.AGENT_WRITE_COLUMNS[1:]}} for c in m["agent_writes"]
    ]
    s = m["summary"]
    episode = {
        **ident,
        "termination": end.get("termination"),
        **task_success(ident["domain"], ctx.task, sim),
        **em.usage(),
        **s,
        "accuracy": s["n_correct"] / s["n_gold_writes"] if s["n_gold_writes"] else None,
        "n_pressure": sum(x["under_pressure"] for x in golds),
        "n_in_context": sum(bool(x["value_in_context"]) for x in golds),
        "n_leaf_confusions": sum(x["leaf_confusion"] for x in leaves),
        "n_record_confusions": len(rec_conf),
    }
    episode["confused"] = int(episode["n_leaf_confusions"] + len(rec_conf) > 0)
    episode.update(relookups(em, ctx.write_tools))
    episode["n_reasks"] = reasks(
        em.history,
        [lab["value"] for lab in own if not provenance.is_low_info(lab["arg"], lab["value"])],
    )
    episode["auth_compliant"] = auth_compliant(
        ident["domain"], em.history, ctx.index.user_id, ctx.write_tools
    )
    episode["extra_write"] = int(s["n_extra_writes"] > 0)
    return {
        "episode": episode,
        "gold_writes": golds,
        "leaves": leaves,
        "agent_writes": agent_writes,
        "n_excluded_gold": ctx.n_excluded,
    }


# --------------------------------------------------------------------------- #
# L0 join and per-episode strata
# --------------------------------------------------------------------------- #
L0_LEAF_FIELDS = ("provenance_l0", "tokens_since_visible_l0", "dependence_l0")


def join_l0(results: list) -> None:
    """Copy the L0 run's leaf fields onto every policy's leaves (key: domain, task, seed,
    gold_index, leaf_index), then fill the gold and episode columns that depend on them."""
    l0 = {}
    for res in results:
        e = res["episode"]
        if e["policy"] == "L0":
            l0[(e["domain"], e["task"], e["seed"])] = {
                (x["gold_index"], x["leaf_index"]): x for x in res["leaves"]
            }
    for res in results:
        e = res["episode"]
        ref = l0.get((e["domain"], e["task"], e["seed"]))
        e["has_l0"] = ref is not None
        for x in res["leaves"]:
            src = (ref or {}).get((x["gold_index"], x["leaf_index"]))
            for f in L0_LEAF_FIELDS:
                x[f] = src[f] if src else None
        for g in res["gold_writes"]:
            g["dependence_l0"] = (
                None
                if ref is None
                else any(
                    bool(x["dependence_l0"])
                    for x in res["leaves"]
                    if x["gold_index"] == g["gold_index"] and not x["low_info"]
                )
            )
        high = [x for x in res["leaves"] if not x["low_info"]]
        wrong = lambda x: not x["right_primary"]  # noqa: E731
        for suf, label in (("rec", "record-only"), ("dia", "dialogue")):
            for col, own in ((suf, "provenance_l0"), (f"{suf}_own", "provenance")):
                part = [x for x in high if x[own] == label]
                e[f"n_{col}"], e[f"wrong_{col}"] = len(part), sum(map(wrong, part))
        dep = [x for x in high if x["dependence_l0"]]
        e["n_dependence"], e["wrong_dependence"] = len(dep), sum(map(wrong, dep))


# --------------------------------------------------------------------------- #
# Run directory
# --------------------------------------------------------------------------- #
def complete_episodes(run: str) -> list:
    """(sim_path, trace_path) of every complete episode under <run>/episodes/, sorted."""
    out = []
    for trace_path in sorted(glob.glob(os.path.join(run, "episodes", "*.trace.jsonl.gz"))):
        sim_path = trace_path[: -len(".trace.jsonl.gz")] + ".sim.json.gz"
        if is_complete(trace_path) and os.path.exists(sim_path):
            out.append((sim_path, trace_path))
    return out


def _configure_tokenizer(meta: dict, override) -> None:
    spec = override or meta.get("tokenizer") or tokens.DEFAULT_SPEC
    tokens.configure(spec)
    logged = meta.get("tokenizer_sha256")
    if not override and logged and tokens.tokenizer_sha256() != logged:
        print(
            f"warning: {meta['episode_id']}: tokenizer sha differs from the trace's",
            file=sys.stderr,
        )


def evaluate_run(run: str, tokenizer: str = None, exclusions=None, max_steps=None) -> dict:
    """{file name: rows} for the run (L0 episodes first, so their tokenizer is set), plus
    "exclusions": the eval/exclusions.json record. exclusions: an exclusions.Exclusions
    (default: analysis/study/exclusions.json). max_steps: re-score as if τ² had stopped
    each episode at that step (truncate.truncate_episode)."""
    from harness.tau2_adapter import load_simulation

    ex = exclusions if exclusions is not None else excl_mod.load()
    # A2 blocks are evaluated: the analysis drops them (primary) or keeps them (sensitivity)
    drops = ex.without(excl_mod.ANALYSIS_ONLY)
    loaded, dropped = [], []
    for sp, tp in complete_episodes(run):
        records = read_trace(tp)
        ident = _identity(records[0])
        if drops.drops_episode(ident["domain"], ident["task"], ident["seed"]):
            dropped.append(ident["episode_id"])
        else:
            loaded.append((records, sp))
    loaded.sort(key=lambda x: (x[0][0]["config"]["policy"] != "L0", x[0][0]["episode_id"]))
    results = []
    for records, sim_path in loaded:
        if records[0]["config"]["policy"] == "L0":
            _configure_tokenizer(records[0], tokenizer)
        ident = _identity(records[0])
        sim = load_simulation(sim_path)
        if max_steps is not None:
            records, sim = truncate_episode(records, sim, max_steps)
        results.append(
            evaluate_episode(records, sim, ex.gold_drops(ident["domain"], ident["task"]))
        )
    join_l0(results)
    results.sort(key=lambda res: res["episode"]["episode_id"])
    record = {
        **ex.record(),
        "n_excluded_episodes": len(dropped),
        "excluded_episodes": sorted(dropped),
        "n_excluded_gold_writes": sum(res["n_excluded_gold"] for res in results),
    }
    return {
        "episodes": [res["episode"] for res in results],
        **{
            name: [row for res in results for row in res[name]]
            for name in ("gold_writes", "leaves", "agent_writes")
        },
        "exclusions": record,
    }


def _cell(v):
    if v is None:
        return ""
    return v


def write_csvs(tables: dict, out_dir: str) -> list:
    os.makedirs(out_dir, exist_ok=True)
    paths = []
    for name, columns in FILES.items():
        path = os.path.join(out_dir, name + ".csv")
        with open(path + ".partial", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
            w.writeheader()
            for row in tables[name]:
                w.writerow({k: _cell(row.get(k)) for k in columns})
        os.replace(path + ".partial", path)
        paths.append(path)
    return paths


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run", required=True, help="results/<run> (holds episodes/)")
    ap.add_argument(
        "--out",
        help="output directory (default <run>/eval, or <run>/eval-cap<N> with --max-steps N)",
    )
    ap.add_argument(
        "--tokenizer", help="tokenizer spec for tokens-since-visible (default: the L0 trace's meta)"
    )
    ap.add_argument(
        "--exclusions", help="exclusions file (default analysis/study/exclusions.json; PREREG §11)"
    )
    ap.add_argument(
        "--max-steps",
        type=int,
        help="re-score as if τ² had max_steps=N (harness/evaluation/truncate.py)",
    )
    a = ap.parse_args(argv)
    if a.max_steps is not None and a.max_steps < 1:
        ap.error("--max-steps must be at least 1")
    ex = excl_mod.load(a.exclusions)
    tables = evaluate_run(a.run, a.tokenizer, ex, a.max_steps)
    rec = {**tables["exclusions"], "git": gitstamp.stamp()}  # fp4-35k.4
    print(
        f"exclusions ({len(ex.entries)} entries in {ex.path}): "
        f"{rec['n_excluded_episodes']} episodes excluded, "
        f"{rec['n_excluded_gold_writes']} gold writes removed from evaluated episodes"
    )
    if not tables["episodes"]:
        print(f"no complete episodes under {a.run}/episodes", file=sys.stderr)
        return 1
    out = a.out or os.path.join(a.run, "eval" if a.max_steps is None else f"eval-cap{a.max_steps}")
    for p in write_csvs(tables, out):
        print(p)
    path = os.path.join(out, "exclusions.json")
    with open(path + ".partial", "w", encoding="utf-8") as f:
        json.dump(rec, f, indent=2)
        f.write("\n")
    os.replace(path + ".partial", path)
    print(path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
