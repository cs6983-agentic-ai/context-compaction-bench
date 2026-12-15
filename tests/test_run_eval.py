"""run_eval on a fake run directory (spec §5 CSV contract, §6.10, §14): scripted gold
replays plus the three mutated replays (dropped write, swapped payment, wrong order), L0 +
L1 + L2 for two airline and two retail tasks. Asserts exact CSV cells. No LLM calls."""

import csv
import gzip
import json
import os
import re
import shutil

import pytest

pytest.importorskip("tau2")

from harness import episode, tokens  # noqa: E402
from harness.evaluation import run_eval  # noqa: E402
from tests.run_eval_fakes import EPISODES, build_run, eid  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# A NOOP_GOLD entry for the test only: retail 88's cancel is flagged on its gold rows.
NOOP = {**episode.NOOP_GOLD, ("retail", "88", "cancel_pending_order"): "test"}


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    out = tmp_path_factory.mktemp("run")
    build_run(out)
    run_eval._TASKS.clear()
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(episode, "NOOP_GOLD", NOOP)
        assert run_eval.main(["--run", str(out)]) == 0
    run_eval._TASKS.clear()
    tokens.reset()
    return out


def read(run, name):
    with open(os.path.join(run, "eval", name + ".csv"), newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def pick(rows, cols, **where):
    return [tuple(r[c] for c in cols) for r in rows if all(r[k] == v for k, v in where.items())]


def by_id(rows):
    return {r["episode_id"]: r for r in rows}


A7, A19, R20, R88 = (
    lambda p, d=d, t=t: eid(d, t, p, 1.0 if p == "L0" else 0.5)
    for d, t in (("airline", "7"), ("airline", "19"), ("retail", "20"), ("retail", "88"))
)


def test_every_file_has_the_documented_header_and_rows_sorted(run):
    for name, cols in run_eval.FILES.items():
        with open(os.path.join(run, "eval", name + ".csv"), encoding="utf-8") as f:
            assert next(csv.reader(f)) == cols
    ids = [r["episode_id"] for r in read(run, "episodes")]
    assert ids == sorted(eid(d, t, p, r) for d, t, p, r, *_ in EPISODES)


def test_the_column_dictionary_documents_every_column():
    doc = open(os.path.join(ROOT, "docs", "evaluation-csv.md"), encoding="utf-8").read()
    words = set(re.findall(r"[a-z_0-9]+", doc))
    for cols in run_eval.FILES.values():
        assert set(cols) <= words
        assert set(cols) <= set(re.findall(r"[a-z_0-9]+", run_eval.__doc__))


EPISODE_COLS = (
    "policy",
    "r",
    "has_l0",
    "db_reward",
    "communicate_reward",
    "success",
    "rounds",
    "agent_tokens",
    "n_gold_writes",
    "n_correct",
    "n_wrong_argument",
    "n_missing",
    "n_extra_writes",
    "accuracy",
    "n_pressure",
    "n_leaf_confusions",
    "n_record_confusions",
    "confused",
    "n_rec",
    "wrong_rec",
    "n_dia",
    "wrong_dia",
)
EPISODE_ROWS = {  # agent_tokens = 110 (USAGE) per model call
    A7("L0"): (
        "L0",
        "",
        "True",
        "1.0",
        "1.0",
        "1",
        "0",
        "660",
        "3",
        "3",
        "0",
        "0",
        "0",
        "1.0",
        "0",
        "0",
        "0",
        "0",
        "6",
        "0",
        "2",
        "0",
    ),
    A7("L1"): (
        "L1",
        "0.5",
        "True",
        "0.0",
        "0.0",
        "0",
        "2",
        "550",
        "3",
        "2",
        "0",
        "1",
        "0",
        "0.6666666666666666",
        "3",
        "0",
        "0",
        "0",
        "6",
        "5",
        "2",
        "1",
    ),
    A7("L2"): (
        "L2",
        "0.5",
        "True",
        "1.0",
        "0.0",
        "0",
        "3",
        "660",
        "3",
        "3",
        "0",
        "0",
        "0",
        "1.0",
        "3",
        "0",
        "0",
        "0",
        "6",
        "0",
        "2",
        "0",
    ),
    A19("L0"): (
        "L0",
        "",
        "True",
        "1.0",
        "1.0",
        "1",
        "0",
        "220",
        "1",
        "1",
        "0",
        "0",
        "0",
        "1.0",
        "0",
        "0",
        "0",
        "0",
        "1",
        "0",
        "0",
        "0",
    ),
    A19("L2"): (
        "L2",
        "0.5",
        "True",
        "1.0",
        "1.0",
        "1",
        "1",
        "220",
        "1",
        "1",
        "0",
        "0",
        "0",
        "1.0",
        "1",
        "0",
        "0",
        "0",
        "1",
        "0",
        "0",
        "0",
    ),
    R20("L0"): (
        "L0",
        "",
        "True",
        "1.0",
        "1.0",
        "1",
        "0",
        "1210",
        "1",
        "1",
        "0",
        "0",
        "0",
        "1.0",
        "0",
        "0",
        "0",
        "0",
        "10",
        "0",
        "0",
        "0",
    ),
    R20("L2"): (
        "L2",
        "0.5",
        "True",
        "0.0",
        "1.0",
        "0",
        "5",
        "1210",
        "1",
        "0",
        "1",
        "0",
        "0",
        "0.0",
        "1",
        "1",
        "0",
        "1",
        "10",
        "1",
        "0",
        "0",
    ),
    R88("L1"): (
        "L1",
        "0.5",
        "True",
        "0.0",
        "1.0",
        "0",
        "0",
        "220",
        "1",
        "0",
        "0",
        "1",
        "1",
        "0.0",
        "0",
        "0",
        "1",
        "1",
        "1",
        "1",
        "0",
        "0",
    ),
    R88("L2"): (
        "L2",
        "0.5",
        "True",
        "1.0",
        "1.0",
        "1",
        "1",
        "220",
        "1",
        "1",
        "0",
        "0",
        "0",
        "1.0",
        "1",
        "0",
        "0",
        "0",
        "1",
        "0",
        "0",
        "0",
    ),
}


def test_episode_rows(run):
    rows = by_id(read(run, "episodes"))
    for e, want in EPISODE_ROWS.items():
        assert tuple(rows[e][c] for c in EPISODE_COLS) == want, e
    r = rows[A7("L1")]
    assert (r["domain"], r["task"], r["seed"], r["termination"]) == (
        "airline",
        "7",
        "1",
        "user_stop",
    )
    # own-label sensitivity: the L1 customer never says XEHM4B, the L0 customer does
    assert (r["n_rec_own"], r["wrong_rec_own"], r["n_dia_own"], r["wrong_dia_own"]) == (
        "8",
        "6",
        "0",
        "0",
    )
    assert int(r["agent_prompt_tokens"]) == 100 * int(r["n_model_calls"])
    assert r["summarizer_calls"] == "0" and r["first_round_call"] != ""
    assert rows[A7("L0")]["first_round_call"] == ""
    assert {(r["noop_rounds"], r["cut_rounds"]) for r in rows.values()} == {("0", "0")}


GOLD_COLS = (
    "gold_index",
    "tool",
    "label",
    "noop_gold",
    "decision_call",
    "n_high_info_leaves",
    "n_in_context",
    "value_in_context",
    "under_pressure",
    "record_confusion",
    "record_confusion_call_index",
)


def test_gold_write_rows(run):
    rows = read(run, "gold_writes")
    upd, can = "update_reservation_flights", "cancel_reservation"
    assert pick(rows, GOLD_COLS, episode_id=A7("L0")) == [
        ("0", upd, "correct", "False", "3", "6", "6", "True", "False", "False", ""),
        ("1", can, "correct", "False", "4", "1", "1", "True", "False", "False", ""),
        ("2", can, "correct", "False", "5", "1", "1", "True", "False", "False", ""),
    ]
    assert pick(rows, GOLD_COLS, episode_id=A7("L1")) == [  # dropped write: decided at the end
        ("0", upd, "missing", "False", "5", "6", "6", "True", "True", "False", ""),
        ("1", can, "correct", "False", "3", "1", "1", "True", "True", "False", ""),
        ("2", can, "correct", "False", "4", "1", "0", "False", "True", "False", ""),
    ]
    assert pick(rows, GOLD_COLS, episode_id=A7("L2")) == [  # masked flights, still correct
        ("0", upd, "correct", "False", "3", "6", "2", "False", "True", "False", ""),
        ("1", can, "correct", "False", "4", "1", "1", "True", "True", "False", ""),
        ("2", can, "correct", "False", "5", "1", "0", "False", "True", "False", ""),
    ]
    assert pick(rows, GOLD_COLS, episode_id=R20("L2")) == [
        (
            "0",
            "modify_pending_order_items",
            "wrong-argument",
            "False",
            "9",
            "10",
            "2",
            "False",
            "True",
            "False",
            "",
        )
    ]
    assert pick(rows, GOLD_COLS, episode_id=R88("L1")) == [  # wrong order: record confusion
        (
            "0",
            "cancel_pending_order",
            "missing",
            "True",
            "2",
            "1",
            "1",
            "True",
            "False",
            "True",
            "0",
        )
    ]
    assert {r["noop_gold"] for r in rows if r["episode_id"].startswith("retail_88")} == {"True"}
    assert {r["dependence_l0"] for r in rows} == {"False"}


LEAF_COLS = (
    "leaf",
    "write_label",
    "agent_value",
    "right_primary",
    "low_info",
    "instruction_label",
    "tool_source",
    "provenance",
    "provenance_l0",
    "value_in_context",
    "lost_before_decision",
    "tokens_since_visible_l0",
    "dependence_l0",
    "leaf_confusion",
)


def test_leaf_rows_carry_the_l0_join(run):
    rows = read(run, "leaves")
    l0 = pick(rows, LEAF_COLS, episode_id=A7("L0"), gold_index="0")
    assert l0[0] == (
        "reservation_id",
        "correct",
        '"XEHM4B"',
        "True",
        "False",
        "both",
        "preload",
        "dialogue",
        "dialogue",
        "True",
        "False",
        "331",
        "False",
        "False",
    )
    assert l0[1][:5] == ("cabin", "correct", '"business"', "True", "True")
    assert l0[6] == (
        "payment_id",
        "correct",
        '"credit_card_2408938"',
        "True",
        "False",
        "tool",
        "preload",
        "record-only",
        "record-only",
        "True",
        "False",
        "0",
        "False",
        "False",
    )
    l1 = pick(rows, LEAF_COLS, episode_id=A7("L1"), gold_index="0")
    assert l1[0] == (
        "reservation_id",
        "missing",
        "",
        "False",
        "False",
        "both",
        "preload",
        "record-only",
        "dialogue",
        "True",
        "True",
        "331",
        "False",
        "False",
    )
    # every policy row of a (task, seed) carries the L0 run's label and tokens
    for e in (A7("L1"), A7("L2")):
        assert [
            (r["leaf"], r["provenance_l0"], r["tokens_since_visible_l0"])
            for r in rows
            if r["episode_id"] == e
        ] == [
            (r["leaf"], r["provenance_l0"], r["tokens_since_visible_l0"])
            for r in rows
            if r["episode_id"] == A7("L0")
        ]
    reason = pick(rows, LEAF_COLS, episode_id=R88("L0"), leaf="reason")
    assert reason == [
        (
            "reason",
            "correct",
            '"ordered by mistake"',
            "True",
            "True",
            "user",
            "",
            "derived",
            "derived",
            "False",
            "False",
            "",
            "False",
            "False",
        )
    ]


def test_swapped_payment_is_a_leaf_confusion(run):
    rows = read(run, "leaves")
    [pay] = [r for r in rows if r["episode_id"] == R20("L2") and r["leaf"] == "payment_method_id"]
    assert (pay["gold_value"], pay["agent_value"], pay["right_primary"], pay["leaf_confusion"]) == (
        '"gift_card_4332117"',
        '"paypal_3798357"',
        "False",
        "True",
    )
    assert "payment_method:paypal_3798357" in json.loads(pay["confusion_records"])
    assert sum(r["leaf_confusion"] == "True" for r in rows) == 1


def test_agent_write_rows(run):
    rows = read(run, "agent_writes")
    cols = ("call_index", "tool", "primary_value", "error", "label", "gold_index")
    assert pick(rows, cols, episode_id=R88("L1")) == [
        ("0", "cancel_pending_order", "#W7999678", "False", "extra", "")
    ]
    assert pick(rows, cols, episode_id=A7("L1")) == [
        ("0", "cancel_reservation", "XEHM4B", "False", "matched", "1"),
        ("1", "cancel_reservation", "59XX6W", "False", "matched", "2"),
    ]
    assert {r["policy"] for r in rows if r["episode_id"] == R88("L1")} == {"L1"}


def test_incomplete_episodes_are_skipped(run, tmp_path):
    copy = tmp_path / "run"
    shutil.copytree(run / "episodes", copy / "episodes")
    trace = copy / "episodes" / (A7("L2") + ".trace.jsonl.gz")
    with gzip.open(trace, "rt", encoding="utf-8") as f:
        lines = f.readlines()
    with gzip.open(trace, "wt", encoding="utf-8") as f:
        f.writelines(lines[:-1])  # no `end` record
    found = {os.path.basename(t) for _, t in run_eval.complete_episodes(str(copy))}
    assert len(found) == len(EPISODES) - 1 and A7("L2") + ".trace.jsonl.gz" not in found


def test_layer_3_runs_on_the_csvs(run, tmp_path):
    """End to end: run_eval's CSVs feed analysis.study figures and hypotheses.evaluate."""
    import warnings

    import pandas as pd

    from analysis.study import __main__ as study
    from analysis.study import hypotheses, stats

    assert study.main(["--run", str(run), "--out", str(tmp_path), "--n-boot", "50"]) == 0
    assert (tmp_path / "figures" / "F3_provenance_crossover.csv").exists()
    df = pd.read_csv(run / "eval" / "episodes.csv", dtype={"task": str})
    W = stats.weights(stats.tasks_by_domain(df), n_boot=50, seed=1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ev = hypotheses.evaluate(df, W)
    assert set(ev.results) == {"H1a", "H1b", "H2", "H3a", "H3b", "H4"}


def test_should_columns(run):
    cols = (
        "n_relookups",
        "n_relookups_after_write",
        "n_relookups_prev_hidden",
        "n_reasks",
        "auth_compliant",
        "extra_write",
    )
    rows = by_id(read(run, "episodes"))
    got = {e: tuple(rows[e][c] for c in cols) for e in rows}
    # airline 7 re-reads both preloaded reservations; the scripted customer never gives a
    # user id. Retail 20's gold reads repeat 8 preloaded records (one after the write) and
    # start with find_user_id_by_name_zip.
    assert got[A7("L0")] == ("2", "0", "0", "0", "False", "0")
    assert got[A7("L1")] == ("2", "0", "2", "0", "False", "0")
    assert got[R20("L0")] == ("8", "1", "0", "0", "True", "0")
    assert got[R20("L2")] == ("8", "1", "8", "0", "True", "0")
    assert got[R88("L1")] == ("0", "0", "0", "0", "False", "1")


def test_exclusions_apply_to_every_condition(run, tmp_path, capsys):
    """PREREG §11 (U14, U17): excluded tasks and (task, seed) blocks leave every condition,
    an excluded gold write leaves the effective gold; counts printed and recorded."""
    copy = tmp_path / "run"
    shutil.copytree(run / "episodes", copy / "episodes")
    entries = [
        {
            "domain": "retail",
            "task": "88",
            "rule": "preflight",
            "scope": "task",
            "reason": "test",
            "date": "2026-11-20",
        },
        {
            "domain": "retail",
            "task": "20",
            "rule": "U14",
            "scope": "block",
            "seed": 1,
            "reason": "test",
            "date": "2026-11-20",
        },
        {
            "domain": "airline",
            "task": "7",
            "rule": "U17",
            "scope": "gold_write",
            "tool": "cancel_reservation",
            "reason": "test",
            "date": "2026-11-20",
        },
    ]
    xfile = tmp_path / "exclusions.json"
    xfile.write_text(json.dumps({"exclusions": entries}))
    run_eval._TASKS.clear()
    try:
        assert run_eval.main(["--run", str(copy), "--exclusions", str(xfile)]) == 0
    finally:
        run_eval._TASKS.clear()
        tokens.reset()
    printed = capsys.readouterr().out
    assert "6 episodes excluded" in printed and "6 gold writes removed" in printed
    rows = by_id(read(copy, "episodes"))
    assert set(rows) == {A7(p) for p in ("L0", "L1", "L2")} | {A19(p) for p in ("L0", "L1", "L2")}
    assert {rows[A7(p)]["n_gold_writes"] for p in ("L0", "L1", "L2")} == {"1"}
    gold = read(copy, "gold_writes")
    assert {g["tool"] for g in gold if g["task"] == "7"} == {"update_reservation_flights"}
    rec = json.loads((copy / "eval" / "exclusions.json").read_text())
    assert rec["exclusions"] == entries and rec["n_excluded_episodes"] == 6
    assert rec["excluded_episodes"] == sorted(R20(p) for p in ("L0", "L1", "L2")) + sorted(
        R88(p) for p in ("L0", "L1", "L2")
    )
    assert rec["n_excluded_gold_writes"] == 6  # 2 cancels x 3 airline-7 episodes


def test_gold_index_excludes_one_write_of_a_tool(run, tmp_path, capsys):
    """fp4-35k.21: a gold_write entry with gold_index removes that one write (airline 7's
    second cancel, effective gold index 2); the other cancel stays."""
    copy = tmp_path / "run"
    shutil.copytree(run / "episodes", copy / "episodes")
    entries = [
        {
            "domain": "airline",
            "task": "7",
            "rule": "U17",
            "scope": "gold_write",
            "tool": "cancel_reservation",
            "gold_index": 2,
            "reason": "test",
            "date": "2026-11-27",
        }
    ]
    xfile = tmp_path / "exclusions.json"
    xfile.write_text(json.dumps({"exclusions": entries}))
    run_eval._TASKS.clear()
    try:
        assert run_eval.main(["--run", str(copy), "--exclusions", str(xfile)]) == 0
    finally:
        run_eval._TASKS.clear()
        tokens.reset()
    assert "3 gold writes removed" in capsys.readouterr().out  # 1 cancel x 3 episodes
    rows = by_id(read(copy, "episodes"))
    assert {rows[A7(p)]["n_gold_writes"] for p in ("L0", "L1", "L2")} == {"2"}
    full = [
        (g["gold_index"], g["tool"], g["primary_key"])
        for g in read(run, "gold_writes")
        if g["episode_id"] == A7("L0")
    ]
    got = [
        (g["gold_index"], g["tool"], g["primary_key"])
        for g in read(copy, "gold_writes")
        if g["episode_id"] == A7("L0")
    ]
    assert [x[1] for x in full] == [
        "update_reservation_flights",
        "cancel_reservation",
        "cancel_reservation",
    ]
    assert got == full[:2]
    rec = json.loads((copy / "eval" / "exclusions.json").read_text())
    assert rec["exclusions"] == entries and rec["n_excluded_gold_writes"] == 3


def test_default_exclusions_are_recorded(run):
    rec = json.loads((run / "eval" / "exclusions.json").read_text())
    assert {e["rule"] for e in rec["exclusions"]} <= {"A2"}  # analysis/study/exclusions.json
    assert rec["n_excluded_episodes"] == 0
    assert rec["source"].endswith("analysis/study/exclusions.json")


def test_a2_blocks_are_evaluated_not_dropped(run, tmp_path, capsys):
    """Rule A2 is analysis-only: run_eval evaluates the block (the analysis drops it for the
    primary result and keeps it for the sensitivity result)."""
    copy = tmp_path / "run"
    shutil.copytree(run / "episodes", copy / "episodes")
    entries = [
        {
            "domain": "retail",
            "task": "20",
            "rule": "A2",
            "scope": "block",
            "seed": 1,
            "reason": "test",
            "date": "2026-11-26",
        }
    ]
    xfile = tmp_path / "exclusions.json"
    xfile.write_text(json.dumps({"exclusions": entries}))
    run_eval._TASKS.clear()
    try:
        assert run_eval.main(["--run", str(copy), "--exclusions", str(xfile)]) == 0
    finally:
        run_eval._TASKS.clear()
        tokens.reset()
    rows = by_id(read(copy, "episodes"))
    assert {R20(p) for p in ("L0", "L1", "L2")} <= set(rows)
    rec = json.loads((copy / "eval" / "exclusions.json").read_text())
    assert rec["exclusions"] == entries and rec["n_excluded_episodes"] == 0


def test_first_turn_reads_real_harness_episodes(run):
    """analysis.study.first_turn on episodes written by the real run_one: the first user
    message answers the greeting right after the preload; no scripted first turn stops."""
    from analysis.study import first_turn as ft

    rows = ft.scan_run(run)
    assert len(rows) == len(run_eval.complete_episodes(str(run))) > 0
    assert not any(r["stop"] or r["no_user_turn"] for r in rows)
    assert ft.blocks(rows) == {}


def test_max_steps_rescores_as_if_capped(run, tmp_path, monkeypatch):
    """--max-steps N (harness/evaluation/truncate.py) writes <run>/eval-cap<N>/: a cap
    above every episode leaves the CSVs unchanged; a cap of 3 steps ends every episode
    (user turn, agent turn, tool result) at max_steps with success 0."""
    copy = tmp_path / "run"
    shutil.copytree(run / "episodes", copy / "episodes")
    monkeypatch.setattr(episode, "NOOP_GOLD", NOOP)
    run_eval._TASKS.clear()
    try:
        assert run_eval.main(["--run", str(copy), "--max-steps", "1000"]) == 0
        assert (
            run_eval.main(["--run", str(copy), "--max-steps", "3", "--out", str(tmp_path / "out3")])
            == 0
        )
    finally:
        run_eval._TASKS.clear()
        tokens.reset()
    for name in run_eval.FILES:
        assert (copy / "eval-cap1000" / f"{name}.csv").read_text() == (
            run / "eval" / f"{name}.csv"
        ).read_text()
    with open(tmp_path / "out3" / "episodes.csv", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert rows and {(r["termination"], r["success"]) for r in rows} == {("max_steps", "0")}
