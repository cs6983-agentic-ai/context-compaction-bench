"""analysis/study/first_turn.py: exclusion rule A2 (zero-call blocks) from synthetic episodes."""

import gzip
import json

import pytest

from analysis.study import exclusions as ex
from analysis.study import first_turn as ft
from harness.episode import GREETING

PRELOAD = [
    {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {
                "id": "p0",
                "name": "get_user_details",
                "arguments": {"user_id": "u"},
                "requestor": "assistant",
            }
        ],
    },
    {"role": "tool", "id": "p0", "content": "{}", "requestor": "assistant"},
    {"role": "assistant", "content": GREETING},
]
CONDS = [("L0", 1.0)] + [(p, r) for p in ("L1", "L2", "L3", "L4") for r in (0.3, 0.5, 0.7)]


def user(text):
    return {"role": "user", "content": text}


def write_episode(run, domain, task, seed, policy, r, first, later=(), complete=True):
    """A trace (meta + end) and a sim file whose first user message is `first` (None: the
    simulator never spoke), followed by `later` messages."""
    eid = f"{domain}_{task}_{policy}_r{float(r)}_s{seed}"
    d = run / "episodes"
    d.mkdir(parents=True, exist_ok=True)
    meta = {
        "kind": "meta",
        "episode_id": eid,
        "preload_msgs": len(PRELOAD),
        "config": {"domain": domain, "task_id": task, "policy": policy, "r": r, "seed": seed},
    }
    recs = [meta] + ([{"kind": "end", "retryable": False}] if complete else [])
    with gzip.open(d / f"{eid}.trace.jsonl.gz", "wt") as f:
        f.write("".join(json.dumps(x) + "\n" for x in recs))
    msgs = PRELOAD + ([] if first is None else [user(first)]) + list(later)
    with gzip.open(d / f"{eid}.sim.json.gz", "wt") as f:
        json.dump({"messages": msgs}, f)
    return eid


def block(run, domain, task, seed, first_by_cond=None, default="Hi, I need to return an item."):
    first_by_cond = first_by_cond or {}
    for p, r in CONDS:
        write_episode(run, domain, task, seed, p, r, first_by_cond.get((p, r), default))


def test_is_stop_is_taus_rule():
    assert ft.is_stop(user("###OUT-OF-SCOPE###"))
    assert ft.is_stop(user("Sorry, I can't help. ###STOP###"))
    assert ft.is_stop(user("###TRANSFER###"))
    assert not ft.is_stop(user("Hi, I want to stop my order"))
    assert not ft.is_stop(
        {
            "role": "user",
            "content": None,
            "tool_calls": [{"id": "x", "name": "t", "arguments": {}, "requestor": "user"}],
        }
    )
    assert ft.stop_tokens(user("a ###STOP### b")) == ["###STOP###"]


def test_first_user_message_must_answer_the_greeting():
    assert ft.first_user_message(PRELOAD + [user("hi")], len(PRELOAD)) == user("hi")
    assert ft.first_user_message(PRELOAD) is None  # simulator never spoke
    agent_first = PRELOAD + [{"role": "assistant", "content": "anything else?"}, user("hi")]
    with pytest.raises(ValueError, match="greeting"):
        ft.first_user_message(agent_first)
    with pytest.raises(ValueError, match="expected"):
        ft.first_user_message(PRELOAD + [user("hi")], len(PRELOAD) + 2)


def test_rule_excludes_block_on_any_condition_and_ignores_later_turns(tmp_path):
    run = tmp_path / "run"
    block(run, "retail", "5", 2, default="###OUT-OF-SCOPE###")  # all 13
    block(run, "retail", "55", 2, {("L4", 0.3): "Hi there ###STOP###"})  # one condition
    block(run, "retail", "7", 2)  # normal
    # a later stop message (the usual end of a conversation) is not screened
    for p, r in CONDS:
        write_episode(
            run,
            "airline",
            "3",
            2,
            p,
            r,
            "Hi, I need help.",
            later=[{"role": "assistant", "content": "Done."}, user("###STOP###")],
        )
    # an incomplete episode is not read (run_eval does not evaluate it either)
    write_episode(run, "retail", "9", 2, "L0", 1.0, "###STOP###", complete=False)
    rows = ft.scan_run(run)
    assert len(rows) == 4 * 13
    found = ft.blocks(rows)
    assert list(found) == [("retail", "5", 2), ("retail", "55", 2)]
    assert found[("retail", "55", 2)]["n"] == 13
    assert [r["policy"] for r in found[("retail", "55", 2)]["stopped"]] == ["L4"]
    entries = ft.entries(found, "2026-11-26")
    assert [(e["task"], e["seed"], e["rule"], e["scope"]) for e in entries] == [
        ("5", 2, "A2", "block"),
        ("55", 2, "A2", "block"),
    ]
    assert "1 of 13 conditions: L4 r=0.3" in entries[1]["reason"]
    assert "###STOP###" in entries[1]["reason"]
    for i, e in enumerate(entries):
        ex._validate(i, e)


def test_cli_writes_entries_idempotently_and_keeps_other_seeds_and_rules(tmp_path, capsys):
    run2, run3 = tmp_path / "s2", tmp_path / "s3"
    block(run2, "retail", "5", 2, default="###OUT-OF-SCOPE###")
    block(run3, "retail", "8", 3, {("L0", 1.0): "###TRANSFER###"})
    block(run3, "retail", "5", 3)
    u14 = {
        "domain": "retail",
        "task": "20",
        "rule": "U14",
        "scope": "block",
        "seed": 1,
        "reason": "3 infra failures",
        "date": "2026-11-20",
    }
    xfile = tmp_path / "exclusions.json"
    xfile.write_text(json.dumps({"doc": "d", "exclusions": [u14]}))

    assert (
        ft.main(["--run", str(run2), "--exclusions", str(xfile), "--write", "--date", "2026-11-26"])
        == 0
    )
    assert "rule A2: 1 blocks, 13 episodes" in capsys.readouterr().out
    # seed 3 arrives later: re-running with its folder adds its blocks, keeps seed 2's
    assert (
        ft.main(["--run", str(run3), "--exclusions", str(xfile), "--write", "--date", "2026-12-01"])
        == 0
    )
    doc = json.loads(xfile.read_text())
    assert doc["doc"] == "d"
    # the scanned seeds are recorded (seed 2 kept, seed 3 added), so the analysis can tell an
    # unscanned seed from a seed with no A2 block
    assert list(doc) == ["doc", "a2_scanned_seeds", "exclusions"]
    assert doc["a2_scanned_seeds"] == {
        "2": {"runs": [str(run2)], "complete_episodes": 13},
        "3": {"runs": [str(run3)], "complete_episodes": 26},
    }
    got = [(e["rule"], e["task"], e["seed"], e["date"]) for e in doc["exclusions"]]
    assert got == [
        ("U14", "20", 1, "2026-11-20"),
        ("A2", "5", 2, "2026-11-26"),
        ("A2", "8", 3, "2026-12-01"),
    ]
    # same data again: nothing changes, dates included
    before = xfile.read_text()
    assert (
        ft.main(
            [
                "--run",
                str(run2),
                "--run",
                str(run3),
                "--exclusions",
                str(xfile),
                "--write",
                "--date",
                "2027-01-01",
            ]
        )
        == 0
    )
    assert xfile.read_text() == before
    e = ex.load(xfile)
    assert sorted(e.a2_scanned) == [2, 3]
    assert e.blocks() == {("retail", "20", 1), ("retail", "5", 2), ("retail", "8", 3)}
    assert e.without({"A2"}).blocks() == {("retail", "20", 1)}
    assert e.drops_episode("retail", "8", 3)["rule"] == "A2"
    assert e.without(ex.ANALYSIS_ONLY).drops_episode("retail", "8", 3) is None


def test_scan_record_lists_every_folder_of_a_seed_and_only_on_write(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    write_episode(a, "retail", "5", 3, "L0", 1.0, "hi")
    write_episode(b, "retail", "5", 3, "L1", 0.3, "hi")
    write_episode(b, "retail", "6", 2, "L0", 1.0, "hi")
    xfile = tmp_path / "exclusions.json"
    xfile.write_text(json.dumps({"exclusions": []}))
    assert ft.main(["--run", str(a), "--run", str(b), "--exclusions", str(xfile)]) == 0
    assert "a2_scanned_seeds" not in json.loads(xfile.read_text())  # no --write
    assert ft.main(["--run", str(a), "--run", str(b), "--exclusions", str(xfile), "--write"]) == 0
    assert json.loads(xfile.read_text())["a2_scanned_seeds"] == {
        "2": {"runs": [str(b)], "complete_episodes": 1},
        "3": {"runs": [str(a), str(b)], "complete_episodes": 2},
    }
