"""PREREG A5 (analysis/study/cap_compare.py) on synthetic eval CSVs: the 26 airline study tasks
x 13 conditions, two gold writes per episode. At cap 44, compaction episodes of the first
`capped` tasks end at the cap with one write right and one missing (D(44) = 0.25 for 13 tasks);
L0 and every other episode gets both writes right and ends normally. Matched gold writes take
write calls 0, 1, … in order, so a write gained at 88 is made after the cap-44 cut."""

import json

import pandas as pd
import pytest

pytest.importorskip("tau2")

from analysis.study import cap_compare as cc  # noqa: E402
from harness.episode import task_ids  # noqa: E402

TASKS = task_ids("airline")
CONDS = [("L0", "")] + [(p, r) for p in ("L1", "L2", "L3", "L4") for r in (0.3, 0.5, 0.7)]


def recover(pol, r):
    return 2, 0


def episodes(seeds=(4, 5, 6), capped=13, at88=None):
    """at88(policy, r) -> (n_correct, n_wrong_argument) of a capped episode at cap 88, where it
    ends normally; None = the cap-44 table."""
    rows = []
    for seed in seeds:
        for i, task in enumerate(TASKS):
            for pol, r in CONDS:
                cut = pol != "L0" and i < capped
                (ok, wrong), term = ((1, 0), "max_steps") if cut else ((2, 0), "user_stop")
                if cut and at88 is not None:
                    (ok, wrong), term = at88(pol, r), "user_stop"
                rows.append(
                    {
                        "episode_id": f"airline_{task}_{pol}_r{float(r or 1.0)}_s{seed}",
                        "domain": "airline",
                        "task": task,
                        "seed": seed,
                        "policy": pol,
                        "r": r,
                        "termination": term,
                        "n_gold_writes": 2,
                        "n_correct": ok,
                        "n_wrong_argument": wrong,
                        "n_missing": 2 - ok - wrong,
                        "success": int(ok == 2),
                        "agent_tokens": 1000,
                        "confused": 0,
                    }
                )
    return pd.DataFrame(rows)


def write(tmp_path, name, df):
    (tmp_path / name).mkdir()
    df.to_csv(tmp_path / name / "episodes.csv", index=False)
    gold, calls = [], []
    for e in df.itertuples():
        labels = (
            ["correct"] * e.n_correct
            + ["wrong-argument"] * e.n_wrong_argument
            + ["missing"] * e.n_missing
        )
        gold += [
            {
                "episode_id": e.episode_id,
                "label": x,
                "agent_call_index": i if x != "missing" else None,
            }
            for i, x in enumerate(labels)
        ]
        calls += [{"episode_id": e.episode_id}] * (e.n_correct + e.n_wrong_argument)
    pd.DataFrame(gold).to_csv(tmp_path / name / "gold_writes.csv", index=False)
    pd.DataFrame(calls).to_csv(tmp_path / name / "agent_writes.csv", index=False)
    return str(tmp_path / name)


def run(tmp_path, at88=recover, capped=13, ref_capped=13, scanned=(4, 5, 6), edit=None):
    """edit(df44, df88) -> (df44, df88) changes the inputs before they are written."""
    excl = tmp_path / "exclusions.json"
    excl.write_text(
        json.dumps(
            {
                "exclusions": [],
                "a2_scanned_seeds": {
                    str(s): {"runs": ["x"], "complete_episodes": 338} for s in scanned
                },
            }
        )
    )
    d44, d88 = episodes(capped=capped), episodes(capped=capped, at88=at88)
    if edit:
        d44, d88 = edit(d44, d88)
    ref = episodes((1, 2, 3), capped=ref_capped)  # registered exclusions.json scans 1-3
    cc.main(
        [
            "--cap44",
            write(tmp_path, "44", d44),
            "--cap88",
            write(tmp_path, "88", d88),
            "--reference",
            write(tmp_path, "ref", ref),
            "--out",
            str(tmp_path / "out"),
            "--exclusions",
            str(excl),
        ]
    )
    t = pd.read_csv(tmp_path / "out" / "cap_compare.csv")
    return t, (tmp_path / "out" / "cap_compare.md").read_text()


def point(t, q, cap, policy=None):
    sel = (t["quantity"] == q) & (t["cap"] == cap)
    if policy:
        sel &= t["policy"] == policy
    return t[sel]["point"].item()


def row(t, q, cap):
    return t[(t["quantity"] == q) & (t["cap"] == cap)].iloc[0]


def test_full_recovery_recovers_and_is_consistent(tmp_path):
    t, md = run(tmp_path)
    assert point(t, "drop", "44") == pytest.approx(0.25)
    assert point(t, "drop", "88") == 0 and point(t, "drop", "88/44") == 0
    assert point(t, "capped", "88", "L1+L2") == 0 and point(t, "timeouts", "88") == 0
    assert point(t, "capped", "44", "L1-L4") == pytest.approx(0.5)
    assert point(t, "headroom", "44", "L1-L4") == pytest.approx(0.25)
    assert point(t, "headroom", "88", "L1-L4") == 0 and point(t, "headroom", "88", "L0") == 0
    assert row(t, "recovery_G", "88 vs 44")["ci_lo"] == pytest.approx(1.0)
    assert point(t, "wrong_late", "88") == 0 and point(t, "late_excess", "88") == 0
    assert "**Verdict: recovers with more steps.**" in md and "468 late" in md
    assert point(t, "drop", "44-reference") == 0 and "consistent." in md


def test_consistency_fails_when_the_reference_had_no_drop(tmp_path):
    t, md = run(tmp_path, ref_capped=0)
    assert row(t, "drop", "44-reference")["ci_lo"] > 0
    assert "INCONSISTENT (drop, capped_L1L2)" in md


def test_persisting_drop_is_loss_persists(tmp_path):
    t, md = run(tmp_path, at88=lambda p, r: (1, 1))
    assert point(t, "drop", "88/44") == pytest.approx(1.0)
    assert row(t, "recovery_G", "88 vs 44")["ci_hi"] == 0
    assert point(t, "wrong_late", "88") == 1
    assert "**Verdict: loss persists at 2x steps.**" in md


def test_half_recovery_is_mixed(tmp_path):
    # L1, L2 recover, L3, L4 stay at one write: G = 0.5 in every replicate
    t, md = run(tmp_path, at88=lambda p, r: (2, 0) if p in ("L1", "L2") else (1, 0))
    assert point(t, "recovery_G", "88 vs 44") == pytest.approx(0.5)
    assert "**Verdict: mixed.**" in md


def test_recovery_whose_late_writes_misfill_is_mixed(tmp_path):
    # L1–L3 recover (G = 0.75); L4's late writes are all wrong: 3 of 12 late writes, 25 pp excess
    t, md = run(tmp_path, at88=lambda p, r: (1, 1) if p == "L4" else (2, 0))
    assert row(t, "recovery_G", "88 vs 44")["ci_lo"] == pytest.approx(0.75)
    assert row(t, "late_excess", "88")["ci_lo"] == pytest.approx(0.25)
    assert "**Verdict: mixed.**" in md


def test_late_writes_count_only_calls_after_the_cut(tmp_path):
    for name, rows in (("44", [{"episode_id": "a"}]), ("88", [])):
        (tmp_path / name).mkdir()
        pd.DataFrame(rows, columns=["episode_id"]).to_csv(
            tmp_path / name / "agent_writes.csv", index=False
        )
    # a: call 0 existed at 44, call 1 is new (wrong); b: no call at 44, call 0 is new; c: missing
    pd.DataFrame(
        {
            "episode_id": ["a", "a", "a", "b", "c"],
            "label": ["correct", "wrong-argument", "missing", "correct", "missing"],
            "agent_call_index": [0, 1, None, 0, None],
        }
    ).to_csv(tmp_path / "88" / "gold_writes.csv", index=False)
    late = cc.late_writes([tmp_path / "44"], [tmp_path / "88"])
    assert late.to_dict() == {"n_late_matched": {"a": 1, "b": 1}, "n_late_wrong": {"a": 1, "b": 0}}


def test_drop_whose_lower_bound_reaches_0_is_inconclusive(tmp_path):
    t, md = run(tmp_path, capped=1, ref_capped=1)
    assert point(t, "drop", "44") > 0 and row(t, "drop", "44")["ci_lo"] <= 0
    assert "**Verdict: inconclusive.**" in md


def test_incomplete_seed_is_dropped_and_named(tmp_path, capsys):
    def drop_one(d44, d88):
        gone = "airline_" + TASKS[20] + "_L2_r0.5_s6"
        return d44[d44["episode_id"] != gone], d88[d88["episode_id"] != gone]

    t, md = run(tmp_path, edit=drop_one)
    assert "seed 6 dropped" in capsys.readouterr().out
    assert "Seeds 4, 5; 676 airline episodes" in md and "dropped as incomplete: {6: 1}" in md


def test_fewer_than_two_complete_seeds_is_refused(tmp_path):
    def drop_two(d44, d88):
        bad = d88["episode_id"].str.endswith(("L2_r0.5_s5", "L2_r0.5_s6"))
        return d44[~bad.values], d88[~bad]

    with pytest.raises(SystemExit, match="1 complete seed"):
        run(tmp_path, edit=drop_two)


def test_mismatched_episode_ids_are_refused(tmp_path):
    with pytest.raises(SystemExit, match="different episodes"):
        run(tmp_path, edit=lambda d44, d88: (d44, d88.iloc[1:]))


def test_swapped_caps_are_refused(tmp_path):
    with pytest.raises(SystemExit, match="swapped"):
        run(tmp_path, edit=lambda d44, d88: (d88, d44))


def test_episode_ending_before_44_must_match(tmp_path):
    def change(d44, d88):
        d88 = d88.copy()
        d88.loc[d88["episode_id"] == f"airline_{TASKS[20]}_L0_r1.0_s4", "n_correct"] = 1
        d88.loc[d88["episode_id"] == f"airline_{TASKS[20]}_L0_r1.0_s4", "n_missing"] = 1
        return d44, d88

    with pytest.raises(SystemExit, match="end before step 44 differ"):
        run(tmp_path, edit=change)


def test_unscanned_seed_is_refused(tmp_path):
    with pytest.raises(SystemExit, match="never scanned for seed 6"):
        run(tmp_path, scanned=(4, 5))
