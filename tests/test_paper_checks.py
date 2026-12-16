"""analysis/checks agreement, later_writes, decision_timing and evalcsv on synthetic eval CSVs."""

import json

import pandas as pd

from analysis.checks import agreement, decision_timing, evalcsv, later_writes

EXCL = {
    "a2_scanned_seeds": {"1": {"runs": ["r"], "complete_episodes": 10}},
    "exclusions": [
        {
            "domain": "airline",
            "task": "9",
            "rule": "A2",
            "scope": "block",
            "seed": 1,
            "reason": "test",
            "date": "2026-11-26",
        }
    ],
}


def ep(eid, accuracy, db, success=None, term="user_stop", extra=0):
    domain, task = eid.split("_")[:2]
    return {
        "episode_id": eid,
        "domain": domain,
        "task": task,
        "seed": 1,
        "policy": "L1",
        "r": 0.3,
        "termination": term,
        "db_reward": db,
        "success": db if success is None else success,
        "accuracy": accuracy,
        "extra_write": extra,
        "first_round_call": 2,
        "n_model_calls": 9,
    }


EPISODES = [
    ep("airline_1_L1_r0.3_s1", 1.0, 1.0),  # agree
    ep("airline_2_L1_r0.3_s1", 0.5, 0.0),  # agree
    ep("airline_3_L1_r0.3_s1", 1.0, 0.0, term="max_steps", extra=1),  # step cap (+ extra)
    ep("airline_4_L1_r0.3_s1", 1.0, 0.0, extra=1),  # extra write
    ep("retail_21_L1_r0.3_s1", 1.0, 0.0),  # item-order bug task
    ep("retail_5_L1_r0.3_s1", 1.0, 0.0),  # other
    ep("airline_6_L1_r0.3_s1", 0.5, 1.0, success=0.0),  # acc < 1, reward 1
    ep("airline_9_L1_r0.3_s1", 1.0, 0.0),  # A2 block: excluded
]


def gw(eid, idx, label, call, value, decision=5, view=True, pressure=True, policy="L1"):
    return {
        "episode_id": eid,
        "domain": eid.split("_")[0],
        "task": eid.split("_")[1],
        "seed": 1,
        "policy": policy,
        "gold_index": idx,
        "tool": "t",
        "label": label,
        "agent_call_index": call,
        "primary_value": value,
        "decision_call": decision,
        "under_pressure": pressure,
        "value_in_context": view,
    }


def aw(eid, call, value, label):
    return {
        "episode_id": eid,
        "domain": eid.split("_")[0],
        "task": eid.split("_")[1],
        "seed": 1,
        "call_index": call,
        "primary_value": value,
        "label": label,
    }


E1, E9 = "airline_1_L1_r0.3_s1", "airline_9_L1_r0.3_s1"
GOLD = [
    gw(E1, 0, "correct", 0, "A"),
    gw(E1, 1, "correct", 1, "B"),
    gw(E1, 2, "missing", None, "C", decision=9, view=False),
    gw(E1, 3, "missing", None, "D", decision=9, view=True, pressure=False),
    gw("airline_2_L0_r1.0_s1", 0, "missing", None, "E", view=False, policy="L0"),
    gw(E9, 0, "correct", 0, "A"),
]
AGENT = [
    aw(E1, 0, "A", "matched"),
    aw(E1, 1, "B", "matched"),
    aw(E1, 2, "A", "extra"),  # A rewritten later: counts
    aw(E1, 3, "B", "error"),  # failed call: does not count
    aw(E9, 0, "A", "matched"),
    aw(E9, 1, "A", "extra"),
]  # excluded block


def run_folder(tmp_path):
    ev = tmp_path / "run" / "eval"
    ev.mkdir(parents=True)
    pd.DataFrame(EPISODES).to_csv(ev / "episodes.csv", index=False)
    pd.DataFrame(GOLD).to_csv(ev / "gold_writes.csv", index=False)
    pd.DataFrame(AGENT).to_csv(ev / "agent_writes.csv", index=False)
    excl = tmp_path / "exclusions.json"
    excl.write_text(json.dumps(EXCL))
    return str(tmp_path / "run"), str(excl)


def test_evalcsv_applies_a2_unless_kept(tmp_path):
    run, excl = run_folder(tmp_path)
    df, dropped = evalcsv.read([run], "episodes", evalcsv.exclusions(excl))
    assert (len(df), dropped) == (7, 1) and E9 not in set(df["episode_id"])
    df, dropped = evalcsv.read([run], "episodes", evalcsv.exclusions(excl, keep_a2=True))
    assert (len(df), dropped) == (8, 0)


def test_agreement_categories(tmp_path, capsys):
    run, excl = run_folder(tmp_path)
    agreement.main(["--run", run, "--exclusions", excl])
    out = json.loads(capsys.readouterr().out)
    assert (out["n_episodes"], out["episodes_excluded"]) == (7, 1)
    assert (out["agree_db"], out["agree_success"], out["disagree_db"]) == (2, 3, 5)
    assert out["acc1_reward0"] == 4
    assert out["categories"] == {
        "acc_lt1_reward1": 1,
        "step_cap": 1,
        "extra_write": 1,
        "item_order_bug": 1,
        "other": 1,
    }
    assert out["step_cap_with_extra"] == 1
    assert out["episodes"] == {
        "acc_lt1_reward1": ["airline_6_L1_r0.3_s1"],
        "item_order_bug": ["retail_21_L1_r0.3_s1"],
    }


def test_later_writes(tmp_path, capsys):
    run, excl = run_folder(tmp_path)
    later_writes.main(["--run", run, "--exclusions", excl])
    out = json.loads(capsys.readouterr().out)
    assert (out["n_writes"], out["n_episodes"], out["episodes"]) == (1, 1, [E1])
    later_writes.main(["--run", run, "--exclusions", excl, "--keep-a2"])
    assert json.loads(capsys.readouterr().out)["n_writes"] == 2


def test_decision_timing(tmp_path, capsys):
    run, excl = run_folder(tmp_path)
    decision_timing.main(["--run", run, "--exclusions", excl, "--show", E1])
    out = json.loads(capsys.readouterr().out)
    lab = out["by_label"]
    assert lab["correct"] == {
        "n": 2,
        "in_view": 2,
        "n_view": 2,
        "in_view_pct": 100.0,
        "not_in_view_pct": 0.0,
        "pressure_pct": 100.0,
    }
    assert (lab["missing"]["n"], lab["missing"]["in_view"]) == (2, 1)  # L0 row left out
    assert (lab["missing"]["not_in_view_pct"], lab["missing"]["pressure_pct"]) == (50.0, 50.0)
    shown = out["show"][E1]
    assert shown["episode"]["first_round_call"] == 2
    assert [g["label"] for g in shown["gold_writes"]] == [
        "correct",
        "correct",
        "missing",
        "missing",
    ]
    assert shown["gold_writes"][2]["agent_call_index"] is None
