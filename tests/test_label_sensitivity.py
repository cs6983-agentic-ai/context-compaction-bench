"""analysis/study/label_sensitivity.py: post-hoc sensitivity of the gold-write labels to two
false wrong-argument sources (fp4-35k.26, DEVIATIONS D62): the payment_id leaf of zero-charge
update_reservation_baggages gold writes, and flight keys τ²'s FlightInfo drops."""

import json

import numpy as np
import pandas as pd
import pytest

from analysis.study import figures as fg
from analysis.study import hypotheses as hy
from analysis.study import label_sensitivity as ls
from analysis.study import stats
from harness.evaluation import matching
from tests.test_numbers import parse
from tests.test_secondary import make_sec_run

# --- argument reconstruction and stripping -------------------------------------------------------


def test_args_from_leaves_rebuilds_nested_gold_arguments():
    rows = [
        ("reservation_id", '"ABC123"'),
        ("cabin", '"economy"'),
        ("flights[0].flight_number", '"HAT001"'),
        ("flights[0].date", '"2024-05-01"'),
        ("flights[1].flight_number", '"HAT002"'),
        ("flights[1].date", '"2024-05-02"'),
        ("payment_methods[0].payment_id", '"gift_card_1"'),
        ("payment_methods[0].amount", "100"),
        ("insurance", "null"),
    ]
    assert ls.args_from_leaves(rows) == {
        "reservation_id": "ABC123",
        "cabin": "economy",
        "flights": [
            {"flight_number": "HAT001", "date": "2024-05-01"},
            {"flight_number": "HAT002", "date": "2024-05-02"},
        ],
        "payment_methods": [{"payment_id": "gift_card_1", "amount": 100}],
        "insurance": None,
    }


def test_strip_drops_zero_charge_payment_and_flightinfo_extra_keys_only():
    bag = {
        "reservation_id": "R",
        "total_baggages": 2,
        "nonfree_baggages": 0,
        "payment_id": "credit_card_1",
    }
    assert ls.strip_args("update_reservation_baggages", bag, zero_charge=True) == {
        "reservation_id": "R",
        "total_baggages": 2,
        "nonfree_baggages": 0,
    }
    assert ls.strip_args("update_reservation_baggages", bag, zero_charge=False) == bag
    fl = {
        "reservation_id": "R",
        "payment_id": "p",
        "flights": [{"flight_number": "HAT1", "date": "d", "origin": "A", "price": 5}],
        "passengers": [{"first_name": "x", "nickname": "y"}],
    }
    out = ls.strip_args("book_reservation", fl, zero_charge=False)
    assert out["flights"] == [{"flight_number": "HAT1", "date": "d"}]
    assert out["passengers"] == fl["passengers"]  # only FlightInfo's keys are dropped
    assert out["payment_id"] == "p"
    assert ls.strip_args("cancel_reservation", fl, zero_charge=False) == fl
    assert fl["flights"][0]["origin"] == "A"  # input not mutated


# --- re-matching ---------------------------------------------------------------------------------

BAG_GOLD = {
    "reservation_id": "R1",
    "total_baggages": 2,
    "nonfree_baggages": 0,
    "payment_id": "credit_card_1",
}
FL_GOLD = {
    "reservation_id": "R1",
    "cabin": "economy",
    "flights": [
        {"flight_number": "HAT1", "date": "2024-05-01"},
        {"flight_number": "HAT2", "date": "2024-05-02"},
    ],
    "payment_id": "gift_card_1",
}


def _g(args, tool, k=0, zc=False):
    return {"gold_index": k, "tool": tool, "args": args, "zero_charge": zc}


def test_rematch_without_sensitivity_matches_the_evaluator():
    agent = dict(BAG_GOLD, payment_id="gift_card_9")
    want, _ = matching.match_writes(
        [{"name": "update_reservation_baggages", "arguments": BAG_GOLD}],
        [
            {
                "name": "update_reservation_baggages",
                "arguments": agent,
                "error": False,
                "created_id": None,
            }
        ],
    )
    got = ls.rematch(
        [_g(BAG_GOLD, "update_reservation_baggages", zc=True)],
        [{"call_index": 0, "args": agent}],
        sensitivity=False,
    )
    assert (
        (got[0]["label"], got[0]["call_index"], got[0]["cost"])
        == (want[0].label, want[0].call_index, want[0].cost)
        == ("wrong-argument", 0, 1)
    )
    assert [p for p, *_ in got[0]["leaves"]] == [l.path for l in want[0].leaves]


def test_zero_charge_payment_leaf_is_not_a_leaf_under_the_sensitivity():
    agent = dict(BAG_GOLD, payment_id="gift_card_9")
    got = ls.rematch(
        [_g(BAG_GOLD, "update_reservation_baggages", zc=True)],
        [{"call_index": 0, "args": agent}],
        sensitivity=True,
    )[0]
    assert (got["label"], got["cost"]) == ("correct", 0)
    assert "payment_id" not in [p for p, *_ in got["leaves"]]
    # a charged baggage write keeps its payment leaf
    got = ls.rematch(
        [_g(BAG_GOLD, "update_reservation_baggages", zc=False)],
        [{"call_index": 0, "args": agent}],
        sensitivity=True,
    )[0]
    assert (got["label"], got["cost"]) == ("wrong-argument", 1)
    # another wrong leaf still makes it wrong
    agent2 = dict(agent, nonfree_baggages=1)
    got = ls.rematch(
        [_g(BAG_GOLD, "update_reservation_baggages", zc=True)],
        [{"call_index": 0, "args": agent2}],
        sensitivity=True,
    )[0]
    assert (got["label"], got["cost"]) == ("wrong-argument", 1)


def test_flight_keys_flightinfo_drops_are_ignored_but_extra_flights_are_not():
    extra_keys = dict(
        FL_GOLD, flights=[dict(f, origin="A", destination="B") for f in FL_GOLD["flights"]]
    )
    before = ls.rematch(
        [_g(FL_GOLD, "update_reservation_flights")],
        [{"call_index": 0, "args": extra_keys}],
        sensitivity=False,
    )[0]
    after = ls.rematch(
        [_g(FL_GOLD, "update_reservation_flights")],
        [{"call_index": 0, "args": extra_keys}],
        sensitivity=True,
    )[0]
    assert (before["label"], before["cost"], before["n_extra"]) == ("wrong-argument", 4, 4)
    assert (after["label"], after["cost"], after["n_extra"]) == ("correct", 0, 0)
    third = dict(
        FL_GOLD,
        flights=FL_GOLD["flights"]
        + [{"flight_number": "HAT3", "date": "2024-05-03", "origin": "C"}],
    )
    got = ls.rematch(
        [_g(FL_GOLD, "update_reservation_flights")],
        [{"call_index": 0, "args": third}],
        sensitivity=True,
    )[0]
    assert (got["label"], got["cost"]) == ("wrong-argument", 2)


def test_rematch_keeps_record_constraint_and_missing_writes():
    other = dict(BAG_GOLD, reservation_id="R2")
    got = ls.rematch(
        [_g(BAG_GOLD, "update_reservation_baggages", zc=True)],
        [{"call_index": 3, "args": other}],
        sensitivity=True,
    )[0]
    assert (got["label"], got["call_index"], got["cost"]) == ("missing", None, None)
    assert all(not right for *_, right in got["leaves"])


# --- relabelling the CSV frames ------------------------------------------------------------------


def _frames():
    """Three airline episodes: A (task 21, zero-charge baggage write gold_index 1, wrong only on
    payment_id), B (task 30, flights with extra origin/destination keys), C (task 21, wrong
    nonfree_baggages and payment_id: stays wrong)."""
    ident = {
        "A": ("airline", "21", 1, "L1", 0.5),
        "B": ("airline", "30", 1, "L0", np.nan),
        "C": ("airline", "21", 2, "L2", 0.3),
    }
    gw, lv, aw = [], [], []

    def add(eid, k, tool, gold, agent, label, cost, n_extra, call):
        d, t, s, p, r = ident[eid]
        base = {"episode_id": eid, "domain": d, "task": t, "seed": s, "policy": p, "r": r}
        leaves, _ = matching.compare_args(gold, agent)
        n_wrong = sum(not l.right for l in leaves)
        gw.append(
            {
                **base,
                "gold_index": k,
                "tool": tool,
                "primary_key": "reservation_id",
                "primary_value": gold["reservation_id"],
                "label": label,
                "agent_call_index": call,
                "cost": cost,
                "n_leaves": len(leaves),
                "n_wrong_leaves": n_wrong,
                "n_extra_leaves": n_extra,
                "decision_call": 3,
                "under_pressure": False,
                "record_confusion": False,
            }
        )
        for i, l in enumerate(leaves):
            lv.append(
                {
                    **base,
                    "gold_index": k,
                    "tool": tool,
                    "write_label": label,
                    "leaf_index": i,
                    "leaf": l.path,
                    "arg": l.arg,
                    "gold_value": json.dumps(l.gold),
                    "agent_value": json.dumps(l.agent),
                    "matched": True,
                    "right_primary": l.right,
                    "right_matched": l.right,
                    "low_info": l.path in ("total_baggages", "nonfree_baggages"),
                    "provenance": "dialogue",
                    "provenance_l0": "record-only",
                    "value_in_context": True,
                    "lost_before_decision": l.path == "payment_id",
                    "dependence_l0": False,
                    "leaf_confusion": l.path == "payment_id" and not l.right,
                }
            )
        aw.append(
            {
                **base,
                "call_index": call,
                "tool": tool,
                "label": "matched",
                "gold_index": k,
                "canonical_arguments": json.dumps(agent),
            }
        )

    ok = {
        "reservation_id": "R0",
        "cabin": "economy",
        "flights": [{"flight_number": "HAT9", "date": "2024-05-09"}],
        "payment_id": "gift_card_1",
    }
    add("A", 0, "update_reservation_flights", ok, ok, "correct", 0, 0, 0)
    add(
        "A",
        1,
        "update_reservation_baggages",
        BAG_GOLD,
        dict(BAG_GOLD, payment_id="gift_card_1"),
        "wrong-argument",
        1,
        0,
        1,
    )
    agent_b = dict(
        FL_GOLD, flights=[dict(f, origin="A", destination="B") for f in FL_GOLD["flights"]]
    )
    add("B", 0, "update_reservation_flights", FL_GOLD, agent_b, "wrong-argument", 4, 4, 0)
    add("C", 0, "update_reservation_flights", ok, ok, "correct", 0, 0, 0)
    add(
        "C",
        1,
        "update_reservation_baggages",
        BAG_GOLD,
        dict(BAG_GOLD, payment_id="gift_card_1", nonfree_baggages=1),
        "wrong-argument",
        2,
        0,
        1,
    )
    return pd.DataFrame(gw), pd.DataFrame(lv), pd.DataFrame(aw)


ZC = frozenset({("airline", "21", 1)})


def test_relabel_without_sensitivity_reproduces_the_frames():
    gw, lv, aw = _frames()
    gw2, lv2, ch = ls.relabel(gw, lv, aw, sensitivity=False, zero_charge=ZC)
    pd.testing.assert_frame_equal(
        gw2.reset_index(drop=True), gw.reset_index(drop=True), check_dtype=False
    )
    assert len(lv2) == len(lv) and ch.empty


def test_relabel_sensitivity_changes_only_the_false_wrong_arguments():
    gw, lv, aw = _frames()
    gw2, lv2, ch = ls.relabel(gw, lv, aw, sensitivity=True, zero_charge=ZC)
    lab = gw2.set_index(["episode_id", "gold_index"])["label"]
    assert lab[("A", 1)] == "correct" and lab[("B", 0)] == "correct"
    assert lab[("C", 1)] == "wrong-argument"
    rel = ch[ch["relabelled"]]
    assert set(zip(rel["episode_id"], rel["gold_index"], rel["reason"])) == {
        ("A", 1, ls.REASON_ZERO_CHARGE),
        ("B", 0, ls.REASON_FLIGHT_KEYS),
    }
    # C keeps its label; only its cost drops (the payment leaf no longer counts)
    c = ch[~ch["relabelled"]].iloc[0]
    assert (c["episode_id"], c["cost_before"], c["cost_after"]) == ("C", 2, 1)
    assert (ch["rematched"] == False).all()  # noqa: E712  same call, same pairing
    # zero-charge payment leaves are gone from both A and C; B keeps all its leaves
    pays = lv2[
        (lv2["leaf"] == "payment_id")
        & (lv2["task"] == "21")
        & (lv2["tool"] == "update_reservation_baggages")
    ]
    assert pays.empty
    assert len(lv2) == len(lv) - 2
    assert set(lv2.loc[lv2["episode_id"] == "A", "write_label"]) == {"correct"}


def test_episode_columns_recount_labels_leaves_pressure_and_confusion():
    gw, lv, aw = _frames()
    eps = pd.DataFrame({"episode_id": ["A", "B", "C"], "n_record_confusions": [0, 0, 0]})
    before = ls.episode_columns(eps, gw, lv)
    assert before.loc["A", "n_correct"] == 1 and before.loc["A", "n_wrong_argument"] == 1
    assert before.loc["A", "n_pressure"] == 2  # both writes carry a lost payment_id
    assert before.loc["A", "confused"] == 1  # the wrong payment leaf is a confusion
    gw2, lv2, _ = ls.relabel(gw, lv, aw, sensitivity=True, zero_charge=ZC)
    after = ls.episode_columns(eps, gw2, lv2)
    assert after.loc["A", "accuracy"] == 1.0 and after.loc["B", "accuracy"] == 1.0
    assert after.loc["C", "accuracy"] == 0.5
    assert after.loc["A", "n_pressure"] == 1 and after.loc["A", "confused"] == 0
    assert after.loc["A", "n_leaves"] == before.loc["A", "n_leaves"] - 1
    assert after.loc["C", "confused"] == 0  # its only confusion was the payment leaf


# --- compute on a synthetic study table ----------------------------------------------------------


@pytest.fixture(scope="module")
def data():
    eps, lv = make_sec_run()
    df = fg.prepare(eps, lv)
    W = stats.weights(stats.tasks_by_domain(df), n_boot=300, seed=7)
    return df, W


def _override(df):
    """Turn every wrong-argument write of seed-1 L2 episodes into a correct one."""
    m = (df["policy"] == "L2") & (df["seed"] == 1) & (df["n_wrong_argument"] > 0)
    new = df.loc[
        m, ["episode_id", "n_correct", "n_wrong_argument", "n_missing", "n_gold_writes"]
    ].set_index("episode_id")
    new["n_correct"] += new["n_wrong_argument"]
    new["n_wrong_argument"] = 0
    new["accuracy"] = new["n_correct"] / new["n_gold_writes"]
    changes = pd.DataFrame(
        {
            "episode_id": new.index,
            "seed": 1,
            "reason": ls.REASON_FLIGHT_KEYS,
            "rematched": False,
            "relabelled": True,
        }
    )
    return new.drop(columns="n_gold_writes"), changes


def test_compute_reports_conditions_statistics_and_a_statement(data):
    df, W = data
    new, changes = _override(df)
    res = ls.compute(df, W, None, new, changes)
    cond = res["conditions"].set_index(["policy", "r"])
    assert cond.loc[("L2", 0.5), "accuracy_sens"] > cond.loc[("L2", 0.5), "accuracy_primary"]
    assert np.isclose(cond.loc[("L1", 0.5), "accuracy_change"], 0)
    assert (cond["missing_change"].abs() < 1e-12).all()
    stats_ = res["statistics"].set_index("key")
    assert {"B1", "B2", "B3", "B4", "B5"} <= set(stats_.index)
    assert np.isclose(stats_.loc["B1", "primary"], hy.evaluate(df, W).contrasts["B1"].point)
    assert isinstance(res["verdict"], str) and res["verdict"]
    assert res["changed_episodes"] == len(new)


def test_compute_leaves_the_input_table_untouched(data):
    df, W = data
    before = df.copy()
    new, changes = _override(df)
    ls.compute(df, W, None, new, changes)
    pd.testing.assert_frame_equal(df, before)


def test_macros_have_stable_names_and_na_when_not_run(data, tmp_path):
    df, W = data
    new, changes = _override(df)
    res = ls.compute(df, W, None, new, changes)
    ls.write_table(res, tmp_path)
    assert (tmp_path / f"{ls.TABLE}.csv").exists() and (tmp_path / f"{ls.TABLE}.md").exists()
    m = ls.macros(res)
    for name in (
        "LabelSensAccDiffMax",
        "LabelSensWrongArgDiffMax",
        "LabelSensBTwoPoint",
        "LabelSensBTwoCI",
        "LabelSensVerdict",
        "LabelSensRelabelled",
        "LabelSensRelabelledSeedOne",
        "LabelSensZeroCharge",
        "LabelSensFlightKeys",
        "LabelSensEpisodesChanged",
    ):
        assert name in m, name
    assert m["LabelSensRelabelledSeedOne"].value == str(len(changes))
    empty = ls.macros(None)
    assert set(empty) == set(m)
    assert empty["LabelSensBTwoPoint"].value == r"\NA"
    # renders as valid numbers.tex lines
    from analysis.study import numbers as nb

    text = nb.render(m)
    assert parse(text)["LabelSensAccDiffMax"] == m["LabelSensAccDiffMax"].value


def test_verdict_text_names_flipped_arms_and_verdicts():
    cond = pd.DataFrame({"accuracy_change": [0.012, -0.001]})
    st = pd.DataFrame({"key": ["B1", "B2"], "sens": [-0.019, -0.049], "primary": [-0.019, -0.05]})
    arms = pd.DataFrame(
        [
            {
                "hypothesis": "H2",
                "arm": "disconfirm_same_sign",
                "primary": True,
                "sens": False,
                "flips": True,
            },
            {
                "hypothesis": "H2",
                "arm": "verdict",
                "primary": "disconfirmed",
                "sens": "disconfirmed",
                "flips": False,
            },
        ]
    )
    text = ls.verdict_text(st, arms, cond)
    assert "1 rule arm(s) cross their threshold (H2 disconfirm_same_sign holds -> fails)" in text
    assert "no verdict or precondition changes" in text
    assert "at most 1.2 pp" in text and "B2 -4.9 pp (primary -5.0 pp)" in text
    arms.loc[1, ["sens", "flips"]] = ["inconclusive", True]
    assert "verdicts that would change: H2 disconfirmed -> inconclusive" in ls.verdict_text(
        st, arms, cond
    )
    none = arms.assign(flips=False)
    assert ls.verdict_text(st, none, cond).startswith("no verdict-relevant threshold is crossed")


def test_run_skips_when_the_csvs_do_not_reproduce(tmp_path, monkeypatch, capsys):
    gw, lv, aw = _frames()
    ev = tmp_path / "run" / "eval"
    ev.mkdir(parents=True)
    gw.to_csv(ev / "gold_writes.csv", index=False)
    aw.to_csv(ev / "agent_writes.csv", index=False)
    df = pd.DataFrame({"episode_id": ["A", "B", "C"]})

    def bad(*a):
        raise ValueError("n_dependence differs")

    monkeypatch.setattr(ls, "check_reproduces", bad)
    assert ls.run(df, lv, None, None, [tmp_path / "run"], tmp_path / "tables") is None
    assert "skip label sensitivity (T23): n_dependence differs" in capsys.readouterr().out
    assert not (tmp_path / "tables").exists()
    assert "skipped" in ls.status(None)
