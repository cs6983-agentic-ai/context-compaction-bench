"""Compaction regime per episode from the traces (fp4-35k.7): overshoot, above-B, back-to-back
rounds, rule mix, stub rounds, protected units > r·B; T26 and its macros."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from analysis.study import numbers as nb
from analysis.study import regime as rg
from analysis.study import stats

# --- synthetic trace records ---------------------------------------------------------------------


def comp(
    call,
    rule,
    after,
    *,
    before=120,
    B=100,
    target=30,
    stub=False,
    hl=10,
    view_idx=(8, 9),
    summary=None,
    compacted=True,
):
    return {
        "kind": "compaction",
        "call": call,
        "event": {
            "round": call,
            "policy": "L2",
            "rule": rule,
            "B": B,
            "target": target,
            "tokens_before": before,
            "tokens_after": after,
            "overshoot": after > target,
            "dropped": [],
            "masked": [],
            "summarized": [],
            "stub": stub,
            "history_len": hl,
            "compacted": compacted,
        },
        "snapshot": {
            "history_len": hl,
            "view_idx": list(view_idx),
            "masked": {},
            "summary": summary,
        },
    }


def call(k):
    return {"kind": "model_call", "call": k, "history_len": 2 * k + 8}


META = {
    "kind": "meta",
    "episode_id": "airline_1_L2_r0.3_s1",
    "config": {"domain": "airline", "policy": "L2", "r": 0.3, "seed": 1},
}


def records(*comps, n_calls=8):
    out = [META]
    by_call = {c["call"]: c for c in comps}
    for k in range(1, n_calls + 1):
        if k in by_call:
            out.append(by_call[k])
        out.append(call(k))
    out.append({"kind": "end"})
    return out


def prot(tokens_by_hl, idx=(8, 9)):
    """protected(history_len) -> (tokens of the protected units, their indices)."""
    return lambda hl: (tokens_by_hl[hl], list(idx))


# --- rounds of one episode -----------------------------------------------------------------------


def test_round_rows_flags_overshoot_above_b_refire_and_stub():
    recs = records(
        comp(2, "mask", 25, hl=12),
        comp(4, "mask+truncate", 110, hl=16, stub=True),  # > B and > r·B
        comp(5, "truncate", 40, hl=18),  # the very next call
        comp(7, "mask", 20, hl=22),
    )
    rows = rg.round_rows(recs, prot({12: 10, 16: 105, 18: 35, 22: 5}))
    assert [r["call"] for r in rows] == [2, 4, 5, 7]
    assert [r["overshoot"] for r in rows] == [False, True, True, False]
    assert [r["above_b"] for r in rows] == [False, True, False, False]
    assert [r["refire"] for r in rows] == [False, False, True, False]
    assert [r["next_fire"] for r in rows] == [False, True, False, False]
    assert [r["later_fire"] for r in rows] == [True, True, True, False]
    assert [r["stub"] for r in rows] == [False, True, False, False]
    assert [r["protected_over"] for r in rows] == [False, True, True, False]


def test_round_rows_overshoot_is_tokens_after_above_target_not_the_logged_flag():
    c = comp(3, "truncate", 31, target=30)
    c["event"]["overshoot"] = False  # a disagreeing flag is an error, not ignored
    with pytest.raises(ValueError, match="overshoot"):
        rg.round_rows(records(c), prot({10: 31}))


def test_floor_counts_the_summary_block_and_view_floor_compares_indices():
    summary = "S" * 7
    recs = records(
        comp(3, "summarize", 40, target=30, view_idx=(8, 9), summary=summary),
        comp(6, "summarize+truncate", 40, target=30, hl=14, view_idx=(5, 8, 9), summary=summary),
    )
    rows = rg.round_rows(recs, prot({10: 25, 14: 25}), summary_tokens=len)
    assert [r["protected_over"] for r in rows] == [False, False]  # 25 <= 30
    assert [r["floor_over"] for r in rows] == [True, True]  # 25 + 7 > 30
    assert [r["view_floor"] for r in rows] == [True, False]  # (5, 8, 9) != (8, 9)
    assert [r["summary_tokens"] for r in rows] == [7, 7]


def test_round_rows_without_history_leave_protected_columns_empty():
    rows = rg.round_rows(records(comp(2, "mask", 50)), None)
    assert rows[0]["protected_tokens"] is None
    assert rows[0]["protected_over"] is None


def test_episode_counts():
    recs = records(
        comp(2, "mask", 25, hl=12),
        comp(4, "mask+truncate", 110, hl=16, stub=True),
        comp(5, "truncate", 40, hl=18),
        comp(7, "mask", 20, hl=22),
    )
    c = rg.episode_counts(rg.round_rows(recs, prot({12: 10, 16: 105, 18: 25, 22: 5})))
    assert c["n_rounds"] == 4 and c["n_noop"] == 0
    assert c["n_overshoot"] == 2 and c["n_above_b"] == 1
    assert c["n_refire"] == 1  # call 5 fired right after call 4
    assert c["n_overshoot_refired"] == 2  # both overshoots have a later round
    assert c["n_above_b_next"] == 1
    assert c["n_truncating"] == 2 and c["n_pure_mask"] == 2
    assert c["n_rule_mask"] == 2 and c["n_rule_mask_truncate"] == 1
    assert c["n_rule_truncate"] == 1 and c["n_rule_summarize"] == 0
    assert c["n_stub"] == 1
    assert c["n_protected_over"] == 1  # call 4 only (call 5: 25 <= 30)
    assert c["n_floor_over"] == 1
    assert c["first_fire_call"] == 2


def test_episode_counts_no_rounds():
    c = rg.episode_counts([])
    assert c["n_rounds"] == 0 and c["n_overshoot"] == 0
    assert pd.isna(c["first_fire_call"])


def test_first_fire_call_skips_noop_rounds():
    recs = records(comp(2, "none", 120, compacted=False), comp(3, "mask", 20))
    c = rg.episode_counts(rg.round_rows(recs, prot({10: 5})))
    assert c["n_rounds"] == 2 and c["n_noop"] == 1 and c["n_rule_none"] == 1
    assert c["first_fire_call"] == 3


def test_unknown_rule_is_an_error():
    with pytest.raises(ValueError, match="rule"):
        rg.episode_counts(rg.round_rows(records(comp(2, "fold", 20)), None))


# --- protected units -----------------------------------------------------------------------------


def test_protected_view_is_the_newest_unit_and_the_newest_tool_unit():
    tc = {"id": "a", "type": "function", "function": {"name": "f", "arguments": "{}"}}
    history = [
        {"role": "user", "content": "u1"},  # 0
        {"role": "assistant", "content": "", "tool_calls": [tc]},  # 1
        {"role": "tool", "tool_call_id": "a", "content": "RESULT"},  # 2
        {"role": "assistant", "content": "a3"},  # 3
        {"role": "user", "content": "u4"},  # 4
        {"role": "assistant", "content": "later"},  # 5 (after the round)
    ]
    count = lambda msgs: sum(len(m.get("content") or "") for m in msgs)  # noqa: E731
    tokens, idx = rg.protected_view(history, 5, count)
    assert idx == [1, 2, 4]
    assert tokens == len("RESULT") + len("u4")


# --- estimates over episodes ---------------------------------------------------------------------

TASKS = {"airline": ["1", "2", "3"], "retail": ["1", "2"]}


@pytest.fixture(scope="module")
def W():
    return stats.weights(TASKS, n_boot=300, seed=5)


def _df():
    rng = np.random.default_rng(0)
    rows = []
    for seed in (1, 2):
        for dom, tasks in TASKS.items():
            for t in tasks:
                rows.append(
                    dict(
                        episode_id=f"{dom}_{t}_L0_r1.0_s{seed}",
                        domain=dom,
                        task=t,
                        seed=seed,
                        policy="L0",
                        r=np.nan,
                        first_round_call=np.nan,
                        rounds=0,
                        noop_rounds=0,
                    )
                )
                for p in rg.POLICIES:
                    for r in (0.3, 0.5, 0.7):
                        rows.append(
                            dict(
                                episode_id=f"{dom}_{t}_{p}_r{r}_s{seed}",
                                domain=dom,
                                task=t,
                                seed=seed,
                                policy=p,
                                r=r,
                                first_round_call=2.0,
                                rounds=0,
                                noop_rounds=0,
                            )
                        )
    df = pd.DataFrame(rows)
    counts = []
    for e, p in zip(df["episode_id"], df["policy"]):
        if p == "L0":
            counts.append({"episode_id": e, **rg.episode_counts([])})
            continue
        n = int(rng.integers(2, 6))
        over = int(rng.integers(0, n + 1))
        c = {
            **rg.episode_counts([]),
            "episode_id": e,
            "n_rounds": n,
            "n_overshoot": over,
            "n_above_b": over // 2,
            "n_refire": over // 2,
            "n_truncating": over,
            "n_pure_mask": n - over if p == "L2" else 0,
            "n_stub": over // 2,
            "n_protected_over": over,
            "n_floor_over": over,
            "n_view_floor": over,
            "first_fire_call": 2,
        }
        counts.append(c)
    counts = pd.DataFrame(counts)
    df["rounds"] = df["episode_id"].map(counts.set_index("episode_id")["n_rounds"])
    return df, counts


def test_estimates_ratio_of_sums_with_task_bootstrap(W):
    df, counts = _df()
    d = rg.attach(df, counts)
    rows = {(x["domain"], x["policy"], x["r"]): x for x in rg.estimates(d, W)["rows"]}
    sub = d[(d["domain"] == "airline") & (d["policy"] == "L2") & (d["r"] == 0.3)]
    x = rows[("airline", "L2", "0.3")]
    assert x["n_rounds"] == sub["n_rounds"].sum()
    assert x["overshoot"] == pytest.approx(sub["n_overshoot"].sum() / sub["n_rounds"].sum())
    b = stats.boot_ratio(
        d[d["domain"] == "airline"],
        "n_overshoot",
        "n_rounds",
        stats.Cond("L2", 0.3),
        W.subset(["airline"]),
    )
    assert (x["overshoot_lo"], x["overshoot_hi"]) == pytest.approx(b.ci())
    pooled = d[(d["domain"] == "retail") & (d["policy"] != "L0")]
    y = rows[("retail", rg.POOLED, rg.ALL_R)]
    assert y["stub"] == pytest.approx(pooled["n_stub"].sum() / pooled["n_rounds"].sum())
    assert y["protected_over"] == pytest.approx(
        pooled["n_protected_over"].sum() / pooled["n_overshoot"].sum()
    )
    assert y["seeds"] == "1,2"
    assert len(rows) == 2 * 5 * 4


def test_by_seed_points(W):
    df, counts = _df()
    d = rg.attach(df, counts)
    got = {(x["seed"], x["domain"], x["policy"], x["r"]): x for x in rg.by_seed(d)}
    s2 = d[(d["seed"] == 2) & (d["domain"] == "airline") & (d["policy"] != "L0") & (d["r"] == 0.5)]
    x = got[(2, "airline", rg.POOLED, "0.5")]
    assert x["n_overshoot"] == s2["n_overshoot"].sum()
    assert x["overshoot"] == pytest.approx(s2["n_overshoot"].sum() / s2["n_rounds"].sum())


def test_first_fire_call_median_over_compacting_episodes():
    df, counts = _df()
    d = rg.attach(df, counts)
    assert rg.first_fire_median(d) == 2


def test_l0_median_tokens_since_visible_uses_t15_leaves():
    df = pd.DataFrame({"episode_id": ["e0", "e1", "e2"], "policy": ["L0", "L0", "L1"]})
    leaves = pd.DataFrame(
        {
            "episode_id": ["e0", "e0", "e0", "e1", "e1", "e2"],
            "low_info": [False, True, False, "False", False, False],
            "provenance_l0": ["tool", "tool", "derived", "user", "tool", "tool"],
            "tokens_since_visible_l0": [10, 999, 999, 30, np.nan, 999],
        }
    )
    # high-information, non-derived leaves of L0 episodes with a value: 10 and 30
    assert rg.l0_median_tokens_since_visible(df, leaves) == 20
    assert rg.l0_median_tokens_since_visible(df, None) is None


# --- outputs -------------------------------------------------------------------------------------

PAPER = (
    "AirlineOvershootRZeroPointThree",
    "AirlineOvershootRZeroPointFive",
    "AirlineOvershootRZeroPointSeven",
    "RetailOvershootMax",
    "AirlineMaskTruncShare",
    "RetailMaskPureShare",
    "AirlineMaskStubShare",
    "AirlineMaskStubShareRZeroPointThree",
    "RetailMaskStubShare",
    "FirstFireCall",
    "LZeroMedianTokensSinceVisible",
)


def _doc(W):
    df, counts = _df()
    d = rg.attach(df, counts)
    return rg.document(d, counts, None, W)


def test_macros_same_names_with_and_without_data(W):
    full, empty = rg.macros(_doc(W)), rg.macros(None)
    assert list(full) == list(empty)
    for name in PAPER:
        assert name in full
    assert all(m.value == nb.NA for m in empty.values())
    assert full["FirstFireCall"].value == "2"
    pre = rg.macros(None, "KeepAtwo")
    assert all(k.startswith("KeepAtwo") for k in pre)


def test_macro_values_are_the_table_points(W):
    doc = _doc(W)
    m = rg.macros(doc)
    rows = {(x["domain"], x["policy"], x["r"]): x for x in doc["estimates"]["rows"]}
    assert m["AirlineMaskTruncShare"].value == nb.pct(
        rows[("airline", "L2", rg.ALL_R)]["truncating"]
    )
    assert m["AirlineOvershootRZeroPointFive"].value == nb.pct(
        rows[("airline", rg.POOLED, "0.5")]["overshoot"]
    )
    assert m["RetailOvershootMax"].value == nb.pct(
        max(rows[("retail", rg.POOLED, r)]["overshoot"] for r in ("0.3", "0.5", "0.7"))
    )


def test_write_table_and_json(W, tmp_path):
    doc = _doc(W)
    paths = rg.write(doc, tmp_path, tmp_path / "tables")
    names = sorted(p.name for p in paths)
    assert names == sorted([rg.JSON, f"{rg.TABLE}.csv", f"{rg.TABLE}.tex", f"{rg.TABLE}.md"])
    t = pd.read_csv(tmp_path / "tables" / f"{rg.TABLE}.csv")
    assert len(t) == 40 and {"overshoot", "overshoot_lo", "overshoot_hi"} <= set(t.columns)
    assert rg.write(None, tmp_path, tmp_path / "tables") == []


def test_validation_compares_round_counts_and_first_call(W):
    df, counts = _df()
    v = rg.validation(counts, df)
    assert v["round_mismatch_episodes"] == 0
    assert v["first_call_mismatch_episodes"] == 0
    df.loc[df.index[1], "rounds"] += 1
    assert rg.validation(counts, df)["round_mismatch_episodes"] == 1
