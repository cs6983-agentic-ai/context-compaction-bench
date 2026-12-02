"""analysis/study/h2_instruction.py: the post-hoc H2 sensitivity by the run-independent
instruction label (T24, fp4-35k.24) and the dialogue-echo diagnostics."""

import json

import pandas as pd
import pytest

from analysis.study import figures as fg
from analysis.study import h2_instruction as hi
from analysis.study import hypotheses as hy
from analysis.study import stats
from tests.test_exclusions import SCANNED
from tests.test_numbers import NA, parse
from tests.test_secondary import make_sec_run

# make_run's leaf layout (tests/test_figures.LAYOUT) with an instruction label per leaf:
# 0 record-only → tool; 1 dialogue → both; 2 (dialogue or record-only by the L0 run) → tool,
# so its dialogue cases are echoes; 3 low-information → user (never counted); 4 derived.
INSTR = {0: "tool", 1: "both", 2: "tool", 3: "user", 4: "derived"}


def make_instr_run(seed: int = 0):
    eps, lv = make_sec_run(seed)
    lv = lv.copy()
    lv["instruction_label"] = lv["leaf_index"].map(INSTR)
    return eps, lv


@pytest.fixture(scope="module")
def data():
    eps, lv = make_instr_run()
    df = fg.prepare(eps, lv)
    W = stats.weights(stats.tasks_by_domain(df), n_boot=300, seed=7)
    return df, lv, W


@pytest.fixture(scope="module")
def result_(data, tmp_path_factory):
    df, lv, W = data
    return hi.run(df, lv, W, tmp_path_factory.mktemp("tabs"), label="Primary (A2 applied).")


def _meta(df, lv):
    return lv.join(
        df.set_index("episode_id")[["domain", "task", "seed", "policy"]], on="episode_id"
    )


# --- mapping and per-episode columns -----------------------------------------------------------


def test_mapping_follows_the_prereg_strata():
    # PREREG §3: dialogue = a customer turn holds the value; record-only = only read-tool
    # outputs; derived leaves are dropped. "both" is dialogue (a customer can state it, and
    # the per-episode rule puts dialogue first); "tool" is record-only.
    assert hi.INSTRUCTION_STRATUM == {
        "user": "dialogue",
        "both": "dialogue",
        "tool": "record-only",
        "derived": None,
    }


def test_prepare_counts_high_info_leaves_by_instruction_stratum(data):
    df, lv, _ = data
    d, skipped = hi.prepare(df, lv)
    assert "instruction" not in skipped
    got = d.set_index("episode_id")
    h = lv[~lv["low_info"]]
    for suf, labels in (("rec", {"tool"}), ("dia", {"user", "both"})):
        part = h[h["instruction_label"].isin(labels)]
        n = part.groupby("episode_id").size().reindex(got.index).fillna(0)
        w = (~part["right_primary"]).groupby(part["episode_id"]).sum().reindex(got.index).fillna(0)
        assert (got[f"n_{suf}_instr"] == n).all()
        assert (got[f"wrong_{suf}_instr"] == w).all()
    # leaf 3 (low-info, "user") and leaf 4 (derived) never count: dia = leaf 1 only
    one = lv[(lv["leaf_index"] == 1)].groupby("episode_id").size().reindex(got.index).fillna(0)
    assert (got["n_dia_instr"] == one).all()


def test_prepare_skips_without_instruction_label(data):
    df, lv, _ = data
    d, skipped = hi.prepare(df, lv.drop(columns="instruction_label"))
    assert "instruction" in skipped and "n_rec_instr" not in d
    _, skipped = hi.prepare(df, None)
    assert "instruction" in skipped and "echo" in skipped


def test_instruction_row_equals_primary_when_labels_agree(data):
    """If the instruction label maps onto exactly the L0-run strata, T24's instruction row is
    the primary H2 statistic, bit for bit (same W, same ratio of sums)."""
    df, lv, W = data
    inverse = {"record-only": "tool", "dialogue": "both", "derived": "derived"}
    same = lv.assign(instruction_label=lv["provenance_l0"].map(inverse))
    t = hi.h2_table(*hi.prepare(df, same)[:1], W)
    for s in hi.H2_STATS:
        a = t[(t["variant"] == "primary") & (t["statistic"] == s)].reset_index(drop=True)
        b = t[(t["variant"] == "instruction") & (t["statistic"] == s)].reset_index(drop=True)
        pd.testing.assert_series_equal(a["point"], b["point"])
        pd.testing.assert_series_equal(a["ci_lo"], b["ci_lo"])


def test_primary_row_is_hypotheses_json(data, result_):
    df, _, W = data
    ev = hy.evaluate(df, W)
    t = result_["h2"]
    pooled = t[(t["variant"] == "primary") & (t["scope"] == "all") & (t["r"] == "pooled")]
    for s, key in (("e_rec", "e_rec"), ("e_dia", "e_dia"), ("I", "I")):
        row = pooled[pooled["statistic"] == s].iloc[0]
        e = ev.contrasts[key]
        assert row["point"] == pytest.approx(e.point, abs=1e-12)
        assert (row["ci_lo"], row["ci_hi"]) == pytest.approx((e.lo, e.hi), abs=1e-12)


def test_instruction_row_by_hand(data, result_):
    df, lv, W = data
    t = result_["h2"]
    row = t[
        (t["variant"] == "instruction")
        & (t["scope"] == "all")
        & (t["r"] == "pooled")
        & (t["statistic"] == "I")
    ].iloc[0]
    d, _ = hi.prepare(df, lv)
    pooled = fg.r_values(df)
    rate = {}
    for pol in ("L2", "L3"):
        m = d[(d["policy"] == pol) & d["r"].isin(pooled)]
        rate[pol] = {
            s: m[f"wrong_{s}_instr"].sum() / m[f"n_{s}_instr"].sum() for s in ("rec", "dia")
        }
    want = ((rate["L2"]["rec"] - rate["L3"]["rec"]) + (rate["L3"]["dia"] - rate["L2"]["dia"])) / 2
    assert row["point"] == pytest.approx(want)
    assert row["kind"] == "post-hoc sensitivity" and "no verdict" in row["note"]
    assert row["n_leaves_dia"] > 0 and row["n_leaves_rec"] > 0


def test_table_has_every_scope_and_r(result_):
    t = result_["h2"]
    assert set(t["variant"]) == {"primary", "instruction"}
    assert set(t["scope"]) == {"all", "airline", "retail"}
    assert set(t["r"]) == {"pooled", "0.3", "0.5", "0.7"}
    assert len(t) == 2 * 3 * 4 * 3


# --- echo diagnostics ----------------------------------------------------------------------------


def test_echo_counts_by_hand(data, result_):
    df, lv, _ = data
    e = result_["echo"].set_index("scope")
    m = _meta(df, lv)
    l0 = m[(m["policy"] == "L0") & ~m["low_info"]]
    dia = l0[l0["provenance_l0"] == "dialogue"]
    echo = dia[dia["instruction_label"] == "tool"]
    tool = l0[l0["instruction_label"] == "tool"]
    a = e.loc["all"]
    assert a["n_l0_dialogue"] == len(dia) and a["n_echo"] == len(echo)
    assert a["echo_share"] == pytest.approx(len(echo) / len(dia))
    assert a["n_tool"] == len(tool)
    assert a["tool_dialogue_share"] == pytest.approx(len(echo) / len(tool))
    ok = tool["write_label"] == "correct"
    assert a["tool_dialogue_share_correct"] == pytest.approx(
        (tool[ok]["provenance_l0"] == "dialogue").mean()
    )
    assert a["tool_dialogue_share_not_correct"] == pytest.approx(
        (tool[~ok]["provenance_l0"] == "dialogue").mean()
    )
    # per seed rows sum to the pooled counts
    seeds = [s for s in e.index if s.startswith("seed ")]
    assert sorted(seeds) == ["seed 1", "seed 2"]
    assert sum(e.loc[s, "n_echo"] for s in seeds) == a["n_echo"]


def test_label_agreements(data, result_):
    df, lv, _ = data
    a = result_["echo"].set_index("scope").loc["all"]
    m = _meta(df, lv)
    h = m[~m["low_info"]]
    nl0 = h[h["policy"] != "L0"]
    assert a["own_l0_agreement"] == pytest.approx(
        (nl0["provenance"] == nl0["provenance_l0"]).mean()
    )
    l0 = h[h["policy"] == "L0"]
    st = l0["instruction_label"].map(hi.INSTRUCTION_STRATUM)
    keep = st.notna() & (l0["provenance_l0"] != "derived")
    assert a["instr_l0_agreement"] == pytest.approx((st[keep] == l0["provenance_l0"][keep]).mean())


# --- tables, macros, CLI -----------------------------------------------------------------------


def test_tables_are_written_and_labelled_post_hoc(result_, tmp_path):
    hi.write_tables(result_, tmp_path, label="Primary (A2 applied).")
    for name in (hi.TABLE, hi.ECHO_TABLE):
        for ext in ("csv", "tex", "md"):
            assert (tmp_path / f"{name}.{ext}").exists()
    md = (tmp_path / f"{hi.TABLE}.md").read_text()
    assert "Post hoc" in md and "no verdict" in md and "Primary (A2 applied)" in md


def test_macros_names_values_and_na():
    from analysis.study import numbers as nb

    names = set(hi.macros(None))
    for n in (
        "HTwoInstrI",
        "HTwoInstrIPoint",
        "HTwoInstrICI",
        "HTwoInstrERecPoint",
        "HTwoInstrEDiaCI",
        "DialogueEchoShare",
        "DialogueEchoShareSeedOne",
        "DialogueEchoShareSeedThree",
        "OwnLZeroAgreement",
    ):
        assert n in names
    assert all(m.value == NA for m in hi.macros(None).values())
    assert all(nb._VALID.match(k) for k in names)


def test_macros_from_result(result_):
    m = hi.macros(result_)
    e = result_["echo"].set_index("scope")
    assert m["DialogueEchoShare"].value == f"{e.loc['all', 'echo_share'] * 100:.1f}"
    assert m["HTwoInstrI"].value == m["HTwoInstrIPoint"].value != NA
    keep = hi.macros(result_, "KeepAtwo")
    assert set(keep) == {"KeepAtwo" + k for k in m}


def test_status_is_json(result_):
    st = hi.status(result_)
    json.dumps(st, allow_nan=False)
    assert st["rows"] == len(result_["h2"])


def _cli(tmp_path, eps, lv, *extra):
    from analysis.study.__main__ import main

    run = tmp_path / "run"
    if not run.exists():
        (run / "eval").mkdir(parents=True)
        eps.to_csv(run / "eval" / "episodes.csv", index=False)
        lv.to_csv(run / "eval" / "leaves.csv", index=False)
    x = tmp_path / "exclusions.json"
    x.write_text(json.dumps({"a2_scanned_seeds": SCANNED, "exclusions": []}))
    return main(
        ["--run", str(run), "--n-boot", "60", "--exclusions", str(x), "--no-mc-error", *extra]
    )


def test_cli_writes_t24_macros_and_scope(tmp_path, capsys):
    eps, lv = make_instr_run()
    assert _cli(tmp_path, eps, lv) == 0
    out = tmp_path / "run" / "analysis"
    assert (out / "tables" / f"{hi.TABLE}.csv").exists()
    assert (out / "tables" / f"{hi.ECHO_TABLE}.csv").exists()
    scope = json.loads((out / "scope.json").read_text())
    assert scope["h2_instruction"]["rows"] > 0
    m = parse((out / "numbers.tex").read_text())
    assert m["HTwoInstrIPoint"] != NA and m["DialogueEchoShare"] != NA
    assert "H2 instruction-label sensitivity" in capsys.readouterr().out
