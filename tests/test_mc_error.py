"""Monte Carlo error of every Holm-deciding p (PREREG §14 A4 Change 3; fp4-35k.9)."""

from __future__ import annotations

import json
import math

import pytest

from analysis.study import hypotheses as hy
from analysis.study import mc_error as mc
from analysis.study import numbers as nb
from analysis.study import stats
from tests.test_hypotheses import FOR, TBD, make_df
from tests.test_numbers import parse

NA = nb.NA
N_BOOT = 400
SEEDS = (1, 2, 3)


@pytest.fixture(scope="module")
def df():
    return make_df(FOR)


@pytest.fixture(scope="module")
def W():
    return stats.weights(TBD, n_boot=N_BOOT, seed=11)


@pytest.fixture(scope="module")
def ev(df, W):
    return hy.evaluate(df, W)


@pytest.fixture(scope="module")
def doc(df, W, ev):
    return mc.run(df, W, ev, seeds=SEEDS)


def test_deciding_keys_are_the_holm_p_each_rule_reads():
    assert mc.deciding() == [("H1a", "A2"), ("H1a", "E1"), ("H1b", "A7"), ("H2", "I"),
                             ("H3a", "B1"), ("H3a", "B2"), ("H3b", "B3"), ("H3b", "B4"),
                             ("H3b", "B5"), ("H4", "S"), ("H4", "E2")]


def test_mc_se_two_sided_scales_the_tail_count_se_by_the_holm_multiplier():
    # B2 at the registered seed: 8 of 2000 replicates >= 0, raw p = 2 * 9 / 2001, Holm x5
    raw = 2 * 9 / 2001
    got = mc.mc_se(5 * raw, raw, 2000, two_sided=True)
    assert got == pytest.approx(5 * math.sqrt(raw * (2 - raw) / 2000))
    assert 0.014 < got < 0.016


def test_mc_se_one_sided_capped_and_missing():
    assert mc.mc_se(0.02, 0.01, 2000, two_sided=False) == pytest.approx(
        2 * math.sqrt(0.01 * 0.99 / 2000))
    assert mc.mc_se(1.0, 0.4, 2000, two_sided=True) == 0.0     # Holm caps at 1: no local error
    assert mc.mc_se(None, None, 2000, two_sided=True) is None
    assert mc.mc_se(float("nan"), float("nan"), 2000, two_sided=True) is None


def test_reweight_changes_only_the_seed(W):
    W2 = mc.reweight(W, 2)
    want = stats.weights(TBD, n_boot=N_BOOT, seed=2)
    assert W2.key == want.key and (W2.matrix == want.matrix).all()
    assert W2.excluded == W.excluded and W2.expected == W.expected


def test_run_reuses_evaluate_per_seed(df, ev, doc):
    assert doc["n_boot"] == N_BOOT and doc["registered_seed"] == 11
    assert doc["mc_seeds"] == list(SEEDS)
    other = {s: hy.evaluate(df, stats.weights(TBD, n_boot=N_BOOT, seed=s)) for s in SEEDS}
    rows = {r["key"]: r for r in doc["contrasts"]}
    assert list(rows) == [k for _, k in mc.deciding()]
    for key, row in rows.items():
        e = ev.contrasts[key]
        assert row["p"] == e.p and row["p_raw"] == e.p_raw
        by_seed = [other[s].contrasts[key].p for s in SEEDS]
        assert row["p_by_seed"] == {str(s): p for s, p in zip(SEEDS, by_seed)}
        assert row["min"] == min(by_seed) and row["max"] == max(by_seed)
        alpha = 0.025 if key in ("E1", "E2") else 0.05
        assert row["alpha"] == alpha
        assert row["n_below"] == sum(p < alpha for p in [e.p, *by_seed])
        assert row["n_seeds"] == len(SEEDS) + 1
        assert row["n_below_mc"] == sum(p < alpha for p in by_seed)
        assert row["mc_se"] == mc.mc_se(e.p, e.p_raw, N_BOOT,
                                        two_sided=key not in ("E1", "E2"))


def test_run_leaves_the_registered_evaluation_alone(df, W):
    ev = hy.evaluate(df, W)
    before = json.dumps(hy.to_json(ev, boot=(W.n_boot, W.seed)))
    mc.run(df, W, ev, seeds=(1,))
    assert json.dumps(hy.to_json(ev, boot=(W.n_boot, W.seed))) == before


def test_run_without_an_evaluation_is_none(df, W):
    assert mc.run(df, W, None) is None


def test_write_table_and_json(tmp_path, doc):
    tabs = tmp_path / "tables"
    mc.write(doc, tmp_path, tabs)
    back = json.loads((tmp_path / "mc_error.json").read_text())
    assert back == json.loads(json.dumps(doc, allow_nan=False))
    t = (tabs / f"{mc.TABLE}.csv").read_text().splitlines()
    assert t[0].startswith("hypothesis,key,") and len(t) == 1 + len(mc.deciding())
    assert mc.TABLE == "T17_mc_error"
    md = (tabs / f"{mc.TABLE}.md").read_text()
    assert "B2" in md and "of 4" in md
    assert (tabs / f"{mc.TABLE}.tex").exists()


def test_write_none_writes_nothing(tmp_path):
    mc.write(None, tmp_path, tmp_path / "tables")
    assert not (tmp_path / "mc_error.json").exists()


def test_macros_match_the_paper_names(doc):
    m = mc.macros(doc)
    b2 = next(r for r in doc["contrasts"] if r["key"] == "B2")
    assert m["BTwoHolmSeedsBelow"].value == f"{b2['n_below']} of 4"
    assert m["BTwoHolmRange"].value == f"{nb.pval(b2['min'])}--{nb.pval(b2['max'])}"
    assert m["BTwoMCSE"].value == nb.pval(b2["mc_se"])
    assert m["MCBootSeeds"].value == "1--3"
    for _, k in mc.deciding():
        for suffix in ("HolmSeedsBelow", "HolmRange", "HolmMin", "HolmMax", "MCSE"):
            assert nb.macro_name(k, suffix) in m


def test_macros_na_and_prefix(doc):
    na = mc.macros(None)
    assert set(na) == set(mc.macros(doc))
    assert all(v.value == NA for v in na.values())
    pre = mc.macros(doc, prefix="KeepAtwo")
    assert set(pre) == {"KeepAtwo" + k for k in mc.macros(doc)}


def _write_hypothesis_run(tmp_path):
    df = make_df(FOR)
    df["episode_id"] = [f"e{i}" for i in range(len(df))]
    df["n_correct"] = (df["accuracy"].clip(0, 1) * 4).round().astype(int)
    df["n_wrong_argument"] = 0
    df["n_gold_writes"] = 4
    df["accuracy"] = df["n_correct"] / 4
    ev = tmp_path / "run" / "eval"
    ev.mkdir(parents=True)
    df.to_csv(ev / "episodes.csv", index=False)
    return tmp_path / "run"


def test_study_cli_writes_mc_error_by_default(tmp_path):
    from analysis.study.__main__ import main
    run, out = _write_hypothesis_run(tmp_path), tmp_path / "out"
    assert main(["--run", str(run), "--out", str(out), "--n-boot", "100"]) == 0
    doc = json.loads((out / "mc_error.json").read_text())
    hyp = json.loads((out / "hypotheses.json").read_text())
    assert doc["mc_seeds"] == list(range(1, 11)) and doc["registered_seed"] == 20261207
    b2 = next(r for r in doc["contrasts"] if r["key"] == "B2")
    assert b2["p"] == hyp["contrasts"]["B2"]["p"] and b2["n_seeds"] == 11
    assert (out / "tables" / f"{mc.TABLE}.csv").exists()
    m = parse((out / "numbers.tex").read_text())
    assert m["BTwoHolmSeedsBelow"].endswith("of 11")


def test_study_cli_no_mc_error_leaves_macros_na(tmp_path):
    from analysis.study.__main__ import main
    run, out = _write_hypothesis_run(tmp_path), tmp_path / "out"
    assert main(["--run", str(run), "--out", str(out), "--n-boot", "100",
                 "--no-mc-error"]) == 0
    assert not (out / "mc_error.json").exists()
    assert not (out / "tables" / f"{mc.TABLE}.csv").exists()
    m = parse((out / "numbers.tex").read_text())
    assert m["BTwoHolmSeedsBelow"] == NA and m["BTwoMCSE"] == NA
