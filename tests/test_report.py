"""analysis/study/report.py: the interim-results PDF built from present.make_all facts."""

import copy
import re

import pytest

from analysis.study import figures as fg
from analysis.study import present as pr
from analysis.study import report as rp
from analysis.study import stats
from tests.test_figures import make_run
from tests.test_present import VERDICTS


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    episodes, leaves = make_run()
    df = fg.prepare(episodes, leaves)
    W = stats.weights(stats.tasks_by_domain(df), n_boot=200, seed=5)
    figs = tmp_path_factory.mktemp("figs")
    facts = pr.make_all(df, W, figs, t1=fg.contrast_table(df, W), verdicts=VERDICTS,
                        planned=(1, 2))
    return facts, figs


def _seed2(facts):
    f = copy.deepcopy(facts)
    f.update(seeds=[2], seed_note="Seed 2 only; seed 1 pending.")
    return f


def _loss(f, points, his):
    for p, x, h in zip(fg.POLICIES, points, his):
        f["loss"][p] = {"point": x, "lo": x - 0.04, "hi": h}


# --- cover page --------------------------------------------------------------------------------

def test_cover_numbers_come_from_facts(built):
    facts, _ = built
    cover = rp.cover(facts)
    assert cover["title"] == "Memory compaction for LLM agents: results"
    assert cover["subtitle"] == f"Seeds 1 and 2 · {facts['n_episodes']:,} conversations"
    setup = " ".join(cover["setup"])
    assert "3 airline + 4 retail tasks" in setup and "30%, 50% or 70%" in setup
    assert cover["status"][0] == "All planned seeds are analysed"
    assert "the agent model as a customer-service agent" in setup        # no run.json model
    assert "amendments A1-A3 were made after data were seen" in setup
    assert rp.cover({**facts, "model": "Qwen3.5-9B"})["setup"][0].startswith("Agent: Qwen3.5-9B")
    s2 = rp.cover(_seed2(facts))
    assert s2["title"].endswith("interim results")
    assert s2["status"][0] == "Seed 1 still to come; ranges will narrow once it is in"


def test_key_findings_claims_follow_the_data(built):
    f = _seed2(built[0])
    _loss(f, [-0.100, -0.200, -0.050, -0.150], [-0.02, -0.03, -0.01, -0.04])
    f["tps_diff"] = {p: {"point": 2e4, "lo": -1e3, "hi": 5e4} for p in fg.POLICIES}
    f["verdicts"] = {"H1a": "inconclusive", "H1b": "disconfirmed", "H2": "inconclusive",
                     "H3a": "inconclusive", "H3b": "inconclusive", "H4": "inconclusive"}
    got = rp.key_findings(f)
    assert got == ["Exploratory: every policy loses <b>5 to 20 points</b> of accuracy compared "
                   "with full history (unadjusted 95% ranges)",
                   "Exploratory: shrinking memory <b>does not save tokens</b> per solved task",
                   "Hypotheses: <b>one disconfirmed (H1b)</b>, five not yet decided"]
    _loss(f, [-0.100, -0.200, -0.050, 0.01], [-0.02, -0.03, -0.01, 0.05])
    f["tps_diff"]["L1"] = {"point": -2e4, "lo": -4e4, "hi": -1e4}
    got = rp.key_findings(f)
    assert got[0] == "Exploratory: change in accuracy vs full history: truncation -10.0, " \
                     "masking -20.0, summarization -5.0, hybrid +1.0 points"
    assert not any("matters much less" in g for g in got)       # point estimates only (§4.3)
    assert "Exploratory: truncation costs fewer tokens per solved task than full history" in got


# --- figure pages ------------------------------------------------------------------------------

def test_loss_bullets(built):
    f = copy.deepcopy(built[0])
    f["l0_accuracy"] = 0.500
    _loss(f, [-0.100, -0.200, -0.050, -0.150], [-0.02, -0.03, -0.01, -0.04])
    b = rp.page_bullets(f)["P1"]
    assert b.pop(0) == rp.EXPLORATORY_BULLET
    assert b[0] == "Change vs full history (50.0%): truncation -10.0, masking -20.0, " \
                   "summarization -5.0, hybrid -15.0 points"
    assert b[1] == "All four losses are clear (95% ranges exclude zero); the four ranges overlap"
    _loss(f, [-0.100, -0.200, -0.050, -0.01], [-0.02, -0.03, -0.01, 0.02])
    assert rp.page_bullets(f)["P1"][2] == "3 of 4 losses are clear (95% range excludes zero)"


def test_cost_bullets(built):
    f = copy.deepcopy(built[0])
    f["tps"] = {"L0": 100e3, "L1": 110e3, "L2": 120e3, "L3": 130e3, "L4": 140e3}
    f["tps_diff"] = {p: {"point": 2e4, "lo": -1e3 if p == "L1" else 1e3, "hi": 5e4}
                     for p in fg.POLICIES}
    b = rp.page_bullets(f)["P2"]
    assert b.pop(0) == rp.EXPLORATORY_BULLET
    assert b[0] == "Tokens per solved task: full history 100k; the four policies 110k to 140k"
    assert b[1] == "Every policy uses more tokens per solved task than full history " \
                   "(not yet clear for truncation)"


def test_by_r_bullets(built):
    f = copy.deepcopy(built[0])
    f.update(by_r_narrows=True, rs=[0.3, 0.5, 0.7])
    f["by_r"] = [{"policy": "L1", "r": 0.7, "point": -0.020, "lo": -0.06, "hi": 0.02}]
    f["by_r_close"] = ["truncation at 70%"]
    b = rp.page_bullets(f)["P3"]
    assert b.pop(0) == rp.EXPLORATORY_BULLET
    assert b == ["Every policy does better at 70% kept than at 30%",
                 "Closest to full history: truncation at 70% (-2.0 points; range includes zero)"]
    f.update(by_r_narrows=False, by_r_close=[])
    assert rp.page_bullets(f)["P3"][1:] == [
        "Not every policy does better at 70% kept than at 30%",
        "No setting comes close to full history (every range is below zero)"]


def test_failure_bullets(built):
    f = copy.deepcopy(built[0])
    f["missing_diff"] = dict(zip(fg.POLICIES, [0.20, 0.15, 0.10, 0.25]))
    f["wrong_diff"] = dict(zip(fg.POLICIES, [0.05, 0.02, 0.01, -0.01]))
    f["mix"] = [{"scope": d, "policy": p, "correct": c}
                for d, cs in (("airline", [0.50, 0.30, 0.35, 0.40, 0.45]),
                              ("retail", [0.60, 0.55, 0.50, 0.58, 0.52]))
                for p, c in zip(("L0", *fg.POLICIES), cs)]
    b = rp.page_bullets(f)["P4"]
    assert b.pop(0) == rp.EXPLORATORY_BULLET
    assert b[0] == '"Never done" changes by +10 to +25 points; "wrong details" by -1 to +5'
    assert b[1] == "Airline is hit hardest: done right falls from 50% to 30-45%"
    f["wrong_diff"]["L4"] = 0.01
    assert rp.page_bullets(f)["P4"][1] == '"Never done" grows by 10 to 25 points; ' \
                                          '"wrong details" by 1 to 5'


def test_hypothesis_table(built):
    f = copy.deepcopy(built[0])
    f["verdicts"]["H2"] = "disconfirmed"
    rows = rp.hypothesis_table(f)
    assert [r[0] for r in rows] == ["H1a", "H1b", "H2", "H3a", "H3b", "H4"]
    h2 = dict((r[0], r) for r in rows)["H2"]
    i = [s for s in f["scorecard"] if s["id"] == "A9"][0]["point"] * 100
    assert h2[2] == f"Crossover {i:+.1f} points (needed 5+)"
    assert h2[3] == "Disconfirmed"
    h1a = dict((r[0], r) for r in rows)["H1a"]
    assert "masking 50% more expensive" in h1a[2]         # rho = 1.50 from the verdict doc


def test_h2_bullets(built):
    f = copy.deepcopy(built[0])
    f["h2"]["strata"] = [
        {"policy": "L2", "stratum": "dialogue", "point": 0.50},
        {"policy": "L2", "stratum": "record-only", "point": 0.40},
        {"policy": "L3", "stratum": "dialogue", "point": 0.30},
        {"policy": "L3", "stratum": "record-only", "point": 0.20}]
    b = rp.page_bullets(f)["P6"]
    assert b[1] == "Found: masking errs more on <b>both</b> kinds of fact"
    f["h2"]["strata"][2]["point"] = 0.60
    assert rp.page_bullets(f)["P6"][1] == "Found: the two policies err on different kinds of fact"


# --- PDF ---------------------------------------------------------------------------------------

def _pages(pdf: bytes) -> int:
    return len(re.findall(rb"/Type /Page\b(?!s)", pdf))


def test_build_pdf_pages_and_determinism(built, tmp_path):
    facts, figs = built
    a = rp.build(tmp_path / "a.pdf", figs, facts)
    b = rp.build(tmp_path / "b.pdf", figs, facts)
    data = a.read_bytes()
    assert data.startswith(b"%PDF") and _pages(data) == 7
    assert data == b.read_bytes()


def test_build_pdf_without_hypothesis_figures(built, tmp_path):
    facts, figs = built
    f = {k: v for k, v in facts.items() if k not in ("verdicts", "scorecard", "h2")}
    f["titles"] = {k: v for k, v in facts["titles"].items() if k in ("P1", "P2", "P3", "P4")}
    assert _pages(rp.build(tmp_path / "c.pdf", figs, f).read_bytes()) == 5


def test_text_is_encodable_in_the_pdf_font(built):
    for s in rp.all_text(built[0]):
        rp.ascii_safe(s).encode("cp1252")
    assert rp.ascii_safe("A − B ≥ 5 · ok") == "A - B >= 5 · ok"


def test_page_headings_are_section_names_not_the_figure_titles(built):
    facts, _ = built
    assert rp.headings(facts) == ["1. Accuracy vs full history", "2. Cost per solved task",
                                  "3. How much memory is kept", "4. What went wrong",
                                  "5. Hypotheses", "6. H2 in detail"]
    f = {**facts, "titles": {k: v for k, v in facts["titles"].items() if k != "P2"}}
    assert rp.headings(f)[1] == "2. How much memory is kept"


def test_unbounded_ranges_are_never_clear(built):
    """A range with no finite bound (e.g. tokens per success when a replicate has no success)
    is stored as null in the strict-JSON facts; it must count as 'not clear', not crash."""
    f = copy.deepcopy(built[0])
    _loss(f, [-0.100, -0.200, -0.050, -0.150], [-0.02, -0.03, -0.01, -0.04])
    f["loss"]["L4"]["hi"] = None
    f["tps_diff"] = {p: {"point": 2e4, "lo": None, "hi": None} for p in fg.POLICIES}
    f["tps_diff"]["L2"]["point"] = None
    f["by_r"] = [{"policy": "L1", "r": 0.7, "point": -0.020, "lo": None, "hi": None}]
    got = rp.key_findings(f)
    assert got[0].startswith("Exploratory: change in accuracy vs full history")
    assert not any("tokens" in g for g in got)
    b = rp.page_bullets(f)
    assert b["P1"][2] == "3 of 4 losses are clear (95% range excludes zero)"
    assert b["P2"][2] == "No clear difference in tokens per solved task from full history"
    for s in rp.all_text(f):
        rp.ascii_safe(s).encode("cp1252")


def test_h2_bullets_with_a_missing_stratum(built):
    f = copy.deepcopy(built[0])
    f["h2"]["strata"] = [r for r in f["h2"]["strata"]
                         if (r["policy"], r["stratum"]) != ("L3", "dialogue")]
    assert rp.page_bullets(f)["P6"][1] == "Found: not every stratum has data yet"
    f["h2"]["I"]["point"] = None
    assert rp.page_bullets(f)["P6"][2] == "Crossover: not estimable yet (predicted 5+)"
