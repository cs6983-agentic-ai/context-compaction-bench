"""Tests for analysis/study/figures.py and the analysis CLI (spec §6.11, plan P6c)."""

import numpy as np
import pandas as pd
import pytest

from analysis.study import figures as fg
from analysis.study import stats


# --- Task 1: writers and deterministic figures -------------------------------------------------

def _table():
    return pd.DataFrame({"id": ["A_1", "B|2"], "value": [0.12345, float("inf")],
                         "note": ["50% & #1", ""]})


def test_write_table_writes_three_formats(tmp_path):
    paths = fg.write_table(_table(), tmp_path, "T0_demo", caption="Demo table")
    assert sorted(p.name for p in paths) == ["T0_demo.csv", "T0_demo.md", "T0_demo.tex"]
    back = pd.read_csv(tmp_path / "T0_demo.csv", keep_default_na=False)
    assert back["value"].iloc[0] == pytest.approx(0.12345)
    assert back["id"].tolist() == ["A_1", "B|2"]


def test_write_table_latex_is_escaped_booktabs(tmp_path):
    fg.write_table(_table(), tmp_path, "T0_demo", caption="Demo_table")
    tex = (tmp_path / "T0_demo.tex").read_text()
    for token in (r"\toprule", r"\midrule", r"\bottomrule", r"A\_1", r"50\% \& \#1",
                  r"\caption{Demo\_table}", r"\label{tab:T0_demo}"):
        assert token in tex


def test_write_table_markdown_escapes_pipes(tmp_path):
    fg.write_table(_table(), tmp_path, "T0_demo")
    md = (tmp_path / "T0_demo.md").read_text().splitlines()
    assert md[0].startswith("| id | value | note |")
    assert set(md[1].replace("|", "").replace(" ", "")) <= {"-", ":"}
    assert r"B\|2" in md[3]


def test_write_table_formatted_view(tmp_path):
    """tex/md may show a formatted view while the CSV keeps raw numbers."""
    raw = pd.DataFrame({"x": [0.5]})
    shown = pd.DataFrame({"x (%)": ["50.0"]})
    fg.write_table(raw, tmp_path, "T0_fmt", display=shown)
    assert "50.0" in (tmp_path / "T0_fmt.md").read_text()
    assert pd.read_csv(tmp_path / "T0_fmt.csv")["x"].iloc[0] == 0.5


def _demo_figure():
    fig, ax = fg.new_figure(1)
    ax[0].plot([0.3, 0.5, 0.7], [0.4, 0.5, 0.6], **fg.policy_style("L2"))
    ax[0].set_xlabel("r")
    return fig


def test_save_figure_png_pdf_deterministic(tmp_path):
    a = fg.save_figure(_demo_figure(), tmp_path / "a", "F0")
    b = fg.save_figure(_demo_figure(), tmp_path / "b", "F0")
    assert sorted(p.name for p in a) == ["F0.pdf", "F0.png"]
    for pa, pb in zip(sorted(a), sorted(b)):
        assert pa.read_bytes() == pb.read_bytes()
    assert b"CreationDate" not in (tmp_path / "a" / "F0.pdf").read_bytes()


def test_policy_styles_distinct_without_colour():
    styles = [fg.policy_style(p) for p in fg.POLICIES]
    assert len({s["marker"] for s in styles}) == 4
    assert len({s["linestyle"] for s in styles}) == 4
    assert len({s["color"] for s in styles}) == 4


def test_palette_is_okabe_ito_with_one_marker_per_policy():
    """One colour + marker per policy across every figure (validated for CVD with the
    dataviz checker; identity also carried by marker and direct label)."""
    assert fg.COLORS == {"L0": "#595959", "L1": "#D55E00", "L2": "#0072B2", "L3": "#009E73",
                         "L4": "#CC79A7"}
    assert fg.MARKERS == {"L0": "s", "L1": "o", "L2": "^", "L3": "D", "L4": "v"}
    assert fg.SHORT == {"L0": "Full history", "L1": "Truncation", "L2": "Masking",
                        "L3": "Summarization", "L4": "Hybrid"}
    for p in fg.POLICIES:
        st = fg.policy_style(p)
        assert (st["color"], st["marker"]) == (fg.COLORS[p], fg.MARKERS[p])
    assert fg.L0_COLOR == fg.COLORS["L0"]


# --- synthetic run fixture ---------------------------------------------------------------------

DOMAINS = {"airline": ["0", "3", "7"], "retail": ["12", "40", "57", "88"]}
RS = (0.3, 0.5, 0.7)
SEEDS = (1, 2)
CONDS = [("L0", np.nan)] + [(p, r) for p in fg.POLICIES for r in RS]
ACC = {"L0": lambda r: 0.78, "L1": lambda r: 0.30 + 0.55 * r, "L2": lambda r: 0.55 + 0.25 * r,
       "L3": lambda r: 0.60 + 0.15 * r, "L4": lambda r: 0.62 + 0.20 * r}
P_MISSING = {"L0": 0.3, "L1": 0.7, "L2": 0.25, "L3": 0.6, "L4": 0.35}
COST = {"L0": 1.0, "L1": 0.55, "L2": 0.6, "L3": 0.85, "L4": 0.7}
# Leaf layout of every gold write: (low_info, provenance_l0); leaf 2's label depends on what the
# customer said in the L0 run of that (task, seed).
LAYOUT = [(False, "record-only"), (False, "dialogue"), (False, None), (True, "record-only"),
          (False, "derived")]


def make_run(seed: int = 0):
    """A small, realistic run: (episodes.csv frame, leaves.csv frame) with planted effects.

    2 domains (3 + 4 tasks), 13 conditions, 2 seeds = 182 episodes. L1 loses accuracy at low r;
    L1 and L3 fail more often by missing writes; L2's wrong arguments hit record-only leaves, L3's
    hit dialogue leaves (a crossover); L3 has more same-customer confusion; compaction saves tokens.
    """
    rng = np.random.default_rng(seed)
    eps, leaves = [], []
    for dom, tasks in DOMAINS.items():
        for t in tasks:
            n_gold = 1 + int(t) % 3
            ease = rng.uniform(-0.12, 0.12)
            base_tokens = (18_000 if dom == "airline" else 55_000) * (1 + 0.3 * n_gold)
            for s in SEEDS:
                said = "dialogue" if (int(t) + s) % 2 else "record-only"
                for pol, r in CONDS:
                    rr = 1.0 if np.isnan(r) else r
                    eid = f"{dom}_{t}_{pol}" + ("" if np.isnan(r) else f"_r{r}") + f"_s{s}"
                    labels = []
                    for _ in range(n_gold):
                        if rng.random() < np.clip(ACC[pol](rr) + ease, 0.05, 0.97):
                            labels.append("correct")
                        elif rng.random() < P_MISSING[pol]:
                            labels.append("missing")
                        else:
                            labels.append("wrong-argument")
                    for g, lab in enumerate(labels):
                        bad = {"L2": 0, "L3": 1}.get(pol, int(rng.integers(0, 3)))
                        for k, (low, prov) in enumerate(LAYOUT):
                            right = lab == "correct" or (lab == "wrong-argument" and k != bad)
                            leaves.append({"episode_id": eid, "gold_index": g, "leaf_index": k,
                                           "write_label": lab, "right_primary": right,
                                           "low_info": low, "provenance_l0": prov or said})
                    n_ok = labels.count("correct")
                    eps.append({
                        "episode_id": eid, "domain": dom, "task": t, "seed": s, "policy": pol,
                        "r": r, "n_gold_writes": n_gold, "n_correct": n_ok,
                        "n_wrong_argument": labels.count("wrong-argument"),
                        "n_missing": labels.count("missing"),
                        "success": int(n_ok == n_gold and rng.random() < 0.9),
                        "agent_tokens": int(base_tokens * COST[pol] * (0.85 + 0.3 * rr)
                                            * rng.lognormal(0, 0.15)),
                        "confused": int(rng.random() < (0.25 if pol == "L3" else 0.06)),
                    })
    return pd.DataFrame(eps), pd.DataFrame(leaves)


@pytest.fixture(scope="module")
def run():
    episodes, leaves = make_run()
    df = fg.prepare(episodes, leaves)
    W = stats.weights(stats.tasks_by_domain(df), n_boot=300, seed=11)
    return df, W, episodes, leaves


def test_fixture_shape():
    episodes, leaves = make_run()
    assert len(episodes) == 7 * 13 * 2
    assert set(leaves["episode_id"]) <= set(episodes["episode_id"])


# --- Task 2: prepare and condition estimates ---------------------------------------------------

def test_prepare_requires_columns():
    episodes, leaves = make_run()
    with pytest.raises(KeyError, match="agent_tokens"):
        fg.prepare(episodes.drop(columns="agent_tokens"))
    with pytest.raises(KeyError, match="provenance_l0"):
        fg.prepare(episodes, leaves.drop(columns="provenance_l0"))


def test_prepare_derives_accuracy_and_types():
    episodes, _ = make_run()
    csv_like = episodes.astype({"task": int})  # read_csv would parse task ids as int
    df = fg.prepare(csv_like)
    assert df["task"].map(type).eq(str).all()
    assert np.allclose(df["accuracy"], episodes["n_correct"] / episodes["n_gold_writes"])
    assert df.loc[df["policy"] == "L0", "r"].isna().all()


def test_prepare_l0_r_is_nan_whatever_the_csv_holds(tmp_path):
    """run_eval writes r = "" for L0; a table naming L0 with r = 1.0 (D21's episode ids) is
    normalized too, so Cond("L0") always finds it. L1-L4 without r is an error."""
    episodes, _ = make_run()
    episodes.to_csv(tmp_path / "e.csv", index=False)
    text = (tmp_path / "e.csv").read_text()
    back = pd.read_csv(tmp_path / "e.csv", dtype={"task": str})
    assert back.loc[back["policy"] == "L0", "r"].isna().all() and ",L0,," in text
    as_one = episodes.copy()
    as_one.loc[as_one["policy"] == "L0", "r"] = 1.0
    for table in (back, as_one):
        df = fg.prepare(table)
        assert df.loc[df["policy"] == "L0", "r"].isna().all()
        W = stats.weights(stats.tasks_by_domain(df), n_boot=20, seed=1)
        assert np.isfinite(stats.boot_mean(df, "accuracy", "L0", W).point)
        assert fg.conditions(df)[0] == stats.Cond("L0")
    from analysis.study import gee
    assert gee.cond_label("L0", float("nan")) == "L0" and gee.cond_label("L0", 1.0) == "L0"
    bad = episodes.copy()
    bad.loc[bad["policy"] == "L2", "r"] = np.nan
    with pytest.raises(ValueError, match="r"):
        fg.prepare(bad)


def test_prepare_stratum_counts_from_leaves():
    episodes, leaves = make_run()
    as_text = leaves.astype({"right_primary": str, "low_info": str})  # "True"/"False" from CSV
    df = fg.prepare(episodes, as_text).set_index("episode_id")
    hi = leaves[~leaves["low_info"]]
    for prov, suf in (("record-only", "rec"), ("dialogue", "dia")):
        part = hi[hi["provenance_l0"] == prov].groupby("episode_id")
        n = part.size().reindex(df.index, fill_value=0)
        wrong = part["right_primary"].apply(lambda x: int((~x).sum())).reindex(df.index,
                                                                               fill_value=0)
        assert (df[f"n_leaves_{suf}"] == n).all()
        assert (df[f"n_wrong_{suf}"] == wrong).all()


def test_condition_estimates_equal_stats(run):
    df, W, *_ = run
    est = fg.condition_estimates(df, W, "accuracy")
    assert len(est) == 13 * 3
    row = est[(est["scope"] == "all") & (est["policy"] == "L2") & np.isclose(est["r"], 0.5)]
    b = stats.boot_mean(df, "accuracy", ("L2", 0.5), W)
    assert row["point"].item() == b.point
    assert (row["ci_lo"].item(), row["ci_hi"].item()) == b.ci()
    l0 = est[(est["scope"] == "retail") & (est["policy"] == "L0")]
    b0 = stats.boot_mean(df[df["domain"] == "retail"], "accuracy", "L0", W.subset(["retail"]))
    assert l0["point"].item() == b0.point and l0["ci_lo"].item() == b0.ci()[0]
    tps = fg.condition_estimates(df, W, "tps", scopes=("all",))
    bt = stats.boot_ratio(df, "agent_tokens", "success", ("L3", 0.3), W)
    assert tps.query("policy == 'L3' and r == 0.3")["point"].item() == bt.point


def test_condition_estimates_skip_missing_cell(run):
    df, W, *_ = run
    cut = df[~((df["policy"] == "L4") & np.isclose(df["r"], 0.7))]
    est = fg.condition_estimates(cut, W, "accuracy", scopes=("all",))
    assert len(est) == 12
    assert not ((est["policy"] == "L4") & np.isclose(est["r"], 0.7)).any()


def test_figure_frame_keeps_complete_seeds(run):
    df, *_ = run
    partial = df[(df["seed"] == 1) | df["policy"].isin(["L0"])]  # seed 2 has only L0
    assert sorted(fg.figure_frame(partial)["seed"].unique()) == [1]
    assert sorted(fg.figure_frame(df)["seed"].unique()) == [1, 2]


# --- Task 3: F1 and F7 -------------------------------------------------------------------------

def _files(out, name):
    return sorted(p.name for p in out.glob(f"{name}.*"))


def test_f1_accuracy_files_and_numbers(run, tmp_path):
    df, W, *_ = run
    est = fg.fig_accuracy(df, W, tmp_path)
    assert _files(tmp_path, "F1_accuracy_vs_r") == [f"F1_accuracy_vs_r.{e}" for e in
                                                    ("csv", "pdf", "png")]
    assert len(est) == 13 * 3
    back = pd.read_csv(tmp_path / "F1_accuracy_vs_r.csv")
    assert np.allclose(back["point"], est["point"]) and np.allclose(back["ci_hi"], est["ci_hi"])
    b = stats.boot_mean(df, "accuracy", ("L1", 0.3), W)
    row = est.query("scope == 'all' and policy == 'L1' and r == 0.3")
    assert row["point"].item() == b.point and row["ci_lo"].item() == b.ci()[0]


def test_f7_tokens_per_success_with_infinite_ci(run, tmp_path):
    df, W, *_ = run
    cut = df.copy()
    sel = (cut["policy"] == "L1") & np.isclose(cut["r"], 0.3) & (cut["domain"] == "airline")
    keep = cut.index[sel][:1]                 # one successful episode left in this cell
    cut.loc[sel, "success"] = 0
    cut.loc[keep, "success"] = 1
    est = fg.fig_tokens_per_success(cut, W, tmp_path)
    assert _files(tmp_path, "F7_tokens_per_success") == [
        f"F7_tokens_per_success.{e}" for e in ("csv", "pdf", "png")]
    row = est.query("scope == 'airline' and policy == 'L1' and r == 0.3")
    assert np.isinf(row["ci_hi"].item())
    bt = stats.boot_ratio(cut, "agent_tokens", "success", ("L4", 0.5), W)
    assert est.query("scope == 'all' and policy == 'L4' and r == 0.5")["point"].item() == bt.point


def test_f7_cell_with_zero_successes_is_an_off_scale_marker(run, tmp_path):
    """A cell with no success has tokens per success = inf: F7 still renders, the CSV keeps
    inf, and the plot shows an open marker at the axis top with a note."""
    df, W, *_ = run
    cut = df.copy()
    sel = (cut["policy"] == "L3") & np.isclose(cut["r"], 0.3) & (cut["domain"] == "retail")
    cut.loc[sel, "success"] = 0
    est = fg.fig_tokens_per_success(cut, W, tmp_path)
    row = est.query("scope == 'retail' and policy == 'L3' and r == 0.3")
    assert np.isinf(row["point"].item())
    back = pd.read_csv(tmp_path / "F7_tokens_per_success.csv")
    assert np.isinf(back.query("scope == 'retail' and policy == 'L3' and r == 0.3")["point"]
                    .item())
    assert (tmp_path / "F7_tokens_per_success.png").exists()
    fig, axes = fg.new_figure(1)
    fg._policy_r_panel(axes[0], row.assign(scope="retail"), 1e-3)
    texts = [t.get_text() for t in axes[0].texts]
    assert any("no success" in t for t in texts)


def test_figures_use_complete_seeds_only(run, tmp_path):
    df, W, *_ = run
    g3 = df[(df["seed"] == 1) | ((df["policy"] == "L0")
                                 | ((df["policy"].isin(["L2", "L3"])) & np.isclose(df["r"], 0.5)))]
    est = fg.fig_accuracy(g3, W, tmp_path)
    b = stats.boot_mean(g3[g3["seed"] == 1], "accuracy", ("L2", 0.5), W)
    assert est.query("scope == 'all' and policy == 'L2' and r == 0.5")["point"].item() == b.point


# --- Task 4: F3 and F5 -------------------------------------------------------------------------

def test_f3_provenance_crossover(run, tmp_path):
    df, W, *_ = run
    est = fg.fig_provenance(df, W, tmp_path)
    assert _files(tmp_path, "F3_provenance_crossover") == [
        f"F3_provenance_crossover.{e}" for e in ("csv", "pdf", "png")]
    assert len(est) == 4 * 3 * 2
    assert set(est["panel"]) == {"r-pooled", "r = 0.3", "r = 0.5", "r = 0.7"}
    b = stats.boot_ratio(df, "n_wrong_rec", "n_leaves_rec", stats.Cond("L2", RS), W)
    row = est.query("panel == 'r-pooled' and policy == 'L2' and stratum == 'record-only'")
    assert row["point"].item() == b.point and row["ci_hi"].item() == b.ci()[1]
    b = stats.boot_ratio(df, "n_wrong_dia", "n_leaves_dia", ("L3", 0.5), W)
    row = est.query("panel == 'r = 0.5' and policy == 'L3' and stratum == 'dialogue'")
    assert row["point"].item() == b.point
    # planted crossover: L2 worse on record-only, L3 worse on dialogue
    pooled = est[est["panel"] == "r-pooled"].set_index(["policy", "stratum"])["point"]
    assert pooled["L2", "record-only"] > pooled["L3", "record-only"]
    assert pooled["L3", "dialogue"] > pooled["L2", "dialogue"]


def test_f3_needs_leaf_columns(run, tmp_path):
    _, W, episodes, _ = run
    with pytest.raises(KeyError):
        fg.fig_provenance(fg.prepare(episodes), W, tmp_path)


def test_f5_failure_types(run, tmp_path):
    df, W, *_ = run
    est = fg.fig_failures(df, W, tmp_path)
    assert _files(tmp_path, "F5_failure_types") == [
        f"F5_failure_types.{e}" for e in ("csv", "pdf", "png")]
    assert len(est) == 3 * 13
    assert set(est["metric"]) == {"wrong_argument_share", "missing_share", "confusion_rate"}
    b = stats.boot_ratio(df, "n_missing", "n_gold_writes", ("L1", 0.3), W)
    row = est.query("metric == 'missing_share' and policy == 'L1' and r == 0.3")
    assert row["point"].item() == b.point and row["ci_lo"].item() == b.ci()[0]
    b = stats.boot_mean(df, "confused", "L0", W)
    assert est.query("metric == 'confusion_rate' and policy == 'L0'")["point"].item() == b.point


# --- Task 5: T1 contrast table -----------------------------------------------------------------

POOLED = stats.Cond  # alias for readability below


@pytest.fixture(scope="module")
def t1(run, tmp_path_factory):
    df, W, *_ = run
    out = tmp_path_factory.mktemp("t1")
    return fg.table_contrasts(df, W, out).set_index("id"), out


def _row_is(row, boot, p):
    assert row["point"] == boot.point
    assert (row["ci_lo"], row["ci_hi"]) == boot.ci()
    assert row["p"] == p


def test_t1_rows_and_files(t1):
    table, out = t1
    assert list(table.index) == [f"A{i}" for i in range(1, 10)] + ["E1", "E2"] + \
        [f"B{i}" for i in range(1, 6)]
    assert _files(out, "T1_contrasts") == [f"T1_contrasts.{e}" for e in ("csv", "md", "tex")]
    assert (table["note"] == "").all()
    assert (table["seeds"] == "1,2").all()


def test_t1_family_a_equals_stats(run, t1):
    df, W, *_ = run
    table, _ = t1
    a2 = stats.contrast(df, "accuracy", ("L3", 0.5), ("L2", 0.5), W)
    _row_is(table.loc["A2"], a2, a2.p_two_sided())
    b03 = stats.boot_means(df, "accuracy", [(p, 0.3) for p in fg.POLICIES], W)
    _row_is(table.loc["A4"], stats.gap(b03), stats.range_test_p(b03))
    b07 = stats.boot_means(df, "accuracy", [(p, 0.7) for p in fg.POLICIES], W)
    a7 = stats.gap(b03) - stats.gap(b07)
    _row_is(table.loc["A7"], a7, a7.p_two_sided())
    pooled = stats.boot_means(df, "accuracy", [POOLED(p, RS) for p in fg.POLICIES], W)
    best, _ = stats.select(pooled[:3], "max")
    a8 = pooled[3] - best
    _row_is(table.loc["A8"], a8, a8.p_two_sided())
    l2, l3 = POOLED("L2", RS), POOLED("L3", RS)
    e_rec = stats.contrast(df, "n_wrong_rec", l2, l3, W, den="n_leaves_rec")
    e_dia = stats.contrast(df, "n_wrong_dia", l3, l2, W, den="n_leaves_dia")
    a9 = (e_rec + e_dia) * 0.5
    _row_is(table.loc["A9"], a9, a9.p_two_sided())
    fam = table[table["family"] == "A"]
    assert np.allclose(fam["p_holm"], stats.holm(fam["p"]))


def test_t1_margin_and_rq3_equal_stats(run, t1):
    df, W, *_ = run
    table, _ = t1
    a2 = stats.contrast(df, "accuracy", ("L3", 0.5), ("L2", 0.5), W)
    assert table.loc["E1", "p"] == stats.p_margin_upper(a2.dist, 0.10)
    assert table.loc["E1", "p_tost"] == stats.tost_p(a2.dist, 0.10)
    pooled = stats.boot_means(df, "accuracy", [POOLED(p, RS) for p in fg.POLICIES], W)
    s = stats.select(pooled[:3], "max")[0] - pooled[3]
    _row_is(table.loc["E2"], s, stats.p_margin_upper(s.dist, 0.10))
    e = table[table["family"] == "E"]
    assert np.allclose(e["p_holm"], stats.holm(e["p"]))
    b2 = stats.contrast(df, "n_missing", POOLED("L3", RS), POOLED("L2", RS), W, den="n_gold_writes")
    _row_is(table.loc["B2"], b2, b2.p_two_sided())
    b5 = stats.contrast(df, "confused", POOLED("L3", RS), POOLED("L4", RS), W)
    _row_is(table.loc["B5"], b5, b5.p_two_sided())
    rq3 = table[table["family"] == "RQ3"]
    assert np.allclose(rq3["p_holm"], stats.holm(rq3["p"]))


def test_t1_not_run_and_seed_rules(run, tmp_path):
    df, W, *_ = run
    cut = df[~((df["policy"] == "L4") & np.isclose(df["r"], 0.7))]
    table = fg.table_contrasts(cut, W, tmp_path).set_index("id")
    gone = ["A6", "A7", "A8", "E2", "B5"]
    assert (table.loc[gone, "note"] == "not run").all()
    assert table.loc[gone, "p"].isna().all()
    ran = table[(table["family"] == "A") & (table["note"] == "")]
    assert len(ran) == 6 and np.allclose(ran["p_holm"], stats.holm(ran["p"]))
    g3 = df[(df["seed"] == 1) | (df["policy"] == "L0")
            | (df["policy"].isin(["L2", "L3"]) & np.isclose(df["r"], 0.5))]
    t = fg.table_contrasts(g3, W, tmp_path).set_index("id")
    assert t.loc["A2", "seeds"] == "1,2" and t.loc["A1", "seeds"] == "1"
    a2 = stats.contrast(g3, "accuracy", ("L3", 0.5), ("L2", 0.5), W)
    assert t.loc["A2", "point"] == a2.point


def test_t1_without_leaves_skips_a9(run, tmp_path):
    _, W, episodes, _ = run
    table = fg.table_contrasts(fg.prepare(episodes), W, tmp_path).set_index("id")
    assert table.loc["A9", "note"].startswith("needs leaves.csv")
    assert table.loc["A1", "note"] == ""


def test_t1_display_in_percentage_points(t1):
    table, out = t1
    md = (out / "T1_contrasts.md").read_text()
    a2 = table.loc["A2"]
    assert f"{a2['point'] * 100:.1f}" in md
    assert "pp" in md


def test_t1_caption_states_each_metrics_weighting(t1):
    """fp4-35k.37 (R4-11): accuracy averages episodes, share missing sums gold writes, the A9
    leaf error rates sum leaves."""
    _, out = t1
    md = (out / "T1_contrasts.md").read_text().split("\n")[0]
    for w in ("episode-weighted", "write-weighted", "leaf-weighted"):
        assert w in md, w


# --- Task 6: T9 verdict table ------------------------------------------------------------------

VERDICTS = [
    {"hypothesis": "H1a", "verdict": "inconclusive", "reason": "cost arm failed",
     "numbers": {"Δ (pp)": -1.234, "Δ CI (pp)": [-6.1, 3.7], "ρ": 0.812}},
    {"hypothesis": "H2", "verdict": "partial", "reason": "I ≥ 5 pp, e_dia < 10 pp",
     "numbers": {"I (pp)": 7.25}},
    {"hypothesis": "H3b", "verdict": "supported", "reason": "", "numbers": {}},
]


def test_t9_from_list(tmp_path):
    t = fg.table_verdicts(VERDICTS, tmp_path)
    assert _files(tmp_path, "T9_verdicts") == [f"T9_verdicts.{e}" for e in ("csv", "md", "tex")]
    assert t["hypothesis"].tolist() == ["H1a", "H2", "H3b"]
    md = (tmp_path / "T9_verdicts.md").read_text()
    assert "Δ (pp) = -1.23; Δ CI (pp) = [-6.1, 3.7]; ρ = 0.812" in md
    assert "Partial" in md
    tex = (tmp_path / "T9_verdicts.tex").read_text()
    assert r"$\Delta$ (pp) = -1.23" in tex and r"$\rho$ = 0.812" in tex


def test_t9_from_mapping_and_validation(tmp_path):
    mapping = {v["hypothesis"]: {k: v[k] for k in ("verdict", "reason", "numbers")}
               for v in VERDICTS}
    t = fg.table_verdicts(mapping, tmp_path)
    assert t["verdict"].tolist() == ["inconclusive", "partial", "supported"]
    assert fg.table_verdicts({"hypotheses": VERDICTS}, tmp_path)["hypothesis"].tolist() == \
        ["H1a", "H2", "H3b"]
    with pytest.raises(ValueError, match="verdict"):
        fg.table_verdicts([{"hypothesis": "H1b", "verdict": "maybe"}], tmp_path)


# --- Task 7: CLI -------------------------------------------------------------------------------

def _write_run(tmp_path, with_leaves=True):
    episodes, leaves = make_run()
    ev = tmp_path / "run" / "eval"
    ev.mkdir(parents=True)
    episodes.to_csv(ev / "episodes.csv", index=False)
    if with_leaves:
        leaves.to_csv(ev / "leaves.csv", index=False)
    return tmp_path / "run"


def test_cli_writes_every_output(tmp_path, capsys):
    from analysis.study.__main__ import main
    run_dir = _write_run(tmp_path)
    out = run_dir / "analysis"
    out.mkdir()
    (tmp_path / "verdicts.json").write_text(__import__("json").dumps(VERDICTS))
    assert main(["--run", str(run_dir), "--n-boot", "200",
                 "--verdicts", str(tmp_path / "verdicts.json")]) == 0
    figs = {p.name for p in (out / "figures").iterdir()}
    for name in ("F1_accuracy_vs_r", "F3_provenance_crossover", "F5_failure_types",
                 "F7_tokens_per_success"):
        assert {f"{name}.png", f"{name}.pdf", f"{name}.csv"} <= figs
    tabs = {p.name for p in (out / "tables").iterdir()}
    assert {f"T{i}_{n}.{e}" for i, n in ((1, "contrasts"), (9, "verdicts"))
            for e in ("csv", "tex", "md")} <= tabs
    # same numbers as the library with the same W
    df = fg.prepare(*make_run())
    W = stats.weights(stats.tasks_by_domain(df), n_boot=200)
    a2 = stats.contrast(df, "accuracy", ("L3", 0.5), ("L2", 0.5), W)
    t1 = pd.read_csv(out / "tables" / "T1_contrasts.csv").set_index("id")
    assert t1.loc["A2", "point"] == pytest.approx(a2.point, abs=1e-12)
    assert t1.loc["A2", "ci_lo"] == pytest.approx(a2.ci()[0], abs=1e-12)


def test_cli_without_leaves_or_verdicts(tmp_path, capsys):
    from analysis.study.__main__ import main
    run_dir = _write_run(tmp_path, with_leaves=False)
    out = tmp_path / "elsewhere"
    assert main(["--run", str(run_dir), "--out", str(out), "--n-boot", "100"]) == 0
    msg = capsys.readouterr().out
    assert "skip F3" in msg and "skip T9" in msg
    assert not (out / "figures" / "F3_provenance_crossover.png").exists()
    assert (out / "figures" / "F1_accuracy_vs_r.png").exists()
    t1 = pd.read_csv(out / "tables" / "T1_contrasts.csv", keep_default_na=False)
    assert t1.set_index("id").loc["A9", "note"].startswith("needs leaves.csv")


def test_cli_missing_episodes_is_an_error(tmp_path):
    from analysis.study.__main__ import main
    with pytest.raises(SystemExit):
        main(["--run", str(tmp_path / "nope")])


def _write_split_runs(tmp_path, seeds_a=(1,), seeds_b=(2,), leaves_b=True):
    """Two run folders, one per seed (how seed 1 and seed 2 land in results/)."""
    episodes, leaves = make_run()
    dirs = []
    for name, seeds, with_leaves in (("run_a", seeds_a, True), ("run_b", seeds_b, leaves_b)):
        ev = tmp_path / name / "eval"
        ev.mkdir(parents=True)
        part = episodes[episodes["seed"].isin(seeds)]
        part.to_csv(ev / "episodes.csv", index=False)
        if with_leaves:
            leaves[leaves["episode_id"].isin(part["episode_id"])].to_csv(ev / "leaves.csv",
                                                                         index=False)
        dirs.append(tmp_path / name)
    return dirs


def test_cli_merges_seeds_from_several_run_folders(tmp_path, capsys):
    """--run may repeat: seeds from several results/ folders give the same numbers as one folder
    holding every seed (spec §7, review m7)."""
    from analysis.study.__main__ import main
    a, b = _write_split_runs(tmp_path)
    one = _write_run(tmp_path)
    assert main(["--run", str(a), "--run", str(b), "--out", str(tmp_path / "merged"),
                 "--n-boot", "100"]) == 0
    assert "2 run folders" in capsys.readouterr().out
    assert main(["--run", str(one), "--n-boot", "100"]) == 0
    for rel in ("tables/T1_contrasts.csv", "figures/F1_accuracy_vs_r.csv",
                "figures/F3_provenance_crossover.csv"):
        got = pd.read_csv(tmp_path / "merged" / rel)
        want = pd.read_csv(one / "analysis" / rel)
        pd.testing.assert_frame_equal(got, want)


def test_cli_several_runs_need_out(tmp_path):
    from analysis.study.__main__ import main
    a, b = _write_split_runs(tmp_path)
    with pytest.raises(SystemExit, match="--out"):
        main(["--run", str(a), "--run", str(b)])


def test_cli_rejects_an_episode_in_two_run_folders(tmp_path):
    from analysis.study.__main__ import main
    a, b = _write_split_runs(tmp_path, seeds_a=(1, 2), seeds_b=(2,))
    with pytest.raises(SystemExit, match="in more than one run folder"):
        main(["--run", str(a), "--run", str(b), "--out", str(tmp_path / "o")])


def test_cli_rejects_a_condition_cell_run_twice_under_other_ids(tmp_path):
    """The same (domain, task, seed, policy, r) from two folders (e.g. the A40 seed-1 episodes
    next to the DeltaAI re-run, D54) is an error even when the episode ids differ."""
    from analysis.study.__main__ import main
    a, b = _write_split_runs(tmp_path, seeds_a=(1, 2), seeds_b=(2,))
    ep = pd.read_csv(b / "eval" / "episodes.csv", dtype={"task": str})
    ep.assign(episode_id=ep["episode_id"] + "_rerun").to_csv(b / "eval" / "episodes.csv",
                                                             index=False)
    for d in (a, b):
        (d / "eval" / "leaves.csv").unlink()
    with pytest.raises(SystemExit, match="more than once"):
        main(["--run", str(a), "--run", str(b), "--out", str(tmp_path / "o")])


def test_cli_leaves_need_every_run_folder(tmp_path, capsys):
    """A merge where one folder lacks leaves.csv fails loudly (it would silently drop F3, P6
    and H2); with no folder holding leaves the analysis runs without them."""
    from analysis.study.__main__ import main
    a, b = _write_split_runs(tmp_path, leaves_b=False)
    with pytest.raises(SystemExit, match="leaves.csv is missing in .*run_b"):
        main(["--run", str(a), "--run", str(b), "--out", str(tmp_path / "o"), "--n-boot", "50"])
    (a / "eval" / "leaves.csv").unlink()
    assert main(["--run", str(a), "--run", str(b), "--out", str(tmp_path / "o"),
                 "--n-boot", "50"]) == 0
    assert "skip F3" in capsys.readouterr().out


def test_cli_checks_gold_write_record_of_every_run_folder(tmp_path):
    import json
    from analysis.study.__main__ import main
    a, b = _write_split_runs(tmp_path)
    gold = {"domain": "airline", "task": "7", "rule": "U17", "scope": "gold_write",
            "tool": "cancel_reservation", "reason": "x", "date": "2026-11-20"}
    (b / "eval" / "exclusions.json").write_text(json.dumps({"exclusions": [gold]}))
    with pytest.raises(SystemExit, match="make eval"):
        main(["--run", str(a), "--run", str(b), "--out", str(tmp_path / "o")])


def test_t12_length_cuts_per_condition(tmp_path):
    """D48: cut replies per domain, policy and r; L0 has no r; share = cut / agent replies."""
    df = pd.DataFrame({
        "domain": ["airline"] * 4 + ["retail"],
        "policy": ["L0", "L2", "L2", "L3", "L2"],
        "r": [np.nan, 0.3, 0.3, 0.5, 0.3],
        "agent_length_cuts": [1, 0, 2, 0, 0],
        "n_model_calls": [10, 20, 30, 15, 12],
        "summary_length_cuts": [0, 0, 0, 3, 0],
        "summarizer_calls": [0, 0, 0, 4, 0]})
    t = fg.table_length_cuts(df, tmp_path)
    rows = {(d, p, None if pd.isna(r) else r): row for (d, p, r), row in
            zip(zip(t["domain"], t["policy"], t["r"]), t.to_dict("records"))}
    a_l2 = rows[("airline", "L2", 0.3)]
    assert (a_l2["episodes"], a_l2["episodes_cut"], a_l2["cut_replies"], a_l2["agent_replies"]) == (2, 1, 2, 50)
    assert a_l2["cut_share"] == pytest.approx(0.04)
    assert rows[("airline", "L0", None)]["cut_replies"] == 1
    assert rows[("retail", "L2", 0.3)]["cut_share"] == 0
    l3 = rows[("airline", "L3", 0.5)]
    assert (l3["summary_cuts"], l3["summaries"]) == (3, 4)
    assert l3["summary_cut_share"] == pytest.approx(0.75)
    assert {p.name for p in tmp_path.iterdir()} == {
        "T12_length_cuts.csv", "T12_length_cuts.tex", "T12_length_cuts.md"}
    assert "| airline | L0 |  | 1 | 1 | 1 | 10 | 10.0% |  |" in (tmp_path / "T12_length_cuts.md").read_text()


def test_t12_skipped_without_the_column(tmp_path):
    df = pd.DataFrame({"domain": ["airline"], "policy": ["L0"], "r": [np.nan], "n_model_calls": [3]})
    assert fg.table_length_cuts(df, tmp_path) is None
    assert not any(tmp_path.iterdir())
