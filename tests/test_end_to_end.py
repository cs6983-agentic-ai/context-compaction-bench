"""End to end on a fake run (ticket fp4-7u7.9): scripted episodes of all 13 conditions on four
tasks (tests/run_eval_fakes.py GRID, real run_one / orchestrator / managers, FakeSummarizer)
-> make eval -> make analysis -> eval CSVs, figures, tables, hypotheses.json, numbers.tex.
Every numbers.tex macro computable from the data is filled; \\NA only where the value is
undefined. No LLM calls."""
import json
import math
import os
import shutil
import subprocess

import pytest

pytest.importorskip("tau2")

import pandas as pd  # noqa: E402

from tests.run_eval_fakes import GRID, build_grid_run  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
N_BOOT = 400
NA = r"\NA"


def _make(target, run, *extra):
    make = shutil.which("make")
    if make is None:                     # same commands, in process
        if target == "eval":
            from harness.evaluation import run_eval
            assert run_eval.main(["--run", str(run)]) == 0
        else:
            from analysis.study.__main__ import main
            assert main(["--run", str(run), "--n-boot", str(N_BOOT)]) == 0
        return ""
    r = subprocess.run([make, "-C", ROOT, target, f"RUN={run}", *extra],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    return r.stdout


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    out = tmp_path_factory.mktemp("e2e")
    build_grid_run(out)
    printed = _make("eval", out) + _make("analysis", out, f"N_BOOT={N_BOOT}")
    return out, printed


def test_eval_outputs(run):
    out, _ = run
    for name in ("episodes", "gold_writes", "leaves", "agent_writes"):
        assert (out / "eval" / f"{name}.csv").exists()
    ep = pd.read_csv(out / "eval" / "episodes.csv", dtype={"task": str})
    assert len(ep) == len(GRID) == 52
    assert ep.loc[ep["policy"] == "L0", "r"].isna().all()
    assert sorted(ep.loc[ep["policy"] != "L0", "r"].unique()) == [0.3, 0.5, 0.7]
    rec = json.loads((out / "eval" / "exclusions.json").read_text())
    assert rec["n_excluded_episodes"] == 0


def test_analysis_outputs(run):
    out, printed = run
    a = out / "analysis"
    for f in ("F1_accuracy_vs_r", "F3_provenance_crossover", "F5_failure_types",
              "F7_tokens_per_success"):
        for ext in ("png", "pdf", "csv"):
            assert (a / "figures" / f"{f}.{ext}").exists(), f
    for t in ("T1_contrasts", "T9_verdicts", "T10_gee", "T10_gee_models", "T11_gee_contrasts"):
        for ext in ("csv", "tex", "md"):
            assert (a / "tables" / f"{t}.{ext}").exists(), t
    doc = json.loads((a / "hypotheses.json").read_text())
    t9 = pd.read_csv(a / "tables" / "T9_verdicts.csv")
    assert list(t9["hypothesis"]) == ["H1a", "H1b", "H2", "H3a", "H3b", "H4"]
    assert list(t9["verdict"]) == [h["verdict"] for h in doc["hypotheses"]]
    if printed:
        assert "0 episodes excluded" in printed


def _is_na(x) -> bool:
    return x is None or (isinstance(x, float) and math.isnan(x))


def test_numbers_tex_fills_every_computable_macro(run):
    """Same data and bootstrap weights in process: every contrast has its cells, so it must
    be computed; a macro is \\NA exactly when its value is undefined (NaN)."""
    import warnings

    from analysis.study import figures as fg
    from analysis.study import hypotheses as hy
    from analysis.study import numbers as nb
    from analysis.study import stats
    from tests.test_numbers import parse

    out, _ = run
    m = parse((out / "analysis" / "numbers.tex").read_text())
    ep = pd.read_csv(out / "eval" / "episodes.csv", dtype={"task": str})
    lv = pd.read_csv(out / "eval" / "leaves.csv")
    df = fg.prepare(ep, lv)
    W = stats.weights(stats.tasks_by_domain(df), n_boot=N_BOOT, seed=stats.DEFAULT_SEED)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ev = hy.evaluate(df, W)

    missing = [k for k, *_ in nb.contrast_specs() if ev.contrasts.get(k) is None]
    assert not missing, f"contrasts not run on the full grid: {missing}"
    for key, tested, _ in nb.contrast_specs():
        e = ev.contrasts[key]
        fields = {"Point": e.point, "Lo": e.lo, "Hi": e.hi}
        if tested:
            fields.update(P=e.p, PRaw=e.p_raw)
        for suffix, value in fields.items():
            name = nb.macro_name(key, suffix)
            assert (m[name] == NA) == _is_na(value), (name, m[name], value)
        assert m[nb.macro_name(key, "Seeds")] == "1"
        assert m[nb.macro_name(key, "NSeeds")] == "1"
    for h, res in ev.results.items():
        assert m[nb.macro_name(h, "Verdict")] == res.verdict.value
        assert m[nb.macro_name(h, "Reason")] != NA
    assert m["PreconditionMet"] in ("met", "not met") and m["PreconditionReason"] != NA
    assert (m["BootReplicates"], m["BootSeed"]) == (str(N_BOOT), str(stats.DEFAULT_SEED))
    from analysis.study import exclusions as ex      # the committed file's entries of the
    seeds = {1}                                       # grid's seed (A2; none hits its tasks)
    applied = [e for e in ex.load().entries if e["scope"] != "block" or e["seed"] in seeds]
    assert (m["ExclusionEntries"], m["ExcludedEpisodes"]) == (str(len(applied)), "0")
    # design and exclusion macros come from committed files: none is \NA
    design = nb.merge(nb.design_numbers(), nb.exclusion_numbers(0, 0, 0, 0))
    assert [k for k in design if m[k] == NA] == []
    # PREREG §8 macros (secondary.py): the same as in process with the same W; every analysis
    # runs on the full grid, so \NA only where a value is undefined (e.g. no dependence write)
    from analysis.study import secondary as sec
    res = sec.compute(df, lv, W)
    assert res["skipped"] == {}
    for t in ("h2", "refetch", "dependence"):
        assert not (res[t]["note"] == "not run").any(), t
    smac = sec.macros(res)
    assert {k: m[k] for k in smac} == {k: v.value for k, v in smac.items()}
    # T24 (h2_instruction.py, post hoc): its strict rows need --h2-strict-labels, so they are
    # \NA here by design; the instruction-label I is computable on the grid
    from analysis.study import h2_instruction as h2i
    tmac = h2i.macros(None)
    assert m["HTwoInstrIPoint"] != NA and m["HTwoStrictIPoint"] == NA
    # cache-aware cost (fp4-35k.34): the grid's traces use cl100k (no chat template), so T22 is
    # skipped and its macros are \NA by design
    from analysis.study import cache_cost as cc
    cmac = cc.macros(None)
    assert all(m[k] == NA for k in cmac)
    # annotation κ and the D59 sensitivity (fp4-35k.47) need --human-labels: \NA by design
    from analysis.study import annotation_sens as asn
    amac = asn.macros(None)
    assert all(m[k] == NA for k in amac)
    na = sorted(k for k, v in m.items()
                if v == NA and k not in smac and k not in cmac and k not in tmac
                and k not in amac)
    assert len(na) < (len(m) - len(smac) - len(cmac) - len(tmac) - len(amac)) // 10, na
    # §8.4, all tasks: defined on the grid (a share of 0 is a value), so never \NA
    assert [k for k in _all_tasks(smac, ("Refetch",)) if m[k] == NA] == []
    # §8.5: no L0 value of the grid is last visible > 4k tokens before its write (max ~3.8k),
    # so the subset is empty and its contrasts are undefined; test_dependence_subset_macros_
    # filled covers them on the same CSVs with a lower cutoff
    assert lv["dependence_l0"].astype(str).str.lower().eq("false").all()
    assert res["dependence"]["n_episodes"].sum() == 0


def _all_tasks(macros, prefixes):
    """The §8 macros of the all-tasks rows (per-domain shares left out)."""
    return [k for k in macros if k.startswith(prefixes)
            and not k.startswith(("RefetchShareAirline", "RefetchShareRetail"))]


def test_dependence_subset_macros_filled(run, tmp_path):
    """The evaluator's CSVs with dependence_l0 recomputed at a 1,000-token cutoff (the grid's
    histories are too short for 4,000): every all-tasks §8.4 and §8.5 macro is filled."""
    from analysis.study import secondary as sec
    from analysis.study.__main__ import main
    from tests.test_numbers import parse

    out, _ = run
    ev = tmp_path / "run" / "eval"
    shutil.copytree(out / "eval", ev)
    lv = pd.read_csv(ev / "leaves.csv")
    lv["dependence_l0"] = lv["tokens_since_visible_l0"].fillna(0) > 1000
    assert lv["dependence_l0"].any()
    lv.to_csv(ev / "leaves.csv", index=False)
    assert main(["--run", str(tmp_path / "run"), "--n-boot", str(N_BOOT)]) == 0
    m = parse((tmp_path / "run" / "analysis" / "numbers.tex").read_text())
    names = _all_tasks(sec.macros(None), ("Refetch", "Dep"))
    assert len(names) > 80
    assert [k for k in names if m[k] == NA] == []
