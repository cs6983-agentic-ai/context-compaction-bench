"""python -m analysis.study: seeds merged from several folders, the whole-seed rule (amendment
A2), the manifest's global task set (review B2) and the primary / sensitivity (A2) variants."""

import json
import shutil

import pandas as pd
import pytest

from analysis.study import present as pr
from analysis.study.__main__ import main
from tests.test_exclusions import SCANNED, write
from tests.test_figures import make_run
from tests.test_numbers import parse

A2_BLOCK = {
    "domain": "retail",
    "task": "40",
    "rule": "A2",
    "scope": "block",
    "seed": 2,
    "reason": "first user message ###OUT-OF-SCOPE###",
    "date": "2026-11-26",
}


def _folder(path, episodes, leaves=None, record=None):
    ev = path / "eval"
    ev.mkdir(parents=True)
    episodes.to_csv(ev / "episodes.csv", index=False)
    if leaves is not None:
        leaves.to_csv(ev / "leaves.csv", index=False)
    if record is not None:
        (ev / "exclusions.json").write_text(json.dumps(record))
    return path


# make_run's task ids -> real study task ids (harness.sweep.study_tasks checks manifests)
REAL = {
    "airline": {"0": "8", "3": "11", "7": "7"},
    "retail": {"12": "1", "40": "40", "57": "2", "88": "88"},
}


def _seed_folders(tmp_path, seed3=None, real_ids=False):
    """Seeds 1 and 2 (make_run) in two folders, plus an optional seed-3 folder built from
    seed 1's rows by `seed3(frame) -> frame`. real_ids: tasks renamed to study tasks (REAL),
    without leaves."""
    eps, lvs = make_run()
    if real_ids:
        new = [REAL[d][t] for d, t in zip(eps.domain, eps.task)]
        eps = eps.assign(
            episode_id=[
                f"{d}_{n}_" + i.split("_", 2)[2] for d, n, i in zip(eps.domain, new, eps.episode_id)
            ],
            task=new,
        )
    out = []
    for s in (1, 2):
        e = eps[eps.seed == s]
        out.append(
            _folder(
                tmp_path / f"s{s}", e, None if real_ids else lvs[lvs.episode_id.isin(e.episode_id)]
            )
        )
    if seed3 is not None:
        e = seed3(eps[eps.seed == 1]).assign(seed=3)
        lv = lvs[lvs.episode_id.isin(e.episode_id)]
        e = e.assign(episode_id=e.episode_id.str.replace(r"_s1$", "_s3", regex=True))
        lv = lv.assign(episode_id=lv.episode_id.str.replace(r"_s1$", "_s3", regex=True))
        out.append(_folder(tmp_path / "s3", e, lv))
    return out


def _xfile(tmp_path, entries, scanned=SCANNED):
    return write(tmp_path, entries, scanned)


def _run(runs, out, *extra, exclusions):
    args = [x for r in runs for x in ("--run", str(r))]
    return main(
        args + ["--out", str(out), "--n-boot", "50", "--exclusions", str(exclusions), *extra]
    )


def test_planned_seeds_include_seed_3():
    assert pr.PLANNED_SEEDS == (1, 2, 3)
    assert pr.seed_note([1, 2]) == "Seeds 1 and 2 only; seed 3 pending."


def test_three_folders_merge_and_partial_seed_3_is_dropped(tmp_path, capsys):
    """Seed 3 has run only L0-L2 for every task: the L0 vs L2 contrasts would accept it, but a
    seed enters only if complete as a whole, so it is dropped everywhere and the output says so."""
    runs = _seed_folders(tmp_path, seed3=lambda e: e[e.policy.isin(["L0", "L1", "L2"])])
    out = tmp_path / "merged"
    assert _run(runs, out, exclusions=_xfile(tmp_path, [])) == 0
    printed = capsys.readouterr().out
    assert "3 run folders: seeds [1, 2, 3]" in printed
    assert "seed 3 excluded (incomplete): 42 (domain, task, condition) cells missing" in printed
    scope = json.loads((out / "scope.json").read_text())
    assert scope["seeds_used"] == [1, 2] and scope["seeds_excluded_incomplete"] == {"3": 42}
    assert scope["n_episodes"] == 182
    t1 = pd.read_csv(out / "tables" / "T1_contrasts.csv", dtype={"seeds": str})
    assert set(t1["seeds"].dropna()) == {"1,2"}
    facts = json.loads((out / "presentation.json").read_text())
    assert facts["seed_note"] == (
        "Seeds 1 and 2 only; seed 3 excluded (incomplete). Primary (A2 applied)."
    )
    assert facts["dropped_seeds"] == [3]
    from analysis.study import report as rp

    cover = rp.cover(facts)
    assert not cover["title"].endswith("interim results")  # seed 3 is not pending
    assert any(x.startswith("Seed 3 excluded (incomplete)") for x in cover["status"])
    assert not any("still to come" in x for x in cover["status"]), cover["status"]


def test_complete_seed_3_is_used(tmp_path, capsys):
    runs = _seed_folders(tmp_path, seed3=lambda e: e)
    out = tmp_path / "merged"
    assert _run(runs, out, exclusions=_xfile(tmp_path, [])) == 0
    assert "excluded (incomplete)" not in capsys.readouterr().out
    scope = json.loads((out / "scope.json").read_text())
    assert scope["seeds_used"] == [1, 2, 3] and scope["n_episodes"] == 273
    t1 = pd.read_csv(out / "tables" / "T1_contrasts.csv", dtype={"seeds": str})
    assert set(t1["seeds"].dropna()) == {"1,2,3"}


def test_seed_not_scanned_by_rule_a2_is_refused(tmp_path):
    """Review 2026-11-27 (fp4-35k.11): seed 3 is analysed but make a2 never scanned it, so its
    zero-call blocks would silently stay in. Both variants refuse and name the fix."""
    runs = _seed_folders(tmp_path, seed3=lambda e: e)
    two = {s: SCANNED[s] for s in ("1", "2")}
    hint = 'make a2 RUN="' + " ".join(str(r) for r in runs) + '"'
    for extra in ((), ("--keep-a2",)):
        with pytest.raises(SystemExit, match="seed 3") as err:
            _run(
                runs,
                tmp_path / f"out{len(extra)}",
                *extra,
                exclusions=_xfile(tmp_path, [], scanned=two),
            )
        assert hint in str(err.value)
    # scanned: the analysis runs
    assert _run(runs, tmp_path / "ok", exclusions=_xfile(tmp_path, [])) == 0


def test_exclusions_file_without_a2_scan_record_is_refused(tmp_path):
    """An exclusions file written before first_turn recorded its scans cannot show that any
    seed was scanned: regenerate it with make a2."""
    runs = _seed_folders(tmp_path)
    with pytest.raises(SystemExit, match=r"no a2_scanned_seeds record.*make a2 RUN="):
        _run(runs, tmp_path / "out", exclusions=_xfile(tmp_path, [], scanned=None))


def test_seed_with_more_episodes_than_the_a2_scan_is_refused(tmp_path):
    """make a2 ran on a partial seed 3; more episodes were evaluated since: scan again."""
    runs = _seed_folders(tmp_path, seed3=lambda e: e)
    stale = {**SCANNED, "3": {"runs": ["s3"], "complete_episodes": 40}}
    with pytest.raises(SystemExit, match=r"seed 3 has 91 .* scanned 40"):
        _run(runs, tmp_path / "out", exclusions=_xfile(tmp_path, [], scanned=stale))


def _manifest(tmp_path, domains):
    core = json.loads(
        (pr.Path(__file__).parents[1] / "manifests" / "core-qwen3.5-9b.json").read_text()
    )
    p = tmp_path / "manifest.json"
    p.write_text(json.dumps({**core, "domains": domains}))
    return p


def test_global_task_set_is_the_manifest_from_run_json(tmp_path, capsys):
    """Review B2: the task set every seed must cover is the study manifest (named in
    runs/*/run.json), not the tasks the data happen to hold."""
    runs = _seed_folders(tmp_path, real_ids=True)
    real = {d: list(m.values()) for d, m in REAL.items()}
    good = _manifest(tmp_path, real)
    for r in runs:
        (r / "runs" / "x").mkdir(parents=True)
        (r / "runs" / "x" / "run.json").write_text(json.dumps({"manifest": {"path": str(good)}}))
    assert _run(runs, tmp_path / "a", exclusions=_xfile(tmp_path, [])) == 0
    assert "global task set: manifest" in capsys.readouterr().out
    assert json.loads((tmp_path / "a" / "scope.json").read_text())["n_tasks_expected"] == 7
    # a manifest task that no seed has run: no seed is complete
    bigger = _manifest(tmp_path, {**real, "retail": real["retail"] + ["20"]})
    with pytest.raises(SystemExit, match="no seed is complete"):
        _run(runs, tmp_path / "b", "--manifest", str(bigger), exclusions=_xfile(tmp_path, []))
    assert "seed 1 excluded (incomplete): 13" in capsys.readouterr().out
    # ... unless that task is excluded as a whole
    whole = {
        "domain": "retail",
        "task": "20",
        "rule": "preflight",
        "scope": "task",
        "reason": "test",
        "date": "2026-11-26",
    }
    assert (
        _run(runs, tmp_path / "c", "--manifest", str(bigger), exclusions=_xfile(tmp_path, [whole]))
        == 0
    )


def test_primary_applies_a2_and_sensitivity_keeps_it_with_labels(tmp_path, capsys):
    runs = _seed_folders(tmp_path)
    xfile = _xfile(tmp_path, [A2_BLOCK])
    prim, sens = tmp_path / "primary", tmp_path / "keepA2"
    assert _run(runs, prim, exclusions=xfile) == 0
    printed = capsys.readouterr().out
    assert "analysis variant: primary" in printed
    assert "rule A2: 1 blocks, 13 episodes excluded" in printed
    assert _run(runs, sens, "--keep-a2", exclusions=xfile) == 0
    printed = capsys.readouterr().out
    assert "analysis variant: sensitivity (Sensitivity: A2 blocks kept)" in printed
    assert "rule A2: 1 blocks KEPT" in printed

    sp, ss = (json.loads((d / "scope.json").read_text()) for d in (prim, sens))
    assert (sp["variant"], sp["a2"], sp["n_episodes"]) == ("primary", "applied", 182 - 13)
    assert (ss["variant"], ss["a2"], ss["n_episodes"]) == ("sensitivity", "kept", 182)
    assert sp["seeds_used"] == ss["seeds_used"] == [1, 2]  # the A2 block keeps seed 2 complete
    assert (
        sp["exclusions"]["blocks_by_rule"] == {"A2": 1} and ss["exclusions"]["a2_blocks_kept"] == 1
    )

    mp, ms = (parse((d / "numbers.tex").read_text()) for d in (prim, sens))
    assert (
        mp["AnalysisVariant"],
        mp["ExcludedBlocksAtwo"],
        mp["ExcludedEpisodesAtwo"],
        mp["ExcludedEpisodes"],
    ) == ("primary", "1", "13", "13")
    assert all(k.startswith("KeepAtwo") for k in ms)  # \input-able next to the primary
    assert (
        ms["KeepAtwoAnalysisVariant"],
        ms["KeepAtwoExcludedBlocksAtwo"],
        ms["KeepAtwoExcludedEpisodes"],
    ) == ("sensitivity", "0", "0")
    fp, fs = (json.loads((d / "presentation.json").read_text()) for d in (prim, sens))
    assert fp["seed_note"].endswith("Primary (A2 applied).")
    assert fp["variant"] == "Primary (A2 applied)"
    assert fs["seed_note"].endswith("Sensitivity: A2 blocks kept.")

    # one output folder holds one variant
    with pytest.raises(SystemExit, match="other analysis variant"):
        _run(runs, prim, "--keep-a2", exclusions=xfile)


def test_single_run_default_outputs_are_separate(tmp_path):
    eps, lvs = make_run()
    run = _folder(tmp_path / "run", eps, lvs)
    x = str(_xfile(tmp_path, [A2_BLOCK]))
    assert main(["--run", str(run), "--n-boot", "50", "--exclusions", x]) == 0
    assert main(["--run", str(run), "--n-boot", "50", "--exclusions", x, "--keep-a2"]) == 0
    assert json.loads((run / "analysis" / "scope.json").read_text())["variant"] == "primary"
    assert (
        json.loads((run / "analysis-keepA2" / "scope.json").read_text())["variant"] == "sensitivity"
    )


def test_sensitivity_refuses_csvs_that_dropped_a2_blocks(tmp_path):
    """CSVs from an evaluator that dropped the A2 block cannot give the A2-kept result."""
    eps, lvs = make_run()
    blk = (eps.domain == "retail") & (eps.task == "40") & (eps.seed == 2)
    run = _folder(
        tmp_path / "run",
        eps[~blk],
        record={
            "exclusions": [A2_BLOCK],
            "n_excluded_episodes": int(blk.sum()),
            "excluded_episodes": sorted(
                eps.loc[blk, "episode_id"].str.replace(r"_(L\d)_s2$", r"_\1_r1.0_s2", regex=True)
            ),
        },
    )
    x = str(_xfile(tmp_path, [A2_BLOCK]))
    with pytest.raises(SystemExit, match="run make eval again"):
        main(["--run", str(run), "--n-boot", "50", "--exclusions", x, "--keep-a2"])


# --- review fixes: W, block counts, verdict comparison, manifest, --verdicts --------------------


def _hyp_run(tmp_path):
    """A run whose episodes.csv has every hypotheses.Columns column (hypotheses.json is written)."""
    from tests.test_hypotheses import FOR, make_df

    df = make_df(FOR)
    df["episode_id"] = [f"e{i}" for i in range(len(df))]
    df["n_correct"] = (df["accuracy"].clip(0, 1) * 4).round().astype(int)
    df["n_wrong_argument"] = 0
    df["n_gold_writes"] = 4
    df["accuracy"] = df["n_correct"] / 4
    return _folder(tmp_path / "run", df), df


@pytest.fixture(scope="module")
def hyp_primary(tmp_path_factory):
    """(run, df, exclusions, out) of one primary analysis of _hyp_run, shared by the tests below;
    they only read it (the test that edits scope.json works on a copy)."""
    d = tmp_path_factory.mktemp("hyp")
    run, df = _hyp_run(d)
    x = _xfile(d, [])
    p = d / "p"
    assert _run([run], p, exclusions=x) == 0
    return run, df, x, p


def test_primary_equals_sensitivity_without_a2_entries(tmp_path, capsys, hyp_primary):
    """With no A2 entry the two variants are the same analysis: same W (manifest-free: data
    tasks), same tables and verdicts, and the comparison finds no difference."""
    run, _, x, p = hyp_primary
    s = tmp_path / "s"
    assert _run([run], s, "--keep-a2", "--compare-with", str(p), exclusions=x) == 0
    assert "0 verdict(s) differ" in capsys.readouterr().out
    hp, hs = (json.loads((d / "hypotheses.json").read_text()) for d in (p, s))
    assert hp == hs
    for rel in ("tables/T1_contrasts.csv", "tables/T9_verdicts.csv"):
        pd.testing.assert_frame_equal(pd.read_csv(p / rel), pd.read_csv(s / rel))
    t13 = pd.read_csv(s / "tables" / "T13_a2_sensitivity.csv")
    assert t13["differs"].sum() == 0 and len(t13) == len(hp["hypotheses"])
    m = parse((s / "numbers.tex").read_text())
    assert (m["CompareAtwoVerdictsDiffer"], m["CompareAtwoVerdictChanges"]) == ("0", "none")
    facts = json.loads((s / "presentation.json").read_text())
    assert facts["a2_compare"].endswith("no verdict differs with the A2 blocks kept")


def test_compare_states_every_verdict_that_differs():
    from analysis.study import compare as cmp

    p = cmp.side("primary", {"H1a": {"verdict": "supported"}, "H2": {"verdict": "partial"}})
    s = cmp.side("sensitivity", {"H1a": {"verdict": "inconclusive"}, "H2": {"verdict": "partial"}})
    t = cmp.compare(p, s)
    assert list(t["differs"]) == [1, 0] and cmp.n_differ(t) == 1
    assert cmp.report_line(t).endswith(
        "verdicts that differ: H1a: supported (A2 applied) vs inconclusive (A2 blocks kept)"
    )
    m = cmp.macros(t)
    assert m["CompareAtwoVerdictsDiffer"].value == "1"
    assert "H1a: supported (A2 applied) vs inconclusive" in m["CompareAtwoVerdictChanges"].value


def test_compare_with_needs_the_other_variant(tmp_path, hyp_primary):
    run, _, x, p = hyp_primary
    with pytest.raises(SystemExit, match="same \\(primary\\) variant"):
        _run([run], tmp_path / "p2", "--compare-with", str(p), exclusions=x)
    with pytest.raises(SystemExit, match="run that variant first"):
        _run(
            [run],
            tmp_path / "s",
            "--keep-a2",
            "--compare-with",
            str(tmp_path / "nowhere"),
            exclusions=x,
        )


def test_verdicts_of_the_other_variant_are_refused(tmp_path, hyp_primary):
    run, _, x, p = hyp_primary
    with pytest.raises(SystemExit, match="--verdicts .* is from the primary analysis"):
        _run(
            [run],
            tmp_path / "s",
            "--keep-a2",
            "--verdicts",
            str(p / "hypotheses.json"),
            exclusions=x,
        )


def test_block_counts_cover_only_analysed_seeds(tmp_path, capsys):
    """An A2 block of a seed that is not analysed (absent, or excluded as incomplete) is not
    counted in ExcludedBlocks, ExcludedBlocksAtwo or scope.json."""
    seed3_block = {**A2_BLOCK, "task": "12", "seed": 3}
    absent = {**A2_BLOCK, "task": "57", "seed": 4}
    xfile = _xfile(tmp_path, [A2_BLOCK, seed3_block, absent])
    runs = _seed_folders(tmp_path, seed3=lambda e: e[e.policy != "L4"])
    out = tmp_path / "o"
    assert _run(runs, out, exclusions=xfile) == 0
    assert "seed 3 excluded (incomplete)" in capsys.readouterr().out
    scope = json.loads((out / "scope.json").read_text())
    assert scope["exclusions"]["blocks_by_rule"] == {"A2": 1}
    assert scope["exclusions"]["a2_episodes_excluded"] == 13
    m = parse((out / "numbers.tex").read_text())
    assert (
        m["ExcludedBlocks"],
        m["ExcludedBlocksAtwo"],
        m["ExcludedEpisodesAtwo"],
        m["ExcludedEpisodes"],
        m["ExclusionEntries"],
    ) == ("1", "1", "13", "13", "1")
    assert json.loads((out / "presentation.json").read_text())["excluded_blocks"] == {"A2": 1}


def test_bootstrap_w_is_the_manifest_task_set_in_both_variants(tmp_path):
    """PREREG §4.1: W's clusters are the manifest's tasks, so the primary and the sensitivity
    analyses draw the same W even when A2 removes a task from every seed."""
    from analysis.study import stats
    from analysis.study.__main__ import _clusters

    expected = frozenset({("airline", "7"), ("retail", "40"), ("retail", "88")})
    df = pd.DataFrame({"domain": ["airline", "retail"], "task": ["7", "88"]})
    assert _clusters(expected, df) == {"airline": ["7"], "retail": ["40", "88"]}
    eps, _ = make_run()
    both = [(1, 2)]
    gone = {("retail", "40", s) for s in both[0]}
    keep = eps[~((eps.domain == "retail") & (eps.task == "40"))]
    from analysis.study import figures as fg

    d = fg.prepare(keep, None)
    full = {(dom, t) for dom, t in zip(eps.domain, eps.task)}
    W = stats.weights(_clusters(full, d), n_boot=50, seed=1, excluded=gone, expected=full)
    assert len(W.tasks) == 7  # retail 40 stays a cluster
    W2 = stats.weights(_clusters(full, fg.prepare(eps, None)), n_boot=50, seed=1)
    assert (W.matrix == W2.matrix).all()
    b = stats.boot_mean(d, "accuracy", stats.Cond("L0"), W)  # no rows for retail 40: allowed
    assert b.point == pytest.approx(d[d.policy == "L0"]["accuracy"].mean())
    with pytest.raises(stats.PairingError, match="misses 1 task"):
        stats.boot_mean(
            d, "accuracy", stats.Cond("L0"), stats.weights(_clusters(full, d), n_boot=50, seed=1)
        )  # not excluded


def test_manifest_sha_is_checked(tmp_path, capsys):
    """run.json's manifest sha256 must match the file read, or the file may differ from the
    run's git version only in its seeds (seed 3 added after seeds 1-2 ran)."""
    from analysis.study.__main__ import _sha, check_manifest

    root = pr.Path(__file__).parents[1]
    cur = root / "manifests" / "core-qwen3.5-9b.json"
    rel = "manifests/core-qwen3.5-9b.json"
    assert (
        check_manifest({"manifest": {"path": rel, "sha256": _sha(cur.read_bytes())}}, cur, "x")
        == "sha256 matches"
    )
    # seeds 1-2 ran from 5792e68 (seeds [1, 2]); this branch's manifest adds seed 3
    old = {
        "manifest": {
            "path": rel,
            "sha256": "c3a2b215a251237734c7e79606555b81940da4fa636f7071c802906583156ef5",
        },
        "git": {"sha": "5792e68a702909141edf1c022acadf81649cf455"},
    }
    note = check_manifest(old, cur, "x")
    assert "only in seeds" in note or note.startswith("accepted")
    edited = tmp_path / "m.json"
    edited.write_text(cur.read_text().replace('"max_steps": null', '"max_steps": 5'))
    with pytest.raises(SystemExit, match="manifest"):
        check_manifest(old, edited, "x")
    assert check_manifest({"manifest": {"path": rel}}, cur, "x") == "unchecked"
    assert "WARNING" in capsys.readouterr().out


def test_model_name_comes_from_run_json(tmp_path):
    runs = _seed_folders(tmp_path)
    for r in runs:
        (r / "runs" / "x").mkdir(parents=True)
        (r / "runs" / "x" / "run.json").write_text(
            json.dumps({"models": {"agent": {"hf_repo": "Org/Some-Model-7B"}}})
        )
    from analysis.study.__main__ import _model_name

    assert _model_name(runs) == "Some-Model-7B"


def test_compare_with_needs_the_same_runs_seeds_exclusions_and_bootstrap(tmp_path, hyp_primary):
    """The two variants may differ only in rule A2."""
    run, df, x, shared = hyp_primary
    p = shutil.copytree(shared, tmp_path / "p")  # scope.json is edited below
    with pytest.raises(SystemExit, match="bootstrap"):  # other n_boot
        main(
            [
                "--run",
                str(run),
                "--out",
                str(tmp_path / "s1"),
                "--n-boot",
                "60",
                "--exclusions",
                str(x),
                "--keep-a2",
                "--compare-with",
                str(p),
            ]
        )
    (tmp_path / "x2").mkdir()
    other_x = _xfile(
        tmp_path / "x2",
        [
            {
                **A2_BLOCK,
                "domain": df.domain.iloc[0],
                "task": str(df.task.iloc[0]),
                "seed": int(df.seed.iloc[0]),
            }
        ],
    )
    with pytest.raises(SystemExit, match="exclusions sha256"):
        _run([run], tmp_path / "s2", "--keep-a2", "--compare-with", str(p), exclusions=other_x)
    copy = _folder(tmp_path / "run2", df)
    with pytest.raises(SystemExit, match="run folders"):
        _run([copy], tmp_path / "s3", "--keep-a2", "--compare-with", str(p), exclusions=x)
    scope = json.loads((p / "scope.json").read_text())
    (p / "scope.json").write_text(json.dumps({**scope, "seeds_used": [1]}))
    with pytest.raises(SystemExit, match="seeds used"):
        _run([run], tmp_path / "s4", "--keep-a2", "--compare-with", str(p), exclusions=x)
    (p / "scope.json").write_text(json.dumps(scope))
    assert _run([run], tmp_path / "s5", "--keep-a2", "--compare-with", str(p), exclusions=x) == 0
