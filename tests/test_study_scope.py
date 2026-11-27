"""python -m analysis.study: seeds merged from several folders, the whole-seed rule (amendment
A2), the manifest's global task set (review B2) and the primary / sensitivity (A2) variants."""
import json

import pandas as pd
import pytest

from analysis.study import present as pr
from analysis.study.__main__ import main
from tests.test_figures import make_run
from tests.test_numbers import parse

A2_BLOCK = {"domain": "retail", "task": "40", "rule": "A2", "scope": "block", "seed": 2,
            "reason": "first user message ###OUT-OF-SCOPE###", "date": "2026-11-26"}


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
REAL = {"airline": {"0": "8", "3": "11", "7": "7"},
        "retail": {"12": "1", "40": "40", "57": "2", "88": "88"}}


def _seed_folders(tmp_path, seed3=None, real_ids=False):
    """Seeds 1 and 2 (make_run) in two folders, plus an optional seed-3 folder built from
    seed 1's rows by `seed3(frame) -> frame`. real_ids: tasks renamed to study tasks (REAL),
    without leaves."""
    eps, lvs = make_run()
    if real_ids:
        new = [REAL[d][t] for d, t in zip(eps.domain, eps.task)]
        eps = eps.assign(episode_id=[f"{d}_{n}_" + i.split("_", 2)[2] for d, n, i in
                                     zip(eps.domain, new, eps.episode_id)], task=new)
    out = []
    for s in (1, 2):
        e = eps[eps.seed == s]
        out.append(_folder(tmp_path / f"s{s}", e, None if real_ids else
                           lvs[lvs.episode_id.isin(e.episode_id)]))
    if seed3 is not None:
        e = seed3(eps[eps.seed == 1]).assign(seed=3)
        e = e.assign(episode_id=e.episode_id.str.replace(r"_s1$", "_s3", regex=True))
        out.append(_folder(tmp_path / "s3", e))
    return out


def _xfile(tmp_path, entries):
    p = tmp_path / "exclusions.json"
    p.write_text(json.dumps({"exclusions": entries}))
    return p


def _run(runs, out, *extra, exclusions):
    args = [x for r in runs for x in ("--run", str(r))]
    return main(args + ["--out", str(out), "--n-boot", "50", "--exclusions", str(exclusions),
                        *extra])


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
    assert "seed 3 dropped as incomplete: 42 (domain, task, condition) cells missing" in printed
    scope = json.loads((out / "scope.json").read_text())
    assert scope["seeds_used"] == [1, 2] and scope["seeds_dropped_incomplete"] == {"3": 42}
    assert scope["n_episodes"] == 182
    t1 = pd.read_csv(out / "tables" / "T1_contrasts.csv", dtype={"seeds": str})
    assert set(t1["seeds"].dropna()) == {"1,2"}
    assert json.loads((out / "presentation.json").read_text())["seed_note"] == \
        "Seeds 1 and 2 only; seed 3 pending."


def test_complete_seed_3_is_used(tmp_path, capsys):
    runs = _seed_folders(tmp_path, seed3=lambda e: e)
    out = tmp_path / "merged"
    assert _run(runs, out, exclusions=_xfile(tmp_path, [])) == 0
    assert "dropped as incomplete" not in capsys.readouterr().out
    scope = json.loads((out / "scope.json").read_text())
    assert scope["seeds_used"] == [1, 2, 3] and scope["n_episodes"] == 273
    t1 = pd.read_csv(out / "tables" / "T1_contrasts.csv", dtype={"seeds": str})
    assert set(t1["seeds"].dropna()) == {"1,2,3"}


def _manifest(tmp_path, domains):
    core = json.loads((pr.Path(__file__).parents[1] / "manifests" /
                       "core-qwen3.5-9b.json").read_text())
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
    assert "seed 1 dropped as incomplete: 13" in capsys.readouterr().out
    # ... unless that task is excluded as a whole
    whole = {"domain": "retail", "task": "20", "rule": "preflight", "scope": "task",
             "reason": "test", "date": "2026-11-26"}
    assert _run(runs, tmp_path / "c", "--manifest", str(bigger),
                exclusions=_xfile(tmp_path, [whole])) == 0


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
    assert sp["seeds_used"] == ss["seeds_used"] == [1, 2]   # the A2 block keeps seed 2 complete
    assert sp["exclusions"]["blocks_by_rule"] == {"A2": 1} and ss["exclusions"]["a2_blocks_kept"] == 1

    mp, ms = (parse((d / "numbers.tex").read_text()) for d in (prim, sens))
    assert (mp["AnalysisVariant"], mp["ExcludedBlocksAtwo"], mp["ExcludedEpisodesAtwo"],
            mp["ExcludedEpisodes"]) == ("primary", "1", "13", "13")
    assert all(k.startswith("KeepAtwo") for k in ms)         # \input-able next to the primary
    assert (ms["KeepAtwoAnalysisVariant"], ms["KeepAtwoExcludedBlocksAtwo"],
            ms["KeepAtwoExcludedEpisodes"]) == ("sensitivity", "0", "0")
    fp, fs = (json.loads((d / "presentation.json").read_text()) for d in (prim, sens))
    assert "Sensitivity" not in fp["seed_note"] and fp["variant"] is None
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
    assert json.loads((run / "analysis-keepA2" / "scope.json").read_text())["variant"] == \
        "sensitivity"


def test_sensitivity_refuses_csvs_that_dropped_a2_blocks(tmp_path):
    """CSVs from an evaluator that dropped the A2 block cannot give the A2-kept result."""
    eps, lvs = make_run()
    blk = (eps.domain == "retail") & (eps.task == "40") & (eps.seed == 2)
    run = _folder(tmp_path / "run", eps[~blk], record={
        "exclusions": [A2_BLOCK], "n_excluded_episodes": int(blk.sum()),
        "excluded_episodes": sorted(eps.loc[blk, "episode_id"].str.replace(
            r"_(L\d)_s2$", r"_\1_r1.0_s2", regex=True))})
    x = str(_xfile(tmp_path, [A2_BLOCK]))
    with pytest.raises(SystemExit, match="run make eval again"):
        main(["--run", str(run), "--n-boot", "50", "--exclusions", x, "--keep-a2"])
