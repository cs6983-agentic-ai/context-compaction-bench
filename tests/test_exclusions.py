"""analysis/study/exclusions.py: the pre-registered exclusions file (PREREG §11, U14, U17)."""
import json

import pandas as pd
import pytest

from analysis.study import exclusions as ex

TASK = {"domain": "retail", "task": "88", "rule": "preflight", "scope": "task",
        "reason": "preflight: gold write errors", "date": "2026-11-20"}
GOLD = {"domain": "airline", "task": "7", "rule": "U17", "scope": "gold_write",
        "tool": "cancel_reservation", "reason": "two reviewers", "date": "2026-11-20"}
BLOCK = {"domain": "retail", "task": "20", "rule": "U14", "scope": "block", "seed": 1,
         "reason": "3 infra failures", "date": "2026-11-20"}


def write(tmp_path, entries):
    p = tmp_path / "exclusions.json"
    p.write_text(json.dumps({"exclusions": entries}))
    return p


def test_committed_file_is_valid_and_empty():
    e = ex.load()
    assert e.entries == () and e.path.endswith("analysis/study/exclusions.json")


def test_episode_and_gold_write_scopes(tmp_path):
    e = ex.load(write(tmp_path, [TASK, GOLD, BLOCK]))
    assert e.drops_episode("retail", "88", 2)["rule"] == "preflight"      # every seed
    assert e.drops_episode("retail", 20, 1)["rule"] == "U14"
    assert e.drops_episode("retail", "20", 2) is None                     # other seed kept
    assert e.drops_episode("airline", "7", 1) is None                     # only a gold write
    assert e.gold_tools("airline", "7") == {"cancel_reservation"}
    assert e.gold_tools("retail", "88") == frozenset()
    assert e.gold_write_entries == [GOLD]


@pytest.mark.parametrize("bad, msg", [
    ({**TASK, "rule": "outcome"}, "unknown rule"),
    ({**TASK, "scope": "gold_write"}, "allows scope"),
    ({**GOLD, "tool": None}, "'tool' is required"),
    ({**BLOCK, "seed": None}, "'seed' is required"),
    ({**TASK, "reason": ""}, "missing 'reason'"),
    ({**TASK, "date": "Nov 20"}, "YYYY-MM-DD"),
    ({**TASK, "policy": "L3"}, "every condition"),
    ({**TASK, "domain": "telecom"}, "unknown domain"),
])
def test_validation(tmp_path, bad, msg):
    with pytest.raises(ValueError, match=msg):
        ex.load(write(tmp_path, [bad]))


def test_filter_episodes_applies_to_every_condition(tmp_path):
    e = ex.load(write(tmp_path, [TASK, BLOCK]))
    df = pd.DataFrame([{"episode_id": f"{d}_{t}_{p}_s{s}", "domain": d, "task": t, "seed": s,
                        "policy": p} for d, t in (("retail", "88"), ("retail", "20"),
                                                  ("airline", "7"))
                       for p in ("L0", "L2", "L3") for s in (1, 2)])
    kept, dropped = ex.filter_episodes(df, e)
    assert len(dropped) == 6 + 3 and len(kept) == 18 - 9
    assert not ((kept["task"] == "88").any())
    assert set(kept.loc[kept["task"] == "20", "seed"]) == {2}


def test_check_gold_writes(tmp_path):
    e = ex.load(write(tmp_path, [TASK, GOLD]))
    ex.check_gold_writes(e, {"exclusions": [GOLD, BLOCK]})       # episode-level may differ
    with pytest.raises(ValueError, match="make eval"):
        ex.check_gold_writes(e, None)
    with pytest.raises(ValueError, match="make eval"):
        ex.check_gold_writes(ex.load(write(tmp_path, [TASK])), {"exclusions": [GOLD]})
    ex.check_gold_writes(ex.load(write(tmp_path, [TASK])), None)


def test_study_cli_applies_and_reports_exclusions(tmp_path, capsys):
    """analysis.study drops excluded tasks from the CSVs (every condition), prints the count
    and writes it to numbers.tex; gold_write entries need a matching eval/exclusions.json."""
    from analysis.study.__main__ import main
    from tests.test_figures import _write_run
    from tests.test_numbers import parse
    run_dir = _write_run(tmp_path)
    episodes = pd.read_csv(run_dir / "eval" / "episodes.csv", dtype={"task": str})
    n88 = int((episodes["task"] == "88").sum())
    xfile = write(tmp_path, [TASK])
    out = tmp_path / "out"
    assert main(["--run", str(run_dir), "--out", str(out), "--n-boot", "50",
                 "--exclusions", str(xfile)]) == 0
    printed = capsys.readouterr().out
    assert f"{n88} episodes excluded" in printed
    assert f"{len(episodes) - n88} episodes" in printed
    m = parse((out / "numbers.tex").read_text())
    assert (m["ExclusionEntries"], m["ExcludedTasks"], m["ExcludedEpisodes"],
            m["ExcludedGoldWrites"]) == ("1", "1", str(n88), "0")
    with pytest.raises(SystemExit, match="make eval"):
        main(["--run", str(run_dir), "--out", str(out), "--n-boot", "50",
              "--exclusions", str(write(tmp_path, [GOLD]))])


def test_blocks_lists_block_scope_entries(tmp_path):
    e = ex.load(write(tmp_path, [TASK, GOLD, BLOCK]))
    assert e.blocks() == frozenset({("retail", "20", 1)})
    assert ex.load(write(tmp_path, [TASK])).blocks() == frozenset()


def test_study_cli_block_exclusion_keeps_the_seed_complete(tmp_path, capsys):
    """Review B2 + U14: a (task, seed) block excluded by rule U14 must not make its seed
    incomplete, so T1, hypotheses.json and the figures still use both seeds."""
    from analysis.study.__main__ import main
    from tests.test_figures import _write_run
    run_dir = _write_run(tmp_path)
    block = {**BLOCK, "task": "40", "seed": 1}
    out = tmp_path / "out"
    assert main(["--run", str(run_dir), "--out", str(out), "--n-boot", "50",
                 "--exclusions", str(write(tmp_path, [block]))]) == 0
    t1 = pd.read_csv(out / "tables" / "T1_contrasts.csv", dtype={"seeds": str}).set_index("id")
    assert t1.loc["A2", "seeds"] == "1,2"
    f1 = pd.read_csv(out / "figures" / "F1_accuracy_vs_r.csv")
    l0 = f1[(f1["scope"] == "all") & (f1["policy"] == "L0")]
    assert l0["n_episodes"].item() == 7 * 2 - 1
