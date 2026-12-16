"""Makefile (spec §8): every documented target exists and builds the right command."""

import pathlib
import shutil
import subprocess

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
MAKE = shutil.which("make")
pytestmark = pytest.mark.skipif(MAKE is None, reason="make not installed")


def make(*args):
    return subprocess.run([MAKE, "-C", str(ROOT), *args], capture_output=True, text=True)


@pytest.mark.parametrize(
    "target",
    [
        "help",
        "setup",
        "test",
        "test-integration",
        "lint",
        "preflight",
        "budgets",
        "replay",
        "reproduce",
        "sweep-local",
        "sweep",
        "collect",
        "prompts",
        "eval",
        "analysis",
        "a2",
    ],
)
def test_target_exists(target):
    r = make("-n", target, "RUN=results/sweep/x")
    assert r.returncode == 0, r.stderr
    assert "up to date" not in r.stdout and "Nothing to be done" not in r.stdout  # .PHONY


def test_reproduce_covers_both_models():
    out = make("-n", "reproduce").stdout
    for model in ("qwen3-8b", "qwen3.5-9b"):
        assert f"harness.budgets --tokenizer {model}" in out
        assert (
            f"harness.reproduce replay out/reproduce/replay-{model} results/replay/{model}" in out
        )


def test_sweep_local_is_a_tiny_run():
    out = make("-n", "sweep-local", "LOCAL_MODEL=hosted_vllm/m").stdout
    assert "harness.sweep run --manifest manifests/core-qwen3.5-9b.json" in out
    assert "--limit 2" in out and "--model hosted_vllm/m" in out and "--out out/sweep-local" in out


@pytest.mark.parametrize("target", ["eval", "analysis", "a2", "prompts"])
def test_eval_and_analysis_need_run(target):
    r = make(target)
    assert r.returncode != 0 and f"make {target} RUN=" in r.stderr


def test_eval_and_analysis_commands():
    out = make("-n", "eval", "RUN=results/sweep/x").stdout
    assert "harness.evaluation.run_eval --run results/sweep/x" in out
    out = make("-n", "eval", "RUN=r", "TOKENIZER=qwen3-8b", "EXCLUSIONS=x.json").stdout
    assert "--tokenizer qwen3-8b" in out and "--exclusions x.json" in out
    out = make("-n", "analysis", "RUN=results/sweep/x").stdout
    assert "analysis.study --run results/sweep/x" in out
    out = make("-n", "analysis", "RUN=r", "N_BOOT=50", "EXCLUSIONS=x.json").stdout
    assert "--n-boot 50" in out and "--exclusions x.json" in out
    assert "--keep-a2" not in out


def test_analysis_merges_seed_folders_and_runs_the_a2_sensitivity():
    out = make(
        "-n",
        "analysis",
        "RUN=results/s1 results/s2 results/s3",
        "ANALYSIS_OUT=results/merged/analysis",
    ).stdout
    assert (
        "analysis.study --run results/s1 --run results/s2 --run results/s3 "
        "--out results/merged/analysis"
    ) in out
    out = make(
        "-n", "analysis", "RUN=a b", "ANALYSIS_OUT=o", "KEEP_A2=1", "PLANNED_SEEDS=1,2,3"
    ).stdout
    assert "--keep-a2" in out and "--planned-seeds 1,2,3" in out
    for off in ("KEEP_A2=0", "KEEP_A2=", "KEEP_A2=no"):
        assert "--keep-a2" not in make("-n", "analysis", "RUN=a", off).stdout, off
    out = make("-n", "analysis", "RUN=a", "KEEP_A2=1", "COMPARE_WITH=p/analysis").stdout
    assert "--keep-a2 --compare-with p/analysis" in out
    out = make("-n", "a2", "RUN=results/s1 results/s2").stdout
    assert "analysis.study.first_turn --run results/s1 --run results/s2 --write" in out


def test_reproduce_with_run_adds_eval_and_analysis():
    out = make("-n", "reproduce", "RUN=results/sweep/x").stdout
    assert "harness.evaluation.run_eval --run results/sweep/x" in out
    assert "analysis.study --run results/sweep/x" in out
    assert "run_eval" not in make("-n", "reproduce").stdout


def test_collect_needs_run():
    r = make("collect")
    assert r.returncode != 0 and "RUN=" in r.stderr


def _head():
    return subprocess.run(
        ["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True
    ).stdout.strip()


def test_pilot_prints_the_one_shard_pilot_command_with_canary():
    r = make("pilot", "MODEL=qwen3.5-9b")
    assert r.returncode == 0, r.stderr
    assert r.stdout.strip().splitlines() == [
        "sbatch --array=0 --time=02:00:00 --job-name=fp4-pilot --export=ALL,"
        f"EXPECT_SHA={_head()},MANIFEST=manifests/pilot-qwen3.5-9b.json,SEEDS=0,"
        "N_SHARDS=1,N_WORKERS=10,CANARY=1 slurm/sweep.sbatch"
    ]


def test_sweep_submits_n_shards_with_the_pinned_commit():
    out = make("-n", "sweep", "N_SHARDS=12", "SEEDS=1").stdout
    assert "sbatch --array=0-11 --time=06:00:00 --export=ALL," in out
    assert f"EXPECT_SHA={_head()}," in out and "SEEDS=1,N_SHARDS=12,N_WORKERS=10" in out


def test_prompts_command():
    out = make("-n", "prompts", "RUN=results/x").stdout
    assert "scripts/dump_prompts.py --run results/x" in out and "--commit" not in out
    assert "--commit abc1234" in make("-n", "prompts", "RUN=results/x", "COMMIT=abc1234").stdout
