"""Static checks on the Delta scripts: valid bash, right account, 1 GPU, model profiles."""
import pathlib
import subprocess

import pytest

SLURM = pathlib.Path(__file__).resolve().parents[1] / "slurm"
SCRIPTS = ["common.sh", "serve_vllm.sh", "serve_check.sbatch", "smoke.sbatch"]
PROFILES = ["qwen3.5-9b", "qwen3-8b"]


@pytest.mark.parametrize("name", SCRIPTS)
def test_script_is_valid_bash(name):
    subprocess.run(["bash", "-n", str(SLURM / name)], check=True)


@pytest.mark.parametrize("name", ["serve_check.sbatch", "smoke.sbatch"])
def test_sbatch_uses_gpu_account_and_one_gpu(name):
    text = (SLURM / name).read_text()
    assert "#SBATCH --account=bjff-delta-gpu" in text
    assert "#SBATCH --gpus-per-node=1" in text
    assert "#SBATCH --time=" in text


@pytest.mark.parametrize("profile", PROFILES)
def test_model_profile_has_required_keys(profile):
    keys = {
        line.split("=", 1)[0]
        for line in (SLURM / "models" / f"{profile}.env").read_text().splitlines()
        if "=" in line and not line.startswith("#")
    }
    assert {"HF_REPO", "SERVED_NAME", "TOOL_PARSER", "EXTRA_FLAGS"} <= keys


def test_smoke_writes_outside_the_checkout():
    # Results are committed on the Mac; if the Delta checkout also held them as untracked
    # files, the next `git pull` on Delta would refuse to overwrite them.
    assert 'RESULTS_DIR="${RESULTS_DIR:-$HOME/ccb-results}"' in (SLURM / "common.sh").read_text()
    text = (SLURM / "smoke.sbatch").read_text()
    assert 'OUT="$RESULTS_DIR/smoke/$SLURM_JOB_ID"' in text
    assert "git status --porcelain --untracked-files=no" in text


def test_serve_flags_match_spec():
    text = (SLURM / "serve_vllm.sh").read_text()
    for flag in ["--max-model-len 40960", "--enable-auto-tool-choice", "--tool-call-parser",
                 "enable_thinking", "--enable-prefix-caching", "--seed 0"]:
        assert flag in text
