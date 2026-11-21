"""Static checks on the Delta scripts: valid bash, right account, 1 GPU, model profiles."""
import pathlib
import subprocess

import pytest

SLURM = pathlib.Path(__file__).resolve().parents[1] / "slurm"
SCRIPTS = ["common.sh", "serve_vllm.sh", "serve_check.sbatch", "smoke.sbatch", "sweep.sbatch"]
PROFILES = ["qwen3.5-9b", "qwen3-8b"]


@pytest.mark.parametrize("name", SCRIPTS)
def test_script_is_valid_bash(name):
    subprocess.run(["bash", "-n", str(SLURM / name)], check=True)


@pytest.mark.parametrize("name", ["serve_check.sbatch", "smoke.sbatch", "sweep.sbatch"])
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


def test_sweep_sbatch_conventions():
    text = (SLURM / "sweep.sbatch").read_text()
    for line in ["#SBATCH --partition=gpuA100x4,gpuA40x4", "#SBATCH --array=0-9",
                 "#SBATCH --output=slurm-%x-%A_%a.out", "trap stop_vllm EXIT",
                 'OUT="$RESULTS_DIR/sweep/$RUN_NAME"', 'N_SHARDS="${N_SHARDS:-10}"',
                 "-m harness.sweep profile", "-m harness.sweep run", '--shard "$SHARD/$N_SHARDS"',
                 '--billed-since "$JOB_START"', 'server_info "$LOGS/server.json"',
                 "gpuA100x4-preempt,gpuA40x4-preempt",
                 "git status --porcelain --untracked-files=no"]:
        assert line in text, line


def test_start_vllm_runs_the_pinned_flags_and_server_info_records_them(tmp_path):
    """Fake vLLM venv and HF cache: start_vllm's command and server_info's JSON, no GPU."""
    import json
    import os
    import sys

    venv = tmp_path / "vllm-venv" / "bin"
    venv.mkdir(parents=True)
    (venv / "vllm").write_text('#!/bin/bash\nprintf "%s\\n" "$@"\n')
    (venv / "vllm").chmod(0o755)
    (venv / "python").symlink_to(sys.executable)
    rev = "b968826d9c46dd6066d109eabc6255188de91218"
    repo = tmp_path / "hf" / "hub" / "models--Qwen--Qwen3-8B"
    (repo / "refs").mkdir(parents=True)
    (repo / "refs" / "main").write_text(rev)
    (repo / "snapshots" / rev).mkdir(parents=True)
    (repo / "snapshots" / rev / "tokenizer_config.json").write_text("{}")
    log, out = tmp_path / "vllm.log", tmp_path / "server.json"
    script = (f'set -euo pipefail; source "{SLURM}/common.sh"; source "{SLURM}/serve_vllm.sh"; '
              f'start_vllm qwen3-8b "{log}"; wait "$VLLM_PID"; server_info "{out}"')
    subprocess.run(["bash", "-c", script], check=True,
                   env={**os.environ, "FP4_STORE": str(tmp_path)})
    args = log.read_text().splitlines()
    assert args[:2] == ["serve", "Qwen/Qwen3-8B"]
    assert "--max-model-len" in args and args[args.index("--max-model-len") + 1] == "40960"
    assert args[args.index("--tool-call-parser") + 1] == "hermes"
    info = json.loads(out.read_text())
    assert info["hf_repo"] == "Qwen/Qwen3-8B" and info["revision"] == rev
    assert info["profile"] == "qwen3-8b" and info["served_name"] == "qwen3-8b"
    assert info["serve_cmd"][1:3] == ["serve", "Qwen/Qwen3-8B"]
    assert info["chat_template_sha256"] is None and len(info["tokenizer_config_sha256"]) == 64
    assert set(info) >= {"vllm", "torch", "cuda", "cuda_driver", "gpu"}


def test_common_uses_the_local_litellm_cost_map():
    # Compute nodes have no internet: LiteLLM would try to fetch its cost map from GitHub
    # at import and wait for the request to time out.
    out = subprocess.run(["bash", "-c", f"source {SLURM / 'common.sh'}; "
                          "echo $LITELLM_LOCAL_MODEL_COST_MAP"],
                         env={"FP4_STORE": "/tmp/x", "HOME": "/tmp", "PATH": "/usr/bin:/bin"},
                         capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "True"
