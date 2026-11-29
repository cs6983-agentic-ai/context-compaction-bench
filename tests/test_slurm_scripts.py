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


def test_lock_pins_the_delta_stack():
    lock = (SLURM / "vllm-lock.txt").read_text().splitlines()
    for pin in ["vllm==0.34.0", "torch==2.14.0", "transformers==5.22.2", "triton==3.8.0",
                "flashinfer-python==0.7.3"]:
        assert pin in lock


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
                 "enable_thinking", "--enable-prefix-caching", "--seed 0",
                 '--revision "$revision"', '--tokenizer-revision "$revision"']:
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
    # D66: vLLM is started at the cached snapshot's commit SHA, the one server_info records
    assert args[args.index("--revision") + 1] == rev
    assert args[args.index("--tokenizer-revision") + 1] == rev
    info = json.loads(out.read_text())
    assert info["hf_repo"] == "Qwen/Qwen3-8B" and info["revision"] == rev
    assert info["profile"] == "qwen3-8b" and info["served_name"] == "qwen3-8b"
    assert info["serve_cmd"][1:3] == ["serve", "Qwen/Qwen3-8B"]
    assert info["chat_template_sha256"] is None and len(info["tokenizer_config_sha256"]) == 64
    assert set(info) >= {"vllm", "torch", "cuda", "cuda_driver", "gpu"}
    # fp4-35k.33: resolved engine settings parsed from start_vllm's log (the fake vLLM logs
    # none, so every key is there and empty) and the VLLM_* environment
    from harness import vllm_log
    assert set(info["engine"]) == set(vllm_log.KEYS)
    assert all(v is None for v in info["engine"].values())
    assert "VLLM_CACHE_ROOT" in info["vllm_env"] and "VLLM_VENV" not in info["vllm_env"]


def test_common_uses_the_local_litellm_cost_map():
    # Compute nodes have no internet: LiteLLM would try to fetch its cost map from GitHub
    # at import and wait for the request to time out.
    out = subprocess.run(["bash", "-c", f"source {SLURM / 'common.sh'}; "
                          "echo $LITELLM_LOCAL_MODEL_COST_MAP"],
                         env={"FP4_STORE": "/tmp/x", "HOME": "/tmp", "PATH": "/usr/bin:/bin"},
                         capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "True"


# --------------------------------------------------------------------------- #
# EXPECT_SHA guard (fp4-1ey.9 #1): Slurm copies the .sbatch at submit time, but common.sh,
# serve_vllm.sh and all Python are read from the checkout when the job starts.
# --------------------------------------------------------------------------- #
def _repo(tmp_path):
    import os

    repo = tmp_path / "ccb"
    repo.mkdir()
    env = {**os.environ, "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t",
           "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@t"}
    git = lambda *a: subprocess.run(["git", "-C", str(repo), *a], check=True, env=env,  # noqa: E731
                                    capture_output=True, text=True).stdout.strip()
    git("init", "-q")
    (repo / "f.txt").write_text("a\n")
    git("add", "f.txt")
    git("commit", "-qm", "init")
    return repo, git("rev-parse", "HEAD")


def _run_sbatch(name, repo, **env):
    import os

    base = {k: v for k, v in os.environ.items() if k != "EXPECT_SHA"}
    return subprocess.run(["bash", str(SLURM / name)], cwd=repo, capture_output=True, text=True,
                          env={**base, "SLURM_SUBMIT_DIR": str(repo), "SLURM_JOB_ID": "1",
                               "SLURM_ARRAY_TASK_ID": "0", "SLURM_ARRAY_JOB_ID": "1",
                               "MANIFEST": "m.json", "SEEDS": "0", **env})


@pytest.mark.parametrize("name", ["serve_check.sbatch", "smoke.sbatch", "sweep.sbatch"])
def test_expect_sha_guard_stops_a_job_on_another_commit(name, tmp_path):
    repo, head = _repo(tmp_path)
    r = _run_sbatch(name, repo, EXPECT_SHA="0" * 40)
    assert r.returncode == 3, r.stderr
    assert "EXPECT_SHA" in r.stderr and head in r.stderr
    assert "vLLM was not started" in r.stderr


@pytest.mark.parametrize("name", ["serve_check.sbatch", "smoke.sbatch", "sweep.sbatch"])
def test_expect_sha_guard_stops_a_job_with_modified_tracked_files(name, tmp_path):
    repo, head = _repo(tmp_path)
    (repo / "f.txt").write_text("changed\n")
    r = _run_sbatch(name, repo, EXPECT_SHA=head[:12])
    assert r.returncode == 3 and "modified tracked files" in r.stderr


@pytest.mark.parametrize("name", ["serve_check.sbatch", "smoke.sbatch", "sweep.sbatch"])
def test_expect_sha_guard_passes_on_the_submitted_commit(name, tmp_path):
    # the job goes on past the guard (and then fails here: no slurm/common.sh in the repo)
    repo, head = _repo(tmp_path)
    for sha in (head, head[:12], ""):
        r = _run_sbatch(name, repo, EXPECT_SHA=sha)
        assert r.returncode not in (0, 3) and "EXPECT_SHA guard" not in r.stderr
        assert "common.sh" in r.stderr


def test_sweep_sbatch_audit_fixes():
    # fp4-1ey.9 #2 canary, #3 STOP_AFTER, #8 guard before vLLM, #9 shard count, #10, #11
    text = (SLURM / "sweep.sbatch").read_text()
    for line in ["#SBATCH --mem=60g", "export PYTHONUNBUFFERED=1",
                 'SLURM_ARRAY_TASK_COUNT" != "$N_SHARDS"',
                 'squeue -h -j "$SLURM_JOB_ID" -o %L', "-m harness.sweep stop-after",
                 '--stop-after "$STOP_AFTER"', 'CANARY_OUT="$OUT/canary"',
                 '--seeds 1 --limit 13', "--label canary"]:
        assert line in text, line
    start = text.index('start_vllm "$PROFILE"')
    assert text.index("-m harness.sweep check") < start          # CPU guard first
    assert text.index("-m harness.sweep stop-after") < start
    assert text.index('--out "$CANARY_OUT"') > text.index('--out "$OUT"')   # pilot first
    assert "sweep/core" not in text.split('CANARY_OUT="$OUT/canary"')[0].split("\n")[-1]


def test_smoke_sbatch_memory_and_timeout():
    text = (SLURM / "smoke.sbatch").read_text()
    assert "#SBATCH --mem=60g" in text and "timeout 35m" in text


def _fake_sweep_env(tmp_path, run_rc=0):
    """sweep.sbatch in a scratch repo whose common.sh / serve_vllm.sh are stubs, with a fake
    harness python and squeue that log their calls (no GPU, no Slurm)."""
    import os
    import shutil

    repo = tmp_path / "ccb"
    (repo / "slurm").mkdir(parents=True)
    shutil.copy(SLURM / "sweep.sbatch", repo / "slurm" / "sweep.sbatch")
    calls = tmp_path / "calls.txt"
    bin_ = tmp_path / "bin"
    bin_.mkdir()
    (bin_ / "py").write_text(f"""#!/bin/bash
echo "py $*" >> {calls}
case "$3" in
  profile) echo qwen3.5-9b ;;
  stop-after) echo 4800 ;;
  run) case "$*" in *"--label canary"*) exit 0 ;; *) exit {run_rc} ;; esac ;;
esac
""")
    (bin_ / "squeue").write_text(f'#!/bin/bash\necho "squeue $*" >> {calls}\necho 1:59:58\n')
    for f in ("py", "squeue"):
        (bin_ / f).chmod(0o755)
    (repo / "slurm" / "common.sh").write_text(
        f'HARNESS_PY={bin_ / "py"}\nRESULTS_DIR={tmp_path / "results"}\n'
        'API_BASE=http://127.0.0.1:1/v1\n')
    (repo / "slurm" / "serve_vllm.sh").write_text(
        f'start_vllm() {{ echo "start_vllm $*" >> {calls}; }}\n'
        'wait_vllm() { echo 5; }\nserver_info() { echo "{}" > "$1"; }\nstop_vllm() { :; }\n')
    env = {**{k: v for k, v in os.environ.items() if k not in ("EXPECT_SHA", "STOP_AFTER")},
           "PATH": f"{bin_}:{os.environ['PATH']}", "SLURM_SUBMIT_DIR": str(repo),
           "SLURM_JOB_ID": "42", "SLURM_ARRAY_JOB_ID": "41", "SLURM_ARRAY_TASK_ID": "0",
           "SLURM_ARRAY_TASK_COUNT": "1", "MANIFEST": "manifests/pilot-qwen3.5-9b.json",
           "SEEDS": "0", "N_SHARDS": "1", "CANARY": "1"}
    genv = {**os.environ, "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t",
            "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@t"}
    for args in (["init", "-q"], ["add", "-A"], ["commit", "-qm", "init"]):
        subprocess.run(["git", "-C", str(repo), *args], check=True, env=genv)
    return repo, env, calls


def test_sweep_sbatch_pilot_with_canary_flow(tmp_path):
    repo, env, calls = _fake_sweep_env(tmp_path)
    r = subprocess.run(["bash", str(repo / "slurm" / "sweep.sbatch")], cwd=repo, env=env,
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    log = calls.read_text().splitlines()
    order = [x.split()[3] if x.startswith("py") else x.split()[0] for x in log]
    assert order == ["profile", "check", "check", "squeue", "stop-after", "start_vllm",
                     "run", "run"]
    pilot, canary = [x for x in log if " run " in x]
    assert "--stop-after 4800" in pilot and "--shard 0/1" in pilot
    assert "manifests/core-qwen3.5-9b.json" in canary and "/canary" in canary
    assert "--seeds 1 --limit 13" in canary and "sweep/pilot-qwen3.5-9b/canary" in canary
    assert "warning" not in r.stderr and "SWEEP SHARD OK" in r.stdout


def test_sweep_sbatch_warns_on_shard_count_and_keeps_the_pilot_exit_code(tmp_path):
    repo, env, calls = _fake_sweep_env(tmp_path, run_rc=1)
    env.update(SLURM_ARRAY_TASK_COUNT="2", STOP_AFTER="100")
    r = subprocess.run(["bash", str(repo / "slurm" / "sweep.sbatch")], cwd=repo, env=env,
                       capture_output=True, text=True)
    assert r.returncode == 1
    assert "this array has 2 tasks but N_SHARDS=1" in r.stderr
    log = calls.read_text()
    assert "squeue" not in log and "--stop-after 100" in log
    assert log.count(" run ") == 2                 # the canary still ran after the failure


@pytest.mark.parametrize("profile", PROFILES)
def test_pinned_revisions_match_the_delta_doc(profile):
    from harness.tokens import PINNED
    repo, rev = PINNED[profile].removeprefix("hf:").split("@")
    assert f"HF_REPO={repo}" in (SLURM / "models" / f"{profile}.env").read_text()
    assert f"| {repo} | `{rev}` |" in (SLURM.parent / "docs/setup/delta.md").read_text()
