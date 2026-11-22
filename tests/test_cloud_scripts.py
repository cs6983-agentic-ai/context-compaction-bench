"""cloud/: the rented-GPU route runs the Delta job scripts unchanged (docs/setup/cloud.md)."""
import os
import pathlib
import stat
import subprocess

ROOT = pathlib.Path(__file__).resolve().parents[1]
CLOUD = ROOT / "cloud"


def _bash(script: str, env: dict) -> str:
    return subprocess.run(["bash", "-c", script], cwd=ROOT, env=env, check=True,
                          capture_output=True, text=True).stdout


def test_cloud_scripts_are_valid_bash_and_executable():
    for name in ["env.sh", "setup.sh", "run.sh", "bin/squeue"]:
        p = CLOUD / name
        subprocess.run(["bash", "-n", str(p)], check=True)
        if name != "env.sh":
            assert p.stat().st_mode & stat.S_IXUSR, f"{name} is not executable"


def test_env_points_every_delta_path_at_fp4_home(tmp_path):
    env = {"PATH": os.environ["PATH"], "HOME": str(tmp_path), "FP4_HOME": str(tmp_path / "f"),
           "SLURM_JOB_ID": "x", "VLLM_PORT": "8123"}
    out = _bash("source cloud/env.sh; source slurm/common.sh; "
                "echo $VLLM_VENV $HF_HOME $VLLM_CACHE_ROOT $TORCHINDUCTOR_CACHE_DIR "
                "$TRITON_CACHE_DIR $RESULTS_DIR $API_BASE; command -v squeue", env)
    f = tmp_path / "f"
    assert out.split() == [f"{f}/vllm-venv", f"{f}/hf", f"{f}/cache/vllm", f"{f}/cache/inductor",
                           f"{f}/cache/triton", f"{f}/results", "http://127.0.0.1:8123/v1",
                           str(CLOUD / "bin/squeue")]
    assert "/work/" not in out


def test_pinned_revisions_match_the_delta_doc():
    doc = (ROOT / "docs/setup/delta.md").read_text()
    env = {"PATH": os.environ["PATH"], "HOME": "/tmp"}
    for profile in ["qwen3.5-9b", "qwen3-8b"]:
        repo, rev = _bash(f"source cloud/env.sh; fp4_model_repo {profile}", env).split()
        assert f"| {repo} | `{rev}` |" in doc
        assert f"HF_REPO={repo}" in (ROOT / f"slurm/models/{profile}.env").read_text()


def test_lock_pins_the_delta_stack():
    lock = (CLOUD / "vllm-lock.txt").read_text().splitlines()
    for pin in ["vllm==0.34.0", "torch==2.14.0", "transformers==5.22.2", "triton==3.8.0",
                "flashinfer-python==0.7.3"]:
        assert pin in lock


def test_run_sh_never_passes_stop_after_zero():
    # --stop-after 0 means "no deadline" to harness.sweep, so HOURS=0 must become 1 s.
    src = (CLOUD / "run.sh").read_text()
    line = next(x for x in src.splitlines() if x.startswith("STOP_AFTER=$(awk"))
    for hours, want in [("0", "1"), ("0.5", "1800"), ("20", "72000")]:
        got = _bash(f'HOURS={hours}; {line}; echo $STOP_AFTER', {"PATH": os.environ["PATH"]})
        assert got.strip() == want
