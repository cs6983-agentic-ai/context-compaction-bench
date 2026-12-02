"""Code-version stamp for derived outputs (review 2026-11-27, fp4-35k.4).

stamp() -> {"sha": `git rev-parse HEAD`, "dirty": tracked files modified?, "dirty_files":
the first `max_files` modified tracked paths (then "... +N more")}. Untracked files do not
count, as in run.json's git record (harness/runlog.py). Outside a git checkout, or without
git, every field is None. Written into run_eval's eval/exclusions.json and the analysis
scope.json under "git".
"""

import pathlib
import subprocess

ROOT = pathlib.Path(__file__).resolve().parents[1]


def stamp(root=ROOT, run=subprocess.run, max_files: int = 20) -> dict:
    def git(*args) -> str:
        return run(["git", *args], cwd=root, capture_output=True, text=True, check=True).stdout

    try:
        sha = git("rev-parse", "HEAD").strip()
        status = git("status", "--porcelain", "--untracked-files=no")
    except (OSError, subprocess.CalledProcessError):
        return {"sha": None, "dirty": None, "dirty_files": None}
    files = [ln[3:].split(" -> ")[-1] for ln in status.splitlines() if ln.strip()]
    more = len(files) - max_files
    return {
        "sha": sha,
        "dirty": bool(files),
        "dirty_files": files[:max_files] + ([f"... +{more} more"] if more > 0 else []),
    }
