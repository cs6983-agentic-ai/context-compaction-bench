"""Sweep bookkeeping: run.json and attempts.csv (spec §6.8, §8, §11).

Every sweep invocation (one SLURM array task, or one local run) writes its own directory,
so array tasks running at the same time never share a file:
  <out>/runs/<run_key>/run.json      provenance; written at start, updated after every
                                     episode and at the end (status, counts, SU used)
  <out>/runs/<run_key>/attempts.csv  one row per attempt, infra failures and re-runs included
`collect` merges them into the two files the spec names:
  <out>/run.json       every invocation's record plus SU totals
  <out>/attempts.csv   every attempt, oldest first

run_key = <UTC start>-j<array job>_<array task> (or j<job>, or local<pid>), so keys sort by
start time and a requeued job gets a new key.

SU used = GPUs x hours since the job started x the partition's factor (spec §3,
docs/setup/delta-jobs.md). It is an estimate;
`accounts` is the authority.
"""

import csv
import datetime
import hashlib
import importlib.metadata
import json
import os
import pathlib
import platform
import shlex
import socket
import subprocess
import sys
import threading
import time
from collections import Counter

from harness import tokens
from harness.config import TAU2_SHA

ROOT = pathlib.Path(__file__).resolve().parents[1]
CHARGE = {"gpuA100x4": 1.0, "gpuA40x4": 0.5, "gpuH200x8": 3.0}  # SU per GPU-hour
ATTEMPT_FIELDS = [
    "started_utc",
    "run_key",
    "episode_id",
    "attempt",
    "status",
    "termination",
    "retryable",
    "reward",
    "seconds",
    "error",
    "domain",
    "task_id",
    "policy",
    "r",
    "seed",
    "host",
]
SLURM_KEYS = (
    "SLURM_JOB_ID",
    "SLURM_ARRAY_JOB_ID",
    "SLURM_ARRAY_TASK_ID",
    "SLURM_JOB_PARTITION",
    "SLURM_JOB_NODELIST",
    "SLURM_GPUS_ON_NODE",
    "SLURM_RESTART_COUNT",
)


def utc(ts: float | None = None) -> str:
    ts = time.time() if ts is None else ts
    return datetime.datetime.fromtimestamp(ts, datetime.UTC).isoformat(timespec="seconds")


def sha256_file(path) -> str:
    return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()


def run_key(env=None, now: float | None = None) -> str:
    env = os.environ if env is None else env
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime(now))
    if env.get("SLURM_ARRAY_JOB_ID"):
        tag = f"j{env['SLURM_ARRAY_JOB_ID']}_{env.get('SLURM_ARRAY_TASK_ID', '')}"
    elif env.get("SLURM_JOB_ID"):
        tag = f"j{env['SLURM_JOB_ID']}"
    else:
        tag = f"local{os.getpid()}"
    return f"{stamp}-{tag}"


def charge_factor(partition: str | None) -> float | None:
    """SU per GPU-hour; 0 off Delta (no partition); None for a partition we don't know."""
    if not partition:
        return 0.0
    if partition.endswith("-interactive"):
        return 2.0
    if partition.endswith("-preempt"):
        return 0.5
    return CHARGE.get(partition)


def su_used(start: float, now: float, gpus: int, factor: float | None) -> float | None:
    if factor is None:
        return None
    return round(gpus * (now - start) / 3600 * factor, 4)


# --------------------------------------------------------------------------- #
# attempts.csv
# --------------------------------------------------------------------------- #
class AttemptLog:
    """Thread-safe appender: workers log each attempt as soon as it ends."""

    def __init__(self, path, key: str):
        self.path, self.key = pathlib.Path(path), key
        self._lock = threading.Lock()
        self._host = socket.gethostname()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if not self.path.exists():
            with open(self.path, "w", newline="") as f:
                csv.DictWriter(f, fieldnames=ATTEMPT_FIELDS).writeheader()

    def write(
        self,
        spec: dict,
        attempt: int,
        t0: float,
        status: str,
        summary: dict | None = None,
        error: str | None = None,
    ) -> None:
        s = summary or {}
        row = {
            "started_utc": utc(t0),
            "run_key": self.key,
            "episode_id": spec["id"],
            "attempt": attempt,
            "status": status,
            "termination": s.get("termination"),
            "retryable": s.get("retryable"),
            "reward": s.get("reward"),
            "seconds": round(time.time() - t0, 1),
            "error": (error or "")[:300],
            **{k: spec[k] for k in ("domain", "task_id", "policy", "r", "seed")},
            "host": self._host,
        }
        with self._lock, open(self.path, "a", newline="") as f:
            csv.DictWriter(f, fieldnames=ATTEMPT_FIELDS).writerow(row)


def attempt_rows(out_dir) -> list[dict]:
    rows = []
    for p in sorted(pathlib.Path(out_dir).glob("runs/*/attempts.csv")):
        with open(p, newline="") as f:
            rows += list(csv.DictReader(f))
    return sorted(rows, key=lambda r: (r["started_utc"], r["run_key"]))


def prior_attempts(out_dir) -> Counter:
    """Attempts already made per episode id, over every invocation in `out_dir`."""
    return Counter(r["episode_id"] for r in attempt_rows(out_dir))


# --------------------------------------------------------------------------- #
# run.json
# --------------------------------------------------------------------------- #
def _git(cwd, *args) -> str | None:
    try:
        return subprocess.run(
            ["git", *args], cwd=cwd, capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _version(dist: str) -> str | None:
    try:
        return importlib.metadata.version(dist)
    except importlib.metadata.PackageNotFoundError:
        return None


def provenance(
    manifest: dict,
    argv: list[str],
    *,
    budgets_path,
    preflight_path,
    server: dict | None = None,
    env=None,
    overrides: dict | None = None,
) -> dict:
    """The fixed part of run.json (spec §6.8, §8). `server` comes from slurm's server_info."""
    env = os.environ if env is None else env
    server = server or {}
    dirty = _git(ROOT, "status", "--porcelain", "--untracked-files=no")
    tok = tokens.current()
    return {
        "command": shlex.join([sys.executable, "-m", "harness.sweep", *argv]),
        "manifest": {
            "path": manifest["_path"],
            "sha256": manifest["_sha256"],
            "name": manifest["name"],
        },
        "git": {
            "sha": _git(ROOT, "rev-parse", "HEAD"),
            "dirty": None if dirty is None else bool(dirty),
        },
        "tau2_sha": TAU2_SHA,
        "tau2_clone_sha": _git(ROOT / "tau2bench", "rev-parse", "HEAD"),
        "versions": {
            "python": platform.python_version(),
            "litellm": _version("litellm"),
            "tau2": _version("tau2"),
            **{k: server.get(k) for k in ("vllm", "torch", "cuda", "cuda_driver")},
        },
        "models": {
            "agent": manifest["agent"],
            "user": manifest["user"],
            "overrides": overrides or {},
        },
        "server": server,
        "budgets": {"path": str(budgets_path), "sha256": sha256_file(budgets_path)},
        "preflight": {"path": str(preflight_path), "sha256": sha256_file(preflight_path)},
        "tokenizer": {"spec": tok["spec"], "sha256": tok["sha256"]},
        "slurm": {k: env.get(k) for k in SLURM_KEYS},
        "host": socket.gethostname(),
    }


class RunRecord:
    """<out>/runs/<key>/run.json, rewritten atomically on every update."""

    def __init__(
        self,
        out_dir,
        key: str,
        base: dict,
        *,
        billed_since: float,
        factor: float | None,
        gpus: int = 1,
        clock=time.time,
    ):
        self.dir = pathlib.Path(out_dir) / "runs" / key
        self.path = self.dir / "run.json"
        self.dir.mkdir(parents=True, exist_ok=True)
        self._clock, self._since, self._factor, self._gpus = clock, billed_since, factor, gpus
        self.data = {
            **base,
            "run_key": key,
            "status": "running",
            "start_utc": utc(clock()),
            "billed_since_utc": utc(billed_since),
            "end_utc": None,
            "gpus": gpus,
            "charge_factor": factor,
            "su_used": None,
        }
        self.update()

    def update(self, end: bool = False, **fields) -> None:
        now = self._clock()
        self.data.update(fields)
        self.data["su_used"] = su_used(self._since, now, self._gpus, self._factor)
        if end:
            self.data["end_utc"] = utc(now)
        tmp = self.path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(self.data, indent=1) + "\n")
        os.replace(tmp, self.path)


def collect(out_dir, extra: dict | None = None) -> dict:
    """Merge every invocation into <out>/run.json and <out>/attempts.csv; returns the index.
    `extra` (e.g. the sweep's progress per seed) is stored in the index too."""
    out = pathlib.Path(out_dir)
    runs = [json.loads(p.read_text()) for p in sorted(out.glob("runs/*/run.json"))]
    rows = attempt_rows(out)
    with open(out / "attempts.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=ATTEMPT_FIELDS)
        w.writeheader()
        w.writerows(rows)
    by_label: Counter = Counter()
    for r in runs:
        by_label[r.get("label") or "unlabelled"] += r.get("su_used") or 0.0
    index = {
        "collected_utc": utc(),
        "su_used_total": round(sum(r.get("su_used") or 0.0 for r in runs), 4),
        "su_by_label": {k: round(v, 4) for k, v in sorted(by_label.items())},  # spec §11 tiers
        "su_unknown_runs": [r["run_key"] for r in runs if r.get("su_used") is None],
        "attempts": len(rows),
        "attempt_status": dict(Counter(r["status"] for r in rows)),
        **(extra or {}),
        "runs": runs,
    }
    (out / "run.json").write_text(json.dumps(index, indent=1) + "\n")
    return index
