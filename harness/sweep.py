"""Sweep runner: manifest -> episode specs -> one shard against one vLLM server (spec §6.8).

Manifest (manifests/*.json, committed): models and HF revisions, tokenizer, the budgets file
and its sha256, the preflight report, conditions, domains/tasks and seeds. It expands to
episode specs with id {domain}_{task}_{policy}_r{r}_s{seed}, ordered seed by seed and then
in task blocks (all conditions of one task and seed together), so a budget stop leaves
complete paired blocks. L0 has no r: it runs with r = 1.0 (L0_R), e.g. retail_5_L0_r1.0_s1.

A shard (i/n) is a contiguous run of whole task blocks. A thread pool of N workers runs the
shard's episodes in order against one local vLLM server:
  resume   an episode is done when harness.trace.is_complete(<its trace>) is True
  retry    a `retryable` ending (infrastructure) is re-run up to --retries times; its files
           move to episodes/infra/ first, so it never looks done and a resume re-runs it
  timeout  τ²'s wall clock (tau2_adapter.ORCHESTRATOR_TIMEOUT_S) ended the episode: a final
           outcome (reward 0, never re-run, done for resume) with its own attempts.csv
           status and shard count, so the pilot can measure its rate (fp4-1ey.8 #3)
  U14      an episode with 3 retryable attempts in attempts.csv (over every resubmission;
           PREREG §11.4 [U14]) is not run again: it is logged `exhausted` and its (task,
           seed) block is excluded from every condition (`exhausted` prints the
           analysis/study/exclusions.json entries); a run makes at most the attempts left
  lock     <out>/locks/<id>.lock (O_EXCL) is held while an episode runs, so two jobs never
           write the same episode; a lock older than LOCK_STALE_S, or whose owner job is no
           longer in squeue (or, same job id, was on another node: a requeue; or, outside
           Slurm, whose process on this host is gone) is taken over. An episode locked by a
           live job, or completed by another job since this one started, counts `locked`
  stop     no new episode starts after --stop-after seconds (counted from --billed-since),
           or after --max-consecutive-failures failures in a row (the server is likely down),
           or at once when, after a failed attempt, the server fails a short health check
           (a 1-token chat request, `server_responds`): a hung server would otherwise
           burn timeout x (num_retries + 1) per failure before the count is reached
Every attempt is a row of attempts.csv; run.json records provenance (harness/runlog.py).
Each finished episode prints one progress line (run with PYTHONUNBUFFERED=1 under Slurm).
`run` exits 0 when every episode is done (or exhausted, or locked by another job) or it
stopped cleanly at --stop-after (it prints what is left; resubmit to continue), and 1 when
an episode failed (`exit_code`).
The sweep refuses to start without a passing preflight report for the manifest's tokenizer,
the exact budgets file the manifest pins, and (with --api-base) a server that serves the
manifest's models at the pinned revision.

CLI:
  python -m harness.sweep list    --manifest M [--seeds 1] [--shard 0/10] [--limit N]
  python -m harness.sweep run     --manifest M --out DIR --api-base URL [--shard i/n] ...
  python -m harness.sweep collect --out DIR [--manifest M]   merge runs/* -> run.json, attempts.csv
                                   after the D52 integrity check (exit 1, nothing written,
                                   if a trace lacks one meta/end or an episode has 2 done/timeout)
  python -m harness.sweep profile --manifest M               slurm/models profile to serve
  python -m harness.sweep check   --manifest M [--seeds 1] [--shard i/n]
                                   preflight + budgets guard, no server (before vLLM starts)
  python -m harness.sweep stop-after --time-left "$(squeue -h -j $SLURM_JOB_ID -o %L)"
                                   seconds from job start to stop starting episodes
  python -m harness.sweep exhausted --out DIR                 U14 block exclusions (JSON)
"""

import argparse
import json
import os
import pathlib
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.request
import zlib
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed

from harness import runlog, tokens, trace
from harness.config import TAU2_SHA, RunConfig, quiet_logs
from harness.runlog import sha256_file

ROOT = pathlib.Path(__file__).resolve().parents[1]
POLICIES = ("L0", "L1", "L2", "L3", "L4")
DOMAINS = ("airline", "retail")
L0_R = 1.0  # L0 never compacts; r = 1.0 ("keep everything") names it in ids and configs
OUTCOMES = (
    "done",
    "timeout",
    "retryable",
    "exception",
    "incomplete",
    "skipped",
    "exhausted",
    "locked",
)
U14_ATTEMPTS = 3  # PREREG §11.4 [U14]: retryable attempts before the block is excluded
EXHAUSTED = "exhausted"
LOCKED = "locked"
LOCK_STALE_S = 3 * 3600  # longer than any live episode (1200 s wall clock + retries)
STOP_MARGIN_S = 2400  # STOP_AFTER = time limit - this: the 1200 s orchestrator timeout,
#                           a retry with backoff, and the job's teardown
DEFAULT_STOP_AFTER = 5700  # when the time limit is unknown: a 2 h job (7200 - 1200 - 300)
TIMEOUT = "timeout"  # τ²'s TerminationReason.TIMEOUT value: the episode's wall clock ran out
# τ²'s llm_utils.py:51-53 gives LiteLLM ONE shared httpx client with max_connections=10,
# so at most 10 requests are in flight per process; extra workers would only queue there.
TAU2_POOL_CAP = 10
REQUIRED = (
    "name",
    "profile",
    "agent",
    "user",
    "tokenizer",
    "budgets",
    "budgets_sha256",
    "preflight",
    "conditions",
    "domains",
    "seeds",
)


# --------------------------------------------------------------------------- #
# Manifest -> episode specs
# --------------------------------------------------------------------------- #
def repo_path(path) -> pathlib.Path:
    """Manifest paths are relative to the repo root."""
    p = pathlib.Path(path)
    return p if p.is_absolute() else ROOT / p


def episode_id(domain: str, task_id, policy: str, r: float, seed: int) -> str:
    return f"{domain}_{task_id}_{policy}_r{float(r)}_s{seed}"


def conditions(manifest: dict) -> list[tuple[str, float]]:
    """[(policy, r)] in manifest order; L0 -> (L0, 1.0)."""
    out = []
    for c in manifest["conditions"]:
        pol = c.get("policy")
        if pol not in POLICIES:
            raise ValueError(f"unknown policy {pol!r} (expected one of {POLICIES})")
        if pol == "L0":
            if "r" in c:
                raise ValueError("L0 takes no r (it runs as r = 1.0)")
            out.append(("L0", L0_R))
            continue
        if not c.get("r"):
            raise ValueError(f"{pol} needs r: a list such as [0.3, 0.5, 0.7]")
        for r in c["r"]:
            if not 0 < r < 1:
                raise ValueError(f"{pol}: need 0 < r < 1, got {r}")
            out.append((pol, float(r)))
    if len(set(out)) != len(out):
        raise ValueError(f"duplicate condition in {out}")
    return out


def load_manifest(path) -> dict:
    """The manifest, validated, plus _path and _sha256 (recorded in run.json)."""
    m = json.loads(pathlib.Path(path).read_text())
    missing = [k for k in REQUIRED if k not in m]
    if missing:
        raise ValueError(f"{path}: missing {missing}")
    seeds = m["seeds"]
    if not seeds or len(set(seeds)) != len(seeds) or not all(isinstance(s, int) for s in seeds):
        raise ValueError(f"{path}: seeds must be distinct integers, got {seeds}")
    bad = set(m["domains"]) - set(DOMAINS)
    if bad:
        raise ValueError(f"{path}: unknown domains {sorted(bad)}")
    conditions(m)
    m["_path"], m["_sha256"] = str(path), sha256_file(path)
    return m


def study_tasks(manifest: dict) -> list[tuple[str, str]]:
    """[(domain, task id)]: "all" = episode.task_ids(domain), else the listed ids in order."""
    from harness.episode import task_ids

    pairs = []
    for domain, sel in manifest["domains"].items():
        ids = task_ids(domain)
        chosen = ids if sel == "all" else [str(x) for x in sel]
        unknown = [x for x in chosen if x not in ids]
        if unknown:
            raise ValueError(f"{domain}: {unknown} are not study tasks")
        pairs += [(domain, tid) for tid in chosen]
    return pairs


def expand(manifest: dict) -> list[dict]:
    """Episode specs: seed by seed, then task blocks, then the manifest's condition order."""
    conds = conditions(manifest)
    tasks = study_tasks(manifest)
    return [
        {
            "id": episode_id(domain, tid, pol, r, seed),
            "block": f"{domain}_{tid}_s{seed}",
            "domain": domain,
            "task_id": tid,
            "policy": pol,
            "r": r,
            "seed": seed,
        }
        for seed in manifest["seeds"]
        for domain, tid in tasks
        for pol, r in conds
    ]


def parse_shard(text: str) -> tuple[int, int]:
    i, sep, n = text.partition("/")
    if not sep:
        raise ValueError(f"shard must look like i/n, got {text!r}")
    i, n = int(i), int(n)
    if not 0 <= i < n:
        raise ValueError(f"shard index must satisfy 0 <= i < n, got {text!r}")
    return i, n


def select(specs: list[dict], seeds=None, shard=(0, 1), limit: int | None = None) -> list[dict]:
    """Specs of the given seeds, then shard i of n (contiguous whole blocks), then the first
    `limit` (the quick local run that replaced harness/dryrun.py)."""
    if seeds:
        unknown = set(seeds) - {s["seed"] for s in specs}
        if unknown:
            raise ValueError(f"seeds {sorted(unknown)} are not in the manifest")
        specs = [s for s in specs if s["seed"] in set(seeds)]
    blocks = list(dict.fromkeys(s["block"] for s in specs))
    i, n = shard
    q, rem = divmod(len(blocks), n)
    start = i * q + min(i, rem)
    mine = set(blocks[start : start + q + (1 if i < rem else 0)])
    specs = [s for s in specs if s["block"] in mine]
    return specs[:limit] if limit else specs


# --------------------------------------------------------------------------- #
# Refuse to start
# --------------------------------------------------------------------------- #
def check_budgets(manifest: dict, specs: list[dict]) -> dict:
    """The budgets file is the one the manifest pins and covers every spec; returns its header."""
    path = repo_path(manifest["budgets"])
    if not path.exists():
        raise SystemExit(f"{path} not found")
    got = sha256_file(path)
    if got != manifest["budgets_sha256"]:
        raise SystemExit(
            f"{path} has sha256 {got[:12]}, the manifest pins "
            f"{manifest['budgets_sha256'][:12]}: budgets are frozen (spec §6.2)"
        )
    b = json.loads(path.read_text())
    h = b["header"]
    want = tokens.PINNED.get(manifest["tokenizer"], manifest["tokenizer"])
    if h["tokenizer"] != want:
        raise SystemExit(
            f"{path} was built with tokenizer {h['tokenizer']}, the manifest uses {want}"
        )
    if h["tau2_sha"] != TAU2_SHA:
        raise SystemExit(f"{path} was built with τ² {h['tau2_sha']}, expected {TAU2_SHA}")
    missing = sorted(
        {
            f"{s['domain']} {s['task_id']}"
            for s in specs
            if s["task_id"] not in b["tasks"].get(s["domain"], {})
        }
    )
    if missing:
        raise SystemExit(f"{path}: tasks not in the budgets file: {missing[:5]}")
    rs = {float(r) for r in h["rs"]}
    odd = sorted({s["r"] for s in specs if s["policy"] != "L0" and s["r"] not in rs})
    if odd:
        raise SystemExit(f"r values {odd} have no frozen target in {path} (rs {sorted(rs)})")
    return h


def served_models(api_base: str, timeout: float = 10) -> list[str]:
    """Model ids the OpenAI-compatible server at api_base serves (GET /models)."""
    with urllib.request.urlopen(api_base.rstrip("/") + "/models", timeout=timeout) as r:
        return [m["id"] for m in json.load(r)["data"]]


HEALTH_TIMEOUT_S = 30  # a 1-token request; vLLM schedules it at once even under load


def server_responds(api_base: str, model: str, timeout: float = HEALTH_TIMEOUT_S) -> bool:
    """True iff the server answers a 1-token chat request for `model` (LiteLLM name) with
    HTTP 200 within `timeout` seconds. GET /models is not enough: vLLM's API server can
    answer it while the engine is hung."""
    name = model.split("/", 1)[1] if "/" in model else model
    body = json.dumps(
        {
            "model": name,
            "max_tokens": 1,
            "temperature": 0,
            "messages": [{"role": "user", "content": "ping"}],
        }
    ).encode()
    req = urllib.request.Request(
        api_base.rstrip("/") + "/chat/completions",
        data=body,
        headers={"content-type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status == 200
    except (OSError, ValueError):  # URLError/HTTPError/timeouts are OSErrors
        return False


def check_server(api_base: str, model: str, list_models=served_models) -> list[str]:
    """The server answers and serves `model` (LiteLLM name, e.g. hosted_vllm/qwen3-8b)."""
    name = model.split("/", 1)[1] if "/" in model else model
    try:
        ids = list_models(api_base)
    except OSError as e:
        raise SystemExit(f"{api_base}: server not reachable ({e})") from e
    if name not in ids:
        raise SystemExit(f"{api_base} serves {ids}, not {name!r} ({model})")
    return ids


def check_revision(manifest: dict, server: dict | None) -> None:
    """slurm's server_info names the repo and revision vLLM loaded: they must be the agent's."""
    if not server:
        return
    want = manifest["agent"]
    if server.get("hf_repo") != want["hf_repo"]:
        raise SystemExit(
            f"server loaded {server.get('hf_repo')}, the manifest's agent is {want['hf_repo']}"
        )
    if server.get("revision") != want["revision"]:
        raise SystemExit(
            f"server loaded {want['hf_repo']} revision {server.get('revision')}, "
            f"the manifest pins revision {want['revision']}"
        )


def guard(
    manifest: dict,
    specs: list[dict],
    *,
    api_base=None,
    user_api_base=None,
    server=None,
    models=None,
    list_models=served_models,
) -> dict:
    """Every check that must pass before the first episode. `models` = (agent, user)
    overrides for local runs; they skip the revision check."""
    from harness.preflight import require_preflight

    pre = require_preflight(repo_path(manifest["preflight"]), tokenizer=manifest["tokenizer"])
    header = check_budgets(manifest, specs)
    agent, user = models or (manifest["agent"]["model"], manifest["user"]["model"])
    if api_base:
        check_server(api_base, agent, list_models)
    if user_api_base or api_base:
        check_server(user_api_base or api_base, user, list_models)
    if models is None:
        check_revision(manifest, server)
    return {"preflight": pre, "budgets": header}


# --------------------------------------------------------------------------- #
# Time limit, U14, locks
# --------------------------------------------------------------------------- #
def parse_slurm_duration(text: str) -> int | None:
    """squeue %L / %l: [days-]hours:minutes:seconds, minutes:seconds or seconds -> seconds;
    None for UNLIMITED, INVALID, NOT_SET or anything else."""
    text = (text or "").strip()
    days, _, rest = text.rpartition("-") if "-" in text else ("0", "", text)
    parts = rest.split(":")
    if not text or not days.isdigit() or not all(x.isdigit() for x in parts) or len(parts) > 3:
        return None
    secs = 0
    for x in parts:
        secs = secs * 60 + int(x)
    return int(days) * 86400 + secs


def stop_after_seconds(time_left: str, elapsed: float = 0, margin: float = STOP_MARGIN_S):
    """(seconds after job start to stop starting episodes, warning or None). At least 1:
    --stop-after 0 would mean no deadline."""
    left = parse_slurm_duration(time_left)
    if left is None:
        return DEFAULT_STOP_AFTER, (
            f"warning: job time left {time_left!r} not understood; STOP_AFTER={DEFAULT_STOP_AFTER}"
        )
    return max(1, int(left + elapsed - margin)), None


def retryable_attempts(out_dir) -> Counter:
    """Retryable attempts per episode id over every invocation in `out_dir` (U14)."""
    return Counter(
        r["episode_id"] for r in runlog.attempt_rows(out_dir) if r["status"] == "retryable"
    )


def u14_exhausted(out_dir, attempts: int = U14_ATTEMPTS, date: str | None = None) -> list:
    """analysis/study/exclusions.json entries (rule U14, scope block) for every (task, seed)
    block with an episode that reached `attempts` retryable attempts (PREREG §11.4)."""
    rows = runlog.attempt_rows(out_dir)
    n = Counter(r["episode_id"] for r in rows if r["status"] == "retryable")
    info = {r["episode_id"]: r for r in rows}
    blocks: dict = {}
    for eid, k in sorted(n.items()):
        if k >= attempts:
            r = info[eid]
            blocks.setdefault((r["domain"], str(r["task_id"]), int(r["seed"])), []).append(eid)
    date = date or time.strftime("%Y-%m-%d", time.gmtime())
    return [
        {
            "domain": d,
            "task": t,
            "rule": "U14",
            "scope": "block",
            "seed": seed,
            "reason": f"{', '.join(eids)}: {attempts} retryable attempts (infrastructure "
            f"errors) in {out_dir}/attempts.csv",
            "date": date,
        }
        for (d, t, seed), eids in sorted(blocks.items())
    ]


def job_running(job_id) -> bool | None:
    """Whether Slurm job `job_id` is still queued or running (squeue); None if unknown."""
    try:
        r = subprocess.run(
            ["squeue", "-h", "-j", str(job_id), "-o", "%T"],
            capture_output=True,
            text=True,
            timeout=30,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if r.returncode != 0:  # a job squeue no longer knows: "Invalid job id specified"
        return False if "nvalid job id" in r.stderr else None
    return bool(r.stdout.strip())


def _pid_alive(pid) -> bool:
    try:
        os.kill(int(pid), 0)
    except ProcessLookupError:
        return False
    except (PermissionError, ValueError, TypeError, OverflowError):
        return True
    return True


class EpisodeLocks:
    """<out>/locks/<episode id>.lock, created with O_EXCL while an episode runs (one writer
    per episode). The file holds its owner: Slurm job id, host, pid, time."""

    def __init__(
        self,
        out_dir,
        owner: dict | None = None,
        stale_s: float = LOCK_STALE_S,
        job_running=job_running,
        clock=time.time,
    ):
        self.dir = pathlib.Path(out_dir) / "locks"
        self.owner = owner or {
            "job": os.environ.get("SLURM_JOB_ID"),
            "host": socket.gethostname(),
            "pid": os.getpid(),
        }
        self.stale_s, self.job_running, self.clock = stale_s, job_running, clock

    def path(self, eid: str) -> pathlib.Path:
        return self.dir / f"{eid}.lock"

    def stale(self, path: pathlib.Path) -> bool:
        """Is the lock at `path` safe to take over?"""
        try:
            age = self.clock() - path.stat().st_mtime
        except FileNotFoundError:
            return True
        if age > self.stale_s:
            return True
        try:
            held = json.loads(path.read_text())
        except FileNotFoundError:
            return True
        except (OSError, ValueError):  # being written right now: not stale yet
            return False
        me = self.owner
        if held.get("job"):
            if held["job"] == me.get("job"):  # this job, an earlier incarnation?
                return held.get("host") != me.get("host") or (
                    held.get("pid") != me.get("pid") and not _pid_alive(held.get("pid"))
                )
            return self.job_running(held["job"]) is False
        return held.get("host") == me.get("host") and not _pid_alive(held.get("pid"))

    def acquire(self, eid: str) -> bool:
        self.dir.mkdir(parents=True, exist_ok=True)
        path = self.path(eid)
        for _ in range(3):
            try:
                fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
            except FileExistsError:
                if not self.stale(path):
                    return False
                # Move the stale lock aside under a unique name: only one taker's rename
                # succeeds; the others find it gone and race on O_EXCL again.
                aside = path.with_name(
                    f"{path.name}.stale.{self.owner.get('host')}."
                    f"{self.owner.get('pid')}.{threading.get_ident()}"
                )
                try:
                    os.rename(path, aside)
                    aside.unlink()
                except FileNotFoundError:
                    pass
                continue
            with os.fdopen(fd, "w") as f:
                json.dump({**self.owner, "time": runlog.utc(self.clock())}, f)
            return True
        return False

    def release(self, eid: str) -> None:
        try:
            self.path(eid).unlink()
        except FileNotFoundError:
            pass


# --------------------------------------------------------------------------- #
# Running a shard
# --------------------------------------------------------------------------- #
def run_config(
    manifest: dict, spec: dict, out_dir, *, api_base=None, user_api_base=None, models=None
) -> RunConfig:
    """One episode's RunConfig. max_steps None -> the budgets file's cap. The manifest's HF
    revisions are recorded (spec §6.1) unless `models` overrides the served models."""
    agent, user = models or (manifest["agent"]["model"], manifest["user"]["model"])
    return RunConfig(
        domain=spec["domain"],
        task_id=spec["task_id"],
        policy=spec["policy"],
        r=spec["r"],
        seed=spec["seed"],
        model=agent,
        user_model=user,
        api_base=api_base,
        user_api_base=user_api_base,
        max_steps=manifest.get("max_steps"),
        out_dir=str(out_dir),
        tokenizer=manifest["tokenizer"],
        budgets_file=os.path.relpath(repo_path(manifest["budgets"])),
        model_revision=None if models else manifest["agent"]["revision"],
        user_model_revision=None if models else manifest["user"]["revision"],
    )


class Stopper:
    """Shared stop flag: past the deadline, `max_failures` failed episodes in a row, or a
    failed health check after a failed attempt (`health() -> bool`, None: no check)."""

    def __init__(
        self, deadline: float | None = None, max_failures: int = 5, clock=time.time, health=None
    ):
        self.deadline, self.max_failures, self.clock = deadline, max_failures, clock
        self.health = health
        self.reason: str | None = None
        self._fails = 0
        self._lock = threading.Lock()

    def stopped(self) -> bool:
        if self.reason is None and self.deadline is not None and self.clock() >= self.deadline:
            self.reason = "stop-after"
        return self.reason is not None

    def record(self, ok: bool) -> None:
        with self._lock:
            self._fails = 0 if ok else self._fails + 1
            if self._fails >= self.max_failures and self.reason is None:
                self.reason = f"{self._fails} consecutive failures"

    def check_health(self) -> None:
        """After a failed attempt: stop at once if the server does not answer."""
        if self.health is None or self.reason is not None:
            return
        if not self.health():
            with self._lock:
                self.reason = self.reason or "server not responding (health check failed)"


def set_aside(out_dir, eid: str, attempt: int) -> None:
    """Move a retryable attempt's files (sim, trace, result) to episodes/infra/<id>.a<attempt>.*:
    kept as evidence, and the episode no longer looks done."""
    dest = pathlib.Path(out_dir) / "episodes" / "infra"
    sim, tr = map(pathlib.Path, trace.episode_paths(out_dir, eid))
    for p in (sim, tr, tr.parent / f"{eid}.result.json"):
        if p.exists():
            dest.mkdir(parents=True, exist_ok=True)
            shutil.move(str(p), dest / p.name.replace(eid, f"{eid}.a{attempt}", 1))


def run_episode(
    spec: dict,
    cfg: RunConfig,
    *,
    run_fn,
    log,
    stop: Stopper,
    prior: int,
    retries: int,
    backoff: float,
    sleep,
    prior_retryable: int = 0,
    locks=None,
) -> str:
    """One episode with retries, under its lock (`locks`: EpisodeLocks or None), and at most
    U14_ATTEMPTS retryable attempts over all runs (`prior_retryable` already made).
    Returns done | timeout | retryable | exception | incomplete | skipped | exhausted | locked."""
    if stop.stopped():
        return "skipped"
    if prior_retryable >= U14_ATTEMPTS:
        log.write(
            spec,
            prior,
            time.time(),
            EXHAUSTED,
            error=f"U14: {prior_retryable} retryable attempts; block excluded",
        )
        return EXHAUSTED
    if locks is None:
        return _attempts(
            spec,
            cfg,
            run_fn=run_fn,
            log=log,
            stop=stop,
            prior=prior,
            retries=min(retries, U14_ATTEMPTS - prior_retryable - 1),
            backoff=backoff,
            sleep=sleep,
        )
    if not locks.acquire(spec["id"]):
        return LOCKED
    try:
        if trace.is_complete(trace.episode_paths(cfg.out_dir, spec["id"])[1]):
            return LOCKED  # another job finished it after this one started
        return _attempts(
            spec,
            cfg,
            run_fn=run_fn,
            log=log,
            stop=stop,
            prior=prior,
            retries=min(retries, U14_ATTEMPTS - prior_retryable - 1),
            backoff=backoff,
            sleep=sleep,
        )
    finally:
        locks.release(spec["id"])


def _attempts(
    spec: dict,
    cfg: RunConfig,
    *,
    run_fn,
    log,
    stop: Stopper,
    prior: int,
    retries: int,
    backoff: float,
    sleep,
) -> str:
    outcome = "skipped"
    for k in range(retries + 1):
        if stop.stopped():
            return outcome
        attempt, t0 = prior + k + 1, time.time()
        try:
            s = run_fn(cfg)
            if s.get("episode_id") != spec["id"]:
                raise ValueError(
                    f"run_one returned episode_id {s.get('episode_id')!r}, expected {spec['id']!r}"
                )
        except Exception as e:  # noqa: BLE001 - logged; a resume runs it again
            log.write(spec, attempt, t0, "exception", error=f"{type(e).__name__}: {e}")
            stop.record(False)
            stop.check_health()
            return "exception"
        if s.get("retryable"):
            outcome = "retryable"
        elif trace.is_complete(trace.episode_paths(cfg.out_dir, spec["id"])[1]):
            outcome = TIMEOUT if s.get("termination") == TIMEOUT else "done"
        else:
            outcome = "incomplete"
        log.write(spec, attempt, t0, outcome, summary=s)
        if outcome != "retryable":
            stop.record(outcome in ("done", TIMEOUT))
            return outcome
        set_aside(cfg.out_dir, spec["id"], attempt)
        stop.check_health()
        if k < retries:
            sleep(backoff * (k + 1))
    stop.record(False)
    return outcome


def progress_line(spec: dict, outcome: str, counts: Counter, t0: float, clock=time.time) -> str:
    """One line per finished episode, e.g.
    '12:03:04 +0:41:10 airline_7_L3_r0.3_s1 done | 14/260 finished (13 done, 1 timeout,
    0 failed, 246 left)'."""
    finished = counts["done"] + counts[TIMEOUT]
    failed = sum(counts[k] for k in FAILED)
    total = counts["specs"] - counts["already_done"]
    el = int(clock() - t0)
    return (
        f"{time.strftime('%H:%M:%S')} +{el // 3600}:{el % 3600 // 60:02d}:{el % 60:02d} "
        f"{spec['id']} {outcome} | {finished}/{total} finished ({counts['done']} done, "
        f"{counts[TIMEOUT]} timeout, {failed} failed"
        + (f", {counts[EXHAUSTED]} exhausted" if counts[EXHAUSTED] else "")
        + (f", {counts[LOCKED]} locked" if counts[LOCKED] else "")
        + f", {left_count(counts)} left)"
    )


def run_shard(
    specs: list[dict],
    make_cfg,
    out_dir,
    log,
    *,
    workers: int = 8,
    retries: int = 2,
    backoff: float = 30.0,
    deadline: float | None = None,
    max_failures: int = 5,
    run_fn=None,
    sleep=time.sleep,
    on_progress=None,
    health=None,
    locks=None,
    echo=None,
) -> dict:
    """Run the specs that are not done yet, in order, on `workers` threads; returns counts.
    locks: EpisodeLocks (default: <out_dir>/locks); echo(line): a progress line per episode."""
    if run_fn is None:
        from harness.episode import run_one as run_fn
    done = {s["id"] for s in specs if trace.is_complete(trace.episode_paths(out_dir, s["id"])[1])}
    todo = [s for s in specs if s["id"] not in done]
    prior = runlog.prior_attempts(out_dir)
    prior_retryable = retryable_attempts(out_dir)
    locks = EpisodeLocks(out_dir) if locks is None else locks
    stop = Stopper(deadline, max_failures, health=health)
    counts = Counter(specs=len(specs), already_done=len(done), **dict.fromkeys(OUTCOMES, 0))
    t0 = time.time()
    ex = ThreadPoolExecutor(max_workers=workers)
    try:
        futures = {
            ex.submit(
                run_episode,
                s,
                make_cfg(s),
                run_fn=run_fn,
                log=log,
                stop=stop,
                prior=prior[s["id"]],
                retries=retries,
                backoff=backoff,
                sleep=sleep,
                prior_retryable=prior_retryable[s["id"]],
                locks=locks,
            ): s
            for s in todo
        }
        for f in as_completed(futures):
            outcome = f.result()
            counts[outcome] += 1
            if echo and outcome != "skipped":
                echo(progress_line(futures[f], outcome, counts, t0))
            if on_progress:
                on_progress({**counts, "stop_reason": stop.reason})
    except BaseException:
        stop.reason = stop.reason or "interrupted"
        ex.shutdown(wait=False, cancel_futures=True)
        raise
    ex.shutdown(wait=True)
    return {**counts, "stop_reason": stop.reason}


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m harness.sweep",
        description="Run the study sweep from a manifest (spec §6.8).",
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    def selection(sp):
        sp.add_argument("--manifest", required=True, help="manifests/<name>.json")
        sp.add_argument("--seeds", type=int, nargs="+", default=None, help="default: all")
        sp.add_argument("--shard", type=parse_shard, default=(0, 1), help="i/n, e.g. 3/10")
        sp.add_argument("--limit", type=int, default=None, help="first N episodes only")

    selection(sub.add_parser("list", help="print the selected episode ids"))
    r = sub.add_parser("run", help="run one shard against one server")
    selection(r)
    r.add_argument("--out", required=True, help="run directory, e.g. ~/ccb-results/sweep/<name>")
    r.add_argument("--api-base", default=None, help="agent endpoint, e.g. http://127.0.0.1:8000/v1")
    r.add_argument("--user-api-base", default=None, help="simulator endpoint (default: --api-base)")
    r.add_argument("--model", default=None, help="override the manifest's agent (local runs only)")
    r.add_argument("--user-model", default=None, help="override the simulator (default: --model)")
    r.add_argument(
        "--workers",
        type=int,
        default=8,
        help=f"episodes in flight (at most {TAU2_POOL_CAP}: τ²'s connection pool)",
    )
    r.add_argument("--retries", type=int, default=2, help="re-runs of a retryable episode")
    r.add_argument("--backoff", type=float, default=30.0, help="seconds x retry number")
    r.add_argument(
        "--stop-after",
        type=float,
        default=None,
        help="start no episode after this many seconds from --billed-since",
    )
    r.add_argument(
        "--billed-since",
        type=float,
        default=None,
        help="epoch seconds the SLURM job started (default: now)",
    )
    r.add_argument("--max-consecutive-failures", type=int, default=5)
    r.add_argument("--server-info", default=None, help="JSON from slurm's server_info")
    r.add_argument("--label", default=None, help="budget tier for run.json, e.g. seed1")
    c = sub.add_parser("collect", help="merge runs/* into run.json + attempts.csv")
    c.add_argument("--out", required=True)
    c.add_argument("--manifest", default=None, help="also report progress per seed")
    pr = sub.add_parser("profile", help="print the slurm/models profile to serve")
    pr.add_argument("--manifest", required=True)
    selection(
        sub.add_parser(
            "check", help="preflight + budgets guard without a server (run before vLLM starts)"
        )
    )
    sa = sub.add_parser("stop-after", help="STOP_AFTER from the job's time left (squeue %%L)")
    sa.add_argument("--time-left", required=True, help="squeue -h -j $SLURM_JOB_ID -o %%L")
    sa.add_argument(
        "--elapsed",
        type=float,
        default=0,
        help="seconds since the job started (added back to the time left)",
    )
    sa.add_argument("--margin", type=float, default=STOP_MARGIN_S)
    ex = sub.add_parser("exhausted", help="U14 block exclusions (exclusions.json entries)")
    ex.add_argument("--out", required=True)
    return p


def cmd_list(a) -> int:
    specs = select(expand(load_manifest(a.manifest)), a.seeds, a.shard, a.limit)
    print("\n".join(s["id"] for s in specs))
    print(
        f"{len(specs)} episodes in {len({s['block'] for s in specs})} task blocks", file=sys.stderr
    )
    return 0


FAILED = ("exception", "incomplete", "retryable")


def left_count(counts) -> int:
    """Episodes of the selection without a final outcome yet (exhausted and locked ones
    included: they are not done here)."""
    return counts["specs"] - counts["already_done"] - counts["done"] - counts[TIMEOUT]


def exit_code(counts: dict) -> int:
    """0: every episode is done, U14-exhausted or locked by another job, or the shard
    stopped starting episodes at --stop-after, with no failed episode (resubmit to
    continue). 1: any episode failed this run, or a stop on consecutive failures (the
    server is likely down)."""
    left = left_count(counts)
    if left == 0:
        return 0
    if any(counts.get(k, 0) for k in FAILED):
        return 1
    if counts["stop_reason"] == "stop-after":
        return 0
    elsewhere = counts.get(EXHAUSTED, 0) + counts.get(LOCKED, 0)
    return 0 if counts["stop_reason"] is None and left == elsewhere else 1


def cmd_run(a, argv, run_fn=None, list_models=served_models) -> int:
    m = load_manifest(a.manifest)
    specs = select(expand(m), a.seeds, a.shard, a.limit)
    models = (a.model, a.user_model or a.model) if a.model else None
    server = json.loads(pathlib.Path(a.server_info).read_text()) if a.server_info else None
    guard(
        m,
        specs,
        api_base=a.api_base,
        user_api_base=a.user_api_base,
        server=server,
        models=models,
        list_models=list_models,
    )
    tokens.configure(m["tokenizer"])  # once, before the worker threads
    workers = a.workers
    if workers > TAU2_POOL_CAP:
        print(
            f"warning: --workers {workers} exceeds τ²'s LiteLLM connection pool "
            f"(max_connections={TAU2_POOL_CAP}); using {TAU2_POOL_CAP}",
            file=sys.stderr,
        )
        workers = TAU2_POOL_CAP
    since = a.billed_since or time.time()
    key = runlog.run_key()
    base = runlog.provenance(
        m,
        argv,
        budgets_path=repo_path(m["budgets"]),
        preflight_path=repo_path(m["preflight"]),
        server=server,
        overrides={"model": models[0], "user_model": models[1]} if models else None,
    )
    base.update(
        label=a.label,
        workers=workers,
        selection={
            "seeds": a.seeds,
            "shard": f"{a.shard[0]}/{a.shard[1]}",
            "limit": a.limit,
            "episodes": len(specs),
            "first": specs[0]["id"] if specs else None,
            "last": specs[-1]["id"] if specs else None,
        },
    )
    rec = runlog.RunRecord(
        a.out,
        key,
        base,
        billed_since=since,
        factor=runlog.charge_factor(os.environ.get("SLURM_JOB_PARTITION")),
        gpus=int(os.environ.get("SLURM_GPUS_ON_NODE") or 1),
    )
    log = runlog.AttemptLog(rec.dir / "attempts.csv", key)
    make_cfg = lambda s: run_config(
        m,
        s,
        a.out,
        api_base=a.api_base,  # noqa: E731
        user_api_base=a.user_api_base,
        models=models,
    )
    agent, user = models or (m["agent"]["model"], m["user"]["model"])
    endpoints = list(dict.fromkeys([(a.api_base, agent), (a.user_api_base or a.api_base, user)]))
    health = (
        (
            lambda: all(
                server_responds(b, mod, timeout=HEALTH_TIMEOUT_S)  # noqa: E731
                for b, mod in endpoints
            )
        )
        if a.api_base
        else None
    )
    status, counts = "crashed", None
    try:
        counts = run_shard(
            specs,
            make_cfg,
            a.out,
            log,
            workers=workers,
            retries=a.retries,
            backoff=a.backoff,
            max_failures=a.max_consecutive_failures,
            deadline=since + a.stop_after if a.stop_after else None,
            run_fn=run_fn,
            on_progress=lambda c: rec.update(counts=c),
            health=health,
            echo=lambda line: print(line, flush=True),
        )
        status = f"stopped: {counts['stop_reason']}" if counts["stop_reason"] else "finished"
    except (KeyboardInterrupt, SystemExit):
        status = "terminated"
        raise
    finally:
        rec.update(end=True, status=status, **({"counts": counts} if counts else {}))
    left = left_count(counts)
    print(
        f"{key}: {status}; {counts['done'] + counts[TIMEOUT]} run now "
        f"({counts[TIMEOUT]} wall-clock timeout{'' if counts[TIMEOUT] == 1 else 's'}, "
        f"reward 0, not re-run), {counts['already_done']} already done, "
        f"{left} left; SU used {rec.data['su_used']}; {rec.path}"
    )
    if left:
        failed = sum(counts[k] for k in FAILED)
        print(
            f"{left} left: {counts['skipped']} not started"
            f"{' (' + counts['stop_reason'] + ')' if counts['stop_reason'] else ''}, "
            f"{failed} failed ({', '.join(f'{counts[k]} {k}' for k in FAILED)}), "
            f"{counts[EXHAUSTED]} exhausted (U14: `python -m harness.sweep exhausted "
            f"--out {a.out}`), {counts[LOCKED]} locked by another job; "
            f"resubmit the same command to continue"
        )
    return exit_code(counts)


MAX_LISTED = 50  # integrity problems printed in full; the rest are counted
FINAL = ("done", TIMEOUT)  # terminal attempt statuses: at most one per episode


def integrity_problems(out_dir) -> tuple[int, list[str]]:
    """(traces checked, problems) for the D52 checks that `collect` enforces:
      * every trace (episodes/*.trace.jsonl.gz and the set-aside episodes/infra/ ones) reads
        cleanly and has exactly one `meta` record (first) and one `end` record (last);
      * the merged attempts.csv (runs/*/attempts.csv) has at most one terminal row (`done`
        or `timeout`: a final outcome, never re-run) per episode.
    Two jobs that both run an episode (D52's lock takeover and NFS risks) leave two terminal
    rows and may leave a corrupted trace; analysis must not start on such a run. Only record
    kinds and attempt statuses are read."""
    eps = pathlib.Path(out_dir) / "episodes"
    paths = sorted(eps.glob("*.trace.jsonl.gz")) + sorted(eps.glob("infra/*.trace.jsonl.gz"))
    problems = []
    for p in paths:
        name = p.relative_to(eps).as_posix()
        try:
            kinds = trace.record_kinds(str(p))
        except (OSError, EOFError, ValueError, zlib.error) as e:
            problems.append(f"{name}: unreadable ({type(e).__name__})")
            continue
        problems += [f"{name}: {m}" for m in trace.structure_problems(kinds)]
    final = Counter(r["episode_id"] for r in runlog.attempt_rows(out_dir) if r["status"] in FINAL)
    problems += [
        f"attempts.csv: {eid} has {n} terminal (`done`/`timeout`) rows (expected at most 1)"
        for eid, n in sorted(final.items())
        if n > 1
    ]
    return len(paths), problems


def cmd_collect(a) -> int:
    n_traces, problems = integrity_problems(a.out)
    if problems:
        for line in problems[:MAX_LISTED]:
            print(f"integrity: {line}", file=sys.stderr)
        if len(problems) > MAX_LISTED:
            print(f"integrity: ... and {len(problems) - MAX_LISTED} more", file=sys.stderr)
        print(
            f"collect FAILED: {len(problems)} integrity problem"
            f"{'' if len(problems) == 1 else 's'} in {a.out} ({n_traces} traces checked; "
            "D52: one meta and one end record per trace, at most one done/timeout row per "
            "episode). run.json and attempts.csv were not written.",
            file=sys.stderr,
        )
        return 1
    print(
        f"integrity OK: {n_traces} traces with one meta and one end record each; "
        "no episode has two terminal (done/timeout) rows"
    )
    extra = {}
    if a.manifest:
        specs = expand(load_manifest(a.manifest))
        progress: dict = {}
        for s in specs:
            p = progress.setdefault(str(s["seed"]), {"done": 0, "total": 0})
            p["total"] += 1
            p["done"] += trace.is_complete(trace.episode_paths(a.out, s["id"])[1])
        extra["progress"] = progress
    extra["u14_exhausted"] = u14_exhausted(a.out)
    index = runlog.collect(a.out, extra)
    if extra["u14_exhausted"]:
        print(
            f"U14: {len(extra['u14_exhausted'])} (task, seed) blocks exhausted their 3 "
            f"attempts; add `python -m harness.sweep exhausted --out {a.out}` entries to "
            "analysis/study/exclusions.json with a DEVIATIONS record"
        )
    for seed, p in extra.get("progress", {}).items():
        print(f"seed {seed}: {p['done']}/{p['total']} episodes done")
    done = sum(p["done"] for p in extra.get("progress", {}).values())
    per = f", {index['su_used_total'] / done:.4f} per done episode" if done else ""
    print(
        f"SU used {index['su_used_total']} over {len(index['runs'])} runs{per}; "
        f"{index['attempts']} attempts {index['attempt_status']}"
    )
    return 0


def _on_sigterm(signum, frame):
    raise SystemExit(128 + signum)  # SLURM preemption/time limit: run.json says "terminated"


def main(argv=None, run_fn=None, list_models=served_models) -> int:
    argv = sys.argv[1:] if argv is None else list(argv)
    a = build_parser().parse_args(argv)
    if a.cmd == "list":
        return cmd_list(a)
    if a.cmd == "profile":
        print(load_manifest(a.manifest)["profile"])
        return 0
    if a.cmd == "collect":
        return cmd_collect(a)
    if a.cmd == "check":
        m = load_manifest(a.manifest)
        specs = select(expand(m), a.seeds, a.shard, a.limit)
        if not specs:
            raise SystemExit(
                f"{a.manifest}: no episodes selected (seeds {a.seeds}, shard "
                f"{a.shard[0]}/{a.shard[1]})"
            )
        guard(m, specs)
        print(
            f"check OK: {m['name']}: {len(specs)} episodes (seeds {a.seeds or m['seeds']}, "
            f"shard {a.shard[0]}/{a.shard[1]}); preflight and budgets pass"
        )
        return 0
    if a.cmd == "stop-after":
        secs, warning = stop_after_seconds(a.time_left, a.elapsed, a.margin)
        if warning:
            print(warning, file=sys.stderr)
        print(secs)
        return 0
    if a.cmd == "exhausted":
        print(json.dumps(u14_exhausted(a.out), indent=1))
        return 0
    quiet_logs()  # τ²'s DEBUG logging would flood the SLURM .out
    previous = signal.signal(signal.SIGTERM, _on_sigterm)
    try:
        return cmd_run(a, argv, run_fn=run_fn, list_models=list_models)
    finally:
        signal.signal(signal.SIGTERM, previous)


if __name__ == "__main__":
    sys.exit(main())
