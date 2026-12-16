"""Probe: the user simulator's FIRST reply, for given tasks/seeds, against a running vLLM.

Why: in core seed 2 (DeltaAI GH200) the simulator answered the agent's greeting with
###OUT-OF-SCOPE### in 101 retail episodes (tasks 5 18 21 22 53 63 111: all 13 conditions;
55: 10/13). This probe re-sends exactly that first request to tell apart
(a) a deterministic draw of seed 2 that any GPU reproduces, from (b) GPU/batch numerics.

The request is built by the sweep's own code path, not by hand:
  harness.sweep.run_config (manifest, condition, seed) -> harness.config.llm_args (T=0.7,
  max_tokens 1024, retries, timeout) -> harness.episode.build_preload (+ the fixed GREETING)
  injected as task.initial_state.message_history -> tau2 build_user + Orchestrator, exactly
  as harness.tau2_adapter.run_episode wires them -> Orchestrator.initialize() (sets the
  seed on the user's llm_args, filters the preload out of the user's history) ->
  UserSimulator.generate_next_message(greeting, state), i.e. Orchestrator.step()'s first
  call. τ²'s llm_utils.completion is wrapped only to record the outgoing request.
The first request depends on (task, seed) only, not on the condition: `fingerprint` (a
hash of everything LiteLLM is asked to send, api_base excluded) shows it.

BLINDING: the probe sends only the first simulator request and keeps only that reply.
`dry-run --compare DIR` reads, from each seed's <eid>.sim.json.gz, only the FIRST user
message (its prompt/completion token counts and text); never rewards or later turns.

Usage (from the repo checkout used by the sweep; the script may live outside it):
  # local, no GPU: render the request, count prompt tokens with the served chat template,
  # compare with what the sweep logged
  python scripts/probe_first_turn.py dry-run --compare results/2026-11-25-core-qwen3.5-9b-seed2
  # against a server ($API_BASE from slurm/common.sh)
  python scripts/probe_first_turn.py run --api-base "$API_BASE" --out DIR/probe.jsonl \
      --design seq,batch,replay
Designs (run in the order given to --design):
  seq     tasks (8 affected + 3 controls) x seeds 2,1,0 x --reps sequential requests (L0)
  batch   seed 2, per task: the block's 13 conditions sent at once (barrier), 11 tasks
  affected-seq    seed 2, the 101 affected conversations (exact task + condition), one
                  request at a time, sweep order
  affected-batch  seed 2, per affected task its affected conditions (13; 10 for
                  retail_55) sent at once
  replay  seed 2, the 8 affected blocks x 13 conditions (104 = the 101 affected + the 3
          retail_55 L4 that escaped), in sweep order through a --workers pool (the sweep
          ran --workers 10)
--deadline S stops starting new requests S seconds after the probe starts.
"""

import argparse
import contextlib
import gzip
import hashlib
import json
import os
import pathlib
import socket
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime


def _repo_root() -> pathlib.Path:
    """The checkout whose harness/ is imported: $CCB_REPO, else the script's parent repo,
    else the current directory (the probe may be copied outside the checkout)."""
    for cand in (
        os.environ.get("CCB_REPO"),
        pathlib.Path(__file__).resolve().parent.parent,
        pathlib.Path.cwd(),
    ):
        if cand and (pathlib.Path(cand) / "harness" / "episode.py").exists():
            return pathlib.Path(cand).resolve()
    sys.exit("cannot find the harness checkout: set CCB_REPO or run from the repo root")


ROOT = _repo_root()
sys.path.insert(0, str(ROOT))
os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")

from harness import episode as ep  # noqa: E402
from harness import sweep  # noqa: E402
from harness import tau2_adapter as t  # noqa: E402
from harness.config import llm_args, quiet_logs  # noqa: E402

MANIFEST = "manifests/core-qwen3.5-9b.json"
AFFECTED = ["5", "18", "21", "22", "53", "55", "63", "111"]
CONTROLS = ["4", "16", "30"]  # seed 2: one normal first turn in all 13 conditions
SEEDS = [2, 1, 0]  # seed 2 first: its rep 1 meets a cold prefix cache
# τ²'s stop tokens (tau2/user/user_simulator_base.py)
STOP_TOKENS = ("###OUT-OF-SCOPE###", "###STOP###", "###TRANSFER###")
# retail_55's three L4 conditions answered normally in seed 2
ESCAPED = {("55", "L4", 0.3), ("55", "L4", 0.5), ("55", "L4", 0.7)}


# --------------------------------------------------------------------------- #
# Building the first request through the sweep's code path
# --------------------------------------------------------------------------- #
_EXPANDED: dict = {}


def _expand(manifest: dict) -> list[dict]:
    """sweep.expand, once per manifest (it walks every task's gold actions)."""
    key = manifest.get("_sha256") or manifest["name"]
    if key not in _EXPANDED:
        _EXPANDED[key] = sweep.expand(manifest)
    return _EXPANDED[key]


def spec_for(manifest: dict, task_id: str, seed: int, policy="L0", r=1.0) -> dict:
    """The manifest's episode spec for (retail task, condition), with `seed` (seed 0 is not
    in the core manifest: the pilot used it; the spec is otherwise identical)."""
    for s in _expand(manifest):
        if (
            s["domain"] == "retail"
            and s["task_id"] == task_id
            and s["policy"] == policy
            and float(s["r"]) == float(r)
        ):
            return {
                **s,
                "seed": seed,
                "id": sweep.episode_id("retail", task_id, policy, s["r"], seed),
            }
    raise KeyError(f"retail {task_id} {policy} r={r} not in {MANIFEST}")


def block_specs(manifest: dict, task_id: str, seed: int) -> list[dict]:
    """The 13 condition specs of one task block, in manifest (sweep) order."""
    return [spec_for(manifest, task_id, seed, pol, r) for pol, r in sweep.conditions(manifest)]


def prepare(manifest: dict, spec: dict, api_base: str | None):
    """(user, greeting, user_state) right after Orchestrator.initialize(), wired exactly as
    harness.episode.run_one + harness.tau2_adapter.run_episode wire an episode."""
    from tau2.data_model.tasks import InitialState
    from tau2.orchestrator.orchestrator import Orchestrator
    from tau2.runner import build_user

    from harness.agent import CompactingAgent

    cfg = sweep.run_config(manifest, spec, "/nonexistent-probe-out", api_base=api_base)
    task = t.load_task(cfg.domain, cfg.task_id)
    env = t.fresh_environment(cfg.domain)
    preload = ep.build_preload(cfg.domain, task, env)
    ep.assert_preload_matches(preload, env)
    if task.initial_state is None:
        task.initial_state = InitialState(message_history=preload)
    else:
        task.initial_state.message_history = preload
    agent_args, user_args = llm_args(cfg)
    env = t.fresh_environment(cfg.domain)  # run_episode builds its own env
    agent = CompactingAgent(
        tools=env.get_tools(), domain_policy=env.get_policy(), llm=cfg.model, llm_args=agent_args
    )
    user = build_user("user_simulator", env, task, llm=cfg.user_model, llm_args=user_args)
    orch = Orchestrator(
        domain=cfg.domain,
        agent=agent,
        user=user,
        environment=env,
        task=task,
        max_steps=30,
        seed=cfg.seed,
        timeout=t.ORCHESTRATOR_TIMEOUT_S,
    )
    orch.initialize()
    assert orch.to_role.value == "user" and orch.message.content == ep.GREETING, (
        "the first step is not the greeting sent to the user"
    )
    return orch.user, orch.message, orch.user_state


# τ²'s generate() calls llm_utils.completion; record what it sends (per thread).
_tls = threading.local()


class _DryRun(Exception):
    pass


def _install_recorder(dry: bool) -> None:
    from tau2.utils import llm_utils

    real = llm_utils.completion

    def recording_completion(**kwargs):
        _tls.request = kwargs
        if dry:
            raise _DryRun()
        return real(**kwargs)

    llm_utils.completion = recording_completion


def fingerprint(req: dict) -> str:
    keep = {k: v for k, v in req.items() if k != "api_base"}
    return hashlib.sha256(json.dumps(keep, sort_keys=True, default=str).encode()).hexdigest()[:16]


def first_request(manifest, spec, api_base=None) -> dict:
    """Dry run: the kwargs τ² hands LiteLLM for the first simulator call."""
    user, msg, state = prepare(manifest, spec, api_base)
    _tls.request = None
    with contextlib.suppress(_DryRun):
        user.generate_next_message(msg, state)
    return _tls.request


# --------------------------------------------------------------------------- #
# dry-run: prompt equivalence (no GPU)
# --------------------------------------------------------------------------- #
def _hf_snapshot(manifest: dict) -> pathlib.Path:
    repo, rev = manifest["user"]["hf_repo"], manifest["user"]["revision"]
    home = pathlib.Path(os.environ.get("HF_HOME", pathlib.Path.home() / ".cache/huggingface"))
    return home / "hub" / f"models--{repo.replace('/', '--')}" / "snapshots" / rev


def render_prompt(snap: pathlib.Path, messages: list[dict], tools) -> str:
    """The served chat template rendered as vLLM renders a chat request: generation prompt
    on, enable_thinking false (serve_vllm.sh --default-chat-template-kwargs)."""
    import jinja2
    from jinja2.sandbox import ImmutableSandboxedEnvironment

    def raise_exception(msg):
        raise jinja2.TemplateError(msg)

    env = ImmutableSandboxedEnvironment(
        trim_blocks=True, lstrip_blocks=True, extensions=["jinja2.ext.loopcontrols"]
    )
    env.filters["tojson"] = lambda x, indent=None, ensure_ascii=False, **_: json.dumps(
        x, indent=indent, ensure_ascii=ensure_ascii
    )
    env.globals["raise_exception"] = raise_exception
    env.globals["strftime_now"] = lambda fmt: datetime.now().strftime(fmt)
    tmpl = env.from_string((snap / "chat_template.jinja").read_text())
    return tmpl.render(
        messages=messages, tools=tools, add_generation_prompt=True, enable_thinking=False
    )


def logged_first_turns(result_dirs: list[str], task_id: str) -> list[dict]:
    """From each <eid>.sim.json.gz of retail <task_id>: the FIRST user message only."""
    rows = []
    for d in result_dirs:
        for f in sorted(pathlib.Path(d, "episodes").glob(f"retail_{task_id}_*.sim.json.gz")):
            with gzip.open(f, "rt") as fh:
                msgs = json.load(fh)["messages"]
            fu = next((m for m in msgs if m["role"] == "user"), None)
            if fu is None:
                continue
            u = fu.get("usage") or {}
            rows.append(
                {
                    "eid": f.name[: -len(".sim.json.gz")],
                    "prompt_tokens": u.get("prompt_tokens"),
                    "completion_tokens": u.get("completion_tokens"),
                    "text": (fu.get("content") or "")[:60],
                }
            )
    return rows


def dry_run(a) -> int:
    from tokenizers import Tokenizer

    quiet_logs("CRITICAL")
    manifest = sweep.load_manifest(str(ROOT / MANIFEST))
    _install_recorder(dry=True)
    snap = _hf_snapshot(manifest)
    tok = Tokenizer.from_file(str(snap / "tokenizer.json"))
    tasks = a.tasks.split(",") if a.tasks else AFFECTED + CONTROLS
    ok = True
    for tid in tasks:
        fps, counts = set(), set()
        for seed in (0, 1, 2):
            for spec in block_specs(manifest, tid, seed):
                req = first_request(manifest, spec, api_base="http://probe.invalid/v1")
                fps.add(fingerprint({**req, "seed": None}))
                text = render_prompt(snap, req["messages"], req.get("tools"))
                counts.add(len(tok.encode(text, add_special_tokens=False).ids))
                if spec["policy"] == "L0" and seed == 2:
                    kw = {
                        k: req[k]
                        for k in (
                            "model",
                            "temperature",
                            "max_tokens",
                            "seed",
                            "num_retries",
                            "timeout",
                            "tools",
                            "tool_choice",
                        )
                        if k in req
                    }
                    roles = [m["role"] for m in req["messages"]]
        logged = logged_first_turns(a.compare, tid)
        lp = sorted({r["prompt_tokens"] for r in logged})
        match = lp == sorted(counts)
        ok &= match and len(fps) == 1
        print(
            f"retail_{tid}: rendered prompt tokens {sorted(counts)}; logged {lp} "
            f"({len(logged)} episodes); {'MATCH' if match else 'MISMATCH'}; "
            f"request identical over 3 seeds x 13 conditions except seed: {len(fps) == 1}"
        )
        if a.verbose:
            print("   kwargs (seed 2):", kw, "roles:", roles)
    print("ALL MATCH" if ok else "SOME MISMATCH")
    return 0 if ok else 1


# --------------------------------------------------------------------------- #
# run: against a server
# --------------------------------------------------------------------------- #
def platform() -> dict:
    try:
        gpu = subprocess.run(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=30,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        gpu = None
    return {
        "host": socket.gethostname(),
        "gpu": gpu or None,
        "slurm_job": os.environ.get("SLURM_JOB_ID"),
        "partition": os.environ.get("SLURM_JOB_PARTITION"),
    }


class Sink:
    def __init__(self, path):
        self.f = open(path, "a", buffering=1)
        self.lock = threading.Lock()
        self.seen: set[str] = set()  # prompt fingerprints already sent (prefix cache)

    def cache_state(self, fp_noseed: str) -> str:
        with self.lock:
            cold = fp_noseed not in self.seen
            self.seen.add(fp_noseed)
        return "cold" if cold else "warm"

    def write(self, row: dict) -> None:
        with self.lock:
            self.f.write(json.dumps(row) + "\n")


def send(manifest, spec, api_base, sink: Sink, base: dict, barrier=None) -> dict:
    user, msg, state = prepare(manifest, spec, api_base)
    if barrier is not None:
        barrier.wait()
    _tls.request = None
    t0 = time.time()
    err = None
    try:
        um, _ = user.generate_next_message(msg, state)
    except Exception as exc:  # record and go on: one failed request must not end the probe
        um, err = None, f"{type(exc).__name__}: {str(exc)[:300]}"
    t1 = time.time()
    req = _tls.request or {}
    text = (um.content if um is not None else None) or ""
    raw = (um.raw_data if um is not None else None) or {}
    choice = (raw.get("choices") or [{}])[0]
    usage = (um.usage if um is not None else None) or {}
    fp_noseed = fingerprint({**req, "seed": None})
    row = {
        **base,
        "task": spec["task_id"],
        "seed": spec["seed"],
        "policy": spec["policy"],
        "r": spec["r"],
        "eid": spec["id"],
        "seed2_affected": (
            spec["task_id"] in AFFECTED
            and (spec["task_id"], spec["policy"], float(spec["r"])) not in ESCAPED
        ),
        "reply200": text[:200],
        "is_oos": "###OUT-OF-SCOPE###" in text,
        "stop_tokens": [s for s in STOP_TOKENS if s in text],
        "tool_calls": bool(um is not None and um.tool_calls),
        "finish_reason": choice.get("finish_reason"),
        "prompt_tokens": usage.get("prompt_tokens"),
        "completion_tokens": usage.get("completion_tokens"),
        "req_seed": req.get("seed"),
        "req_temperature": req.get("temperature"),
        "req_max_tokens": req.get("max_tokens"),
        "fingerprint": fingerprint(req),
        "prompt_fingerprint": fp_noseed,
        "prefix_cache": sink.cache_state(fp_noseed),
        "t_start": round(t0, 3),
        "latency_s": round(t1 - t0, 3),
        "error": err,
    }
    sink.write(row)
    return row


def affected_specs(manifest: dict, tid: str) -> list[dict]:
    """Seed 2's affected conditions of retail <tid> (13, or 10 for retail_55), sweep order."""
    return [
        s for s in block_specs(manifest, tid, 2) if (tid, s["policy"], float(s["r"])) not in ESCAPED
    ]


def run(a) -> int:
    quiet_logs("CRITICAL")  # τ² logs an ERROR per call (no cost map); failures land in rows
    manifest = sweep.load_manifest(str(ROOT / MANIFEST))
    _install_recorder(dry=False)
    plat = platform()
    sink = Sink(a.out)
    designs = a.design.split(",")
    tasks = a.tasks.split(",") if a.tasks else AFFECTED + CONTROLS
    seeds = [int(x) for x in a.seeds.split(",")]
    deadline = time.time() + a.deadline if a.deadline else None
    print(
        json.dumps(
            {
                "platform": plat,
                "designs": designs,
                "tasks": tasks,
                "seeds": seeds,
                "repo": str(ROOT),
                "deadline_s": a.deadline,
            }
        ),
        flush=True,
    )

    def late() -> bool:
        if deadline is not None and time.time() >= deadline:
            print("deadline reached: no new requests", flush=True)
            return True
        return False

    def summary(rows, label):
        n_oos = sum(r["is_oos"] for r in rows)
        print(
            f"{label}: {n_oos}/{len(rows)} OOS; replies "
            f"{sorted({r['reply200'][:40] for r in rows})[:3]}",
            flush=True,
        )

    def concurrent(specs, design):
        barrier = threading.Barrier(len(specs))
        with ThreadPoolExecutor(len(specs)) as pool:
            return list(
                pool.map(
                    lambda s: send(
                        manifest, s, a.api_base, sink, {**plat, "design": design, "rep": 1}, barrier
                    ),
                    specs,
                )
            )

    for design in designs:
        if late():
            break
        if design == "seq":  # L0, tasks x seeds x reps, one request at a time
            for seed in seeds:
                for tid in tasks:
                    if late():
                        break
                    rows = [
                        send(
                            manifest,
                            spec_for(manifest, tid, seed),
                            a.api_base,
                            sink,
                            {**plat, "design": "seq", "rep": rep},
                        )
                        for rep in range(1, a.reps + 1)
                    ]
                    summary(rows, f"seq retail_{tid} s{seed}")
        elif design == "batch":  # seed 2: a block's 13 conditions at once
            for tid in tasks:
                if late():
                    break
                summary(
                    concurrent(block_specs(manifest, tid, 2), "batch"), f"batch13 retail_{tid} s2"
                )
        elif design == "affected-seq":  # the 101 affected conversations, one at a time
            for tid in AFFECTED:
                rows = []
                for s in affected_specs(manifest, tid):
                    if late():
                        break
                    rows.append(
                        send(
                            manifest,
                            s,
                            a.api_base,
                            sink,
                            {**plat, "design": "affected-seq", "rep": 1},
                        )
                    )
                summary(rows, f"affected-seq retail_{tid} s2")
        elif design == "affected-batch":  # per task, its affected conditions at once
            for tid in AFFECTED:
                if late():
                    break
                summary(
                    concurrent(affected_specs(manifest, tid), "affected-batch"),
                    f"affected-batch retail_{tid} s2",
                )
        elif design == "replay":  # the 8 blocks (104) through a --workers pool
            specs = [s for tid in AFFECTED for s in block_specs(manifest, tid, 2)]
            order = {s["id"]: i for i, s in enumerate(_expand(manifest))}
            specs.sort(key=lambda s: order[s["id"]])
            with ThreadPoolExecutor(a.workers) as pool:
                rows = list(
                    pool.map(
                        lambda s: send(
                            manifest, s, a.api_base, sink, {**plat, "design": "replay", "rep": 1}
                        ),
                        specs,
                    )
                )
            for tid in AFFECTED:
                summary([r for r in rows if r["task"] == tid], f"replay retail_{tid} s2")
        else:
            print(f"unknown design {design!r}: skipped", flush=True)
    print("done", datetime.now(UTC).isoformat(timespec="seconds"), flush=True)
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("dry-run", help="render the first request locally; compare token counts")
    d.add_argument("--compare", nargs="+", required=True, help="sweep result dirs (episodes/)")
    d.add_argument("--tasks", help="comma-separated retail task ids (default: affected+controls)")
    d.add_argument("--verbose", action="store_true")
    r = sub.add_parser("run", help="send the first requests to a running server")
    r.add_argument("--api-base", required=True)
    r.add_argument("--out", required=True, help="JSONL file (appended)")
    r.add_argument(
        "--design",
        default="seq,batch,replay",
        help="comma list, run in order: seq batch affected-seq affected-batch replay",
    )
    r.add_argument("--tasks", help="seq/batch tasks (default: 8 affected + 3 controls)")
    r.add_argument("--seeds", default="2,1,0", help="seq seeds, in order")
    r.add_argument("--reps", type=int, default=3, help="seq repetitions")
    r.add_argument("--workers", type=int, default=10, help="replay pool size")
    r.add_argument(
        "--deadline", type=float, default=None, help="start no request after this many seconds"
    )
    a = p.parse_args(argv)
    return dry_run(a) if a.cmd == "dry-run" else run(a)


if __name__ == "__main__":
    sys.exit(main())
