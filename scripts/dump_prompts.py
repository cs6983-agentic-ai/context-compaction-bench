"""Write the prompts a run used to <run>/prompts/ (spec §8 "Prompts committed"; blind review M6).

Every file is rendered by the code the episodes ran, not copied by hand:
  agent_system.<domain>.txt        the agent's pinned system message: CompactingAgent built as
                                   harness.tau2_adapter.run_episode builds it (τ²'s
                                   SYSTEM_PROMPT = AGENT_INSTRUCTION + the domain policy)
  agent_tools.<domain>.json        the tool schemas sent with every agent request (the string
                                   whose sha256 is the trace meta's prompt_sha256.tools)
  greeting.txt                     the fixed agent greeting (no trailing newline) that ends
                                   every preload
                                   (harness.episode.GREETING); the simulator's first input
  user_simulator_system.template.txt
                                   τ²'s user-simulator system prompt, from build_user exactly
                                   as run_episode calls it, with the task's scenario left as
                                   the literal slot {instructions}; each episode puts
                                   str(task.user_scenario) there (checked for every study task)
  user_simulator_system.example.<domain>_<task>.txt
                                   the template rendered for the first study task of each
                                   domain (task input only)
  summarize_L3.txt, summarize_L4.txt
                                   byte copies of harness/prompts/ (sha256 = trace meta's
                                   prompt_sha256.summarizer); only the text after
                                   "=== PROMPT ===" is sent
  summarizer_system.L3.txt, summarizer_system.L4.txt
                                   the summarizer's system message as sent, {limit} = cap C
  summarizer_user.format.txt       the summarizer's user message format (placeholder events)
  fixed_strings.json               the other fixed texts the model sees: L2 placeholder, stub
                                   user turn, summary block wrapper, sampling settings
  manifest.json                    sha256 of every file above, the source files' sha256, and
                                   the provenance checks below

Provenance checks (any failure: exit 1, nothing written):
  * the run's commit is the `git_sha` of its trace meta records (or --commit when the run has
    no traces yet); every harness source of a prompt is identical between that commit and
    the working tree (`git diff --quiet <commit> -- <files>`);
  * the τ² clone is at harness.config.TAU2_SHA with no modified tracked file, and every
    trace's tau2_sha is that SHA;
  * every trace meta's prompt_sha256.agent_system / .tools / .summarizer (L3/L4) equals the
    sha256 of the rendered file, and its preload_sha256 equals the preload rebuilt now (the
    preload ends with the greeting).
Only the first record (`meta`) of each trace is read: no outcome is read or written.
Output is deterministic: the same code and run give byte-identical files.

Usage:  python scripts/dump_prompts.py --run results/<run> [--out DIR] [--commit SHA]
        make prompts RUN=results/<run>
"""

import argparse
import gzip
import hashlib
import json
import pathlib
import shutil
import subprocess
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DOMAINS = ("airline", "retail")
SUMMARY_POLICIES = ("L3", "L4")
SLOT = "{instructions}"  # τ²'s own name for the scenario slot (user_simulator.SYSTEM_PROMPT)
# Harness files that build a prompt or a fixed text the models see.
HARNESS_SOURCES = (
    "harness/agent.py",
    "harness/config.py",
    "harness/context_manager.py",
    "harness/episode.py",
    "harness/summarizer.py",
    "harness/tau2_adapter.py",
    "harness/prompts/summarize_L3.txt",
    "harness/prompts/summarize_L4.txt",
)
# τ² files (pinned by TAU2_SHA) that build the agent and user-simulator prompts.
TAU2_SOURCES = (
    "src/tau2/agent/llm_agent.py",
    "src/tau2/user/user_simulator.py",
    "src/tau2/user/user_simulator_base.py",
    "src/tau2/runner/build.py",
    "src/tau2/data_model/tasks.py",
    "src/tau2/data_model/persona.py",
    "src/tau2/domains/airline/tools.py",
    "src/tau2/domains/retail/tools.py",
    "data/tau2/user_simulator/simulation_guidelines.md",
    "data/tau2/domains/airline/policy.md",
    "data/tau2/domains/retail/policy.md",
    "data/tau2/domains/airline/tasks.json",
    "data/tau2/domains/retail/tasks.json",
)


class ProvenanceError(Exception):
    pass


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path) -> str:
    return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()


def tau2_root() -> pathlib.Path:
    import tau2

    return pathlib.Path(tau2.__file__).resolve().parents[2]


# --------------------------------------------------------------------------- #
# Rendering
# --------------------------------------------------------------------------- #
def _agent(domain: str):
    """The agent exactly as tau2_adapter.run_episode builds it (model and args do not enter
    the system prompt)."""
    from harness import tau2_adapter as t
    from harness.agent import CompactingAgent

    env = t.fresh_environment(domain)
    return CompactingAgent(
        tools=env.get_tools(),
        domain_policy=env.get_policy(),
        llm="hosted_vllm/model",
        llm_args={"temperature": 0.0},
    )


def _user(domain: str, task):
    """The user simulator exactly as tau2_adapter.run_episode builds it."""
    from harness import tau2_adapter as t

    return t.build_user(
        "user_simulator",
        t.fresh_environment(domain),
        task,
        llm="hosted_vllm/model",
        llm_args={"temperature": 0.7},
    )


def agent_prompts(domain: str) -> tuple[str, str]:
    """(system message, tools JSON) of `domain`; the system message must equal the one the
    trace meta hashes (tau2_adapter.pinned_prompt_dicts)."""
    from harness import tau2_adapter as t

    pinned_system, tools = (d["content"] for d in t.pinned_prompt_dicts(domain))
    system = _agent(domain).system_prompt
    if system != pinned_system:
        raise ProvenanceError(
            f"{domain}: CompactingAgent.system_prompt differs from "
            "pinned_prompt_dicts (the text the trace meta hashes)"
        )
    return system, tools


def simulator_template(domain: str) -> tuple[str, int]:
    """(template with SLOT for the scenario, study tasks checked). For every study task the
    prompt build_user gives equals the template with str(task.user_scenario) in the slot."""
    from harness.episode import study_tasks

    tasks = study_tasks(domain)
    user = _user(domain, tasks[0])
    user.instructions = SLOT
    template = user.system_prompt
    if template.count(SLOT) != 1:
        raise ProvenanceError(
            f"{domain}: scenario slot {SLOT} appears "
            f"{template.count(SLOT)} times in the simulator prompt"
        )
    for task in tasks:
        got = _user(domain, task).system_prompt
        if got != template.replace(SLOT, str(task.user_scenario)):
            raise ProvenanceError(
                f"{domain} task {task.id}: simulator prompt is not the "
                "template with the task's scenario in the slot"
            )
    return template, len(tasks)


def summarizer_user_format() -> str:
    """The summarizer's user message for placeholder events, through summarizer.build_input."""
    from harness.summarizer import build_input

    fold = [
        {"role": "user", "content": "{customer message}"},
        {"role": "assistant", "content": "{agent message}"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "c1",
                    "type": "function",
                    "function": {"name": "{tool}", "arguments": "{arguments}"},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "c1", "name": "{tool}", "content": "{tool output}"},
    ]
    context = [
        {"role": "user", "content": "{still-visible customer message}"},
        {"role": "assistant", "content": "{still-visible agent message}"},
    ]
    return (
        build_input("{previous summary}", fold, context) + "\n\n"
        "# Format only: one <EVENT> per message part, oldest first. PRIOR_SUMMARY appears\n"
        "# only when there is one; L4 folds tool units only (AGENT_TOOL_CALL, TOOL_RESULT,\n"
        "# AGENT text sent with a tool call). Text is escaped (&, <, >). System messages\n"
        "# and the stub user turn are never events. Built by harness.summarizer.build_input.\n"
    )


def fixed_strings() -> dict:
    from harness import config, summarizer
    from harness import context_manager as cm
    from harness.episode import GREETING
    from harness.tau2_adapter import ORCHESTRATOR_TIMEOUT_S

    l2 = cm.placeholder(
        [
            {
                "role": "assistant",
                "tool_calls": [
                    {"id": "c1", "function": {"name": "{tool}", "arguments": "{arguments}"}}
                ],
            },
            {"role": "tool", "tool_call_id": "c1", "name": "{tool}", "content": "x"},
        ],
        1,
    )
    return {
        "greeting": GREETING,
        "greeting_note": "The last message of every preload (scripted READ lookups, then this "
        "assistant turn). τ²'s Orchestrator gives the user simulator only the "
        "non-tool messages of the history, so its first input is this "
        "greeting, shown to it in the user role (roles flipped).",
        "l2_masked_tool_result": l2,
        "stub_user_turn": cm.STUB_USER_TEXT,
        "stub_note": "Put first in a view that would hold no user turn (every policy).",
        "summary_block": f"{cm.SUMMARY_HEADER}\n{{summary}}\n{cm.SUMMARY_FOOTER}",
        "summary_block_note": "L3/L4: the agent's one system message is the pinned prompt "
        f"(agent_system.<domain>.txt) + {json.dumps(cm.SUMMARY_SEP)} + "
        "this block. The user simulator never sees it.",
        "summarizer_limit": f"{{limit}} = C = min({summarizer.MAX_CAP}, "
        f"floor({summarizer.CAP_FRACTION} * r * B)), also the request's "
        "max_tokens",
        "sampling": {
            "agent": {
                "temperature": config.AGENT_TEMPERATURE,
                "max_tokens": config.RunConfig().agent_max_tokens,
                "seed": "episode seed (+k on the k-th re-ask of an empty reply)",
            },
            "user_simulator": {
                "temperature": config.USER_TEMPERATURE,
                "max_tokens": config.USER_MAX_TOKENS,
                "seed": "episode seed",
            },
            "summarizer": {
                "temperature": config.AGENT_TEMPERATURE,
                "max_tokens": "C",
                "seed": "episode seed",
                "model": "the agent's model and endpoint",
            },
            "episode_wall_clock_s": ORCHESTRATOR_TIMEOUT_S,
        },
    }


def render() -> tuple[dict[str, str], dict]:
    """({file name: text}, facts for the manifest)."""
    from harness.episode import GREETING, task_ids
    from harness.summarizer import load_prompt, prompt_path

    files: dict[str, str] = {}
    facts: dict = {"simulator_tasks_checked": {}, "examples": {}}
    templates = {}
    for d in DOMAINS:
        files[f"agent_system.{d}.txt"], files[f"agent_tools.{d}.json"] = agent_prompts(d)
        templates[d], facts["simulator_tasks_checked"][d] = simulator_template(d)
    if len(set(templates.values())) != 1:
        raise ProvenanceError("the simulator template differs between domains")
    template = templates[DOMAINS[0]]
    files["user_simulator_system.template.txt"] = template
    for d in DOMAINS:
        from harness import tau2_adapter as t

        tid = task_ids(d)[0]
        name = f"user_simulator_system.example.{d}_{tid}.txt"
        files[name] = _user(d, t.load_task(d, tid)).system_prompt
        facts["examples"][name] = f"{d} task {tid}: the first study task of the domain"
    files["greeting.txt"] = GREETING
    for p in SUMMARY_POLICIES:
        files[f"summarize_{p}.txt"] = pathlib.Path(prompt_path(p)).read_text(encoding="utf-8")
        files[f"summarizer_system.{p}.txt"] = load_prompt(p)[1]
    files["summarizer_user.format.txt"] = summarizer_user_format()
    files["fixed_strings.json"] = (
        json.dumps(fixed_strings(), indent=1, ensure_ascii=False, sort_keys=True) + "\n"
    )
    return files, facts


# --------------------------------------------------------------------------- #
# Provenance
# --------------------------------------------------------------------------- #
def trace_metas(run) -> list[dict]:
    """The first record (meta) of every trace in <run>/episodes/; nothing else is read."""
    out = []
    for p in sorted((pathlib.Path(run) / "episodes").glob("*.trace.jsonl.gz")):
        with gzip.open(p, "rt", encoding="utf-8") as f:
            meta = json.loads(f.readline())
        if meta.get("kind") != "meta":
            raise ProvenanceError(f"{p.name}: first record is not meta")
        out.append(meta)
    return out


def run_commit(metas: list[dict], commit: str | None) -> str:
    shas = sorted({m.get("git_sha") for m in metas})
    if None in shas:
        raise ProvenanceError("a trace meta has no git_sha")
    dirty = sorted({str(m.get("git_dirty")) for m in metas})
    if metas and dirty != ["False"]:
        raise ProvenanceError(f"trace metas record git_dirty {dirty}: the code is not a commit")
    if len(shas) > 1:
        raise ProvenanceError(f"the run's traces come from {len(shas)} commits: {shas}")
    if shas and commit and not shas[0].startswith(commit) and not commit.startswith(shas[0]):
        raise ProvenanceError(f"--commit {commit} but the traces were written at {shas[0]}")
    if not shas and not commit:
        raise ProvenanceError("the run has no traces yet: pass --commit <the commit it runs>")
    return shas[0] if shas else commit


def git(*args, cwd=ROOT) -> subprocess.CompletedProcess:
    return subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True)


def check_sources(commit: str) -> str:
    """Harness prompt sources identical between `commit` and the working tree; the τ² clone
    clean at TAU2_SHA. Returns the full commit SHA."""
    from harness.config import TAU2_SHA

    full = git("rev-parse", "--verify", f"{commit}^{{commit}}")
    if full.returncode:
        raise ProvenanceError(f"commit {commit} not found (git fetch?)")
    full_sha = full.stdout.strip()
    diff = git("diff", "--name-only", full_sha, "--", *HARNESS_SOURCES)
    if diff.returncode or diff.stdout.strip():
        raise ProvenanceError(
            f"prompt sources differ from {full_sha[:7]}: "
            f"{diff.stdout.split() or diff.stderr.strip()}"
        )
    root = tau2_root()
    head = git("rev-parse", "HEAD", cwd=root).stdout.strip()
    if head != TAU2_SHA:
        raise ProvenanceError(f"τ² clone {root} is at {head}, expected {TAU2_SHA}")
    if git("status", "--porcelain", "--untracked-files=no", cwd=root).stdout.strip():
        raise ProvenanceError(f"τ² clone {root} has modified tracked files")
    return full_sha


def check_traces(metas: list[dict], files: dict[str, str]) -> dict:
    """Each meta's prompt and preload hashes equal those of the rendered prompts."""
    from harness import budgets
    from harness import tau2_adapter as t
    from harness.config import TAU2_SHA
    from harness.episode import build_preload

    want = {
        d: {
            "agent_system": sha256_text(files[f"agent_system.{d}.txt"]),
            "tools": sha256_text(files[f"agent_tools.{d}.json"]),
        }
        for d in DOMAINS
    }
    summ = {p: sha256_text(files[f"summarize_{p}.txt"]) for p in SUMMARY_POLICIES}
    preloads: dict = {}
    for m in metas:
        cfg, got = m["config"], m["prompt_sha256"]
        d, policy, eid = cfg["domain"], cfg["policy"], m["episode_id"]
        if m.get("tau2_sha") != TAU2_SHA:
            raise ProvenanceError(f"{eid}: tau2_sha {m.get('tau2_sha')}, expected {TAU2_SHA}")
        expected = dict(want[d], **({"summarizer": summ[policy]} if policy in summ else {}))
        if got != expected:
            bad = sorted(k for k in set(got) | set(expected) if got.get(k) != expected.get(k))
            raise ProvenanceError(
                f"{eid}: trace meta prompt_sha256 {bad} differ from the rendered prompts"
            )
        key = (d, str(cfg["task_id"]))
        if key not in preloads:
            env = t.fresh_environment(d)
            preloads[key] = budgets.preload_sha256(build_preload(d, t.load_task(*key), env))
        if m["preload_sha256"] != preloads[key]:
            raise ProvenanceError(f"{eid}: preload_sha256 differs from the rebuilt preload")
    return {
        "traces": len(metas),
        "tasks": len(preloads),
        "agent_system_tools_summarizer_preload_sha256_match": True,
    }


# --------------------------------------------------------------------------- #
# Writing
# --------------------------------------------------------------------------- #
def build(run, commit: str | None = None) -> dict[str, str]:
    """Every output file (manifest.json included) as {name: text}; raises ProvenanceError."""
    from harness.config import TAU2_SHA

    metas = trace_metas(run)
    full_sha = check_sources(run_commit(metas, commit))
    files, facts = render()
    traces = check_traces(metas, files)
    root = tau2_root()
    manifest = {
        "what": "Prompts and fixed texts of this run, rendered by scripts/dump_prompts.py "
        "from the code the episodes ran (spec §8). See that script's docstring for "
        "each file.",
        "run_commit": full_sha,
        "harness_sources_identical_to_run_commit": True,
        "harness_sources_sha256": {f: sha256_file(ROOT / f) for f in HARNESS_SOURCES},
        "tau2_sha": TAU2_SHA,
        "tau2_clone_clean_at_tau2_sha": True,
        "tau2_sources_sha256": {f: sha256_file(root / f) for f in TAU2_SOURCES},
        "trace_meta_check": traces,
        "user_simulator": {
            "template": "user_simulator_system.template.txt",
            "scenario_slot": SLOT,
            "scenario": "str(task.user_scenario) of the τ² task (tau2.runner.build.build_user)",
            "identical_across_domains": True,
            "study_tasks_checked": facts["simulator_tasks_checked"],
            "examples": facts["examples"],
            "first_input": "greeting.txt (role-flipped: the simulator sees it as the user turn)",
        },
        "files_sha256": {name: sha256_text(text) for name, text in sorted(files.items())},
    }
    files["manifest.json"] = (
        json.dumps(manifest, indent=1, ensure_ascii=False, sort_keys=True) + "\n"
    )
    return files


MANIFEST_MARK = "rendered by scripts/dump_prompts.py"  # in manifest.json "what"


class OutputError(Exception):
    pass


def ours(folder: pathlib.Path) -> bool:
    """True iff `folder` holds a manifest.json written by this tool (safe to replace)."""
    try:
        m = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return isinstance(m, dict) and MANIFEST_MARK in str(m.get("what")) and "files_sha256" in m


def write(files: dict[str, str], out) -> None:
    """Replace `out` with exactly these files (written to a temp dir first). An existing
    `out` is removed only if it is a folder this tool wrote (its manifest.json)."""
    out = pathlib.Path(out)
    if out.exists() and not (out.is_dir() and ours(out)):
        raise OutputError(
            f"{out} exists and has no manifest.json from scripts/dump_prompts.py; "
            "refusing to replace it (remove it yourself or pick another --out)"
        )
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = pathlib.Path(tempfile.mkdtemp(prefix=".prompts.", dir=out.parent))
    tmp.chmod(0o755)
    for name, text in files.items():
        (tmp / name).write_text(text, encoding="utf-8")
    if out.exists():
        shutil.rmtree(out)
    tmp.rename(out)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--run", required=True, help="results/<run> (its traces give the commit)")
    p.add_argument("--out", default=None, help="default: <run>/prompts")
    p.add_argument("--commit", default=None, help="the run's commit, if it has no traces yet")
    a = p.parse_args(argv)
    from harness.config import quiet_logs

    quiet_logs("ERROR")
    try:
        files = build(a.run, a.commit)
    except ProvenanceError as e:
        print(f"dump_prompts FAILED: {e}", file=sys.stderr)
        return 1
    out = a.out or str(pathlib.Path(a.run) / "prompts")
    try:
        write(files, out)
    except OutputError as e:
        print(f"dump_prompts FAILED: {e}", file=sys.stderr)
        return 1
    m = json.loads(files["manifest.json"])
    print(
        f"{out}: {len(files)} files; prompts from {m['run_commit'][:7]} (sources identical), "
        f"τ² {m['tau2_sha'][:7]}; {m['trace_meta_check']['traces']} trace metas match"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
