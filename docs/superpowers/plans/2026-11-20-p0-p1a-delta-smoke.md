# P0 + P1a: Delta setup, wiring fix, smoke test — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** By the end of Nov 21, submit the smoke test on NCSA Delta. It serves Qwen3.5-9B and Qwen3-8B with vLLM, runs a small set of real τ² episodes against each, and writes the measurements that gate G1 needs (spec §10–11).

**Architecture:**
- On the laptop: fix the two harness defects the smoke test depends on.
  - **Defect 3:** endpoints and the user model are never wired through.
  - **Defect 9:** there is no single install path.
- Add `harness/smoke.py`. It runs episodes in parallel against one vLLM server and summarizes them, together with vLLM's own counters.
- On Delta: `slurm/` holds every serve flag in a script. A short `serve_check` job proves a server works before the smoke job spends SU.
- `docs/setup/delta.md` is the step-by-step guide the user follows.

**Tech stack:**
- Python 3.12, uv, τ²-bench @ `96a3ef92329baf908ffe9dfe188cea34e8701d2a`, LiteLLM (via τ²)
- vLLM 0.34.0 (separate venv on Delta), SLURM, bash, pytest

**Spec:** `docs/superpowers/specs/2026-11-19-fp4-design.md`. This plan covers spec §13 rows P0 and P1a, defects 3 and 9 from §4, the §6.1 wiring, the §6.9 serving, and §10's smoke test.

**Out of scope:** defects 1, 2, 4–8, airline, budgets, L3/L4 (plan P1b and later). The smoke test deliberately runs the FP3 harness with only defects 3 and 9 fixed (spec §10).

---

## File map

| File | Status | Responsibility |
|---|---|---|
| `scripts/setup_tau2.sh` | create | Clone τ² at the pinned SHA into `tau2bench/` and verify the tree is clean |
| `pyproject.toml` | modify | Rename to `context-compaction-bench`; depend on τ² (editable from the clone); Python 3.12 |
| `uv.lock` | regenerate | Lock that matches the environment the code actually runs in |
| `.gitignore` | modify | Ignore `*.partial`, `slurm-*.out` |
| `docs/DEVIATIONS.md` | create | Dated log of departures from FP2 and the spec; first entry D1 |
| `harness/config.py` | modify | `TAU2_SHA`; new `RunConfig` fields; `llm_args(cfg)` builds fresh agent and user LLM kwargs |
| `harness/episode.py` | modify | `run_one` passes `agent_args`/`user_args`/`max_steps`; gains `select_tasks`; summary gains `stats` |
| `harness/tau2_adapter.py` | modify | `message_stats(messages)`: generated-call counts, suspected tool-call parse failures, token usage |
| `harness/run.py` | modify | CLI flags `--user-model --api-base --user-api-base --num-retries --timeout` |
| `harness/dryrun.py` | delete | Superseded by `harness/smoke.py` now and by the sweep later (spec §5) |
| `harness/smoke.py` | create | Smoke runner + `--ping` tool-call check |
| `slurm/common.sh` | create | Shared env for Delta scripts (`FP4_STORE`, `HF_HOME`, venv paths) |
| `slurm/serve_vllm.sh` | create | `start_vllm` / `wait_vllm` / `stop_vllm` / `model_revision` with the exact flags |
| `slurm/models/qwen3.5-9b.env`, `slurm/models/qwen3-8b.env` | create | Per-model repo, served name, tool parser, extra flags |
| `slurm/serve_check.sbatch` | create | ≤20-min job: start server, list models, ping one tool call |
| `slurm/smoke.sbatch` | create | The smoke test (both models in turn, 1 GPU) |
| `docs/setup/delta.md` | create | P0 guide the user follows on Delta |
| `README.md` | modify | One install path; new run commands |
| `tests/test_install.py`, `tests/test_config.py`, `tests/test_episode_wiring.py`, `tests/test_message_stats.py`, `tests/test_run_cli.py`, `tests/test_select_tasks.py`, `tests/test_smoke.py`, `tests/test_slurm_scripts.py` | create | Tests |

All commands run from the worktree root `/Users/kushalkrishnappa/Playground/context-compaction-bench/.claude/worktrees/fp4` unless a step says "on Delta".

---

### Task 1: One install path (defect 9)

**Files:**
- Create: `scripts/setup_tau2.sh`, `tests/test_install.py`, `docs/DEVIATIONS.md`
- Modify: `pyproject.toml`, `harness/config.py:1-2`, `.gitignore`, `README.md` (Setup + Run sections)
- Regenerate: `uv.lock`

- [ ] **Step 1: Write the failing test**

`tests/test_install.py`:
```python
"""The harness runs against τ² imported from the pinned clone in ./tau2bench."""
import pathlib
import subprocess

import pytest

tau2 = pytest.importorskip("tau2")

from harness.config import TAU2_SHA  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]


def test_tau2_imported_from_pinned_clone():
    clone = (ROOT / "tau2bench").resolve()
    assert pathlib.Path(tau2.__file__).resolve().is_relative_to(clone)
    head = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=clone, capture_output=True, text=True, check=True
    ).stdout.strip()
    assert head == TAU2_SHA
```

- [ ] **Step 2: Run it to verify it fails**

Run: `./tau2bench/.venv/bin/python -m pytest tests/test_install.py -v`
Expected: FAIL with `ImportError: cannot import name 'TAU2_SHA' from 'harness.config'`.

- [ ] **Step 3: Add the constant**

Insert at the top of `harness/config.py`, above `@dataclass(frozen=True)`:
```python
from dataclasses import dataclass

# τ²-bench commit every run uses (spec §3). scripts/setup_tau2.sh checks it out.
TAU2_SHA = "96a3ef92329baf908ffe9dfe188cea34e8701d2a"
```
(Replace the existing `from dataclasses import dataclass` line; don't duplicate it.)

- [ ] **Step 4: Write `scripts/setup_tau2.sh`**

```bash
#!/usr/bin/env bash
# Clone τ²-bench at the pinned commit into ./tau2bench, or verify an existing clone.
# τ² finds its domain data relative to its own source tree, so we install it editable
# from this clone (see [tool.uv.sources] in pyproject.toml and docs/DEVIATIONS.md D1).
set -euo pipefail
TAU2_SHA=96a3ef92329baf908ffe9dfe188cea34e8701d2a
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DEST="$ROOT/tau2bench"

if [ ! -e "$DEST" ]; then
  git clone https://github.com/sierra-research/tau2-bench "$DEST"
fi
cd "$DEST"
if [ "$(git rev-parse HEAD)" != "$TAU2_SHA" ]; then
  git fetch --quiet origin
  git checkout --quiet "$TAU2_SHA"
fi
HEAD="$(git rev-parse HEAD)"
if [ "$HEAD" != "$TAU2_SHA" ]; then
  echo "tau2bench is at $HEAD, expected $TAU2_SHA" >&2
  exit 1
fi
if [ -n "$(git status --porcelain --untracked-files=no)" ]; then
  echo "tau2bench has modified tracked files; refusing to use it" >&2
  exit 1
fi
echo "tau2bench OK at $TAU2_SHA"
```
Run: `chmod +x scripts/setup_tau2.sh && scripts/setup_tau2.sh`
Expected: `tau2bench OK at 96a3ef92329baf908ffe9dfe188cea34e8701d2a`

- [ ] **Step 5: Replace `pyproject.toml`**

```toml
[project]
name = "context-compaction-bench"
version = "0.4.0"
description = "Context-compaction study on tau2-bench (CS 6983 Group 3)"
requires-python = ">=3.12,<3.14"
dependencies = [
    "tau2",
    "tiktoken>=0.7",
    "websockets>=13.0",
]

[dependency-groups]
dev = ["pytest>=8.0"]

[tool.uv.sources]
tau2 = { path = "tau2bench", editable = true }

[build-system]
requires = ["setuptools>=68"]
build-backend = "setuptools.build_meta"

[tool.setuptools.packages.find]
include = ["harness*"]

[tool.pytest.ini_options]
testpaths = ["tests"]
```

- [ ] **Step 6: Regenerate the lock and build the venv**

Run: `uv lock && uv sync`
Expected: `Resolved ... packages`, then `Installed ... packages`, with `tau2==1.0.1 (from file://.../tau2bench)` among them. The resolved litellm must satisfy `>=1.80.15,<1.82.7`:
Run: `uv run python -c "import litellm, importlib.metadata as m; print(m.version('litellm'))"`
Expected: a version in `[1.80.15, 1.82.7)`.

- [ ] **Step 7: Run the whole suite in the new venv**

Run: `uv run pytest -q`
Expected: `19 passed` (18 existing + `test_tau2_imported_from_pinned_clone`).

- [ ] **Step 8: Update `.gitignore`**

Append:
```
# Resumable-run temp files and SLURM logs
*.partial
slurm-*.out
```

- [ ] **Step 9: Create `docs/DEVIATIONS.md`**

```markdown
# Deviations

Every departure from the FP2 method (`paper/fp2/method.md`) or the FP4 spec
(`docs/superpowers/specs/2026-11-19-fp4-design.md`), dated, with its reason and its effect
on results. Planned FP2 deviations (spec §16) are added here when they take effect.

## D1 (2026-11-20): τ² installed from a pinned clone, not a git URL

- **Spec §8 planned:** depend on `tau2 @ git+https://github.com/sierra-research/tau2-bench@<sha>`.
- **Done instead:** `scripts/setup_tau2.sh` clones τ²-bench at
  `96a3ef92329baf908ffe9dfe188cea34e8701d2a` into `tau2bench/`. `pyproject.toml` installs it
  editable from that path (`[tool.uv.sources]`), and `uv sync` is the single install.
- **Why:** τ² finds its domain data relative to its source tree (`tau2/utils/utils.py`:
  `DATA_DIR = SOURCE_DIR / "data"`), so a wheel built from the git URL would have no tasks.
  The evaluator also reads the initial databases from the clone. The spec names this
  fallback.
- **Effect on results:** none.
```

- [ ] **Step 10: Update `README.md` Setup and Run sections**

Replace everything from `## Setup` up to (not including) `## Layout` with:
````markdown
## Setup

Needs [uv](https://docs.astral.sh/uv/) (it fetches Python 3.12 itself).

```bash
scripts/setup_tau2.sh   # clone τ²-bench at the pinned commit into tau2bench/
uv sync                 # one venv: τ² (editable, from the clone) + harness + tests
uv run pytest -q
```

For local runs, also install a model server:

```bash
brew install ollama && ollama serve &
ollama pull qwen2.5:7b-instruct
```

GPU runs happen on NCSA Delta: see [`docs/setup/delta.md`](docs/setup/delta.md).

## Run

```bash
uv run python -m harness.run --task 0 --policy L2 --r 0.5 --seed 1   # one episode (Ollama)
uv run python -m harness.viewer out/retail_0_L2_r0.5_s1.jsonl        # trace -> HTML
uv run pytest -q                                                     # tests
```

Against a vLLM server, add `--model hosted_vllm/qwen3-8b --api-base http://127.0.0.1:8000/v1`.

Policies: **L0** full history, **L1** truncation, **L2** observation masking.
````

- [ ] **Step 11: Commit**

```bash
git add scripts/setup_tau2.sh pyproject.toml uv.lock .gitignore docs/DEVIATIONS.md README.md harness/config.py tests/test_install.py
git commit -m "Single install path: tau2 editable from pinned clone via uv (defect 9)

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

From here on, every test command is `uv run pytest ...`.

---

### Task 2: `RunConfig` fields and `llm_args` (defect 3, part 1)

**Files:**
- Modify: `harness/config.py`
- Test: `tests/test_config.py`

- [ ] **Step 1: Write the failing tests**

`tests/test_config.py`:
```python
from harness.config import RunConfig, llm_args


def test_llm_args_wires_endpoints_and_temperatures():
    cfg = RunConfig(
        api_base="http://a:8000/v1", user_api_base="http://u:8001/v1", num_retries=5, timeout=60
    )
    agent, user = llm_args(cfg)
    assert agent == {
        "temperature": 0.0, "num_retries": 5, "timeout": 60, "api_base": "http://a:8000/v1"
    }
    assert user == {
        "temperature": 0.7, "num_retries": 5, "timeout": 60, "api_base": "http://u:8001/v1"
    }


def test_user_endpoint_defaults_to_agent_endpoint():
    _, user = llm_args(RunConfig(api_base="http://a:8000/v1"))
    assert user["api_base"] == "http://a:8000/v1"


def test_no_endpoint_means_litellm_default():
    agent, user = llm_args(RunConfig())
    assert "api_base" not in agent and "api_base" not in user


def test_llm_args_are_fresh_dicts():
    # τ²'s LLMAgent.set_seed writes llm_args["seed"] in place; dicts must not be shared.
    cfg = RunConfig(api_base="http://a:8000/v1")
    a1, _ = llm_args(cfg)
    a1["seed"] = 7
    a2, _ = llm_args(cfg)
    assert "seed" not in a2


def test_new_fields_have_defaults():
    cfg = RunConfig()
    assert (cfg.max_steps, cfg.num_retries, cfg.timeout, cfg.user_api_base) == (30, 3, 300, None)
```

- [ ] **Step 2: Run them to verify they fail**

Run: `uv run pytest tests/test_config.py -v`
Expected: FAIL with `ImportError: cannot import name 'llm_args'`.

- [ ] **Step 3: Implement**

Replace the body of `harness/config.py` below `TAU2_SHA` with:
```python
AGENT_TEMPERATURE = 0.0   # FP2 §2.3
USER_TEMPERATURE = 0.7    # FP2 §2.3


@dataclass(frozen=True)
class RunConfig:
    domain: str = "retail"
    task_id: str = ""
    policy: str = "L0"                  # L0 | L1 | L2
    r: float = 0.5                      # kept fraction of B
    seed: int = 1
    model: str = "ollama_chat/qwen2.5:7b-instruct"        # agent
    user_model: str = "ollama_chat/qwen2.5:7b-instruct"   # user simulator
    api_base: str | None = None         # agent endpoint, e.g. http://127.0.0.1:8000/v1
    user_api_base: str | None = None    # simulator endpoint; None -> same as api_base
    max_steps: int = 30
    num_retries: int = 3                # LiteLLM retries on exceptions
    timeout: int = 300                  # seconds per LLM request
    out_dir: str = "out"


def llm_args(cfg: RunConfig) -> tuple[dict, dict]:
    """Fresh (agent_args, user_args) for one episode.

    New dicts on every call: τ²'s set_seed mutates them, so sharing across episodes
    would leak seeds. With no api_base, LiteLLM uses the provider default (Ollama locally).
    """
    common = {"num_retries": cfg.num_retries, "timeout": cfg.timeout}
    agent = {"temperature": AGENT_TEMPERATURE, **common}
    user = {"temperature": USER_TEMPERATURE, **common}
    if cfg.api_base:
        agent["api_base"] = cfg.api_base
    user_base = cfg.user_api_base or cfg.api_base
    if user_base:
        user["api_base"] = user_base
    return agent, user
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run pytest tests/test_config.py -v`
Expected: 5 passed.

- [ ] **Step 5: Commit**

```bash
git add harness/config.py tests/test_config.py
git commit -m "RunConfig: endpoints, user model, limits; llm_args builds fresh per-episode kwargs

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 3: `run_one` uses the config (defect 3, part 2)

**Files:**
- Modify: `harness/episode.py` (`run_one`, imports)
- Test: `tests/test_episode_wiring.py`

- [ ] **Step 1: Write the failing test**

`tests/test_episode_wiring.py`:
```python
"""run_one must pass endpoints, the user model and limits through to τ² (defect 3)."""
import pytest

pytest.importorskip("tau2")

from harness import episode  # noqa: E402
from harness.config import RunConfig  # noqa: E402


def test_run_one_passes_endpoints_and_limits(monkeypatch, tmp_path):
    seen = {}

    def fake_run_episode(domain, task, model, user_model, seed, manager, trace=None,
                         agent_args=None, user_args=None, max_steps=30):
        seen.update(model=model, user_model=user_model, seed=seed,
                    agent_args=agent_args, user_args=user_args, max_steps=max_steps)
        return {"messages": [], "agent_writes": [], "reward": 0.0, "termination": "agent_stop"}

    monkeypatch.setattr(episode.t, "run_episode", fake_run_episode)
    cfg = RunConfig(
        task_id="0", model="hosted_vllm/agent", user_model="hosted_vllm/sim",
        api_base="http://127.0.0.1:8000/v1", user_api_base="http://127.0.0.1:8001/v1",
        seed=3, max_steps=50, out_dir=str(tmp_path),
    )
    summary = episode.run_one(cfg)

    assert (seen["model"], seen["user_model"], seen["seed"]) == ("hosted_vllm/agent", "hosted_vllm/sim", 3)
    assert seen["agent_args"]["api_base"] == "http://127.0.0.1:8000/v1"
    assert seen["agent_args"]["temperature"] == 0.0
    assert seen["user_args"]["api_base"] == "http://127.0.0.1:8001/v1"
    assert seen["user_args"]["temperature"] == 0.7
    assert seen["max_steps"] == 50
    assert summary["max_steps"] == 50
```

- [ ] **Step 2: Run it to verify it fails**

Run: `uv run pytest tests/test_episode_wiring.py -v`
Expected: FAIL with `TypeError: 'NoneType' object is not subscriptable` (agent_args is None) or `assert 30 == 50`.

- [ ] **Step 3: Implement**

In `harness/episode.py`, change the config import to:
```python
from harness.config import RunConfig, llm_args
```
Change the `run_one` signature to:
```python
def run_one(cfg: RunConfig, d_ref_tokens: int = 1900) -> dict:
```
Replace the `t.run_episode(...)` call with:
```python
    agent_args, user_args = llm_args(cfg)
    res = t.run_episode(
        cfg.domain, task, cfg.model, cfg.user_model, cfg.seed,
        manager=mgr, trace=log,
        agent_args=agent_args, user_args=user_args, max_steps=cfg.max_steps,
    )
```
(`d_ref_tokens=1900` stays until plan P1b replaces it with the budgets file; that's defect 5.)

- [ ] **Step 4: Run the full suite**

Run: `uv run pytest -q`
Expected: all pass (`tests/test_episode_preload.py` still calls `budget_B(preload, 1900)` and is unaffected).

- [ ] **Step 5: Commit**

```bash
git add harness/episode.py tests/test_episode_wiring.py
git commit -m "run_one passes agent/user endpoints, user model and max_steps to tau2 (defect 3)

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 4: `message_stats` (what the smoke test counts)

**Files:**
- Modify: `harness/tau2_adapter.py` (new function after `extract_agent_writes`); `harness/episode.py` (`run_one` summary)
- Test: `tests/test_message_stats.py`

- [ ] **Step 1: Write the failing test**

`tests/test_message_stats.py`:
```python
import pytest

pytest.importorskip("tau2")

from tau2.data_model.message import AssistantMessage, ToolCall, UserMessage  # noqa: E402

from harness import tau2_adapter as t  # noqa: E402


def _call(i, name):
    return ToolCall(id=i, name=name, arguments={}, requestor="assistant")


def test_message_stats_counts_generated_messages_only():
    preload = AssistantMessage(role="assistant", content=None,
                               tool_calls=[_call("p1", "get_user_details")])  # no usage: scripted
    ok = AssistantMessage(role="assistant", content=None,
                          tool_calls=[_call("c1", "get_order_details")],
                          usage={"prompt_tokens": 100, "completion_tokens": 20},
                          generation_time_seconds=0.5)
    unparsed = AssistantMessage(role="assistant",
                                content='<tool_call>\n{"name": "get_order_details"}\n</tool_call>',
                                usage={"prompt_tokens": 120, "completion_tokens": 30},
                                generation_time_seconds=0.25)
    user = UserMessage(role="user", content="hi",
                       usage={"prompt_tokens": 50, "completion_tokens": 5})

    s = t.message_stats([preload, ok, unparsed, user])

    assert s == {
        "agent_calls": 2,
        "agent_tool_calls": 1,
        "suspected_parse_failures": 1,
        "agent_prompt_tokens": 220,
        "agent_completion_tokens": 50,
        "agent_generation_s": 0.75,
        "user_prompt_tokens": 50,
        "user_completion_tokens": 5,
    }


def test_message_stats_empty():
    assert t.message_stats([])["agent_calls"] == 0
```

- [ ] **Step 2: Run it to verify it fails**

Run: `uv run pytest tests/test_message_stats.py -v`
Expected: FAIL with `AttributeError: module 'harness.tau2_adapter' has no attribute 'message_stats'`.

- [ ] **Step 3: Implement**

In `harness/tau2_adapter.py`, after `extract_agent_writes`, add:
```python
# Text the model emitted as a tool call that vLLM's parser did not turn into tool_calls
# (Qwen3 hermes format and Qwen3.5 qwen3_coder XML format).
TOOL_CALL_MARKERS = ("<tool_call>", "</tool_call>", "<function=")


def message_stats(messages) -> dict:
    """Per-episode call counts and token usage for LLM-generated messages.

    Scripted preload messages carry no `usage` and are skipped. A generated assistant
    message with no tool_calls whose text contains a tool-call marker is counted as a
    suspected tool-call parse failure (spec §10 smoke metric).
    """
    s = {
        "agent_calls": 0, "agent_tool_calls": 0, "suspected_parse_failures": 0,
        "agent_prompt_tokens": 0, "agent_completion_tokens": 0, "agent_generation_s": 0.0,
        "user_prompt_tokens": 0, "user_completion_tokens": 0,
    }
    for m in messages:
        usage = getattr(m, "usage", None)
        if usage is None:
            continue
        if isinstance(m, AssistantMessage):
            s["agent_calls"] += 1
            s["agent_tool_calls"] += len(m.tool_calls or [])
            if not m.tool_calls and m.content and any(k in m.content for k in TOOL_CALL_MARKERS):
                s["suspected_parse_failures"] += 1
            s["agent_prompt_tokens"] += usage.get("prompt_tokens") or 0
            s["agent_completion_tokens"] += usage.get("completion_tokens") or 0
            s["agent_generation_s"] += m.generation_time_seconds or 0.0
        elif isinstance(m, UserMessage):
            s["user_prompt_tokens"] += usage.get("prompt_tokens") or 0
            s["user_completion_tokens"] += usage.get("completion_tokens") or 0
    return s
```

In `harness/episode.py` `run_one`, add one key to the `summary` dict right after `"n_agent_writes": ...`:
```python
        "stats": t.message_stats(res["messages"]),
```

- [ ] **Step 4: Run tests**

Run: `uv run pytest -q`
Expected: all pass.

- [ ] **Step 5: Commit**

```bash
git add harness/tau2_adapter.py harness/episode.py tests/test_message_stats.py
git commit -m "message_stats: generated-call counts, suspected tool-call parse failures, usage

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 5: CLI wiring, `select_tasks` move, remove `dryrun.py`

**Files:**
- Modify: `harness/run.py`, `harness/episode.py` (add `select_tasks`)
- Delete: `harness/dryrun.py`
- Test: `tests/test_run_cli.py`, `tests/test_select_tasks.py`

- [ ] **Step 1: Write the failing tests**

`tests/test_run_cli.py`:
```python
import pytest

pytest.importorskip("tau2")

from harness.run import build_parser, config_from_args  # noqa: E402


def test_cli_sets_separate_user_model_and_endpoints():
    a = build_parser().parse_args([
        "--task", "0", "--model", "hosted_vllm/agent", "--user-model", "hosted_vllm/sim",
        "--api-base", "http://127.0.0.1:8000/v1", "--user-api-base", "http://127.0.0.1:8001/v1",
        "--max-steps", "50", "--num-retries", "5", "--timeout", "60",
    ])
    cfg = config_from_args(a)
    assert cfg.model == "hosted_vllm/agent"
    assert cfg.user_model == "hosted_vllm/sim"
    assert cfg.api_base == "http://127.0.0.1:8000/v1"
    assert cfg.user_api_base == "http://127.0.0.1:8001/v1"
    assert (cfg.max_steps, cfg.num_retries, cfg.timeout) == (50, 5, 60)


def test_cli_user_model_defaults_to_agent_model():
    cfg = config_from_args(build_parser().parse_args(["--task", "0", "--model", "hosted_vllm/m"]))
    assert cfg.user_model == "hosted_vllm/m"
    assert cfg.api_base is None
```

`tests/test_select_tasks.py`:
```python
import pytest

pytest.importorskip("tau2")

from harness import tau2_adapter as t  # noqa: E402
from harness.episode import _resolve_user_id, select_tasks  # noqa: E402


def test_select_tasks_have_gold_writes_and_distinct_users():
    ids = select_tasks("retail", 3)
    assert len(ids) == 3
    users = set()
    for tid in ids:
        task = t.load_task("retail", tid)
        assert t.gold_writes(task, "retail")
        users.add(_resolve_user_id(task, t.fresh_environment("retail")))
    assert len(users) == 3
```

- [ ] **Step 2: Run them to verify they fail**

Run: `uv run pytest tests/test_run_cli.py tests/test_select_tasks.py -v`
Expected: FAIL with `ImportError: cannot import name 'build_parser'` and `cannot import name 'select_tasks'`.

- [ ] **Step 3: Move `select_tasks` into `harness/episode.py`**

Append to `harness/episode.py`:
```python
def select_tasks(domain: str, n: int, distinct_users: bool = True) -> list[str]:
    """First n tasks with a gold write and a resolvable preload, in τ² order.

    With distinct_users=True, at most one task per customer, so a small sample spans
    different account sizes (and therefore different budgets B).
    """
    chosen, seen_users = [], set()
    for task in t.all_tasks(domain):
        if not t.gold_writes(task, domain):
            continue
        try:
            uid = _resolve_user_id(task, t.fresh_environment(domain))
        except Exception:
            continue
        if distinct_users and uid in seen_users:
            continue
        seen_users.add(uid)
        chosen.append(str(task.id))
        if len(chosen) >= n:
            break
    return chosen
```
Then delete the old file: `git rm harness/dryrun.py`

- [ ] **Step 4: Rewrite `harness/run.py`**

```python
"""One-command episode runner.

Examples:
  uv run python -m harness.run --task 0 --policy L2 --r 0.5 --seed 1
  uv run python -m harness.run --task 0 --model hosted_vllm/qwen3-8b \
      --api-base http://127.0.0.1:8000/v1
"""
import argparse
import json

from harness.config import RunConfig
from harness.episode import run_one


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Run one retail episode under a context policy.")
    p.add_argument("--domain", default="retail")
    p.add_argument("--task", required=True, help="task id, e.g. 0")
    p.add_argument("--policy", default="L0", choices=["L0", "L1", "L2"])
    p.add_argument("--r", type=float, default=0.5, help="kept fraction of the trigger budget B")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--model", default="ollama_chat/qwen2.5:7b-instruct", help="agent model")
    p.add_argument("--user-model", default=None, help="user-simulator model (default: --model)")
    p.add_argument("--api-base", default=None, help="agent endpoint, e.g. http://127.0.0.1:8000/v1")
    p.add_argument("--user-api-base", default=None, help="simulator endpoint (default: --api-base)")
    p.add_argument("--max-steps", type=int, default=30)
    p.add_argument("--num-retries", type=int, default=3)
    p.add_argument("--timeout", type=int, default=300, help="seconds per LLM request")
    p.add_argument("--out", default="out")
    return p


def config_from_args(a: argparse.Namespace) -> RunConfig:
    return RunConfig(
        domain=a.domain, task_id=a.task, policy=a.policy, r=a.r, seed=a.seed,
        model=a.model, user_model=a.user_model or a.model,
        api_base=a.api_base, user_api_base=a.user_api_base,
        max_steps=a.max_steps, num_retries=a.num_retries, timeout=a.timeout,
        out_dir=a.out,
    )


def main(argv=None):
    summary = run_one(config_from_args(build_parser().parse_args(argv)))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
```

- [ ] **Step 5: Run tests**

Run: `uv run pytest -q`
Expected: all pass. Also confirm nothing still imports dryrun:
Run: `grep -rn "dryrun" harness tests README.md`
Expected: no output.

- [ ] **Step 6: Commit**

```bash
git add harness/run.py harness/episode.py tests/test_run_cli.py tests/test_select_tasks.py
git commit -m "CLI: separate user model and endpoints; move select_tasks; remove dryrun

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 6: `harness/smoke.py` (pure parts first)

**Files:**
- Create: `harness/smoke.py`
- Test: `tests/test_smoke.py`

- [ ] **Step 1: Write the failing tests**

`tests/test_smoke.py`:
```python
import json
import types

import pytest

pytest.importorskip("tau2")

from harness import smoke  # noqa: E402
from harness.config import RunConfig  # noqa: E402

METRICS = """# HELP vllm:prompt_tokens_total Number of prefill tokens processed.
# TYPE vllm:prompt_tokens_total counter
vllm:prompt_tokens_total{engine="0",model_name="qwen3-8b"} 1200.0
vllm:prompt_tokens_total{engine="1",model_name="qwen3-8b"} 300.0
vllm:generation_tokens_total{model_name="qwen3-8b"} 50.0
vllm:num_requests_running{model_name="qwen3-8b"} 2.0
"""


def test_parse_prometheus_sums_label_sets():
    m = smoke.parse_prometheus(METRICS)
    assert m["vllm:prompt_tokens_total"] == 1500.0
    assert m["vllm:generation_tokens_total"] == 50.0


def test_metric_deltas_only_reports_present_counters():
    after = METRICS.replace("1200.0", "1700.0")
    d = smoke.metric_deltas(METRICS, after)
    assert d["vllm:prompt_tokens_total"] == 500.0
    assert d["vllm:generation_tokens_total"] == 0.0
    assert "vllm:prefix_cache_hits_total" not in d


def test_norm_termination():
    assert smoke.norm_termination("TerminationReason.AGENT_ERROR") == "agent_error"
    assert smoke.norm_termination("user_stop") == "user_stop"
    assert smoke.norm_termination(None) == "exception"


def test_summarize_rates_and_projection():
    rows = [
        {"termination": "TerminationReason.AGENT_STOP", "reward": 1.0,
         "stats": {"agent_calls": 10, "suspected_parse_failures": 0}},
        {"termination": "agent_error", "reward": 0.0,
         "stats": {"agent_calls": 5, "suspected_parse_failures": 1}},
        {"termination": None, "reward": None, "stats": {}},
        {"termination": "user_stop", "reward": 0.0,
         "stats": {"agent_calls": 5, "suspected_parse_failures": 0}},
    ]
    deltas = {
        "vllm:prompt_tokens_total": 9000.0, "vllm:generation_tokens_total": 1000.0,
        "vllm:prefix_cache_queries_total": 9000.0, "vllm:prefix_cache_hits_total": 6000.0,
        "vllm:request_prefill_time_seconds_sum": 3.0, "vllm:request_decode_time_seconds_sum": 20.0,
    }
    s = smoke.summarize(rows, wall_s=3600.0, deltas=deltas, charge_factor=0.5)
    assert s["n_episodes"] == 4
    assert s["agent_error_rate"] == 0.25
    assert s["exception_rate"] == 0.25
    assert s["parse_failure_rate"] == pytest.approx(1 / 20)
    assert s["mean_reward"] == pytest.approx(1 / 3)
    assert s["episodes_per_gpu_hour"] == 4.0
    assert s["projected_sweep_gpu_hours"] == pytest.approx(3354 / 4, abs=0.1)
    assert s["projected_sweep_su"] == pytest.approx(3354 / 8, abs=0.1)
    v = s["vllm"]
    assert v["prefix_cache_hit_rate"] == pytest.approx(2 / 3)
    assert v["prefill_tok_per_s_per_request"] == 3000.0
    assert v["decode_tok_per_s_per_request"] == 50.0
    assert v["throughput_tok_per_s"] == pytest.approx(10000 / 3600)


def test_run_episodes_survives_exceptions():
    def fake(cfg):
        if cfg.task_id == "bad":
            raise RuntimeError("boom")
        return {"reward": 1.0, "termination": "agent_stop", "stats": {"agent_calls": 3}}

    rows = smoke.run_episodes([RunConfig(task_id="ok"), RunConfig(task_id="bad")], 2, run_fn=fake)
    assert [r["task"] for r in rows] == ["ok", "bad"]
    assert rows[0]["termination"] == "agent_stop"
    assert rows[1]["termination"] is None and "boom" in rows[1]["error"]


def test_main_writes_outputs(monkeypatch, tmp_path):
    monkeypatch.setattr(smoke, "select_tasks", lambda domain, n: ["1", "2"])
    monkeypatch.setattr(smoke, "run_one", lambda cfg: {
        "reward": 1.0, "termination": "agent_stop",
        "stats": {"agent_calls": 4, "suspected_parse_failures": 0}})
    texts = iter(["vllm:prompt_tokens_total 100.0\n", "vllm:prompt_tokens_total 900.0\n"])
    monkeypatch.setattr(smoke, "fetch_metrics", lambda api_base: next(texts))

    smoke.main(["--model", "hosted_vllm/m", "--api-base", "http://127.0.0.1:8000/v1",
                "--n-tasks", "2", "--out", str(tmp_path)])

    s = json.loads((tmp_path / "smoke_summary.json").read_text())
    assert s["n_episodes"] == 4                      # 2 tasks x {L0, L2}
    assert s["config"]["tasks"] == ["1", "2"]
    assert s["vllm"]["vllm:prompt_tokens_total"] == 800.0
    assert (tmp_path / "episodes.csv").read_text().count("\n") == 5   # header + 4
    assert (tmp_path / "metrics_before.txt").read_text().startswith("vllm:")


def test_ping_reports_parsed_tool_call(monkeypatch):
    fn = types.SimpleNamespace(name="get_order_details", arguments='{"order_id": "#W1234567"}')
    msg = types.SimpleNamespace(content=None, tool_calls=[types.SimpleNamespace(function=fn)])
    resp = types.SimpleNamespace(choices=[types.SimpleNamespace(message=msg)])
    monkeypatch.setattr("litellm.completion", lambda **kw: resp)

    out = smoke.ping("hosted_vllm/m", "http://127.0.0.1:8000/v1")
    assert out["ok"] is True
    assert out["tool_calls"] == [["get_order_details", '{"order_id": "#W1234567"}']]
```

- [ ] **Step 2: Run them to verify they fail**

Run: `uv run pytest tests/test_smoke.py -v`
Expected: FAIL with `ImportError: cannot import name 'smoke' from 'harness'`.

- [ ] **Step 3: Implement `harness/smoke.py`**

```python
"""Smoke test for one served model (FP4 spec §10).

Runs n retail tasks x {L0, L2@r} at seed 0 against a local vLLM server, with the same
model as agent and user simulator (FP3 harness with defects 3 and 9 fixed), then writes:

  <out>/episodes.csv                one row per episode
  <out>/metrics_before.txt / _after raw vLLM Prometheus metrics around the run
  <out>/smoke_summary.json          rates, throughput, projected sweep cost (gate G1 input)
  <out>/episodes/                   per-episode traces and result JSON

Usage (inside slurm/smoke.sbatch):
  python -m harness.smoke --model hosted_vllm/qwen3-8b --api-base http://127.0.0.1:8000/v1 \
      --out results/smoke/<job>/qwen3-8b
  python -m harness.smoke --ping --model hosted_vllm/qwen3-8b --api-base http://127.0.0.1:8000/v1
"""
import argparse
import csv
import json
import os
import sys
import time
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

from harness.config import RunConfig
from harness.episode import run_one, select_tasks

SWEEP_EPISODES = 3354   # 13 conditions x 129 tasks x 2 seeds (spec §2)
SMOKE_METRICS = (
    "vllm:prompt_tokens_total",
    "vllm:generation_tokens_total",
    "vllm:prefix_cache_queries_total",
    "vllm:prefix_cache_hits_total",
    "vllm:request_prefill_time_seconds_sum",
    "vllm:request_decode_time_seconds_sum",
    "vllm:num_preemptions_total",
)


# ----------------------------------------------------------------------------- #
# Pure helpers
# ----------------------------------------------------------------------------- #
def parse_prometheus(text: str) -> dict[str, float]:
    """Metric name -> value summed over its label sets. Comments are skipped."""
    out: dict[str, float] = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        name_part, _, value = line.rpartition(" ")
        try:
            v = float(value)
        except ValueError:
            continue
        name = name_part.split("{", 1)[0]
        out[name] = out.get(name, 0.0) + v
    return out


def metric_deltas(before: str, after: str, names=SMOKE_METRICS) -> dict[str, float]:
    b, a = parse_prometheus(before), parse_prometheus(after)
    return {n: a[n] - b.get(n, 0.0) for n in names if n in a}


def norm_termination(term) -> str:
    """'TerminationReason.AGENT_ERROR' or 'agent_error' -> 'agent_error'; None -> 'exception'."""
    if term is None:
        return "exception"
    return str(term).split(".")[-1].lower()


def summarize(rows: list[dict], wall_s: float, deltas: dict, charge_factor: float,
              sweep_episodes: int = SWEEP_EPISODES) -> dict:
    n = len(rows)
    terms = Counter(norm_termination(r["termination"]) for r in rows)
    calls = sum(r["stats"].get("agent_calls", 0) for r in rows)
    parse_fail = sum(r["stats"].get("suspected_parse_failures", 0) for r in rows)
    rewards = [r["reward"] for r in rows if r["reward"] is not None]
    eph = n / (wall_s / 3600) if wall_s > 0 else 0.0
    gpu_h = sweep_episodes / eph if eph else None

    def ratio(a: str, b: str):
        return deltas.get(a, 0.0) / deltas[b] if deltas.get(b) else None

    tokens = deltas.get("vllm:prompt_tokens_total", 0.0) + deltas.get("vllm:generation_tokens_total", 0.0)
    return {
        "n_episodes": n,
        "terminations": dict(terms),
        "agent_error_rate": terms.get("agent_error", 0) / n if n else None,
        "exception_rate": terms.get("exception", 0) / n if n else None,
        "agent_calls": calls,
        "parse_failure_rate": parse_fail / calls if calls else None,
        "mean_reward": sum(rewards) / len(rewards) if rewards else None,
        "wall_s": round(wall_s, 1),
        "episodes_per_gpu_hour": round(eph, 2),
        "projected_sweep_gpu_hours": round(gpu_h, 1) if gpu_h else None,
        "charge_factor": charge_factor,
        "projected_sweep_su": round(gpu_h * charge_factor, 1) if gpu_h else None,
        "vllm": {
            **deltas,
            "prefix_cache_hit_rate": ratio("vllm:prefix_cache_hits_total", "vllm:prefix_cache_queries_total"),
            "prefill_tok_per_s_per_request": ratio("vllm:prompt_tokens_total", "vllm:request_prefill_time_seconds_sum"),
            "decode_tok_per_s_per_request": ratio("vllm:generation_tokens_total", "vllm:request_decode_time_seconds_sum"),
            "throughput_tok_per_s": tokens / wall_s if wall_s > 0 and deltas else None,
        },
    }


# ----------------------------------------------------------------------------- #
# I/O
# ----------------------------------------------------------------------------- #
def fetch_metrics(api_base: str) -> str:
    """vLLM's Prometheus text from <server>/metrics, or '' if unreachable."""
    url = api_base.rstrip("/").removesuffix("/v1") + "/metrics"
    try:
        with urllib.request.urlopen(url, timeout=10) as r:
            return r.read().decode()
    except OSError:
        return ""


def run_episodes(cfgs: list[RunConfig], workers: int, run_fn=None) -> list[dict]:
    """Run episodes concurrently; an exception becomes a row, never stops the batch."""
    run_fn = run_fn or run_one

    def one(cfg: RunConfig) -> dict:
        t0 = time.perf_counter()
        row = {"task": cfg.task_id, "policy": cfg.policy, "r": cfg.r, "seed": cfg.seed}
        try:
            s = run_fn(cfg)
            row.update(reward=s["reward"], termination=s["termination"], error=None,
                       stats=s.get("stats", {}))
        except Exception as e:  # recorded, not raised: the smoke test measures failures
            row.update(reward=None, termination=None, error=repr(e)[:300], stats={})
        row["seconds"] = round(time.perf_counter() - t0, 1)
        return row

    with ThreadPoolExecutor(max_workers=workers) as ex:
        return list(ex.map(one, cfgs))


def write_episodes_csv(rows: list[dict], path: str) -> None:
    stat_keys = sorted({k for r in rows for k in r["stats"]})
    fields = ["task", "policy", "r", "seed", "reward", "termination", "error", "seconds", *stat_keys]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, restval="")
        w.writeheader()
        for r in rows:
            w.writerow({**{k: v for k, v in r.items() if k != "stats"}, **r["stats"]})


def ping(model: str, api_base: str) -> dict:
    """One tool-call request; ok iff the server returns a parsed get_order_details call."""
    import litellm

    tools = [{
        "type": "function",
        "function": {
            "name": "get_order_details",
            "description": "Look up an order by its id.",
            "parameters": {
                "type": "object",
                "properties": {"order_id": {"type": "string"}},
                "required": ["order_id"],
            },
        },
    }]
    resp = litellm.completion(
        model=model, api_base=api_base, tools=tools, tool_choice="auto",
        messages=[{"role": "user", "content": "Please look up order #W1234567."}],
        temperature=0, max_tokens=256,
    )
    msg = resp.choices[0].message
    calls = [[c.function.name, c.function.arguments] for c in (msg.tool_calls or [])]
    return {"ok": any(name == "get_order_details" for name, _ in calls),
            "content": msg.content, "tool_calls": calls}


# ----------------------------------------------------------------------------- #
# CLI
# ----------------------------------------------------------------------------- #
def main(argv=None):
    p = argparse.ArgumentParser(description="Smoke-test one served model (spec §10).")
    p.add_argument("--model", required=True, help="e.g. hosted_vllm/qwen3-8b")
    p.add_argument("--user-model", default=None, help="default: --model")
    p.add_argument("--api-base", required=True, help="e.g. http://127.0.0.1:8000/v1")
    p.add_argument("--ping", action="store_true", help="send one tool-call request and exit")
    p.add_argument("--n-tasks", type=int, default=10)
    p.add_argument("--policies", nargs="+", default=["L0", "L2"])
    p.add_argument("--r", type=float, default=0.5)
    p.add_argument("--seed", type=int, default=0, help="pilot/smoke seed; never used in the sweep")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--max-steps", type=int, default=50)
    p.add_argument("--charge-factor", type=float, default=1.0, help="SU per GPU-hour (A40=0.5)")
    p.add_argument("--out", default="out/smoke")
    a = p.parse_args(argv)

    if a.ping:
        result = ping(a.model, a.api_base)
        print(json.dumps(result, indent=2))
        sys.exit(0 if result["ok"] else 1)

    tasks = select_tasks("retail", a.n_tasks)
    cfgs = [
        RunConfig(domain="retail", task_id=tid, policy=pol, r=a.r, seed=a.seed,
                  model=a.model, user_model=a.user_model or a.model, api_base=a.api_base,
                  max_steps=a.max_steps, out_dir=os.path.join(a.out, "episodes"))
        for tid in tasks for pol in a.policies
    ]
    os.makedirs(a.out, exist_ok=True)
    before = fetch_metrics(a.api_base)
    t0 = time.perf_counter()
    rows = run_episodes(cfgs, a.workers)
    wall = time.perf_counter() - t0
    after = fetch_metrics(a.api_base)

    for name, text in (("metrics_before.txt", before), ("metrics_after.txt", after)):
        with open(os.path.join(a.out, name), "w") as f:
            f.write(text)
    write_episodes_csv(rows, os.path.join(a.out, "episodes.csv"))
    summary = summarize(rows, wall, metric_deltas(before, after), a.charge_factor)
    summary["config"] = {
        "model": a.model, "user_model": a.user_model or a.model, "api_base": a.api_base,
        "tasks": tasks, "policies": a.policies, "r": a.r, "seed": a.seed,
        "workers": a.workers, "max_steps": a.max_steps,
    }
    with open(os.path.join(a.out, "smoke_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Run tests**

Run: `uv run pytest tests/test_smoke.py -v`
Expected: 7 passed. Then `uv run pytest -q`: all pass.

- [ ] **Step 5: Local end-to-end check against Ollama (optional, ~5 min, no GPU)**

Only if Ollama is running locally with `qwen2.5:7b-instruct`:
Run: `uv run python -m harness.smoke --model ollama_chat/qwen2.5:7b-instruct --api-base http://localhost:11434 --n-tasks 1 --policies L0 --workers 1 --max-steps 10 --out out/smoke-local`
Expected: a JSON summary with `"n_episodes": 1` and files in `out/smoke-local/`. `vllm` deltas are empty (Ollama has no `/metrics`); that's fine.

- [ ] **Step 6: Commit**

```bash
git add harness/smoke.py tests/test_smoke.py
git commit -m "Add smoke runner: concurrent episodes, vLLM metric deltas, projected sweep cost

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 7: Delta SLURM scripts

**Files:**
- Create: `slurm/common.sh`, `slurm/serve_vllm.sh`, `slurm/models/qwen3.5-9b.env`, `slurm/models/qwen3-8b.env`, `slurm/serve_check.sbatch`, `slurm/smoke.sbatch`
- Test: `tests/test_slurm_scripts.py`

- [ ] **Step 1: Write the failing test**

`tests/test_slurm_scripts.py`:
```python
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


def test_serve_flags_match_spec():
    text = (SLURM / "serve_vllm.sh").read_text()
    for flag in ["--max-model-len 40960", "--enable-auto-tool-choice", "--tool-call-parser",
                 "enable_thinking", "--enable-prefix-caching", "--seed 0"]:
        assert flag in text
```

- [ ] **Step 2: Run it to verify it fails**

Run: `uv run pytest tests/test_slurm_scripts.py -v`
Expected: FAIL (`bash: .../slurm/common.sh: No such file or directory`, missing files).

- [ ] **Step 3: Write the scripts**

`slurm/common.sh`:
```bash
# Sourced by every Delta script (from the repo root). FP4_STORE is the per-user storage
# root on a project filesystem; it is set once in ~/.bashrc (docs/setup/delta.md step 1).
: "${FP4_STORE:?Set FP4_STORE in ~/.bashrc first (docs/setup/delta.md step 1)}"
export PATH="$HOME/.local/bin:$PATH"          # uv
export HF_HOME="$FP4_STORE/hf"                # model weights
export UV_CACHE_DIR="$FP4_STORE/uv-cache"
export VLLM_VENV="$FP4_STORE/vllm-venv"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export REPO_ROOT
export HARNESS_PY="$REPO_ROOT/.venv/bin/python"
export VLLM_PORT="${VLLM_PORT:-8000}"
export API_BASE="http://127.0.0.1:$VLLM_PORT/v1"
```

`slurm/models/qwen3.5-9b.env`:
```bash
# Agent candidate 1 (FP2 design). Needs vLLM >= 0.17 for the qwen3_coder parser.
HF_REPO=Qwen/Qwen3.5-9B
SERVED_NAME=qwen3.5-9b
TOOL_PARSER=qwen3_coder
EXTRA_FLAGS="--language-model-only"
```

`slurm/models/qwen3-8b.env`:
```bash
# Agent candidate 2 (fallback in spec §10).
HF_REPO=Qwen/Qwen3-8B
SERVED_NAME=qwen3-8b
TOOL_PARSER=hermes
EXTRA_FLAGS=""
```

`slurm/serve_vllm.sh`:
```bash
# Sourced after slurm/common.sh. Every vLLM flag the study uses lives here (spec §6.9).
#   start_vllm PROFILE LOGFILE   start the server in the background (sets VLLM_PID)
#   wait_vllm SECONDS            block until /v1/models answers; prints seconds waited
#   stop_vllm                    stop the server
#   model_revision               commit SHA of the cached snapshot of $HF_REPO

start_vllm() {
  local profile="$1" log="$2"
  # shellcheck disable=SC1090
  source "$REPO_ROOT/slurm/models/$profile.env"
  export HF_REPO SERVED_NAME
  # EXTRA_FLAGS is intentionally unquoted so it can hold several flags.
  # shellcheck disable=SC2086
  HF_HUB_OFFLINE=1 "$VLLM_VENV/bin/vllm" serve "$HF_REPO" \
    --served-model-name "$SERVED_NAME" \
    --host 127.0.0.1 --port "$VLLM_PORT" \
    --max-model-len 40960 \
    --enable-auto-tool-choice --tool-call-parser "$TOOL_PARSER" \
    --default-chat-template-kwargs '{"enable_thinking": false}' \
    --enable-prefix-caching \
    --gpu-memory-utilization 0.90 \
    --seed 0 \
    $EXTRA_FLAGS >"$log" 2>&1 &
  VLLM_PID=$!
}

wait_vllm() {
  local limit="$1" waited=0
  until curl -sf "http://127.0.0.1:$VLLM_PORT/v1/models" >/dev/null; do
    if ! kill -0 "$VLLM_PID" 2>/dev/null; then
      echo "vLLM exited during startup" >&2
      return 1
    fi
    sleep 5
    waited=$((waited + 5))
    if [ "$waited" -ge "$limit" ]; then
      echo "vLLM not healthy after ${limit}s" >&2
      return 1
    fi
  done
  echo "$waited"
}

stop_vllm() {
  if [ -n "${VLLM_PID:-}" ]; then
    kill "$VLLM_PID" 2>/dev/null || true
    wait "$VLLM_PID" 2>/dev/null || true
    VLLM_PID=""
  fi
}

model_revision() {
  cat "$HF_HOME/hub/models--${HF_REPO//\//--}/refs/main"
}
```

`slurm/serve_check.sbatch`:
```bash
#!/bin/bash
#SBATCH --job-name=fp4-serve-check
#SBATCH --account=bjff-delta-gpu
#SBATCH --partition=gpuA40x4,gpuA100x4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48g
#SBATCH --gpus-per-node=1
#SBATCH --time=00:20:00
#SBATCH --output=slurm-%x-%j.out
# Prove one model serves and parses a tool call before spending SU on the smoke test.
# Submit from the repo root:
#   sbatch slurm/serve_check.sbatch                               (Qwen3.5-9B)
#   sbatch --export=ALL,PROFILE=qwen3-8b slurm/serve_check.sbatch  (Qwen3-8B)
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source slurm/common.sh
source slurm/serve_vllm.sh
PROFILE="${PROFILE:-qwen3.5-9b}"
trap stop_vllm EXIT

nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
start_vllm "$PROFILE" "vllm-$PROFILE-$SLURM_JOB_ID.log"
secs=$(wait_vllm 900)
echo "healthy after ${secs}s; $HF_REPO revision $(model_revision)"
curl -s "$API_BASE/models"
echo
"$HARNESS_PY" -m harness.smoke --ping --model "hosted_vllm/$SERVED_NAME" --api-base "$API_BASE"
echo "SERVE CHECK PASSED: $PROFILE"
```

`slurm/smoke.sbatch`:
```bash
#!/bin/bash
#SBATCH --job-name=fp4-smoke
#SBATCH --account=bjff-delta-gpu
#SBATCH --partition=gpuA40x4,gpuA100x4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64g
#SBATCH --gpus-per-node=1
#SBATCH --time=01:30:00
#SBATCH --output=slurm-%x-%j.out
# Spec §10 smoke test: each model in turn on 1 GPU, 10 retail tasks x {L0, L2@0.5}, seed 0,
# the same model as agent and simulator. Writes results/smoke/<job id>/<profile>/.
# Submit from the repo root:  sbatch slurm/smoke.sbatch
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source slurm/common.sh
source slurm/serve_vllm.sh
trap stop_vllm EXIT

OUT="results/smoke/$SLURM_JOB_ID"
mkdir -p "$OUT"
squeue -j "$SLURM_JOB_ID" -h -o "submit=%V start=%S partition=%P node=%N" > "$OUT/queue.txt"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv > "$OUT/gpu.csv"
git rev-parse HEAD > "$OUT/git.txt"
git status --porcelain >> "$OUT/git.txt"
uv pip freeze --python "$VLLM_VENV/bin/python" > "$OUT/vllm-freeze.txt"
GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
case "$GPU_NAME" in
  *A40*) CHARGE=0.5 ;;
  *) CHARGE=1.0 ;;
esac

for PROFILE in ${PROFILES:-qwen3.5-9b qwen3-8b}; do
  POUT="$OUT/$PROFILE"
  mkdir -p "$POUT"
  start_vllm "$PROFILE" "$POUT/vllm.log"
  if secs=$(wait_vllm 900); then
    echo "startup_s=$secs repo=$HF_REPO revision=$(model_revision)" > "$POUT/server.txt"
    timeout 25m "$HARNESS_PY" -m harness.smoke \
      --model "hosted_vllm/$SERVED_NAME" --api-base "$API_BASE" \
      --charge-factor "$CHARGE" --out "$POUT" \
      || echo "smoke run failed or timed out" >> "$POUT/server.txt"
  else
    echo "server failed to start" > "$POUT/server.txt"
  fi
  stop_vllm
done
echo "SMOKE DONE: $OUT"
```

- [ ] **Step 4: Run tests**

Run: `chmod +x slurm/*.sbatch && uv run pytest tests/test_slurm_scripts.py -v`
Expected: 9 passed. If `shellcheck` is installed (`which shellcheck`), also run `shellcheck -x slurm/*.sh slurm/*.sbatch` and fix any warnings it reports.

- [ ] **Step 5: Commit**

```bash
git add slurm tests/test_slurm_scripts.py
git commit -m "Add Delta scripts: vLLM serve flags, model profiles, serve check, smoke job

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 8: `docs/setup/delta.md` (the P0 guide)

**Files:**
- Create: `docs/setup/delta.md`

- [ ] **Step 1: Write the guide**

````markdown
# Running on NCSA Delta

What runs where:

```
Mac (this repo)  --git push-->  Delta login node  --sbatch-->  Delta GPU node
  edit, test, commit             ~/ccb (code)                   vLLM server + harness
  commit results  <--rsync--     results/                       write results/
```

Login node: install, download, submit. **Never run models on the login node.**
GPU node: only reached through `sbatch` jobs. Account: `bjff-delta-gpu` (shared, so run
`accounts` before every submission).

## 0. SSH that asks for Duo once (Mac, one time)

```bash
cat >> ~/.ssh/config <<'EOF'
Host delta
  HostName login.delta.ncsa.illinois.edu
  User ssura1
  ControlMaster auto
  ControlPath ~/.ssh/cm-%r@%h:%p
  ControlPersist 8h
EOF
ssh delta
```
After this first login (password + Duo), `ssh delta`, `git push delta` and `rsync delta:...`
reuse the connection for 8 hours with no new prompts.

## 1. Storage (Delta, one time)

```bash
quota
```
Model weights (~35 GB) and the vLLM venv (~10 GB) are too big for home. Use the
project's `/work/hdd` area that `quota` lists for `bjff`:
```bash
echo 'export FP4_STORE=/work/hdd/bjff/$USER' >> ~/.bashrc
echo 'export HF_HOME=$FP4_STORE/hf' >> ~/.bashrc
echo 'export UV_CACHE_DIR=$FP4_STORE/uv-cache' >> ~/.bashrc
source ~/.bashrc
mkdir -p "$FP4_STORE"
```
If `quota` shows a different `bjff` path (for example under `/projects`), use that path in
the first line instead.

## 2. Code (one time, then one command per update)

On Delta:
```bash
git init --bare ~/ccb.git
```
On the Mac, from the fp4 worktree:
```bash
git remote add delta delta:ccb.git
git push delta fp4
```
On Delta:
```bash
git clone -b fp4 ~/ccb.git ~/ccb
```
To update later: Mac `git push delta fp4`, then Delta `cd ~/ccb && git pull`.
(This copies code to your Delta account only. Nothing goes to GitHub.)

## 3. Harness environment (Delta login node, one time)

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
source ~/.bashrc
cd ~/ccb
scripts/setup_tau2.sh
uv sync
uv run pytest -q
```
Expected: `tau2bench OK at 96a3ef9...`, then all tests pass.

## 4. vLLM environment (Delta login node, one time)

vLLM gets its own venv, separate from the harness (they need different library versions).
```bash
uv venv "$FP4_STORE/vllm-venv" --python 3.12
uv pip install --python "$FP4_STORE/vllm-venv/bin/python" "vllm==0.34.0" "huggingface_hub[cli]"
mkdir -p ~/ccb/env
uv pip freeze --python "$FP4_STORE/vllm-venv/bin/python" > ~/ccb/env/delta-vllm.txt
```
This takes 5–15 minutes. Whether these wheels work with Delta's GPU driver is checked in
step 6. If step 6 fails with a CUDA or driver error, stop and share the log.

## 5. Model weights (Delta login node, one time)

```bash
"$FP4_STORE/vllm-venv/bin/hf" download Qwen/Qwen3.5-9B
"$FP4_STORE/vllm-venv/bin/hf" download Qwen/Qwen3-8B
du -sh "$HF_HOME"
```
Expected: about 35 GB in total. Jobs then run with `HF_HUB_OFFLINE=1` and never download.

## 6. Serve check (≤20 min each, ≤0.2 SU on A40)

```bash
cd ~/ccb
accounts
sbatch slurm/serve_check.sbatch
sbatch --export=ALL,PROFILE=qwen3-8b slurm/serve_check.sbatch
squeue -u $USER
```
When both have left the queue:
```bash
tail -n 30 slurm-fp4-serve-check-*.out
```
Pass = each file ends with `SERVE CHECK PASSED: <profile>`, after a `"ok": true` ping that
shows a `get_order_details` tool call. If one fails, its server log is
`vllm-<profile>-<job id>.log` in `~/ccb`.

## 7. Smoke test (≤1.5 h, ≤1.5 SU)

```bash
cd ~/ccb && git pull
accounts
sbatch slurm/smoke.sbatch
```
Results land in `~/ccb/results/smoke/<job id>/`. Each model folder has `smoke_summary.json`
(read this first), `episodes.csv`, `server.txt` and `vllm.log`.

## 8. Bring results back (Mac)

From the fp4 worktree:
```bash
rsync -av delta:ccb/results/smoke/ results/smoke/
rsync -av delta:ccb/env/ env/
```
Then commit them on the Mac.

## Useful commands

| Command | What it tells you |
|---|---|
| `accounts` | SU balance of `bjff-delta-gpu` |
| `squeue -u $USER` | your jobs; `PD` = waiting, `R` = running |
| `squeue -j 12345678 --start` | Slurm's estimated start time for job 12345678 |
| `sacct -j 12345678 --format=JobID,State,Elapsed,ExitCode` | how a finished job ended |
| `scancel 12345678` | cancel a job |
````

- [ ] **Step 2: Check every path and script the guide names exists**

Run: `ls scripts/setup_tau2.sh slurm/serve_check.sbatch slurm/smoke.sbatch slurm/models/qwen3-8b.env slurm/models/qwen3.5-9b.env`
Expected: all five listed, no error.

- [ ] **Step 3: Commit**

```bash
git add docs/setup/delta.md
git commit -m "Add Delta setup guide (P0)

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 9: P0 on Delta (USER runs; Claude guides)

These steps need the user's Delta login (password + Duo), so the user runs them and pastes
the output. Claude does not run them.

- [ ] **Step 1:** The user pastes the GPU-check output (`cat ~/fp4-checks/gpu_check_*.out`) and `quota`. Claude reads the driver version. If it is below what vLLM 0.34.0's CUDA build needs, Claude amends guide step 4 before the user installs.
- [ ] **Step 2:** The user follows `docs/setup/delta.md` steps 0–5 and pastes the last lines of each step.
- [ ] **Step 3:** The user commits `env/delta-vllm.txt` after rsyncing it back (guide step 8, second command):
```bash
git add env/delta-vllm.txt
git commit -m "Record Delta vLLM environment (pip freeze)

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```
- [ ] **Step 4:** The user runs guide step 6 (both serve checks). Pass = `SERVE CHECK PASSED` for both profiles. A failing profile is fixed before the smoke test, or dropped from `PROFILES` if the decision tree allows (Qwen3.5-9B failing means the tree moves on to Qwen3-8B).
- [ ] **Step 5: Checkpoint.** The user explains back in about 5 lines: what runs on the login node versus a GPU node, why vLLM has its own venv, what `serve_vllm.sh` pins, and what the serve check proves.

---

### Task 10: Submit the smoke test (target: Nov 21)

- [ ] **Step 1:** The user runs guide step 7. If only one profile passed the serve check, submit with that profile only:
`sbatch --export=ALL,PROFILES=qwen3-8b slurm/smoke.sbatch`
- [ ] **Step 2:** When it finishes, the user runs guide step 8 (rsync).
- [ ] **Step 3:** Claude checks the size of what will be committed:
Run: `du -sh results/smoke/* && find results/smoke -name vllm.log -size +5M`
Expected: a few MB in total. Any `vllm.log` over 5 MB is trimmed to its first and last 2,000 lines before committing (startup and final stats are what matter):
```bash
for f in $(find results/smoke -name vllm.log -size +5M); do
  { head -n 2000 "$f"; echo "... [trimmed] ..."; tail -n 2000 "$f"; } > "$f.tmp" && mv "$f.tmp" "$f"
done
```
- [ ] **Step 4:** Commit the run (spec §8: smoke and pilot runs are committed):
```bash
git add results/smoke
git commit -m "Smoke test results (spec §10)

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```
- [ ] **Step 5: Gate G1 inputs.** Claude reads both `smoke_summary.json` files and reports, per model:
  - `parse_failure_rate` (needs ≤ 2%) and `agent_error_rate` (≤ 3%)
  - `episodes_per_gpu_hour`, `projected_sweep_su`
  - prefix-cache hit rate, startup time, and queue wait (from `queue.txt`)

  Then the G1 check: projected sweep SU × 1.25 ≤ 0.8 × the `accounts` balance on that day. The G1 decision itself is made with the user in the next plan (P1b).

---

## Done when

- `uv run pytest -q` passes on the Mac and on Delta.
- Both serve checks print `SERVE CHECK PASSED` (or a failure has been recorded and the decision tree applied).
- `results/smoke/<job id>/` is committed with a `smoke_summary.json` per model.
- The user has done the Task 9 explain-back.
````
