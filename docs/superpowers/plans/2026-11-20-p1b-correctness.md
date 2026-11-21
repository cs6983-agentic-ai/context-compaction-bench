# P1b: Correctness — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Before the pilot, make the harness implement the FP2 method faithfully and prove it without a GPU:
- defects 1, 2 and 4–8 fixed, each behind a failing test;
- token counts from the agent model's own tokenizer;
- both domains with the per-order preload;
- the 129 study tasks;
- frozen per-task budgets;
- a preflight that passes 129/129;
- an offline replay showing that compaction fires.

**Architecture:** three areas, planned in parallel on 2026-11-20 and merged here.
- **Compaction core** (`context_manager.py`, `agent.py`, new `errors.py`): one manager per episode, which remembers what it compacted.
  - It fires only when the *visible* history exceeds B, which gives the r·B → B sawtooth.
  - A tool call and its results are never split.
  - The view never contains a second system message, and gets a neutral stub when it has no user turn.
  - Empty replies are retried, and errors are classified.
- **Tokens and budgets** (`tokens.py`, new `budgets.py`, new `replay.py`):
  - Messages are counted in the model's chat format.
  - `budgets/<model>.json` freezes B = P + 0.25·D_ref per task.
  - The step cap comes from the reference trajectories.
  - The offline firing replay runs through the real L1 manager.
- **Tasks and preflight** (`episode.py`, `tau2_adapter.py`, new `preflight.py`):
  - airline preload and per-order retail preload;
  - `task_ids` and `EXCLUDED_GOLD`;
  - a gold replay that fails loudly;
  - all-129-task checks → `preflight.json`.

**Tech stack:** Python 3.12, uv, τ²-bench @ `96a3ef92329baf908ffe9dfe188cea34e8701d2a`, LiteLLM (via τ²), `tokenizers` + `huggingface_hub` (already locked as indirect dependencies), `jinja2` (dev, tests only), pytest.

**Spec:** `docs/superpowers/specs/2026-11-19-fp4-design.md`: §4 defects 1, 2, 4–8; §6.1–6.3, §6.5–6.6; §13 row P1b; §14. Tickets `fp4-kz1.2`–`fp4-kz1.12`.

**Out of scope:** L3/L4 and the summarizer, the trace format freeze, and the sweep runner (P2). The request-before-fire gate threshold goes in PREREG (P2/P3). The "wrong order" mutated replay is deferred to P5, because its label depends on P5's matching rule.

**How this plan was checked:** each part's agent ran every task in a scratch copy of the repo against the pinned τ² clone, and confirmed that each test fails before the change and passes after it:
- Part A: 108 tests;
- Part B: 44 unit + 5 integration tests;
- Part C: 40 fast tests + 1 all-129-task test.

**The parts were checked separately, not together.** The merge fixes listed below are reasoned from reading the code, not run. Task A8 is the first full-suite run of the merged plan.

All commands run from the worktree root `/Users/kushalkrishnappa/Playground/context-compaction-bench/.claude/worktrees/fp4`. No test needs a GPU, an LLM or the network, except `harness.tokens fetch`, which downloads two tokenizer files once. Tests that drive episodes point both endpoints at `http://127.0.0.1:9/v1` (a port nothing listens on), so a broken fake fails locally instead of calling out.

---

## Before you start

- **Keep P1b off Delta until the smoke job has been submitted.**
  - The smoke test (`fp4-box.8`) is meant to run the FP3 harness with only defects 3 and 9 fixed (spec §10). B4 changes how `run_one` gets B.
  - Delta only changes when we run `git push delta fp4`. So commit P1b freely on the Mac, but don't push it to `delta` until `slurm/smoke.sbatch` has been submitted from the current Delta checkout (`787c987` or a later docs-only commit).
- **Decisions to confirm.** Each one has a default, so execution can start; changing a default touches only the task named.

  | # | Decision | Default in this plan | Task(s) |
  |---|---|---|---|
  | 1 | Retail 110's gold `modify_user_address` succeeds but changes nothing (the address is already set) | Keep it as an effective write (`NOOP_GOLD`; counts stay 49 + 174). The alternative is to exclude it (173), so an agent that skips a pointless write isn't marked `missing` | C2, C4, C5 |
  | 2 | Step cap: spec rule gives 43 (p99 = 42.7), but τ² scores a normal stop *on* the cap step as 0 | 44 (p99 rounded up, + 1), logged in DEVIATIONS | B2, B7 |
  | 3 | Empty-reply retry: at temperature 0 a new seed usually gives the same empty reply | Follow the spec (seed + k, T = 0), log `retries`, then check in the pilot whether retries ever recover | A4 |
  | 4 | Wording of the stub user message | `[Earlier messages in this conversation are not shown.]` | A2 |
  | 5 | Other HTTP 400s from the agent's server (not overflow, not malformed output) | Crash the episode, because they usually mean a harness or template bug | A3, A5 |
  | 6 | FP2 protects "the newest tool call", the spec protects "the newest unit" | Protect both | A1 |
  | 7 | Request-before-first-fire gate: definition, data, threshold | Not decided in P1b. B6 reports both lexicons and a CSV for hand-checking; PREREG fixes the gate | B6, B7 |

---

## Execution order

Run the tasks in this order. Each task is self-contained TDD: failing test → implement → pass → commit.

| # | Task | Ticket | Depends on |
|---|---|---|---|
| 1 | B1 Tokenizer selection and chat-format counting | fp4-kz1.9 | — |
| 2 | A1 Stateful sawtooth, whole-unit protection, L2 fallback | fp4-kz1.2, .3, .6 | — |
| 3 | A2 No system message in the view; user-query stub | fp4-kz1.7 | A1 |
| 4 | A3 Classify LLM errors | fp4-kz1.8 | — |
| 5 | A4 Agent retries empty replies, typed endings | fp4-kz1.8 | A2, A3 |
| 6 | A5 `run_episode` closes runs ended by an exception | fp4-kz1.8 | A4 |
| 7 | A6 Agent `max_tokens = 2048` | fp4-kz1.8 | — |
| 8 | C1 Airline write tools, tool types, loud reads | fp4-kz1.10 | — |
| 9 | C2 Task list: `task_ids`, `EXCLUDED_GOLD`, `NOOP_GOLD` | fp4-kz1.11 | C1 |
| 10 | C3 Airline preload, per-order retail preload, resolver | fp4-kz1.10 | C2 |
| 11 | C4 Gold replay that fails loudly | fp4-kz1.4 | C3 |
| 12 | B2 Budgets core: D_ref, B, targets, step cap | fp4-kz1.5 | B1 (C3 for exact P) |
| 13 | B3 Calibration against the real chat templates (integration) | fp4-kz1.9 | B1 |
| 14 | B4 `run_one` reads B / target / cap from the budgets file | fp4-kz1.5 | B2, C3, A6 |
| 15 | A7 `run_one` reports `retryable` | fp4-kz1.8 | B4, A5 |
| 16 | **M1** `run_one` labels against effective gold writes (merge gap) | fp4-kz1.11 | B4, C2 |
| 17 | C5 `harness/preflight.py` → `preflight.json` | fp4-kz1.11 | B2, C4 |
| 18 | B5 Budgets CLI and all-task checks (integration) | fp4-kz1.5 | B2, C3 |
| 19 | B6 Offline firing replay | fp4-kz1.12 | A1, B2, C3 |
| 20 | C6 Scripted-LLM episodes | fp4-kz1.4 | A5, C4 |
| 21 | B7 Generate and commit the frozen budgets | fp4-kz1.5, .12 | everything above; preflight 129/129 |
| 22 | A8 Part A deviations; full suite | — | all |

**Checkpoint (spec §13):**
- every defect has a failing → passing test;
- `python -m harness.preflight` reports 129/129;
- the offline replay passes the firing gate;
- the user walks through it and writes a 5-line explain-back.

### Merge rules for shared files

| File | Edited by | Rule |
|---|---|---|
| `harness/config.py`, `tests/test_config.py` | A6, B4 | B4's line numbers predate A6. Apply B4 by matching content. The exact-dict assertion in `test_llm_args_wires_endpoints_and_temperatures` must end up containing A6's `max_tokens`. |
| `harness/episode.py` | C2, C3 (preload/tasks), B4 (imports, `budget_B`, `run_one`), A7, M1 (one line each) | Apply in the order above. A7 and M1 edit B4's new `run_one`. |
| `tests/test_episode_preload.py` | C3 (rewrite), B4 | Keep C3's version. B4's `budget_B` removal is already done there. |
| `harness/tau2_adapter.py` | A2, A5 (`from_dicts`, `close_early`, `run_episode`), C1, C4, C5 (tools, reads, `replay_gold`, `pinned_prompt_dicts`) | Different functions, so no overlap. |
| `pyproject.toml`, `uv.lock` | B1 | B1 owns `[tool.pytest.ini_options]`. C5's all-129 test uses B1's `integration` marker (already rewritten below). |
| `docs/DEVIATIONS.md` | C2, C3, C5, B7, A8 | Number entries in commit order after `D1`. That gives D2 (C2), D3 (C3), D4 (C5), D5–D8 (B7), D9–D12 (A8). Replace `2026-11-2x` with the commit date. |

**Merge fixes already applied to the task text below:**
- **C6:** `run_episode` now returns the plain termination value (A5), so the assertion reads `"user_stop"`, not `"TerminationReason.USER_STOP"`.
- **C5:** uses `@pytest.mark.integration` instead of a second `markers =` key.
- **M1:** new task, because no part owned labelling against the effective gold writes.

---

## Phase 1: tokenizer

### Task B1: Tokenizer selection and chat-format counting

**Files:**
- Rewrite: `harness/tokens.py`, `tests/test_tokens.py`
- Create: `tests/chat_template_util.py`, `tests/fixtures/chat_templates/{qwen3-8b.jinja,qwen3.5-9b.jinja,sources.json}`
- Modify: `pyproject.toml`, `uv.lock`

- [ ] **Step 1: Declare the dependencies and the `integration` marker**

In `pyproject.toml`, change the `dependencies` list, the dev group and the pytest section to:
```toml
dependencies = [
    "tau2",
    "tiktoken>=0.7",
    "tokenizers>=0.21",
    "huggingface_hub>=0.30",
    "websockets>=13.0",
]

[dependency-groups]
dev = ["pytest>=8.0", "jinja2>=3.1"]
```
```toml
[tool.pytest.ini_options]
testpaths = ["tests"]
addopts = "-m 'not integration'"
markers = [
    "integration: needs cached HF tokenizers or runs over all 129 tasks; no GPU or LLM (uv run pytest -m integration)",
]
```
Run: `uv lock && uv sync`
Expected: no new downloads (all three are already locked transitively); then
`uv run python -c "import tokenizers, huggingface_hub, jinja2; print(tokenizers.__version__)"` prints `0.23.3`.
`-m integration` on the command line overrides the default `-m 'not integration'`.

- [ ] **Step 2: Commit the two pinned chat templates as fixtures (one-time network)**

```bash
mkdir -p tests/fixtures/chat_templates
uv run python - <<'EOF'
import json, pathlib, shutil
from huggingface_hub import hf_hub_download
d = pathlib.Path("tests/fixtures/chat_templates")
p = hf_hub_download("Qwen/Qwen3.5-9B", "chat_template.jinja",
                    revision="c202236235762e1c871ad0ccb60c8ee5ba337b9a")
shutil.copyfile(p, d / "qwen3.5-9b.jinja")
p = hf_hub_download("Qwen/Qwen3-8B", "tokenizer_config.json",
                    revision="b968826d9c46dd6066d109eabc6255188de91218")
(d / "qwen3-8b.jinja").write_text(json.loads(pathlib.Path(p).read_text())["chat_template"])
EOF
shasum -a 256 tests/fixtures/chat_templates/*.jinja
```
Expected:
```
a55ee1b1660128b7098723e0abcd92caa0788061051c62d51cbe87d9cf1974d8  tests/fixtures/chat_templates/qwen3-8b.jinja
a4aee8afcf2e0711942cf848899be66016f8d14a889ff9ede07bca099c28f715  tests/fixtures/chat_templates/qwen3.5-9b.jinja
```
`tests/fixtures/chat_templates/sources.json`:
```json
{
 "qwen3-8b.jinja": {
  "repo": "Qwen/Qwen3-8B",
  "revision": "b968826d9c46dd6066d109eabc6255188de91218",
  "source": "tokenizer_config.json, key chat_template",
  "sha256": "a55ee1b1660128b7098723e0abcd92caa0788061051c62d51cbe87d9cf1974d8"
 },
 "qwen3.5-9b.jinja": {
  "repo": "Qwen/Qwen3.5-9B",
  "revision": "c202236235762e1c871ad0ccb60c8ee5ba337b9a",
  "source": "chat_template.jinja",
  "sha256": "a4aee8afcf2e0711942cf848899be66016f8d14a889ff9ede07bca099c28f715"
 }
}
```

- [ ] **Step 3: Write the template-rendering test helper**

`tests/chat_template_util.py`:
```python
"""Render a committed Hugging Face chat template the way transformers/vLLM do (test helper)."""
import copy
import json
import pathlib

from jinja2.ext import loopcontrols
from jinja2.sandbox import ImmutableSandboxedEnvironment

TEMPLATES = pathlib.Path(__file__).parent / "fixtures" / "chat_templates"
SYSTEM = "You are a customer service agent."


def _tojson(x, ensure_ascii=False, indent=None, separators=None, sort_keys=False):
    return json.dumps(x, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys)


def _raise(msg):
    raise ValueError(msg)


def render_history(template_file: str, history: list[dict]) -> str:
    """Template text for [system] + history, minus the leading system block."""
    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=[loopcontrols])
    env.filters["tojson"] = _tojson
    env.globals["raise_exception"] = _raise
    tmpl = env.from_string((TEMPLATES / template_file).read_text())
    msgs = copy.deepcopy(history)
    for m in msgs:   # vLLM parses JSON-string arguments into dicts before templating
        for tc in m.get("tool_calls") or []:
            if isinstance(tc["function"].get("arguments"), str):
                tc["function"]["arguments"] = json.loads(tc["function"]["arguments"])
    full = tmpl.render(messages=[{"role": "system", "content": SYSTEM}, *msgs],
                       add_generation_prompt=False, enable_thinking=False)
    head = "<|im_start|>system\n" + SYSTEM + "<|im_end|>\n"
    assert full.startswith(head), full[:200]
    return full[len(head):]
```

- [ ] **Step 4: Write the failing tests**

`tests/test_tokens.py` (replaces the file; its three tests are kept, the third now also checks
that the result costs tokens):
```python
"""History token counting (spec §6.2): tokenizer selection and chat-format rendering."""
import hashlib
import json
import pathlib

import pytest

from harness import tokens
from harness.tokens import count_tokens

FIXTURES = pathlib.Path(__file__).parent / "fixtures" / "chat_templates"


@pytest.fixture(autouse=True)
def _default_tokenizer():
    tokens.reset()
    yield
    tokens.reset()


def call(cid, name, args, content=None):
    return {"role": "assistant", "content": content, "tool_calls": [
        {"id": cid, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}]}


# A history with every rendering case: preload calls, greeting, padded user text, text plus
# two parallel calls (nested, list, bool, float, None arguments), an empty result, unicode.
HISTORY = [
    call("p1", "get_user_details", {"user_id": "yusuf_rossi_9620"}),
    {"role": "tool", "tool_call_id": "p1", "name": "get_user_details",
     "content": '{"user_id": "yusuf_rossi_9620", "orders": ["#W2378156"]}'},
    {"role": "assistant", "content": "Hi, thank you for calling our support line. How can I help you today?"},
    {"role": "user", "content": "  I want to exchange my keyboard – café edition.  "},
    {"role": "assistant", "content": "Let me check both.", "tool_calls": [
        {"id": "c1", "type": "function", "function": {
            "name": "get_order_details", "arguments": json.dumps({"order_id": "#W2378156"})}},
        {"id": "c2", "type": "function", "function": {
            "name": "exchange_delivered_order_items", "arguments": json.dumps(
                {"order_id": "#W1", "item_ids": ["1", "2"], "options": {"a": 1},
                 "flag": True, "n": 2.5, "x": None})}}]},
    {"role": "tool", "tool_call_id": "c1", "name": "get_order_details", "content": '{"status": "delivered"}\n'},
    {"role": "tool", "tool_call_id": "c2", "name": "exchange_delivered_order_items", "content": "Error: not found"},
    call("c3", "think", {}, content=""),
    {"role": "tool", "tool_call_id": "c3", "name": "think", "content": ""},
    {"role": "user", "content": "thanks"},
]


def test_empty_history_is_zero():
    assert count_tokens([]) == 0


def test_counts_grow_with_content():
    short = [{"role": "user", "content": "hi"}]
    long = [{"role": "user", "content": "hello " * 100}]
    assert count_tokens(long) > count_tokens(short) > 0


def test_counts_tool_calls_and_results():
    msgs = HISTORY[:2]
    assert count_tokens(msgs) > count_tokens(msgs[1:]) > 0


def test_default_is_cl100k_and_counts_the_chat_wrapper():
    assert tokens.current()["spec"] == "cl100k"
    assert count_tokens([{"role": "user", "content": "hi"}]) == tokens.count_text("<|im_start|>user\nhi<|im_end|>\n")


def test_tool_message_name_is_not_counted():
    a = {"role": "tool", "tool_call_id": "c1", "name": "get_order_details", "content": "x"}
    b = dict(a, name="a_much_longer_tool_name_that_would_cost_tokens")
    assert count_tokens([a]) == count_tokens([b])


def test_consecutive_tool_results_share_one_user_block():
    one, two, three = HISTORY[4:7]
    joined = "".join(tokens.render([one, two, three], family="qwen3"))
    assert joined.count("<|im_start|>user") == 1 and joined.count("<|im_end|>") == 2


def test_sha_identifies_the_tokenizer():
    a = tokens.tokenizer_sha256()
    assert len(a) == 64 and a == tokens.tokenizer_sha256()


def test_hf_spec_must_pin_a_full_commit():
    with pytest.raises(ValueError, match="40-character"):
        tokens.configure("hf:Qwen/Qwen3.5-9B@main")


def test_unknown_family_is_rejected():
    with pytest.raises(ValueError, match="family"):
        tokens.configure("cl100k", family="llama")


def _tiny_tokenizer(path: pathlib.Path) -> pathlib.Path:
    """A word-level tokenizer that knows the ChatML markers (no download)."""
    from tokenizers import Tokenizer, models, pre_tokenizers

    tok = Tokenizer(models.WordLevel({"[UNK]": 0, "hi": 1, "user": 2}, unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    tok.add_special_tokens(["<|im_start|>", "<|im_end|>"])
    path.parent.mkdir(parents=True, exist_ok=True)
    tok.save(str(path))
    return path


def test_local_tokenizer_file(tmp_path):
    path = _tiny_tokenizer(tmp_path / "qwen3.5-tiny" / "tokenizer.json")
    tokens.configure(str(path))                       # family inferred from the path
    assert tokens.current()["family"] == "qwen3.5"
    assert tokens.tokenizer_sha256() == hashlib.sha256(path.read_bytes()).hexdigest()
    # <|im_start|> user hi <|im_end|> = 4 tokens; the trailing newline is whitespace
    assert count_tokens([{"role": "user", "content": "hi"}]) == 4


def test_hf_spec_loads_the_pinned_revision(tmp_path, monkeypatch):
    import huggingface_hub

    path = _tiny_tokenizer(tmp_path / "tokenizer.json")
    seen = {}

    def fake_download(repo_id, filename, revision):
        seen.update(repo_id=repo_id, filename=filename, revision=revision)
        return str(path)

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", fake_download)
    tokens.configure("qwen3-8b")
    assert seen == {"repo_id": "Qwen/Qwen3-8B", "filename": "tokenizer.json",
                    "revision": "b968826d9c46dd6066d109eabc6255188de91218"}
    assert tokens.current()["family"] == "qwen3"
    assert tokens.slug(tokens.current()["spec"]) == "qwen3-8b"


def test_committed_templates_are_the_pinned_ones():
    for name, src in json.loads((FIXTURES / "sources.json").read_text()).items():
        assert hashlib.sha256((FIXTURES / name).read_bytes()).hexdigest() == src["sha256"], name


@pytest.mark.parametrize("family,template", [("qwen3", "qwen3-8b.jinja"), ("qwen3.5", "qwen3.5-9b.jinja")])
def test_rendering_matches_the_chat_template(family, template):
    pytest.importorskip("jinja2")
    from tests.chat_template_util import render_history

    assert "".join(tokens.render(HISTORY, family=family)) == render_history(template, HISTORY)
```

- [ ] **Step 5: Run them to verify they fail**

Run: `uv run pytest tests/test_tokens.py -v`
Expected: 14 errors, each `AttributeError: module 'harness.tokens' has no attribute 'reset'`.

- [ ] **Step 6: Implement**

`harness/tokens.py` (replaces the file):
```python
"""History token counts in the agent model's chat format (spec §6.2, FP2 §2.4).

`configure(spec, family)` selects the tokenizer once per process:
  "cl100k"                  tiktoken cl100k_base (the default; tests and laptop runs)
  "<path>/tokenizer.json"   a local Hugging Face tokenizer file
  "hf:<repo>@<sha>"         tokenizer.json of <repo> at commit <sha>, from the HF cache
                            (on Delta: download on the login node, then HF_HUB_OFFLINE=1)
`family` picks how a message is rendered before it is tokenized, exactly as the model's
chat template renders it inside a conversation:
  "qwen3"    Qwen3 template: tool calls as JSON inside <tool_call> tags
  "qwen3.5"  Qwen3.5 template: tool calls as <function=...><parameter=...> XML; content trimmed
Consecutive tool results share one `<|im_start|>user` block, as in both templates. A tool
message's `name` is never rendered by either template, so it is not counted.

Scope is the caller's: pass history only (preload, dialogue), never the pinned system prompt.
Known gap: the Qwen3.5 template prefixes assistant turns after the last user turn with an
empty `<think>` block (4 tokens each); per-message counting omits it. The calibration
test bounds the total error at 1%.
"""
import functools
import hashlib
import json
import os

FAMILIES = ("qwen3", "qwen3.5")
DEFAULT_SPEC = "cl100k"
DEFAULT_FAMILY = "qwen3.5"
# Revisions downloaded to Delta on 2026-11-20 (docs/setup/delta.md §5); also valid as specs.
PINNED = {
    "qwen3.5-9b": "hf:Qwen/Qwen3.5-9B@c202236235762e1c871ad0ccb60c8ee5ba337b9a",
    "qwen3-8b": "hf:Qwen/Qwen3-8B@b968826d9c46dd6066d109eabc6255188de91218",
}

_state: dict = {}


def _infer_family(spec: str) -> str:
    s = spec.lower()
    if "qwen3.5" in s:
        return "qwen3.5"
    if "qwen3" in s:
        return "qwen3"
    raise ValueError(f"cannot infer the chat family from {spec!r}; pass family=")


def _hf_tokenizer_path(spec: str) -> str:
    """'hf:<repo>@<sha>' -> local path of tokenizer.json (cache, or download unless offline)."""
    body = spec[len("hf:"):]
    repo, sep, rev = body.partition("@")
    if not sep or len(rev) != 40:
        raise ValueError(f"{spec!r}: pin the full 40-character commit, hf:<repo>@<sha>")
    from huggingface_hub import hf_hub_download

    return hf_hub_download(repo_id=repo, filename="tokenizer.json", revision=rev)


def configure(spec: str, family: str | None = None) -> None:
    """Select the tokenizer and chat family used by every count in this process."""
    spec = PINNED.get(spec, spec)
    if family is not None and family not in FAMILIES:
        raise ValueError(f"family must be one of {FAMILIES}, got {family!r}")
    if _state and _state["spec"] == spec and (family is None or _state["family"] == family):
        return
    if spec == "cl100k":
        import tiktoken

        enc = tiktoken.get_encoding("cl100k_base")
        h = hashlib.sha256()
        for tok, _rank in sorted(enc._mergeable_ranks.items(), key=lambda kv: kv[1]):
            h.update(tok + b"\n")

        def encode_len(text: str) -> int:
            return len(enc.encode(text, disallowed_special=()))

        sha, fam = h.hexdigest(), family or DEFAULT_FAMILY
    else:
        path = _hf_tokenizer_path(spec) if spec.startswith("hf:") else spec
        if not os.path.isfile(path):
            raise FileNotFoundError(f"tokenizer file not found: {path}")
        from tokenizers import Tokenizer

        tok = Tokenizer.from_file(path)
        with open(path, "rb") as f:
            sha = hashlib.sha256(f.read()).hexdigest()

        def encode_len(text: str) -> int:
            return len(tok.encode(text, add_special_tokens=False).ids)

        fam = family or _infer_family(spec)
    _state.clear()
    _state.update(spec=spec, family=fam, sha=sha, encode_len=functools.lru_cache(maxsize=200_000)(encode_len))


def reset() -> None:
    """Forget the configured tokenizer (tests); the next count uses the default."""
    _state.clear()


def slug(spec: str) -> str:
    """Short name for file names: 'hf:Qwen/Qwen3.5-9B@<sha>' -> 'qwen3.5-9b'."""
    for name, pinned in PINNED.items():
        if spec in (name, pinned):
            return name
    if spec.startswith("hf:"):
        return spec[3:].split("@")[0].split("/")[-1].lower()
    return os.path.basename(os.path.dirname(os.path.abspath(spec))).lower() if spec.endswith(".json") else spec


def _ensure() -> dict:
    if not _state:
        configure(DEFAULT_SPEC)
    return _state


def current() -> dict:
    """{'spec', 'family', 'sha256'} of the active tokenizer (for trace and budget headers)."""
    s = _ensure()
    return {"spec": s["spec"], "family": s["family"], "sha256": s["sha"]}


def tokenizer_sha256() -> str:
    return _ensure()["sha"]


def count_text(s: str) -> int:
    """Tokens in a bare string (no chat wrapping), e.g. a summary body."""
    return _ensure()["encode_len"](s or "")


# --------------------------------------------------------------------------- #
# Rendering: one message as the chat template renders it inside a conversation
# --------------------------------------------------------------------------- #
def _content(m: dict) -> str:
    c = m.get("content")
    return c if isinstance(c, str) else ""


def _arguments(fn: dict):
    """vLLM parses OpenAI-style JSON-string arguments into a dict before templating."""
    a = fn.get("arguments")
    if isinstance(a, str):
        try:
            return json.loads(a) if a.strip() else {}
        except json.JSONDecodeError:
            return a
    return a if a is not None else {}


def _tojson(x) -> str:
    return json.dumps(x, ensure_ascii=False)   # transformers' tojson filter defaults


def _tool_calls_qwen3(m: dict, content: str) -> str:
    out = []
    for i, tc in enumerate(m.get("tool_calls") or []):
        fn = tc.get("function", tc)
        if (i == 0 and content) or i > 0:
            out.append("\n")
        args = _arguments(fn)
        out.append('<tool_call>\n{"name": "' + fn.get("name", "") + '", "arguments": '
                   + (args if isinstance(args, str) else _tojson(args)) + "}\n</tool_call>")
    return "".join(out)


def _tool_calls_qwen35(m: dict, content: str) -> str:
    out = []
    for i, tc in enumerate(m.get("tool_calls") or []):
        fn = tc.get("function", tc)
        name = fn.get("name", "")
        if i == 0:
            out.append(("\n\n" if content.strip() else "") + "<tool_call>\n<function=" + name + ">\n")
        else:
            out.append("\n<tool_call>\n<function=" + name + ">\n")
        args = _arguments(fn)
        if isinstance(args, dict):
            for k, v in args.items():
                val = _tojson(v) if isinstance(v, (dict, list)) else str(v)
                out.append("<parameter=" + k + ">\n" + val + "\n</parameter>\n")
        out.append("</function>\n</tool_call>")
    return "".join(out)


def render_message(m: dict, prev_role: str | None, next_role: str | None, family: str) -> str:
    """Text of message `m` inside a conversation, given its neighbours' roles."""
    role = m.get("role")
    content = _content(m)
    if family == "qwen3.5":
        content = content.strip()
    if role == "tool":
        head = "" if prev_role == "tool" else "<|im_start|>user"
        tail = "" if next_role == "tool" else "<|im_end|>\n"
        return head + "\n<tool_response>\n" + content + "\n</tool_response>" + tail
    if role == "assistant":
        calls = _tool_calls_qwen35(m, content) if family == "qwen3.5" else _tool_calls_qwen3(m, content)
        return "<|im_start|>assistant\n" + content + calls + "<|im_end|>\n"
    # user, or a non-leading system message
    return "<|im_start|>" + str(role) + "\n" + content + "<|im_end|>\n"


def render(messages: list[dict], family: str | None = None) -> list[str]:
    fam = family or _ensure()["family"]
    roles = [m.get("role") for m in messages]
    return [
        render_message(m, roles[i - 1] if i > 0 else None,
                       roles[i + 1] if i + 1 < len(roles) else None, fam)
        for i, m in enumerate(messages)
    ]


def count_tokens(messages: list[dict]) -> int:
    """History tokens of `messages` in the configured model's chat format."""
    if not messages:
        return 0
    enc = _ensure()["encode_len"]
    return sum(enc(s) for s in render(messages))


def fetch(names=tuple(PINNED)) -> None:
    """Download the pinned tokenizer.json files into the HF cache (login node / laptop)."""
    for name in names:
        print(name, "->", _hf_tokenizer_path(PINNED[name]))


if __name__ == "__main__":
    import sys

    if sys.argv[1:2] != ["fetch"]:
        sys.exit("usage: python -m harness.tokens fetch [qwen3.5-9b] [qwen3-8b]")
    fetch(sys.argv[2:] or tuple(PINNED))
```

- [ ] **Step 7: Run the tests, then the suite**

Run: `uv run pytest tests/test_tokens.py -v`
Expected: 14 passed.
Run: `uv run pytest -q`
Expected: all pass. The existing context-manager tests only compare counts with each other, so
the ChatML wrapper does not change their outcome (checked in the scratch copy).

- [ ] **Step 8: Commit**

```bash
git add pyproject.toml uv.lock harness/tokens.py tests/test_tokens.py tests/chat_template_util.py tests/fixtures/chat_templates
git commit -m "Tokenizer: configurable (cl100k | file | hf:<repo>@<sha>), counts in the model's chat format

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```


---

## Phase 2: compaction core and agent robustness (defects 1, 2, 6, 7, 8)

### Task A1: Stateful sawtooth, whole-unit protection, L2 fallback (defects 1, 2, 6)

**Files:**
- Rewrite: `harness/context_manager.py`
- Create: `tests/test_context_manager_state.py`

- [ ] **Step 1: Write the failing tests**

`tests/test_context_manager_state.py`:
```python
"""Stateful context manager (spec §6.3; defects 1, 2, 6).

Token counts here come from a deterministic character counter patched over
`harness.context_manager.count_tokens`, so the tests do not depend on the tokenizer
`harness.tokens` is configured with.
"""
import pytest

from harness import context_manager as cm
from harness.context_manager import make_manager


def char_count(messages):
    """1 token per character of content and tool-call arguments, +4 per message."""
    n = 0
    for m in messages:
        n += 4 + len(m.get("content") or "")
        for tc in m.get("tool_calls") or []:
            n += len(tc["function"]["arguments"])
    return n


@pytest.fixture(autouse=True)
def fake_tokens(monkeypatch):
    monkeypatch.setattr(cm, "count_tokens", char_count)


def user(text):
    return {"role": "user", "content": text}


def say(text):
    return {"role": "assistant", "content": text}


def call_unit(cid, n_calls=1, size=200):
    """One assistant message with n_calls tool calls, then one result per call."""
    ids = [f"{cid}_{k}" for k in range(n_calls)]
    msgs = [{"role": "assistant", "content": None, "tool_calls": [
        {"id": i, "type": "function",
         "function": {"name": "get_order_details", "arguments": f'{{"order_id":"{i}"}}'}}
        for i in ids]}]
    for i in ids:
        msgs.append({"role": "tool", "tool_call_id": i, "name": "get_order_details",
                     "content": "y" * size})
    return msgs


def conversation(n_turns=12):
    """A growing dialogue: each turn is a user message, a tool unit and an agent reply."""
    msgs = []
    for t in range(n_turns):
        msgs.append(user(f"customer turn {t} " + "u" * 30))
        msgs += call_unit(f"c{t}")
        msgs.append(say(f"agent reply {t} " + "a" * 30))
    return msgs


def agent_call_points(msgs):
    """History lengths at which τ² calls the agent: after a user message or a full tool unit."""
    points = []
    for i, m in enumerate(msgs):
        nxt = msgs[i + 1] if i + 1 < len(msgs) else None
        if m["role"] == "user" or (m["role"] == "tool" and (nxt is None or nxt["role"] != "tool")):
            points.append(i + 1)
    return points


def real(view):
    """The view without the user-query stub (spec §6.3 guard)."""
    return [m for m in view if not m.get("_stub")]


def pairing_ok(view):
    """No orphan tool result and no tool call without all of its results."""
    called, answered = set(), set()
    for m in view:
        for tc in m.get("tool_calls") or []:
            called.add(tc["id"])
        if m.get("role") == "tool":
            if m["tool_call_id"] not in called:
                return False
            answered.add(m["tool_call_id"])
    return called == answered


# --------------------------------------------------------------------------- #
# Defect 1: stateful sawtooth
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("policy", ["L1", "L2"])
def test_sawtooth_visible_history_grows_from_target_to_B(policy):
    msgs = conversation()
    B, r = 1000, 0.5
    mgr = make_manager(policy, trigger_budget_B=B, r=r)
    sizes, events = [], []
    for n in agent_call_points(msgs):
        view, event = mgr.compact(msgs[:n])
        sizes.append(char_count(view))
        events.append(event)
    fired = [i for i, e in enumerate(events) if e is not None]
    assert len(fired) >= 3                              # several rounds, not one per call
    assert len(fired) < len(events) / 2
    assert mgr.rounds == len(fired)
    assert [events[i]["round"] for i in fired] == list(range(1, len(fired) + 1))
    assert all(s <= B for s in sizes)
    for i in fired:
        assert sizes[i] <= mgr.target                   # compacted to <= r·B
        assert events[i]["tokens_before"] > B           # fired only above B
    for a, b in zip(fired, fired[1:]):
        assert sizes[a:b] == sorted(sizes[a:b])         # grows between firings


@pytest.mark.parametrize("policy", ["L1", "L2"])
def test_no_refire_while_visible_history_is_under_B(policy):
    # FP3 compared the FULL history to B and fired on every call once it passed B.
    msgs = conversation()
    B = 1000
    mgr = make_manager(policy, trigger_budget_B=B, r=0.5)
    points = agent_call_points(msgs)
    first = next(i for i, n in enumerate(points) if mgr.compact(msgs[:n])[1] is not None)
    view, event = mgr.compact(msgs[:points[first + 1]])
    assert char_count(msgs[:points[first + 1]]) > B     # full history is over B ...
    assert event is None                                # ... but the visible view is not


def test_l2_mask_persists_across_calls():
    msgs = conversation()
    mgr = make_manager("L2", trigger_budget_B=1000, r=0.7)
    points = agent_call_points(msgs)
    for i, n in enumerate(points):
        if mgr.compact(msgs[:n])[1] is not None:
            break
    still_visible = set(mgr.masked) - mgr.dropped
    assert still_visible
    view, event = mgr.compact(msgs[:points[i + 1]])
    assert event is None
    hidden = [m for m in view if m.get("role") == "tool"
              and m["content"].startswith("[output hidden:")]
    assert len(hidden) == len(still_visible)


def test_history_must_only_grow():
    msgs = conversation()
    mgr = make_manager("L1", trigger_budget_B=1000, r=0.5)
    mgr.compact(msgs[:10])
    with pytest.raises(ValueError):
        mgr.compact(msgs[:5])


def test_make_manager_returns_fresh_state():
    msgs = conversation()
    a = make_manager("L1", trigger_budget_B=1000, r=0.5)
    a.compact(msgs)
    b = make_manager("L1", trigger_budget_B=1000, r=0.5)
    assert a.rounds == 1 and b.rounds == 0 and not b.dropped


def test_event_records_round_budget_and_indices():
    msgs = conversation()
    mgr = make_manager("L1", trigger_budget_B=1000, r=0.5)
    view, event = mgr.compact(msgs)
    assert set(event) == {
        "round", "policy", "rule", "B", "target", "tokens_before", "tokens_after",
        "overshoot", "dropped", "masked", "summarized", "view_idx", "stub", "history_len",
    }
    assert (event["round"], event["policy"], event["rule"]) == (1, "L1", "truncate")
    assert (event["B"], event["target"]) == (1000, 500)
    assert event["tokens_before"] == char_count(msgs)
    assert event["tokens_after"] == char_count(view)
    assert event["dropped"] == sorted(mgr.dropped) and event["dropped"][0] == 0
    assert event["masked"] == [] and event["summarized"] == []
    assert event["view_idx"] == [i for i in range(len(msgs)) if i not in mgr.dropped]
    assert event["history_len"] == len(msgs)


# --------------------------------------------------------------------------- #
# Defect 2: L2 fallback truncates to r·B unconditionally
# --------------------------------------------------------------------------- #
def _text_heavy():
    """Long dialogue turns, short tool outputs: masking alone cannot reach r·B."""
    msgs = [user("u" * 300), say("a" * 300)]
    msgs += call_unit("c0", size=120) + call_unit("c1", size=120)
    msgs.append(user("u" * 50))
    msgs += call_unit("c2", size=120)
    return msgs


def test_l2_fallback_truncates_when_masking_lands_between_target_and_B():
    msgs = _text_heavy()
    B = char_count(msgs) - 1
    mgr = make_manager("L2", trigger_budget_B=B, r=0.5)
    view, event = mgr.compact(msgs)
    assert event["masked"]                               # masking happened ...
    assert event["dropped"]                              # ... and truncation too
    assert event["rule"] == "mask+truncate"
    assert event["tokens_after"] <= mgr.target
    assert not event["overshoot"]


def test_l2_rule_is_mask_when_masking_suffices():
    msgs = conversation(4)
    B = char_count(msgs) - 1
    mgr = make_manager("L2", trigger_budget_B=B, r=0.7)
    view, event = mgr.compact(msgs)
    assert event["rule"] == "mask"
    assert event["dropped"] == []
    assert event["tokens_after"] <= mgr.target


def test_l2_rule_is_truncate_when_nothing_is_left_to_mask():
    msgs = [user("u" * 300), say("a" * 300), user("u" * 300), say("a" * 300), user("why?")]
    mgr = make_manager("L2", trigger_budget_B=char_count(msgs) - 1, r=0.5)
    view, event = mgr.compact(msgs)
    assert event["rule"] == "truncate"
    assert event["masked"] == []


# --------------------------------------------------------------------------- #
# Defect 6: whole-unit protection and unit-aligned truncation
# --------------------------------------------------------------------------- #
def test_units_group_a_call_with_all_its_results():
    msgs = [user("hi")] + call_unit("a", n_calls=3) + [say("ok")] + call_unit("b")
    assert cm.units(msgs) == [[0], [1, 2, 3, 4], [5], [6, 7]]


@pytest.mark.parametrize("policy", ["L1", "L2"])
def test_newest_multi_call_unit_is_never_compacted(policy):
    msgs = conversation(3) + [user("now")] + call_unit("new", n_calls=3, size=150)
    newest = msgs[-4:]
    mgr = make_manager(policy, trigger_budget_B=char_count(msgs) // 2, r=0.3)
    view, event = mgr.compact(msgs)
    assert real(view)[-4:] == newest                     # all three results verbatim
    assert char_count(newest) > mgr.target
    assert event["overshoot"] is True                    # logged, not hidden


@pytest.mark.parametrize("policy", ["L1", "L2"])
def test_newest_tool_unit_survives_a_later_customer_turn(policy):
    # Agent called after a customer turn: the newest unit is that turn, but the lookup the
    # agent just reported on (newest tool unit) is protected too (FP2 §2.3).
    lookup = call_unit("look", size=150)
    msgs = conversation(4) + lookup + [say("a" * 200), user("yes, go ahead")]
    mgr = make_manager(policy, trigger_budget_B=char_count(msgs) - 1, r=0.3)
    view, event = mgr.compact(msgs)
    assert all(m in real(view) for m in lookup)            # verbatim: not masked, not dropped
    assert real(view)[-1] == msgs[-1]
    assert event["tokens_after"] <= mgr.target


@pytest.mark.parametrize("policy", ["L1", "L2"])
def test_truncation_never_splits_a_unit(policy):
    msgs = [user("start")]
    for k in range(6):
        msgs += call_unit(f"m{k}", n_calls=1 + k % 3, size=90)
        msgs.append(say("a" * 40))
    msgs.append(user("next"))
    msgs += call_unit("last", n_calls=2, size=90)
    total = char_count(msgs)
    for B in range(200, total, 37):
        view, _ = make_manager(policy, trigger_budget_B=B, r=0.5).compact(msgs)
        assert pairing_ok(view), B
```

- [ ] **Step 2: Run them to verify they fail**

Run: `uv run pytest tests/test_context_manager_state.py -q`
Expected: `17 failed, 1 passed`. The failures include `AttributeError: module 'harness.context_manager' has no attribute 'units'`, `'L1' object has no attribute 'rounds'`, `KeyError: 'masked'`, and, for the defect-1 regression, `assert {'policy': 'L1', 'rule': 'truncate', ...} is None` (FP3 re-fires on the next call). `test_newest_tool_unit_survives_a_later_customer_turn[L1]` passes by accident under FP3.

- [ ] **Step 3: Rewrite `harness/context_manager.py`**

Replace the whole file with:
```python
"""Stateful per-episode context manager: L0 full history, L1 truncation, L2 masking.

Spec §6.3 (defects 1, 2, 6); FP2 method §2.3 "Context policies".

Input:  `compact(history)` is called before every model call with the FULL history so far,
        as OpenAI-style dicts (`tau2_adapter.to_dicts`), never the pinned system prompt.
        History only grows by appending, so a message's position is its permanent index.
Output: `(view, event | None)`: the visible history the model gets after the pinned prompt,
        and the compaction event if this call fired a round.

One trigger for every level: when the VISIBLE history (not the full one) exceeds the
task's budget B, the manager compacts it to at most r·B and counts one round. Between
rounds the visible history grows back from <= r·B to B: the FP2 sawtooth (defect 1).

State, kept for the whole episode and keyed by message index:
  dropped     indices removed from the view (L1, and the L2 fallback)
  masked      index -> placeholder text for hidden tool results (L2)
  summarized  indices folded into a summary; always empty here, filled by L3/L4 (P2)
  rounds, stub_inserts

Rules shared by every level:
  * Units (defect 6): an assistant message with tool calls plus all of its results is one
    atomic unit; every other message is a unit of its own. Units are dropped whole, so a
    view never holds an orphan result or a call without its results.
  * Never compacted: the newest unit, and the newest tool unit (FP2: "the newest tool call
    and its result"), which differ when the agent is called after a customer turn. If the
    protected units alone exceed r·B, the target is overshot and `overshoot` is logged.
  * Token counts are taken on the view as sent.

Extension point for P2: an L3/L4 subclass sets `policy`, overrides `_compact_round` to fold
units into `self.summarized`, and overrides `summary_block()`.
"""
from harness.tokens import count_tokens


def units(history: list[dict]) -> list[list[int]]:
    """Message indices grouped into atomic units, oldest first."""
    out: list[list[int]] = []
    open_ids: set = set()
    for i, m in enumerate(history):
        role = m.get("role")
        if role == "tool" and m.get("tool_call_id") in open_ids:
            out[-1].append(i)
            continue
        out.append([i])
        open_ids = (
            {tc.get("id") for tc in m.get("tool_calls") or []} if role == "assistant" else set()
        )
    return out


def protected(history: list[dict], all_units: list[list[int]]) -> set[int]:
    """Indices no policy may compact: the newest unit and the newest tool unit."""
    if not all_units:
        return set()
    keep = set(all_units[-1])
    for unit in reversed(all_units):
        if history[unit[0]].get("tool_calls"):
            keep.update(unit)
            break
    return keep


def _args_for(history: list[dict], tool_call_id) -> str:
    for m in history:
        for tc in m.get("tool_calls") or []:
            if tc.get("id") == tool_call_id:
                return tc["function"].get("arguments", "")
    return ""


def placeholder(history: list[dict], i: int) -> str:
    """L2's one-line stand-in for tool result i: keeps the tool name and arguments."""
    m = history[i]
    args = _args_for(history, m.get("tool_call_id"))
    return f"[output hidden: {m.get('name') or 'tool'}({args})]"


class ContextManager:
    """Shared state, trigger and view. `L0` is this class with compaction off."""

    policy = "L0"
    compacts = False

    def __init__(self, trigger_budget_B: int, r: float):
        self.B = trigger_budget_B
        self.r = r
        self.target = int(r * trigger_budget_B)
        self.dropped: set[int] = set()
        self.masked: dict[int, str] = {}
        self.summarized: set[int] = set()
        self.rounds = 0
        self.stub_inserts = 0
        self._seen = 0

    # -- public ------------------------------------------------------------- #
    def compact(self, history: list[dict]) -> tuple[list[dict], dict | None]:
        if len(history) < self._seen:
            raise ValueError("history shrank; use one manager per episode (append-only history)")
        self._seen = len(history)
        view = self.view(history)
        event = None
        if self.compacts:
            before = count_tokens(view)
            if before > self.B:
                event = self._fire(history, before)
                view = self.view(history)
        if view and view[0].get("_stub"):
            self.stub_inserts += 1
        return view, event

    def view(self, history: list[dict]) -> list[dict]:
        """The visible history under the current state."""
        out = []
        for i in self.visible_indices(history):
            m = history[i]
            if i in self.masked:
                m = {**m, "content": self.masked[i]}
            out.append(m)
        return out

    def visible_indices(self, history: list[dict]) -> list[int]:
        return [i for i in range(len(history)) if not self._gone(i)]

    def summary_block(self) -> str | None:
        """Text P2's L3/L4 append to the pinned system message; None for L0-L2."""
        return None

    # -- one compaction round ------------------------------------------------ #
    def _compact_round(self, history: list[dict], all_units: list[list[int]]) -> str:
        """Update dropped/masked/summarized so the view fits the target; return the rule."""
        raise NotImplementedError

    def _fire(self, history: list[dict], tokens_before: int) -> dict:
        self.rounds += 1
        dropped, masked, summarized = set(self.dropped), set(self.masked), set(self.summarized)
        rule = self._compact_round(history, units(history))
        view = self.view(history)
        after = count_tokens(view)
        return {
            "round": self.rounds,
            "policy": self.policy,
            "rule": rule,
            "B": self.B,
            "target": self.target,
            "tokens_before": tokens_before,
            "tokens_after": after,
            "overshoot": after > self.target,
            "dropped": sorted(self.dropped - dropped),
            "masked": sorted(set(self.masked) - masked),
            "summarized": sorted(self.summarized - summarized),
            "view_idx": self.visible_indices(history),
            "stub": bool(view and view[0].get("_stub")),
            "history_len": len(history),
        }

    def _gone(self, i: int) -> bool:
        return i in self.dropped or i in self.summarized

    def _fits(self, history: list[dict]) -> bool:
        return count_tokens(self.view(history)) <= self.target

    def _truncate_oldest(self, history: list[dict], all_units: list[list[int]]) -> bool:
        """Drop whole units, oldest first and never a protected one, until the view fits.
        Returns True if anything was dropped."""
        keep = protected(history, all_units)
        did = False
        for unit in all_units:
            if self._fits(history):
                break
            if unit[0] in keep or self._gone(unit[0]):
                continue
            self.dropped.update(unit)
            did = True
        return did


class L0(ContextManager):
    """Full history: the reference condition. Never fires."""


class L1(ContextManager):
    """Truncation: drop the oldest units."""

    policy = "L1"
    compacts = True

    def _compact_round(self, history, all_units):
        return "truncate" if self._truncate_oldest(history, all_units) else "none"


class L2(ContextManager):
    """Observation masking: hide the oldest tool results behind a placeholder; if that is
    not enough, truncate the oldest units to <= r·B (defect 2: unconditional)."""

    policy = "L2"
    compacts = True

    def _compact_round(self, history, all_units):
        keep = protected(history, all_units)
        actions = []
        for i, m in enumerate(history):
            if self._fits(history):
                break
            if m.get("role") != "tool" or i in keep or i in self.masked or self._gone(i):
                continue
            self.masked[i] = placeholder(history, i)
            if not actions:
                actions.append("mask")
        if not self._fits(history) and self._truncate_oldest(history, all_units):
            actions.append("truncate")
        return "+".join(actions) or "none"


POLICIES = {"L0": L0, "L1": L1, "L2": L2}


def make_manager(policy: str, trigger_budget_B: int, r: float) -> ContextManager:
    """A NEW stateful manager. Make one per episode; never share one across episodes."""
    return POLICIES[policy](trigger_budget_B, r)
```

- [ ] **Step 4: Run the new and the existing context-manager tests**

Run: `uv run pytest tests/test_context_manager_state.py tests/test_context_manager.py tests/test_context_manager_pairing.py tests/test_bridge.py -q`
Expected: `26 passed`. The existing FP3 tests are unchanged (see "Existing tests" below).

- [ ] **Step 5: Commit**

```bash
git add harness/context_manager.py tests/test_context_manager_state.py
git commit -m "Stateful context manager: sawtooth on the visible history, whole-unit protection, L2 fallback to r·B

Fixes defects 1, 2 and 6 (spec §6.3). One manager per episode keeps dropped/masked
indices; it fires only when the visible view exceeds B and compacts to <= r·B. Units
(assistant tool calls + all results) are never split; the newest unit and newest tool
unit are never compacted; overshoot is logged. Events record round, B, target, rule
and the indices changed.

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

### Task A2: No system message in the view; user-query stub (defect 7)

**Files:**
- Modify: `harness/context_manager.py` (docstring, `STUB_USER_TEXT`, `units`, `view`, `visible_indices`)
- Modify: `harness/tau2_adapter.py` (`from_dicts`)
- Create: `tests/test_context_manager_guard.py`, `tests/test_bridge_guard.py`

- [ ] **Step 1: Write the failing tests**

`tests/test_context_manager_guard.py`:
```python
"""Qwen3.5 chat-template constraints on the view (spec §6.3; defect 7).

The template raises on a system message that is not first and on a message list with no
user query. The pinned prompt is the only system message the agent sends, so a view must
hold none; and a view with no user turn gets one neutral stub user message.
"""
import pytest

from harness import context_manager as cm
from harness.context_manager import STUB_USER_TEXT, make_manager
from tests.test_context_manager_state import call_unit, char_count, conversation, say, user


@pytest.fixture(autouse=True)
def fake_tokens(monkeypatch):
    monkeypatch.setattr(cm, "count_tokens", char_count)


def _with_system_note():
    msgs = conversation(3)
    msgs.insert(4, {"role": "system", "content": "note injected mid-history"})
    return msgs


@pytest.mark.parametrize("policy", ["L0", "L1", "L2"])
@pytest.mark.parametrize("B", [100_000, 400])
def test_view_never_holds_a_system_message(policy, B):
    view, _ = make_manager(policy, trigger_budget_B=B, r=0.5).compact(_with_system_note())
    assert all(m["role"] != "system" for m in view)


def test_system_message_is_not_a_unit():
    msgs = [user("hi"), {"role": "system", "content": "x"}] + call_unit("a")
    assert cm.units(msgs) == [[0], [2, 3]]


def test_stub_inserted_first_when_no_user_turn_survives():
    msgs = conversation(3) + call_unit("new", size=600)   # newest unit alone > r·B
    mgr = make_manager("L1", trigger_budget_B=char_count(msgs) - 1, r=0.5)
    view, event = mgr.compact(msgs)
    users = [m for m in view if m["role"] == "user"]
    assert users == [view[0]]
    assert view[0] == {"role": "user", "content": STUB_USER_TEXT, "_stub": True}
    assert event["stub"] is True
    assert mgr.stub_inserts == 1
    assert event["tokens_after"] == char_count(view)     # the stub counts toward the view


def test_stub_counted_per_call_and_absent_when_a_user_turn_is_visible():
    msgs = conversation(3) + call_unit("new", size=600)
    mgr = make_manager("L1", trigger_budget_B=char_count(msgs) - 1, r=0.5)
    mgr.compact(msgs)
    view, event = mgr.compact(msgs + [say("done")])       # still no user turn: stub again
    assert event is None and view[0].get("_stub") and mgr.stub_inserts == 2
    view, _ = mgr.compact(msgs + [say("done"), user("thanks")])
    assert not any(m.get("_stub") for m in view) and mgr.stub_inserts == 2


def test_l0_never_needs_the_stub_on_a_real_dialogue():
    mgr = make_manager("L0", trigger_budget_B=10, r=0.5)
    view, _ = mgr.compact(conversation(3))
    assert mgr.stub_inserts == 0 and not any(m.get("_stub") for m in view)


def test_stub_is_identical_under_every_policy():
    msgs = [say("a" * 300)] + call_unit("c0", size=300) + call_unit("c1", size=300)
    views = [make_manager(p, trigger_budget_B=char_count(msgs) - 1, r=0.3).compact(msgs)[0]
             for p in ("L1", "L2")]
    assert views[0][0] == views[1][0] == {"role": "user", "content": STUB_USER_TEXT, "_stub": True}
```

`tests/test_bridge_guard.py`:
```python
"""Integration (τ² venv, no LLM): the stub and the system-message rule survive the
dict -> τ² Message bridge (spec §6.3; defect 7)."""
import pytest

pytest.importorskip("tau2")

from tau2.data_model.message import (  # noqa: E402
    AssistantMessage, SystemMessage, ToolCall, ToolMessage, UserMessage,
)

from harness import agent as agent_mod  # noqa: E402
from harness import tau2_adapter as t  # noqa: E402
from harness.agent import CompactingAgent  # noqa: E402
from harness.context_manager import STUB_USER_TEXT, make_manager  # noqa: E402
from harness.tokens import count_tokens  # noqa: E402


def _tool_pair(cid, size=400):
    return [
        AssistantMessage(role="assistant", content=None, tool_calls=[
            ToolCall(id=cid, name="get_order_details", arguments={"order_id": f"#{cid}"},
                     requestor="assistant")]),
        ToolMessage(id=cid, role="tool", content="X" * size, requestor="assistant"),
    ]


def test_stub_becomes_a_user_message_and_masks_stay_copies():
    msgs = [UserMessage(role="user", content="I want to return something.")]
    for k in range(5):
        msgs += _tool_pair(f"c{k}")
    B = count_tokens(t.to_dicts(msgs)) - 1
    view, event = t.compact_view(make_manager("L1", B, 0.2), msgs)
    assert isinstance(view[0], UserMessage) and view[0].content == STUB_USER_TEXT
    assert all(m is not msgs[0] for m in view)            # the real customer turn is gone
    assert view[-2:] == msgs[-2:] and view[-1] is msgs[-1]
    assert event["stub"] is True


def test_system_message_in_history_is_never_sent():
    msgs = [UserMessage(role="user", content="hi"),
            SystemMessage(role="system", content="mid-history note")] + _tool_pair("c0")
    view, _ = t.compact_view(make_manager("L0", 10_000, 0.5), msgs)
    assert not any(isinstance(m, SystemMessage) for m in view)
    assert view == [msgs[0], msgs[2], msgs[3]]


def test_agent_sends_only_the_pinned_system_prompt(monkeypatch):
    sent = []

    def fake_generate(model, messages, tools=None, call_name=None, **kwargs):
        sent.append(messages)
        return AssistantMessage(role="assistant", content="ok")

    monkeypatch.setattr(agent_mod, "generate", fake_generate)
    agent = CompactingAgent(tools=[], domain_policy="Be helpful.", llm="hosted_vllm/fake")
    agent.configure_compaction(make_manager("L0", 10_000, 0.5))
    state = agent.get_init_state()
    state.messages += [UserMessage(role="user", content="hi"),
                       SystemMessage(role="system", content="stray note")]
    agent.generate_next_message(UserMessage(role="user", content="still there?"), state)
    assert [type(m).__name__ for m in sent[0]] == ["SystemMessage", "UserMessage", "UserMessage"]
    assert sent[0][0] is state.system_messages[0]
```

- [ ] **Step 2: Run them to verify they fail**

Run: `uv run pytest tests/test_context_manager_guard.py tests/test_bridge_guard.py -q`
Expected: `2 errors during collection`, both `ImportError: cannot import name 'STUB_USER_TEXT' from 'harness.context_manager'`.

- [ ] **Step 3: Implement the guard in `harness/context_manager.py`** (five replacements)

(a) In the module docstring, replace
```
Spec §6.3 (defects 1, 2, 6); FP2 method §2.3 "Context policies".
```
with
```
Spec §6.3 (defects 1, 2, 6, 7); FP2 method §2.3 "Context policies".
```
and replace
```
  * Token counts are taken on the view as sent.
```
with
```
  * No system message is ever in the view (defect 7): the pinned prompt is sent separately.
  * User-query guard (defect 7): if a view would hold no user turn, one stub user message
    (STUB_USER_TEXT, identical under every policy, never a real customer turn) is put
    first. `stub_inserts` counts the calls whose view needed it.
  * Token counts are taken on the view as sent, stub included.
```

(b) Replace
```python
from harness.tokens import count_tokens


def units(history: list[dict]) -> list[list[int]]:
    """Message indices grouped into atomic units, oldest first."""
    out: list[list[int]] = []
    open_ids: set = set()
    for i, m in enumerate(history):
        role = m.get("role")
        if role == "tool" and m.get("tool_call_id") in open_ids:
```
with
```python
from harness.tokens import count_tokens

STUB_USER_TEXT = "[Earlier messages in this conversation are not shown.]"


def units(history: list[dict]) -> list[list[int]]:
    """Message indices grouped into atomic units, oldest first. System messages are never
    visible, so they belong to no unit."""
    out: list[list[int]] = []
    open_ids: set = set()
    for i, m in enumerate(history):
        role = m.get("role")
        if role == "system":
            continue
        if role == "tool" and m.get("tool_call_id") in open_ids:
```

(c) Replace
```python
        """The visible history under the current state."""
        out = []
        for i in self.visible_indices(history):
            m = history[i]
            if i in self.masked:
                m = {**m, "content": self.masked[i]}
            out.append(m)
        return out

    def visible_indices(self, history: list[dict]) -> list[int]:
        return [i for i in range(len(history)) if not self._gone(i)]
```
with
```python
        """The visible history under the current state, with the user-query guard."""
        out = []
        for i in self.visible_indices(history):
            m = history[i]
            if i in self.masked:
                m = {**m, "content": self.masked[i]}
            out.append(m)
        if not any(m.get("role") == "user" for m in out):
            out.insert(0, {"role": "user", "content": STUB_USER_TEXT, "_stub": True})
        return out

    def visible_indices(self, history: list[dict]) -> list[int]:
        return [
            i for i, m in enumerate(history)
            if m.get("role") != "system" and not self._gone(i)
        ]
```

- [ ] **Step 4: Map the stub back to a τ² message in `harness/tau2_adapter.py`**

In `from_dicts`, replace
```python
    """Map compacted dicts back to tau2 Messages by _idx; deep-copy masked tools."""
    out = []
    for d in compacted:
        orig = original[d["_idx"]]
```
with
```python
    """Map compacted dicts back to tau2 Messages by _idx; deep-copy masked tools.

    The user-query stub (spec §6.3) has no _idx: it becomes a fresh UserMessage that is
    sent to the model only and never enters the trajectory."""
    out = []
    for d in compacted:
        if d.get("_stub"):
            out.append(UserMessage(role="user", content=d["content"]))
            continue
        orig = original[d["_idx"]]
```

- [ ] **Step 5: Run the guard tests and every context-manager test**

Run: `uv run pytest tests/test_context_manager_guard.py tests/test_bridge_guard.py tests/test_context_manager_state.py tests/test_context_manager.py tests/test_context_manager_pairing.py tests/test_bridge.py -q`
Expected: `40 passed`.

- [ ] **Step 6: Commit**

```bash
git add harness/context_manager.py harness/tau2_adapter.py tests/test_context_manager_guard.py tests/test_bridge_guard.py
git commit -m "Views never hold a system message; neutral stub when no user turn is visible

Fixes defect 7 (Qwen3.5 chat template, spec §6.3). The pinned prompt is the only system
message sent. A view with no user turn gets one stub user message, identical under every
policy and never a customer turn; manager.stub_inserts counts the calls that needed it.

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

### Task A3: Classify LLM errors into episode endings (defect 8, part 1)

**Files:**
- Create: `harness/errors.py`, `tests/test_errors.py`

- [ ] **Step 1: Write the failing tests**

`tests/test_errors.py`:
```python
"""LiteLLM error -> episode ending (spec §6.6; defect 8). No network."""
import json

import pytest
from litellm import exceptions as llm_exc

from harness.errors import (
    AgentTermination, ContextOverflow, EmptyAgentResponse, InfraError, ModelError,
    classify_llm_error,
)

KW = {"model": "m", "llm_provider": "hosted_vllm"}


@pytest.mark.parametrize("exc", [
    llm_exc.ContextWindowExceededError(message="too long", **KW),
    llm_exc.BadRequestError(message="This model's maximum context length is 40960 tokens.", **KW),
    llm_exc.BadRequestError(
        message="The decoder prompt (length 41000) is longer than the maximum model length of 40960.",
        **KW),
])
def test_context_overflow(exc):
    out = classify_llm_error(exc)
    assert isinstance(out, ContextOverflow)
    assert (out.label, out.reason, out.retryable) == (
        "context_window_exceeded", "CONTEXT_WINDOW_EXCEEDED", False)


@pytest.mark.parametrize("exc", [
    llm_exc.APIConnectionError(message="connection refused", **KW),
    llm_exc.Timeout(message="timed out after 300 s", **KW),
    llm_exc.InternalServerError(message="500", **KW),
    llm_exc.ServiceUnavailableError(message="503", **KW),
    llm_exc.BadGatewayError(message="502", **KW),
    ConnectionResetError("reset by peer"),
])
def test_infrastructure_errors_are_retryable(exc):
    out = classify_llm_error(exc)
    assert isinstance(out, InfraError)
    assert (out.label, out.reason, out.retryable) == (
        "infrastructure_error", "INFRASTRUCTURE_ERROR", True)


def test_malformed_tool_arguments_are_a_final_model_error():
    try:
        json.loads("{not json")
    except json.JSONDecodeError as e:
        out = classify_llm_error(e)
    assert isinstance(out, ModelError)
    assert (out.label, out.reason, out.retryable) == ("agent_error", "AGENT_ERROR", False)


@pytest.mark.parametrize("exc", [
    llm_exc.BadRequestError(message="Invalid tool schema", **KW),
    llm_exc.AuthenticationError(message="bad key", **KW),
    KeyError("harness bug"),
])
def test_unrecognized_errors_are_not_swallowed(exc):
    assert classify_llm_error(exc) is None


def test_empty_reply_label():
    e = EmptyAgentResponse("empty")
    assert isinstance(e, AgentTermination)
    assert (e.label, e.reason, e.retryable) == ("agent_empty", "AGENT_ERROR", False)
```

- [ ] **Step 2: Run them to verify they fail**

Run: `uv run pytest tests/test_errors.py -q`
Expected: collection error `ModuleNotFoundError: No module named 'harness.errors'`.

- [ ] **Step 3: Create `harness/errors.py`**

```python
"""How an agent-side failure ends an episode (spec §6.6; defect 8).

At the pinned τ² SHA an exception raised inside the agent escapes `Orchestrator.run()`:
no SimulationRun is built, so the trajectory is lost, and τ² itself never sets
`TerminationReason.CONTEXT_WINDOW_EXCEEDED`. The agent therefore raises an
`AgentTermination` subclass. `tau2_adapter.run_episode` catches it, closes the τ² run
with the named TerminationReason (`reason`), keeps the trajectory, and reports our
own `label` as the episode's termination.

`retryable` tells the sweep whether re-running the episode could change the outcome:
True only for infrastructure failures (connection, timeout, 5xx after LiteLLM's own
retries). Model failures and the context cap are recorded outcomes, never retried.
"""
import json
import re

import pydantic
from litellm import exceptions as llm_exc


class AgentTermination(Exception):
    label = "agent_error"
    reason = "AGENT_ERROR"          # tau2.data_model.simulation.TerminationReason member
    retryable = False


class EmptyAgentResponse(AgentTermination):
    """No text and no tool calls, after every retry."""
    label = "agent_empty"


class ContextOverflow(AgentTermination):
    """The request did not fit the served context window."""
    label = "context_window_exceeded"
    reason = "CONTEXT_WINDOW_EXCEEDED"


class InfraError(AgentTermination):
    """The endpoint failed; the episode may be re-run."""
    label = "infrastructure_error"
    reason = "INFRASTRUCTURE_ERROR"
    retryable = True


class ModelError(AgentTermination):
    """The model's reply could not be turned into a τ² message (e.g. malformed tool args)."""


# vLLM words this differently across versions; LiteLLM maps only some phrasings to
# ContextWindowExceededError, so a 400 that matches is treated the same way.
_OVERFLOW = re.compile(
    r"maximum context length|maximum model length|max_model_len|context window|"
    r"is longer than the model's context length",
    re.IGNORECASE,
)

_INFRA = (
    llm_exc.APIConnectionError,
    llm_exc.Timeout,
    llm_exc.InternalServerError,
    llm_exc.ServiceUnavailableError,
    llm_exc.BadGatewayError,
    llm_exc.RateLimitError,
    ConnectionError,
    TimeoutError,
)


def classify_llm_error(exc: BaseException) -> AgentTermination | None:
    """Map an exception from τ²'s `generate` to an episode ending, or None to re-raise it.

    Unrecognized errors (authentication, unknown model, other 400s, harness bugs) return
    None so they surface loudly instead of being recorded as an agent outcome.
    """
    msg = str(exc)
    if isinstance(exc, llm_exc.ContextWindowExceededError) or (
        isinstance(exc, llm_exc.BadRequestError) and _OVERFLOW.search(msg)
    ):
        return ContextOverflow(msg)
    status = getattr(exc, "status_code", None)
    if isinstance(exc, _INFRA) or (isinstance(status, int) and status >= 500):
        return InfraError(msg)
    if isinstance(exc, (json.JSONDecodeError, pydantic.ValidationError)):
        return ModelError(msg)
    return None
```

- [ ] **Step 4: Run the tests**

Run: `uv run pytest tests/test_errors.py -q`
Expected: `14 passed`.

- [ ] **Step 5: Commit**

```bash
git add harness/errors.py tests/test_errors.py
git commit -m "Classify LLM errors: context overflow, retryable infrastructure, final model errors

Spec §6.6 (defect 8). Unrecognized errors return None so they surface loudly.

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

### Task A4: Agent retries empty replies and raises typed endings (defect 8, part 2)

**Files:**
- Rewrite: `harness/agent.py`
- Create: `tests/test_agent_robustness.py`

- [ ] **Step 1: Write the failing tests**

`tests/test_agent_robustness.py`:
```python
"""CompactingAgent: empty-reply retry and error mapping (spec §6.6; defect 8).
τ²'s `generate` is replaced by a scripted fake: no LLM, no network."""
import pytest

pytest.importorskip("tau2")

from litellm import exceptions as llm_exc  # noqa: E402
from tau2.data_model.message import AssistantMessage, UserMessage  # noqa: E402

from harness import agent as agent_mod  # noqa: E402
from harness.agent import CompactingAgent  # noqa: E402
from harness.context_manager import make_manager  # noqa: E402
from harness.errors import ContextOverflow, EmptyAgentResponse, InfraError  # noqa: E402


class Script:
    """Fake `generate`: returns (or raises) the scripted items in order; records calls."""

    def __init__(self, *items):
        self.items = list(items)
        self.calls = []

    def __call__(self, model, messages, tools=None, call_name=None, **kwargs):
        self.calls.append({"messages": messages, **kwargs})
        item = self.items.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


class Trace:
    def __init__(self):
        self.records = []

    def step(self, **fields):
        self.records.append(fields)


def empty():
    return AssistantMessage(role="assistant", content=None)


def text(s):
    return AssistantMessage(role="assistant", content=s)


def make_agent(trace=None):
    a = CompactingAgent(tools=[], domain_policy="Be helpful.", llm="hosted_vllm/fake",
                        llm_args={"temperature": 0.0, "max_tokens": 2048})
    a.set_seed(7)
    return a.configure_compaction(make_manager("L0", 10_000, 0.5), trace)


def ask(agent, content="Hi, I need help with an order."):
    state = agent.get_init_state()
    return agent.generate_next_message(UserMessage(role="user", content=content), state)


def test_empty_reply_is_retried_with_seed_plus_k(monkeypatch):
    fake = Script(empty(), empty(), text("How can I help?"))
    monkeypatch.setattr(agent_mod, "generate", fake)
    trace = Trace()
    reply, _ = ask(make_agent(trace))
    assert reply.content == "How can I help?"
    assert [c["seed"] for c in fake.calls] == [7, 8, 9]
    assert all(c["max_tokens"] == 2048 for c in fake.calls)
    assert trace.records[-1]["kind"] == "model_call" and trace.records[-1]["retries"] == 2


def test_three_empty_replies_raise_agent_empty(monkeypatch):
    fake = Script(empty(), empty(), AssistantMessage(role="assistant", content="   "))
    monkeypatch.setattr(agent_mod, "generate", fake)
    trace = Trace()
    with pytest.raises(EmptyAgentResponse) as info:
        ask(make_agent(trace))
    assert info.value.label == "agent_empty"
    assert len(fake.calls) == 3
    assert trace.records[-1]["retries"] == 2          # logged even though the call failed


def test_seed_is_not_mutated_by_retries(monkeypatch):
    fake = Script(empty(), text("ok"))
    monkeypatch.setattr(agent_mod, "generate", fake)
    agent = make_agent()
    ask(agent)
    assert agent.llm_args["seed"] == 7


def test_context_overflow_maps_to_context_window_exceeded(monkeypatch):
    fake = Script(llm_exc.ContextWindowExceededError(message="too long", model="m",
                                                     llm_provider="hosted_vllm"))
    monkeypatch.setattr(agent_mod, "generate", fake)
    with pytest.raises(ContextOverflow) as info:
        ask(make_agent())
    assert info.value.reason == "CONTEXT_WINDOW_EXCEEDED"
    assert len(fake.calls) == 1                         # never retried


def test_connection_error_is_retryable_infra(monkeypatch):
    fake = Script(llm_exc.APIConnectionError(message="refused", model="m",
                                             llm_provider="hosted_vllm"))
    monkeypatch.setattr(agent_mod, "generate", fake)
    with pytest.raises(InfraError) as info:
        ask(make_agent())
    assert info.value.retryable is True


def test_unknown_errors_propagate(monkeypatch):
    monkeypatch.setattr(agent_mod, "generate", Script(KeyError("bug")))
    with pytest.raises(KeyError):
        ask(make_agent())
```

- [ ] **Step 2: Run them to verify they fail**

Run: `uv run pytest tests/test_agent_robustness.py -q`
Expected: `4 failed, 2 passed`. The failures: `assert None == 'How can I help?'` (no retry), `DID NOT RAISE EmptyAgentResponse`, and raw `litellm.exceptions.ContextWindowExceededError` / `APIConnectionError` instead of `ContextOverflow` / `InfraError`.

- [ ] **Step 3: Rewrite `harness/agent.py`**

```python
"""CompactingAgent: τ²'s LLMAgent with a stateful ContextManager over the history view.

Overrides the single method that builds the model's message list
(`_generate_next_message`, agent/llm_agent.py:115). The pinned system prompt
(`state.system_messages`) is never compacted and is the only system message sent; the
view of `state.messages` comes from the episode's manager (spec §6.3).
`state.messages` itself stays the complete trajectory.

Robustness (spec §6.6, defect 8). LiteLLM's `num_retries` retries exceptions only, so:
  * an empty reply (no text, no tool calls) is retried up to EMPTY_RETRIES times with
    seed + k, then `EmptyAgentResponse` ends the episode as `agent_empty`;
  * errors from `generate` go through `errors.classify_llm_error`: context overflow,
    infrastructure (retryable) and malformed model output end the episode as recorded
    outcomes; anything else propagates unchanged.
"""
from tau2.agent.llm_agent import LLMAgent
from tau2.data_model.message import MultiToolMessage, UserMessage
from tau2.utils.llm_utils import generate

from harness.errors import EmptyAgentResponse, classify_llm_error
from harness.tau2_adapter import compact_view

EMPTY_RETRIES = 2   # spec §6.6


class CompactingAgent(LLMAgent):
    def configure_compaction(self, manager, trace=None):
        """Attach the episode's ContextManager (and optional TraceLogger) after construction."""
        self._mgr = manager
        self._trace = trace
        self._calls = 0
        return self

    def _generate_next_message(self, message, state):
        if isinstance(message, UserMessage) and message.is_audio:
            raise ValueError("User message cannot be audio. Use VoiceLLMAgent instead.")
        if isinstance(message, MultiToolMessage):
            state.messages.extend(message.tool_messages)
        else:
            state.messages.append(message)

        stubs_before = self._mgr.stub_inserts
        view, event = compact_view(self._mgr, state.messages)
        self._calls += 1
        self._retries = 0
        try:
            return self._generate_with_retries(state.system_messages + view)
        finally:
            if self._trace is not None:
                self._trace.step(
                    kind="model_call",
                    call=self._calls,
                    history_len=len(state.messages),
                    view_len=len(view),
                    compaction=event,
                    stub=self._mgr.stub_inserts > stubs_before,
                    retries=self._retries,
                )

    def _generate_with_retries(self, messages):
        base_seed = self.llm_args.get("seed")
        for k in range(EMPTY_RETRIES + 1):
            self._retries = k
            args = dict(self.llm_args)
            if k:
                args["seed"] = (base_seed or 0) + k
            try:
                reply = generate(
                    model=self.llm,
                    tools=self.tools,
                    messages=messages,
                    call_name="agent_response",
                    **args,
                )
            except Exception as e:
                ending = classify_llm_error(e)
                if ending is None:
                    raise
                raise ending from e
            if reply.has_content() or reply.is_tool_call():
                return reply
        raise EmptyAgentResponse(f"empty assistant reply on all {EMPTY_RETRIES + 1} attempts")
```

- [ ] **Step 4: Run the agent tests and the bridge tests**

Run: `uv run pytest tests/test_agent_robustness.py tests/test_bridge_guard.py tests/test_bridge.py -q`
Expected: `11 passed`.

- [ ] **Step 5: Commit**

```bash
git add harness/agent.py tests/test_agent_robustness.py
git commit -m "Agent: retry empty replies with seed + k, then end as agent_empty; map LLM errors

Spec §6.6 (defect 8). The model_call trace record now carries call number, stub flag
and retries, and is written even when the call fails.

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

### Task A5: `run_episode` closes runs ended by an exception; orchestrator timeout (defect 8, part 3)

**Files:**
- Modify: `harness/tau2_adapter.py` (imports, new `close_early`, `run_episode`)
- Create: `tests/test_agent_termination.py`

- [ ] **Step 1: Write the failing tests**

`tests/test_agent_termination.py`:
```python
"""Integration (τ² venv, no LLM): an episode ended by an exception is closed with the
mapped termination and keeps its trajectory (spec §6.6; defect 8).

Agent cases: the task's history is one customer message, so τ² calls the agent first and
never reaches the simulator. Simulator case: the history ends with the agent's greeting,
so τ² calls the simulator first. τ²'s `generate` is replaced where each side imports it.
"""
import copy

import pytest

pytest.importorskip("tau2")

from litellm import exceptions as llm_exc  # noqa: E402
from tau2.data_model.message import AssistantMessage, UserMessage  # noqa: E402
from tau2.data_model.simulation import TerminationReason  # noqa: E402
from tau2.data_model.tasks import InitialState  # noqa: E402
from tau2.user import user_simulator as user_mod  # noqa: E402

from harness import agent as agent_mod  # noqa: E402
from harness import tau2_adapter as t  # noqa: E402
from harness.context_manager import make_manager  # noqa: E402

OPENING = "Hi, I want to return an item from my last order."


def _task(first=None):
    task = copy.deepcopy(t.all_tasks("retail")[0])
    first = first or UserMessage(role="user", content=OPENING)
    task.initial_state = InitialState(message_history=[first])
    return task


class Trace:
    def __init__(self):
        self.records = []

    def step(self, **fields):
        self.records.append(fields)


# Unroutable local endpoint: if a test ever reached a real LLM call it fails fast, offline.
NOWHERE = "http://127.0.0.1:9/v1"


def _run(monkeypatch, outcome, max_steps=10, first=None):
    def fake_generate(model, messages, tools=None, call_name=None, **kwargs):
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    monkeypatch.setattr(agent_mod, "generate", fake_generate)
    trace = Trace()
    res = t.run_episode("retail", _task(first), "hosted_vllm/agent", "hosted_vllm/user", seed=1,
                        manager=make_manager("L0", 100_000, 0.5), trace=trace,
                        agent_args={"temperature": 0.0, "api_base": NOWHERE, "num_retries": 0},
                        user_args={"temperature": 0.7, "api_base": NOWHERE, "num_retries": 0},
                        max_steps=max_steps)
    return res, trace


def test_empty_replies_end_the_episode_as_agent_empty(monkeypatch):
    res, trace = _run(monkeypatch, AssistantMessage(role="assistant", content=None))
    assert res["termination"] == "agent_empty"
    assert res["reward"] == 0.0
    assert res["retryable"] is False
    assert [m.content for m in res["messages"]] == [OPENING]     # trajectory kept
    assert trace.records[-1]["kind"] == "early_end"
    assert trace.records[-1]["label"] == "agent_empty"


def test_context_overflow_ends_as_context_window_exceeded(monkeypatch):
    err = llm_exc.ContextWindowExceededError(message="too long", model="m",
                                             llm_provider="hosted_vllm")
    res, _ = _run(monkeypatch, err)
    assert res["termination"] == "context_window_exceeded"
    assert res["retryable"] is False


def test_infrastructure_error_is_marked_retryable(monkeypatch):
    err = llm_exc.APIConnectionError(message="refused", model="m", llm_provider="hosted_vllm")
    res, _ = _run(monkeypatch, err)
    assert res["termination"] == "infrastructure_error"
    assert res["retryable"] is True


def test_close_early_sets_the_tau2_termination_reason(monkeypatch):
    seen = {}
    real = t.close_early

    def spy(orch, exc):
        sim = real(orch, exc)
        seen["reason"] = sim.termination_reason
        return sim

    monkeypatch.setattr(t, "close_early", spy)
    err = llm_exc.ContextWindowExceededError(message="too long", model="m",
                                             llm_provider="hosted_vllm")
    _run(monkeypatch, err)
    assert seen["reason"] == TerminationReason.CONTEXT_WINDOW_EXCEEDED


def test_normal_termination_is_the_plain_tau2_value(monkeypatch):
    # max_steps=1 ends the run right after the agent's reply, before the simulator is called.
    res, _ = _run(monkeypatch, AssistantMessage(role="assistant", content="How can I help?"),
                  max_steps=1)
    assert res["termination"] == "max_steps"
    assert res["retryable"] is False


def _user_fails(monkeypatch, err):
    def broken(*args, **kwargs):
        raise err

    monkeypatch.setattr(user_mod, "generate", broken)
    greeting = AssistantMessage(role="assistant", content="Hi! How can I help you today?")
    return _run(monkeypatch, AssistantMessage(role="assistant", content="unused"), first=greeting)


def test_simulator_connection_error_is_retryable_infra(monkeypatch):
    err = llm_exc.APIConnectionError(message="refused", model="m", llm_provider="hosted_vllm")
    res, _ = _user_fails(monkeypatch, err)
    assert res["termination"] == "infrastructure_error"
    assert res["retryable"] is True


def test_other_simulator_errors_propagate(monkeypatch):
    err = llm_exc.BadRequestError(message="bad request", model="m", llm_provider="hosted_vllm")
    with pytest.raises(llm_exc.BadRequestError):
        _user_fails(monkeypatch, err)
```

- [ ] **Step 2: Run them to verify they fail**

Run: `uv run pytest tests/test_agent_termination.py -q`
Expected: `6 failed, 1 passed`. The failures: `harness.errors.EmptyAgentResponse` / `ContextOverflow` / `InfraError` escape `run_episode`; `AttributeError: module 'harness.tau2_adapter' has no attribute 'close_early'`; `assert 'TerminationReason.MAX_STEPS' == 'max_steps'`; and the simulator's raw `APIConnectionError`. `test_other_simulator_errors_propagate` already passes.

- [ ] **Step 3: Implement in `harness/tau2_adapter.py`**

(a) Replace the τ² imports
```python
from tau2.evaluator.evaluator import EvaluationType
from tau2.orchestrator.orchestrator import Orchestrator
from tau2.runner import build_user, get_tasks, run_simulation
```
with
```python
from tau2.data_model.simulation import TerminationReason
from tau2.evaluator.evaluator import EvaluationType, evaluate_simulation
from tau2.orchestrator.orchestrator import Orchestrator
from tau2.runner import build_user, get_tasks, run_simulation

from harness.errors import AgentTermination, InfraError, classify_llm_error

ORCHESTRATOR_TIMEOUT_S = 1200   # wall clock per episode (spec §6.6)
```

(b) Replace everything from `def run_episode(` to the end of the file with:
```python
def close_early(orch, exc: AgentTermination):
    """Close a τ² run that ended with an exception (spec §6.6, defect 8).

    At the pinned SHA an exception escapes `Orchestrator.run()` before `_finalize()`, so
    τ² builds no SimulationRun. We finalize it here with the mapped TerminationReason, so
    the trajectory up to the failed call is kept and scored like any premature end (τ²'s
    evaluator gives 0.0 to every reason other than agent_stop/user_stop). `_finalize` is
    private τ² API; tests/test_agent_termination.py pins its behaviour.
    """
    orch.done = True
    orch.termination_reason = TerminationReason[exc.reason]
    sim = orch._finalize()
    sim.info = {
        **(sim.info or {}),
        "harness_termination": exc.label,
        "retryable": exc.retryable,
        "error": str(exc)[:2000],
    }
    sim.reward_info = evaluate_simulation(
        simulation=sim,
        task=orch.task,
        evaluation_type=EvaluationType.ENV,
        solo_mode=False,
        domain=orch.environment.get_domain_name(),
    )
    return sim


def run_episode(
    domain,
    task,
    model,
    user_model,
    seed,
    manager,
    trace=None,
    agent_args=None,
    user_args=None,
    max_steps=30,
    timeout=ORCHESTRATOR_TIMEOUT_S,
) -> dict:
    """Hand-wire an Orchestrator with our CompactingAgent and run one episode.

    `termination` is τ²'s reason value (e.g. "user_stop", "max_steps"), or our label when
    the agent ended the episode ("agent_empty", "context_window_exceeded", "agent_error")
    or either endpoint failed ("infrastructure_error", the only `retryable` ending).
    The user simulator's other errors are not the agent's outcome and propagate.
    """
    from harness.agent import CompactingAgent

    env = fresh_environment(domain)
    agent = CompactingAgent(
        tools=env.get_tools(),
        domain_policy=env.get_policy(),
        llm=model,
        llm_args=agent_args or {"temperature": 0.0},
    )
    agent.configure_compaction(manager, trace)
    user = build_user(
        "user_simulator",
        env,
        task,
        llm=user_model,
        llm_args=user_args or {"temperature": 0.7},
    )
    orch = Orchestrator(
        domain=domain,
        agent=agent,
        user=user,
        environment=env,
        task=task,
        max_steps=max_steps,
        seed=seed,
        timeout=timeout,
    )
    try:
        sim = run_simulation(orch, evaluation_type=EvaluationType.ENV)
    except Exception as exc:
        ending = exc if isinstance(exc, AgentTermination) else classify_llm_error(exc)
        if not isinstance(exc, AgentTermination) and not isinstance(ending, InfraError):
            raise
        if trace is not None:
            trace.step(kind="early_end", label=ending.label,
                       retryable=ending.retryable, error=str(exc)[:500])
        sim = close_early(orch, ending)
    info = sim.info or {}
    msgs = sim.messages or []
    return {
        "messages": msgs,
        "agent_writes": extract_agent_writes(msgs, domain),
        "reward": sim.reward_info.reward if sim.reward_info else None,
        "termination": info.get("harness_termination") or sim.termination_reason.value,
        "retryable": bool(info.get("retryable", False)),
    }
```

- [ ] **Step 4: Run the tests and the full suite**

Run: `uv run pytest tests/test_agent_termination.py -q`
Expected: `7 passed`.
Run: `uv run pytest -q`
Expected: all pass. `tests/test_smoke.py::test_norm_termination` still passes: `norm_termination` accepts both the old `"TerminationReason.X"` and the new plain `"x"` form.

- [ ] **Step 5: Commit**

```bash
git add harness/tau2_adapter.py tests/test_agent_termination.py
git commit -m "run_episode: close runs ended by agent endings or endpoint failures, keep the trajectory

Spec §6.6 (defect 8). tau2 at the pinned SHA lets agent exceptions escape
Orchestrator.run() with no SimulationRun; close_early finalizes it with the mapped
TerminationReason (CONTEXT_WINDOW_EXCEEDED, INFRASTRUCTURE_ERROR, AGENT_ERROR) and
records our label and retryable flag in sim.info. Termination is now the plain value
(e.g. agent_stop). Orchestrator wall-clock timeout 1200 s.

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

### Task A6 (merge note: B4 later edits the same `RunConfig` and `tests/test_config.py`; match edits by content, not line numbers): Agent completion cap `max_tokens = 2048` (defect 8, limits)

**Files:**
- Modify: `harness/config.py` (two lines), `tests/test_config.py`

- [ ] **Step 1: Write the failing test**

Append to `tests/test_config.py`:
```python


def test_agent_output_is_capped_at_2048_tokens():
    # spec §6.6; the simulator keeps the provider default.
    agent, user = llm_args(RunConfig())
    assert agent["max_tokens"] == 2048
    assert "max_tokens" not in user
    assert llm_args(RunConfig(agent_max_tokens=512))[0]["max_tokens"] == 512
```

- [ ] **Step 2: Run it to verify it fails**

Run: `uv run pytest tests/test_config.py -q`
Expected: `1 failed, 5 passed` with `KeyError: 'max_tokens'`.

- [ ] **Step 3: Implement** (exact lines, for merging with the other parts' `RunConfig` changes)

In `RunConfig`, directly below `    timeout: int = 300                  # seconds per LLM request`, add:
```python
    agent_max_tokens: int = 2048        # agent completion cap (spec §6.6)
```
In `llm_args`, replace
```python
    agent = {"temperature": AGENT_TEMPERATURE, **common}
```
with
```python
    agent = {"temperature": AGENT_TEMPERATURE, "max_tokens": cfg.agent_max_tokens, **common}
```
In `tests/test_config.py::test_llm_args_wires_endpoints_and_temperatures`, replace
```python
    assert agent == {
        "temperature": 0.0, "num_retries": 5, "timeout": 60, "api_base": "http://a:8000/v1"
    }
```
with
```python
    assert agent == {
        "temperature": 0.0, "max_tokens": 2048, "num_retries": 5, "timeout": 60,
        "api_base": "http://a:8000/v1",
    }
```
The per-request timeout (300 s) is already `RunConfig.timeout`, passed to LiteLLM by `llm_args`.

- [ ] **Step 4: Run the tests**

Run: `uv run pytest tests/test_config.py -q`
Expected: `6 passed`.

- [ ] **Step 5: Commit**

```bash
git add harness/config.py tests/test_config.py
git commit -m "Cap agent completions at 2048 tokens (spec §6.6)

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```


---

## Phase 3: domains, task list, gold replay (defect 4)

### Task C1: Airline write tools, tool types, loud reads

**Files:**
- Modify: `harness/tau2_adapter.py` (the `WRITE_TOOLS` block; `read_tool_output`)
- Test: `tests/test_adapter_tools.py`

- [ ] **Step 1: Write the failing test**

`tests/test_adapter_tools.py`:
```python
"""tau2_adapter knows both domains' WRITE tools, and reads that fail raise."""
import pytest

pytest.importorskip("tau2")

from harness import tau2_adapter as t  # noqa: E402


@pytest.mark.parametrize("domain", ["airline", "retail"])
def test_write_tools_match_tau2_tool_types(domain):
    env = t.fresh_environment(domain)
    from_tau2 = {name for name in env.tools.tools if t.tool_type(env, name) == "write"}
    assert t.WRITE_TOOLS[domain] == from_tau2


def test_airline_gold_writes():
    task = t.load_task("airline", "7")
    names = [w["name"] for w in t.gold_writes(task, "airline")]
    assert names and set(names) <= t.WRITE_TOOLS["airline"]


def test_tool_type_of_reads():
    env = t.fresh_environment("retail")
    assert t.tool_type(env, "get_order_details") == "read"
    assert t.tool_type(env, "cancel_pending_order") == "write"


def test_failing_read_raises():
    env = t.fresh_environment("retail")
    with pytest.raises(ValueError, match="Order not found"):
        t.read_tool_output(env, "get_order_details", {"order_id": "#9502126"})
```

- [ ] **Step 2: Run it to verify it fails**

Run: `uv run pytest tests/test_adapter_tools.py -v`
Expected: 5 FAIL — `AttributeError: module 'harness.tau2_adapter' has no attribute 'tool_type'` (3 tests), `KeyError: 'airline'` (`test_airline_gold_writes`), and `Failed: DID NOT RAISE <class 'ValueError'>` (`test_failing_read_raises`).

- [ ] **Step 3: Implement**

In `harness/tau2_adapter.py`, replace the comment `# Retail WRITE tools (verified ...)` and the whole `WRITE_TOOLS = {...}` dict with:
```python
# WRITE tools per domain, copied from @is_tool(ToolType.WRITE) in
# tau2/domains/{airline,retail}/tools.py. tests/test_adapter_tools.py checks them against τ².
WRITE_TOOLS = {
    "airline": {
        "book_reservation",
        "cancel_reservation",
        "send_certificate",
        "update_reservation_baggages",
        "update_reservation_flights",
        "update_reservation_passengers",
    },
    "retail": {
        "cancel_pending_order",
        "exchange_delivered_order_items",
        "modify_pending_order_address",
        "modify_pending_order_items",
        "modify_pending_order_payment",
        "modify_user_address",
        "return_delivered_order_items",
    },
}
```
Replace the existing `read_tool_output` function with:
```python
def tool_type(env, name: str) -> str:
    """τ²'s ToolType of an agent tool, as a string: "read", "write", "think" or "generic"."""
    return env.tools.tool_type(name).value


def read_tool_output(env, name: str, arguments: dict) -> str:
    """Serialized output of a READ tool on the current env (JSON string).

    Raises ValueError if the call errors, so a preload can never contain an error message.
    """
    tc = ToolCall(id=f"read_{name}", name=name, arguments=arguments, requestor="assistant")
    msg = env.get_response(tc)
    if msg.error:
        raise ValueError(f"{name}({arguments}) failed: {msg.content}")
    return msg.content
```

- [ ] **Step 4: Run the tests**

Run: `uv run pytest tests/test_adapter_tools.py -v && uv run pytest -q`
Expected: 5 passed, then the whole suite passes. Only `build_preload` and `assert_preload_matches` call `read_tool_output`, and the retail preload never reads a missing record.

- [ ] **Step 5: Commit**

```bash
git add harness/tau2_adapter.py tests/test_adapter_tools.py
git commit -m "tau2_adapter: airline write tools, tool_type, reads that fail raise

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

### Task C2: The study's task list (`task_ids`, `EXCLUDED_GOLD`, `NOOP_GOLD`)

**Files:**
- Modify: `harness/episode.py` (insert after `GREETING = ...`)
- Modify: `docs/DEVIATIONS.md` (entry C-b)
- Test: `tests/test_task_ids.py`

- [ ] **Step 1: Write the failing test**

`tests/test_task_ids.py`:
```python
"""The study's task list (spec §6.5, FP2 §2.2): 26 airline + 103 retail tasks,
49 + 174 effective gold writes. Pinned so τ² data drift fails loudly."""
import pytest

pytest.importorskip("tau2")

from harness import tau2_adapter as t  # noqa: E402
from harness.episode import (  # noqa: E402
    EXCLUDED_GOLD, NOOP_GOLD, effective_gold_writes, excluded_tools, noop_tools, task_ids,
)

AIRLINE = ["7", "8", "11", "12", "14", "15", "16", "17", "18", "19", "20", "21", "22",
           "23", "24", "25", "29", "30", "32", "33", "35", "37", "39", "40", "42", "44"]
RETAIL_WITHOUT_WRITES = {10, 12, 24, 25, 50, 57, 62, 65, 67, 68}
RETAIL = [str(i) for i in range(114) if i not in RETAIL_WITHOUT_WRITES | {105}]


def test_airline_task_list():
    assert task_ids("airline") == AIRLINE


def test_retail_task_list():
    ids = task_ids("retail")
    assert ids == RETAIL
    assert len(ids) == 103 and "105" not in ids and "64" in ids


@pytest.mark.parametrize("domain,n", [("airline", 49), ("retail", 174)])
def test_effective_write_counts(domain, n):
    total = sum(len(effective_gold_writes(domain, t.load_task(domain, tid)))
                for tid in task_ids(domain))
    assert total == n


def test_exclusions():
    assert excluded_tools("retail", "105") == t.WRITE_TOOLS["retail"]
    assert excluded_tools("retail", "64") == {"exchange_delivered_order_items"}
    assert excluded_tools("retail", "0") == set()
    names = [w["name"] for w in effective_gold_writes("retail", t.load_task("retail", "64"))]
    assert names == ["modify_pending_order_items"]
    assert noop_tools("retail", 110) == {"modify_user_address"}
    assert all(reason for reason in {**EXCLUDED_GOLD, **NOOP_GOLD}.values())
```

- [ ] **Step 2: Run it to verify it fails**

Run: `uv run pytest tests/test_task_ids.py -v`
Expected: collection ERROR, `ImportError: cannot import name 'EXCLUDED_GOLD' from 'harness.episode'`.

- [ ] **Step 3: Implement**

In `harness/episode.py`, directly after the line `GREETING = "Hi, thank you for calling our support line. How can I help you today?"`, insert:
```python
# Gold writes that fail even under gold replay (FP2 §2.2), keyed (domain, task id, tool);
# "*" means every write of the task. Preflight checks that each one really errors.
EXCLUDED_GOLD = {
    ("retail", "105", "*"):
        "exchange paid by gift_card_7245904 fails: insufficient gift card balance",
    ("retail", "64", "exchange_delivered_order_items"):
        "order #W7464385 is pending, so the exchange fails; modify_pending_order_items stays",
}

# Gold writes that succeed but leave the DB unchanged. They stay effective writes;
# preflight checks they succeed and change nothing (docs/DEVIATIONS.md).
NOOP_GOLD = {
    ("retail", "110", "modify_user_address"):
        "sets the default address the user already has (760 Elm Avenue, Houston TX 77034)",
}


def _listed_tools(table: dict, domain: str, task_id) -> set[str]:
    names = {tool for (d, tid, tool) in table if d == domain and tid == str(task_id)}
    return set(t.WRITE_TOOLS[domain]) if "*" in names else names


def excluded_tools(domain: str, task_id) -> set[str]:
    """Write tools whose gold calls in this task are excluded (they error under replay)."""
    return _listed_tools(EXCLUDED_GOLD, domain, task_id)


def noop_tools(domain: str, task_id) -> set[str]:
    """Write tools whose gold calls in this task succeed without changing the DB."""
    return _listed_tools(NOOP_GOLD, domain, task_id)


def effective_gold_writes(domain: str, task) -> list[dict]:
    """The task's gold writes minus EXCLUDED_GOLD, in gold order."""
    excluded = excluded_tools(domain, task.id)
    return [w for w in t.gold_writes(task, domain) if w["name"] not in excluded]


def study_tasks(domain: str) -> list:
    """τ² task objects with at least one effective gold write, in τ² order (FP2 §2.2)."""
    return [task for task in t.all_tasks(domain) if effective_gold_writes(domain, task)]


def task_ids(domain: str) -> list[str]:
    """The study's task ids: 26 airline, 103 retail (spec §6.5)."""
    return [str(task.id) for task in study_tasks(domain)]
```
Append entry **C-b** from "DEVIATIONS.md entries" below to `docs/DEVIATIONS.md`, numbered after the last entry.

- [ ] **Step 4: Run the tests**

Run: `uv run pytest tests/test_task_ids.py -v`
Expected: 5 passed.

- [ ] **Step 5: Commit**

```bash
git add harness/episode.py tests/test_task_ids.py docs/DEVIATIONS.md
git commit -m "Study task list: 26 airline + 103 retail tasks, EXCLUDED_GOLD, NOOP_GOLD for retail 110

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

### Task C3: Airline preload, per-order retail preload, resolver

**Files:**
- Modify: `harness/episode.py` (module docstring; replace `_resolve_user_id`, `build_preload`, `assert_preload_matches`, `select_tasks`)
- Modify: `docs/DEVIATIONS.md` (entry C-a)
- Rewrite: `tests/test_episode_preload.py`

- [ ] **Step 1: Write the failing test**

Replace `tests/test_episode_preload.py` with:
```python
"""Account preloads (FP2 §2.2, spec §6.5): airline = profile + every reservation;
retail = profile + each order followed by that order's products (deduplicated within
the order). READ tools only, no identity lookups, outputs equal the live reads.
Read-only, no LLM calls."""
import pytest

pytest.importorskip("tau2")

from tau2.data_model.message import AssistantMessage, ToolCall, ToolMessage  # noqa: E402

from harness import tau2_adapter as t  # noqa: E402
from harness.episode import (  # noqa: E402
    GREETING, _resolve_user_id, assert_preload_matches, build_preload, select_tasks, task_ids,
)


def _calls(preload):
    return [(m.tool_calls[0].name, m.tool_calls[0].arguments)
            for m in preload if isinstance(m, AssistantMessage) and m.tool_calls]


def test_retail_preload_matches_live_reads():
    task = t.load_task("retail", "0")
    env = t.fresh_environment("retail")
    preload = build_preload("retail", task, env)
    assert_preload_matches(preload, t.fresh_environment("retail"))  # raises on any mismatch
    assert any(isinstance(m, ToolMessage) for m in preload)
    assert preload[-1].content == GREETING and not preload[-1].tool_calls


def test_airline_preload_is_profile_then_every_reservation():
    task = t.load_task("airline", "7")          # gold names reservations only, no user_id
    env = t.fresh_environment("airline")
    preload = build_preload("airline", task, env)
    assert_preload_matches(preload, t.fresh_environment("airline"))
    user = t.read_tool_object(env, "get_user_details", user_id="daiki_muller_1116")
    assert _calls(preload) == [("get_user_details", {"user_id": "daiki_muller_1116"})] + [
        ("get_reservation_details", {"reservation_id": r}) for r in user.reservations]
    assert preload[-1].content == GREETING


def test_retail_products_follow_each_order_once_per_order():
    # sofia_hernandez_5364 has a product in two orders and a product twice in one order.
    task = t.load_task("retail", "23")
    env = t.fresh_environment("retail")
    calls = _calls(build_preload("retail", task, env))
    assert calls[0] == ("get_user_details", {"user_id": "sofia_hernandez_5364"})
    user = t.read_tool_object(env, "get_user_details", user_id="sofia_hernandez_5364")
    expected = [calls[0]]
    for order_id in user.orders:
        expected.append(("get_order_details", {"order_id": order_id}))
        items = t.read_tool_object(env, "get_order_details", order_id=order_id).items
        expected += [("get_product_details", {"product_id": p})
                     for p in dict.fromkeys(i.product_id for i in items)]
    assert calls == expected
    products = [a["product_id"] for name, a in calls if name == "get_product_details"]
    assert len(products) > len(set(products))      # repeated across orders, by design


def test_no_identity_lookups_in_any_preload():
    for domain in ("airline", "retail"):
        for tid in task_ids(domain)[:5]:
            names = {n for n, _ in _calls(build_preload(domain, t.load_task(domain, tid),
                                                        t.fresh_environment(domain)))}
            assert not names & {"find_user_id_by_name_zip", "find_user_id_by_email"}


def test_resolver_skips_orders_that_do_not_exist():
    env = t.fresh_environment("retail")
    for tid in ("46", "47"):                     # gold looks up #9502126, which doesn't exist
        assert _resolve_user_id(t.load_task("retail", tid), env) == "daiki_johnson_9523"


@pytest.mark.parametrize("domain", ["airline", "retail"])
def test_every_study_task_resolves(domain):
    env = t.fresh_environment(domain)
    for tid in task_ids(domain):
        assert _resolve_user_id(t.load_task(domain, tid), env)


def test_preload_with_a_write_call_is_rejected():
    env = t.fresh_environment("retail")
    args = {"order_id": "#W2378156", "reason": "no longer needed"}
    bad = [AssistantMessage(role="assistant", content=None, tool_calls=[
               ToolCall(id="pre_1", name="cancel_pending_order", arguments=args,
                        requestor="assistant")]),
           ToolMessage(id="pre_1", role="tool", content="{}", requestor="assistant")]
    with pytest.raises(AssertionError, match="not READ"):
        assert_preload_matches(bad, env)


def test_select_tasks_without_user_filter_is_the_study_list():
    assert select_tasks("retail", 500, distinct_users=False) == task_ids("retail")
```

- [ ] **Step 2: Run it to verify it fails**

Run: `uv run pytest tests/test_episode_preload.py -v`
Expected: 8 FAIL, 1 pass (`test_retail_preload_matches_live_reads`). The failures:
- `AssertionError: preload builder is retail-only for FP3` (airline tests)
- the retail call-list comparison fails, because today's code dedups products across orders
- `ValueError: Order not found` (the resolver tests on retail 46)
- the `select_tasks` list comparison fails, because the old version silently skips 46/47 and includes 105
- `ValueError: cannot resolve user_id for task 7` (airline)
- `ValueError: cancel_pending_order(...) failed` instead of `not READ`

- [ ] **Step 3: Implement**

In `harness/episode.py`, replace the module docstring with:
```python
"""Study tasks, account preloads and the single-episode runner (FP2 §2.2, spec §6.5).

The preload is a scripted prefix of READ-only lookups injected via
`task.initial_state.message_history`, ending with an agent greeting:
  airline: the user's profile, then every reservation;
  retail:  the profile, then each order followed by that order's product details.
Every preloaded output equals the live read-tool output on the initial DB (asserted).
The study uses every task with an effective gold write (task_ids); EXCLUDED_GOLD lists
the gold writes that fail even under gold replay.
"""
```
Replace everything from `def _resolve_user_id` up to (not including) `def budget_B` with:
```python
# Per domain: the gold-action argument naming the customer's record, and the READ tool
# whose result carries that record's user_id (spec §6.5 "finding the customer").
RECORD_OWNER = {
    "airline": ("reservation_id", "get_reservation_details"),
    "retail": ("order_id", "get_order_details"),
}
# Identity lookups stay live (FP2 §2.2): never in a preload.
IDENTITY_LOOKUPS = {"find_user_id_by_name_zip", "find_user_id_by_email"}


def _resolve_user_id(task, env) -> str:
    """The task's customer, from its gold actions. All sources must agree:

    1. any `user_id` argument;
    2. the owner of every reservation (airline) or order (retail) named in an argument.
       Lookups that fail are skipped: retail 46 and 47 deliberately name orders that
       don't exist;
    3. only if 1-2 found nothing: a gold find_user_id_by_* lookup (retail).
    """
    key, owner_tool = RECORD_OWNER[env.get_domain_name()]
    actions = (task.evaluation_criteria.actions if task.evaluation_criteria else None) or []
    found = set()
    for a in actions:
        args = a.arguments or {}
        if "user_id" in args:
            found.add(args["user_id"])
        if key in args:
            try:
                found.add(t.read_tool_object(env, owner_tool, **{key: args[key]}).user_id)
            except ValueError:
                pass
    if not found:
        for a in actions:
            if a.name in IDENTITY_LOOKUPS:
                try:
                    found.add(t.read_tool_object(env, a.name, **a.arguments))
                except ValueError:
                    pass
    if len(found) != 1:
        raise ValueError(f"task {task.id}: expected one user_id, found {sorted(found)}")
    return found.pop()


def preload_calls(domain: str, user_id: str, env) -> list[tuple[str, dict]]:
    """The preload's READ calls, in order (FP2 §2.2, spec §6.5).

    airline: the profile, then every reservation, in profile order.
    retail:  the profile, then each order followed by the details of that order's
             products, each product once per order (a product in two orders is
             fetched after each of them).
    """
    user = t.read_tool_object(env, "get_user_details", user_id=user_id)
    calls = [("get_user_details", {"user_id": user_id})]
    if domain == "airline":
        calls += [("get_reservation_details", {"reservation_id": r}) for r in user.reservations]
    elif domain == "retail":
        for order_id in user.orders:
            calls.append(("get_order_details", {"order_id": order_id}))
            order = t.read_tool_object(env, "get_order_details", order_id=order_id)
            for product_id in dict.fromkeys(item.product_id for item in order.items):
                calls.append(("get_product_details", {"product_id": product_id}))
    else:
        raise ValueError(f"no preload recipe for domain {domain!r}")
    return calls


def build_preload(domain: str, task, env) -> list:
    """Scripted prefix: one READ call + its output per assistant turn, then the greeting."""
    user_id = _resolve_user_id(task, env)
    msgs: list = []
    for n, (name, args) in enumerate(preload_calls(domain, user_id, env), start=1):
        call_id = f"pre_{n}"
        msgs += [
            AssistantMessage(
                role="assistant",
                content=None,
                tool_calls=[ToolCall(id=call_id, name=name, arguments=args, requestor="assistant")],
            ),
            ToolMessage(id=call_id, role="tool", content=t.read_tool_output(env, name, args),
                        requestor="assistant"),
        ]
    msgs.append(AssistantMessage(role="assistant", content=GREETING))
    return msgs


def assert_preload_matches(preload: list, env) -> None:
    """Every preloaded call is a READ tool other than an identity lookup, and its output
    equals the live output on `env`, which must hold the initial DB. Raises AssertionError."""
    for i, m in enumerate(preload):
        if isinstance(m, AssistantMessage) and m.tool_calls:
            for call in m.tool_calls:
                assert t.tool_type(env, call.name) == "read", f"preload {i}: {call.name} is not READ"
                assert call.name not in IDENTITY_LOOKUPS, f"preload {i}: identity lookup {call.name}"
        if isinstance(m, ToolMessage):
            call = preload[i - 1].tool_calls[0]
            live = t.read_tool_output(env, call.name, call.arguments)
            assert m.content == live, f"preload mismatch at {i}: {call.name}"
```
Replace `select_tasks` (end of file) with:
```python
def select_tasks(domain: str, n: int, distinct_users: bool = True) -> list[str]:
    """First n study tasks (task_ids order).

    With distinct_users=True, at most one task per customer, so a small sample spans
    different account sizes (and therefore different budgets B).
    """
    env = t.fresh_environment(domain)
    chosen, seen_users = [], set()
    for task in study_tasks(domain):
        uid = _resolve_user_id(task, env)
        if distinct_users and uid in seen_users:
            continue
        seen_users.add(uid)
        chosen.append(str(task.id))
        if len(chosen) >= n:
            break
    return chosen
```
`run_one` needs no change: it already calls `build_preload(cfg.domain, ...)` and `assert_preload_matches`, and `extract_agent_writes` now finds `WRITE_TOOLS["airline"]`.

Append entry **C-a** from "DEVIATIONS.md entries" below to `docs/DEVIATIONS.md`.

- [ ] **Step 4: Run the tests**

Run: `uv run pytest tests/test_episode_preload.py tests/test_task_ids.py tests/test_select_tasks.py tests/test_smoke.py tests/test_episode_wiring.py -v`
Expected: all pass (`test_episode_preload.py`: 9 passed, ≈1 s).

- [ ] **Step 5: Commit**

```bash
git add harness/episode.py tests/test_episode_preload.py docs/DEVIATIONS.md
git commit -m "Airline preload, per-order retail preload, resolver for reservation-only tasks

Retail products are now deduplicated within each order (FP2 §2.2), not across orders.
The resolver checks all gold-action sources agree and skips missing records (retail 46, 47).

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

### Task C4: Gold replay that fails loudly (defect 4)

**Files:**
- Modify: `harness/tau2_adapter.py` (new section above `# Bridge: tau2 Message objects ...`)
- Test: `tests/test_gold_replay.py`

- [ ] **Step 1: Write the failing test**

`tests/test_gold_replay.py`:
```python
"""Defect 4: τ²'s evaluator swallows gold-action exceptions, so a gold replay can score
1.0 even when a gold write fails. Our replay (tau2_adapter.replay_gold) fails loudly.
Read-only τ², no LLM calls."""
import pytest

pytest.importorskip("tau2")

from harness import tau2_adapter as t  # noqa: E402
from harness.episode import build_preload, excluded_tools, noop_tools  # noqa: E402


def _preload(domain, tid):
    return build_preload(domain, t.load_task(domain, tid), t.fresh_environment(domain))


def test_tau2_scores_a_do_nothing_trajectory_1_on_task_105():
    """Documents the defect: 105's only gold write fails, so doing nothing 'succeeds'."""
    task = t.load_task("retail", "105")
    pre = _preload("retail", "105")
    assert t.env_reward("retail", task, pre, pre) == 1.0


def test_replay_raises_when_a_gold_write_fails():
    task = t.load_task("retail", "105")
    with pytest.raises(t.GoldReplayError, match="Insufficient gift card balance"):
        t.replay_gold("retail", task, _preload("retail", "105"))


def test_replay_accepts_listed_exclusions_and_noops():
    task = t.load_task("retail", "64")
    out = t.replay_gold("retail", task, _preload("retail", "64"),
                        expect_error=excluded_tools("retail", "64"))
    assert [(w["name"], w["error"], w["changed"]) for w in out["writes"]] == [
        ("exchange_delivered_order_items", True, False),
        ("modify_pending_order_items", False, True)]
    with pytest.raises(t.GoldReplayError, match="modify_user_address"):
        t.replay_gold("retail", t.load_task("retail", "110"), _preload("retail", "110"))
    t.replay_gold("retail", t.load_task("retail", "110"), _preload("retail", "110"),
                  expect_noop=noop_tools("retail", "110"))


def test_replay_raises_when_an_excluded_write_succeeds():
    task = t.load_task("retail", "0")
    with pytest.raises(t.GoldReplayError, match="expected an error"):
        t.replay_gold("retail", task, _preload("retail", "0"),
                      expect_error={t.gold_writes(task, "retail")[0]["name"]})


@pytest.mark.parametrize("domain,tid", [("airline", "7"), ("airline", "8"), ("retail", "64")])
def test_gold_trajectory_scores_1_and_preload_alone_scores_0(domain, tid):
    task = t.load_task(domain, tid)
    pre = _preload(domain, tid)
    out = t.replay_gold(domain, task, pre, expect_error=excluded_tools(domain, tid))
    assert out["trajectory"][:len(pre)] == pre
    assert t.env_reward(domain, task, out["trajectory"], pre) == 1.0
    assert t.env_reward(domain, task, pre, pre) == 0.0
```

- [ ] **Step 2: Run it to verify it fails**

Run: `uv run pytest tests/test_gold_replay.py -v`
Expected: 7 FAIL, with `AttributeError: module 'harness.tau2_adapter' has no attribute 'env_reward'` / `'GoldReplayError'` / `'replay_gold'`.

- [ ] **Step 3: Implement**

In `harness/tau2_adapter.py`, insert directly above the `# ----...` line that precedes `# Bridge: tau2 Message objects <-> OpenAI dicts`:
```python
# --------------------------------------------------------------------------- #
# Gold replay that fails loudly (defect 4)
# --------------------------------------------------------------------------- #
class GoldReplayError(AssertionError):
    """A gold write did not behave as the study assumes (spec §4 defect 4, §6.5)."""


def replay_gold(domain: str, task, prefix: list, expect_error=frozenset(),
                expect_noop=frozenset()) -> dict:
    """Replay the task's gold actions, in order, on a fresh env after `prefix` (the preload).

    τ²'s evaluator (evaluator_env.py:104-113) logs and swallows gold-action exceptions,
    so a gold write that fails leaves both DBs unchanged and the episode still scores 1.0.
    This replay raises GoldReplayError instead, listing every gold write where:
      - a write not named in expect_error/expect_noop errors or leaves the DB hash unchanged;
      - a write named in expect_noop errors or changes the DB hash;
      - a write named in expect_error succeeds or changes the DB hash.
    Gold reads are replayed into the trajectory but not checked: some fail on purpose
    (retail 46 looks up an order that doesn't exist).

    Returns {"trajectory": prefix + one call/result pair per gold action,
             "writes": [{"index", "name", "arguments", "error", "changed", "content"}]}.
    """
    init = task.initial_state
    env = fresh_environment(domain)
    env.set_state(
        initialization_data=init.initialization_data if init else None,
        initialization_actions=init.initialization_actions if init else None,
        message_history=list(prefix),
    )
    actions = (task.evaluation_criteria.actions if task.evaluation_criteria else None) or []
    trajectory, writes, problems = list(prefix), [], []
    for i, a in enumerate(actions):
        call = ToolCall(id=f"gold_{i}", name=a.name, arguments=a.arguments, requestor=a.requestor)
        before = env.get_db_hash()
        result = env.get_response(call)
        changed = env.get_db_hash() != before
        trajectory += [AssistantMessage(role="assistant", content=None, tool_calls=[call]), result]
        if a.name not in WRITE_TOOLS[domain]:
            continue
        writes.append({"index": i, "name": a.name, "arguments": a.arguments,
                       "error": result.error, "changed": changed, "content": result.content})
        if a.name in expect_error:
            ok, want = result.error and not changed, "an error and no DB change"
        elif a.name in expect_noop:
            ok, want = not result.error and not changed, "success and no DB change"
        else:
            ok, want = not result.error and changed, "success and a DB change"
        if not ok:
            problems.append(f"{domain} task {task.id} gold action {i} {a.name}: expected {want}, "
                            f"got error={result.error} changed={changed}: {result.content[:200]}")
    if problems:
        raise GoldReplayError("\n".join(problems))
    return {"trajectory": trajectory, "writes": writes}


def env_reward(domain: str, task, trajectory: list, prefix: list) -> float:
    """τ²'s DB + env-assertion reward for `trajectory`, with `prefix` as the task's initial
    message history and strict replay (the same evaluator the episodes use)."""
    from tau2.data_model.tasks import InitialState
    from tau2.evaluator.evaluator_env import EnvironmentEvaluator

    scored = task.model_copy(deep=True)
    if scored.initial_state is None:
        scored.initial_state = InitialState(message_history=list(prefix))
    else:
        scored.initial_state.message_history = list(prefix)
    info = EnvironmentEvaluator.calculate_reward(
        environment_constructor=registry.get_env_constructor(domain),
        task=scored,
        full_trajectory=list(trajectory),
        strict_replay=True,
    )
    return info.reward
```

- [ ] **Step 4: Run the tests**

Run: `uv run pytest tests/test_gold_replay.py -v`
Expected: 7 passed (≈3 s). `test_tau2_scores_a_do_nothing_trajectory_1_on_task_105` passes because it *documents* the defect: τ²'s evaluator still gives 1.0 to an agent that does nothing on task 105.

- [ ] **Step 5: Commit**

```bash
git add harness/tau2_adapter.py tests/test_gold_replay.py
git commit -m "Gold replay that raises on failing gold writes; env_reward helper (defect 4)

tau2's evaluator logs and swallows gold-action exceptions (evaluator_env.py:104-113),
so retail 105 scores 1.0 for an agent that does nothing. replay_gold checks every gold
write's error flag and DB-hash change instead. tau2bench/ is not modified.

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```


---

## Phase 4: budgets and `run_one` (defect 5)

### Task B2: Budgets core: reference trials, D_ref, B, targets, step cap

**Files:**
- Create: `harness/budgets.py`, `tests/test_budgets.py`

- [ ] **Step 1: Write the failing tests**

`tests/test_budgets.py`:
```python
"""Frozen budgets (spec §6.2, defect 5) and the step cap (spec §6.6). τ² clone, no LLM."""
import json

import pytest

pytest.importorskip("tau2")

from tau2.data_model.message import AssistantMessage, ToolCall, ToolMessage, UserMessage  # noqa: E402

from harness import budgets, tokens  # noqa: E402
from harness import tau2_adapter as t  # noqa: E402


@pytest.fixture(autouse=True)
def _default_tokenizer():
    tokens.reset()
    yield
    tokens.reset()


def A(text=None, calls=()):
    tcs = [ToolCall(id=i, name=n, arguments=a, requestor="assistant") for i, n, a in calls] or None
    return AssistantMessage(role="assistant", content=text, tool_calls=tcs)


def R(cid, text):
    return ToolMessage(id=cid, role="tool", content=text, requestor="assistant")


def U(text):
    return UserMessage(role="user", content=text)


PRE = [A(calls=[("p1", "get_user_details", {"user_id": "u1"})]), R("p1", "{profile}"),
       A(calls=[("p2", "get_order_details", {"order_id": "#W1"})]), R("p2", "{order W1}"),
       A("Hi, how can I help?")]
TRIAL = [
    A("Hi! How can I help you today?"),                                  # τ²'s greeting: not dialogue
    U("I want to return order #W1. My user id is u1."),
    A(calls=[("c1", "get_user_details", {"user_id": "u1"})]),             # re-fetch: dropped
    R("c1", "{profile}"),
    A("Checking both.", calls=[("c2", "get_order_details", {"order_id": "#W1"}),   # re-fetch
                               ("c3", "get_order_details", {"order_id": "#W9"})]),  # new record
    R("c2", "{order W1}"), R("c3", "{order W9}"),
    U("###STOP###"),
]


def test_live_dialogue_drops_greeting_and_refetches():
    calls = budgets.preload_calls(budgets.strip_idx(t.to_dicts(PRE)))
    live = budgets.live_dialogue(TRIAL, calls)
    assert [m["role"] for m in live] == ["user", "assistant", "tool", "user"]
    assert live[1]["content"] == "Checking both."
    assert [tc["id"] for tc in live[1]["tool_calls"]] == ["c3"]
    assert live[2]["tool_call_id"] == "c3"
    raw = budgets.live_dialogue(TRIAL, calls, drop_refetch=False)
    assert len(raw) == len(TRIAL) - 1


def test_step_count_matches_tau2_orchestrator():
    # user, call, result, call, 2 results (one step), stop = 6 steps after the greeting
    assert budgets.step_count(TRIAL) == 6


def test_p99_cap_rounds_up_and_adds_one():
    steps = list(range(1, 101))            # p99 (inclusive) = 99.01
    cap = budgets.p99_cap(steps)
    assert cap["p99"] == 99.01 and cap["max_steps"] == 101


def test_task_record_for_retail_task_0():
    row = budgets.task_record("retail", "0")
    assert row["B"] == row["P"] + int(0.25 * row["D_ref"])
    assert row["targets"] == {"0.3": int(0.3 * row["B"]), "0.5": int(0.5 * row["B"]), "0.7": int(0.7 * row["B"])}
    assert len(row["D_trials"]) == 4 and row["D_ref"] == int(sorted(row["D_trials"])[1] / 2 + sorted(row["D_trials"])[2] / 2)
    assert row["P"] > 1000 and 0 < row["D_ref"] < 10_000
    assert len(row["steps_trials"]) == 4 and len(row["preload_sha256"]) == 64


def test_d_ref_is_the_records_value():
    assert budgets.d_ref("retail", "0") == budgets.task_record("retail", "0")["D_ref"]


def test_build_load_and_lookup(tmp_path):
    b = budgets.build_budgets({"retail": ["0", "1"]}, "cl100k")
    h = b["header"]
    assert h["tokenizer_sha256"] == tokens.tokenizer_sha256()
    assert (h["factor"], h["rs"], h["preload_mode"]) == (0.25, [0.3, 0.5, 0.7], "per_order")
    assert h["tau2_sha"] == "96a3ef92329baf908ffe9dfe188cea34e8701d2a"
    assert h["steps"]["n"] == 8 and h["max_steps"] == h["steps"]["max_steps"]
    p = tmp_path / "b.json"
    p.write_text(json.dumps(b))
    tb = budgets.task_budget(budgets.load_budgets(p), "retail", "1")
    assert set(tb) == {"P", "D_ref", "B", "targets"}
    assert tb["B"] == b["tasks"]["retail"]["1"]["B"]


def test_budgets_depend_on_the_tokenizer(tmp_path):
    from tests.test_tokens import _tiny_tokenizer

    cl = budgets.task_record("retail", "0")["P"]
    tokens.configure(str(_tiny_tokenizer(tmp_path / "qwen3-tiny" / "tokenizer.json")))
    assert budgets.task_record("retail", "0")["P"] != cl
```

- [ ] **Step 2: Run them to verify they fail**

Run: `uv run pytest tests/test_budgets.py -v`
Expected: collection error `ImportError: cannot import name 'budgets' from 'harness'`.

- [ ] **Step 3: Implement**

`harness/budgets.py` (Tasks B4 and B5 append `episode_budget` and the CLI; the `argparse` and
`sys` imports are for B5):
```python
"""Frozen per-task trigger budgets and the step cap (FP2 §2.4; spec §6.2, §6.6; defect 5).

Inputs:  τ²'s gpt-4.1 reference trajectories (4 trials per task) in the pinned clone, each
         task's account preload (episode.build_preload), and the configured tokenizer.
Output:  budgets/<model-slug>.json = {"header": {...}, "tasks": {domain: {task_id: row}}}.

Definitions (all counts are history tokens, tokens.count_tokens; the pinned prompt is never counted):
  P       the preload: profile, records, and the closing greeting.
  D       one reference trial's live dialogue: every message after τ²'s greeting, with
          re-fetches of preloaded records removed. A re-fetch is a tool call whose name and
          arguments equal a preloaded call; it is cut from its assistant message, its result
          is dropped, and an assistant message left with no text and no calls is dropped.
  D_ref   int(median of D over the task's 4 trials).
  B       P + int(FACTOR * D_ref).        target(r) = int(r * B) for r in RS.
  steps   τ² orchestrator steps of a raw reference trial: one per message after the
          greeting; the results of one assistant message count as one step.
  max_steps  ceil(p99 of steps over the study's trials) + 1. τ² ends an episode as
          MAX_STEPS once step_count reaches max_steps, even on the user's final stop
          message, so the +1 lets a p99-length trajectory end normally.

CLI:  python -m harness.budgets --tokenizer qwen3.5-9b [--out budgets/qwen3.5-9b.json]
"""
import argparse
import functools
import hashlib
import json
import math
import statistics
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

from harness import tau2_adapter as t
from harness import tokens
from harness.config import TAU2_SHA

FACTOR = 0.25
RS = (0.3, 0.5, 0.7)
DOMAINS = ("airline", "retail")
PRELOAD_MODE = "per_order"          # what episode.build_preload builds (spec §6.5)
DIALOGUE_VARIANT = "no_refetch"
REFERENCE_AGENT = "gpt-4.1-2025-04-14"
SCHEMA = 1
ROOT = Path(__file__).resolve().parents[1]


class BudgetMismatch(RuntimeError):
    """The budgets file was built with another tokenizer or another preload."""


# --------------------------------------------------------------------------- #
# Reference trajectories
# --------------------------------------------------------------------------- #
def reference_path(domain: str) -> Path:
    return (ROOT / "tau2bench" / "data" / "tau2" / "results" / "final"
            / f"{REFERENCE_AGENT}_{domain}_default_{REFERENCE_AGENT}_4trials.json")


@functools.lru_cache(maxsize=None)
def reference_trials(domain: str) -> dict:
    """{task_id: [messages of trial 0, 1, 2, 3]} as τ² Message objects."""
    from tau2.data_model.simulation import Results

    out: dict = {}
    sims = Results.load(reference_path(domain)).simulations
    for sim in sorted(sims, key=lambda s: (str(s.task_id), s.trial)):
        out.setdefault(str(sim.task_id), []).append(list(sim.messages))
    return out


def strip_idx(ds: list[dict]) -> list[dict]:
    return [{k: v for k, v in d.items() if k != "_idx"} for d in ds]


def preload_sha256(preload: list) -> str:
    """Content hash of a preload (roles, texts, tool calls), shared with preflight and traces."""
    canon = json.dumps(strip_idx(t.to_dicts(preload)), sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(canon.encode()).hexdigest()


def _call_key(name: str, arguments) -> tuple:
    if isinstance(arguments, str):
        arguments = json.loads(arguments or "{}")
    return name, json.dumps(arguments, sort_keys=True)


def preload_calls(pre: list[dict]) -> set:
    return {_call_key(tc["function"]["name"], tc["function"]["arguments"])
            for d in pre for tc in d.get("tool_calls") or []}


def live_dialogue(trial: list, pre_calls: set, drop_refetch: bool = True) -> list[dict]:
    """A reference trial after τ²'s greeting, as OpenAI dicts, optionally without re-fetches."""
    live = strip_idx(t.to_dicts(trial))[1:]
    if not drop_refetch:
        return live
    out, dropped = [], set()
    for d in live:
        if d["role"] == "tool":
            if d["tool_call_id"] not in dropped:
                out.append(d)
            continue
        if d.get("tool_calls"):
            keep = []
            for tc in d["tool_calls"]:
                if _call_key(tc["function"]["name"], tc["function"]["arguments"]) in pre_calls:
                    dropped.add(tc["id"])
                else:
                    keep.append(tc)
            if not keep and not d.get("content"):
                continue
            d = {k: v for k, v in d.items() if k != "tool_calls"}
            if keep:
                d["tool_calls"] = keep
        out.append(d)
    return out


def step_count(trial: list) -> int:
    """τ² orchestrator steps of a raw reference trial (module docstring)."""
    steps, prev_tool = 0, False
    for m in trial[1:]:
        is_tool = getattr(m, "role", None) == "tool"
        if not (is_tool and prev_tool):
            steps += 1
        prev_tool = is_tool
    return steps


def p99_cap(steps: list[int]) -> dict:
    p99 = statistics.quantiles(steps, n=100, method="inclusive")[98]
    return {"n": len(steps), "median": statistics.median(steps), "p99": round(p99, 2),
            "max": max(steps), "max_steps": math.ceil(p99) + 1}


def study_task_ids() -> dict[str, list[str]]:
    from harness.episode import task_ids

    return {d: task_ids(d) for d in DOMAINS}


def step_cap(task_ids: dict[str, list[str]]) -> dict:
    steps = [step_count(m) for d, ids in task_ids.items() for tid in ids
             for m in reference_trials(d)[str(tid)]]
    return p99_cap(steps)


# --------------------------------------------------------------------------- #
# Budgets
# --------------------------------------------------------------------------- #
def budget_B(P: int, D_ref: int) -> int:
    return P + int(FACTOR * D_ref)


def _build_preload(domain: str, task_id: str) -> list:
    from harness.episode import build_preload

    return build_preload(domain, t.load_task(domain, task_id), t.fresh_environment(domain))


def task_record(domain: str, task_id: str, preload: list | None = None) -> dict:
    """One task's row, counted with the configured tokenizer."""
    preload = preload if preload is not None else _build_preload(domain, task_id)
    pre = strip_idx(t.to_dicts(preload))
    calls = preload_calls(pre)
    P = tokens.count_tokens(pre)
    trials = reference_trials(domain)[str(task_id)]
    D = [tokens.count_tokens(pre + live_dialogue(m, calls)) - P for m in trials]
    D_ref = int(statistics.median(D))
    B = budget_B(P, D_ref)
    return {
        "P": P, "D_ref": D_ref, "D_trials": D, "B": B,
        "targets": {str(r): int(r * B) for r in RS},
        "preload_sha256": preload_sha256(preload), "preload_msgs": len(preload),
        "steps_trials": [step_count(m) for m in trials],
    }


def d_ref(domain: str, task_id: str) -> int:
    return task_record(domain, task_id)["D_ref"]


def _git() -> tuple[str, bool]:
    def run(*a):
        return subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True).stdout.strip()

    return run("rev-parse", "HEAD"), bool(run("status", "--porcelain", "--untracked-files=no"))


def build_budgets(task_ids: dict[str, list[str]], model_slug: str) -> dict:
    rows = {d: {str(tid): task_record(d, tid) for tid in ids} for d, ids in task_ids.items()}
    steps = p99_cap([s for d in rows for row in rows[d].values() for s in row["steps_trials"]])
    git_sha, dirty = _git()
    tok = tokens.current()
    header = {
        "schema": SCHEMA, "model_slug": model_slug,
        "tokenizer": tok["spec"], "tokenizer_family": tok["family"],
        "tokenizer_sha256": tok["sha256"],
        "factor": FACTOR, "rs": list(RS), "preload_mode": PRELOAD_MODE,
        "dialogue_variant": DIALOGUE_VARIANT, "reference_agent": REFERENCE_AGENT,
        "reference_sha256": {d: hashlib.sha256(reference_path(d).read_bytes()).hexdigest() for d in rows},
        "tau2_sha": TAU2_SHA, "git_sha": git_sha, "git_dirty": dirty,
        "n_tasks": {d: len(v) for d, v in rows.items()},
        "steps": steps, "max_steps": steps["max_steps"],
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    return {"header": header, "tasks": rows}


def load_budgets(path) -> dict:
    return json.loads(Path(path).read_text())


def task_budget(budgets: dict, domain: str, task_id: str) -> dict:
    row = budgets["tasks"][domain][str(task_id)]
    return {k: row[k] for k in ("P", "D_ref", "B", "targets")}
```

- [ ] **Step 4: Run the tests**

Run: `uv run pytest tests/test_budgets.py -v`
Expected: 7 passed (about 2 s; they load the real retail reference file).

- [ ] **Step 5: Commit**

```bash
git add harness/budgets.py tests/test_budgets.py
git commit -m "Budgets: D_ref from reference trials without re-fetches, B = P + 0.25*D_ref, step cap

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

### Task B3: Calibration against the real chat templates (integration)

**Files:**
- Create: `tests/test_tokens_calibration.py`

How this runs without a network: the templates are committed (B1), and the tokenizer is read from
the Hugging Face cache with `local_files_only=True`. If it is not cached the test **skips with
the command to fetch it**; it never downloads during a test. On Delta the tokenizer is already
cached by `docs/setup/delta.md` §5, so it runs with `HF_HUB_OFFLINE=1`. Committing the two
`tokenizer.json` files (24 MB) was rejected as repo bloat; a committed table of expected counts
was rejected because checking it needs the tokenizer anyway.

- [ ] **Step 1: Write the test**

`tests/test_tokens_calibration.py`:
```python
"""Calibration (spec §6.2): our history count is within ±1% of the real chat template.

Integration: needs the pinned Qwen tokenizer.json in the Hugging Face cache (no network at
test time) and the τ² clone. Skips with a reason when the tokenizer is not cached.
  Mac:   uv run python -m harness.tokens fetch      (one-time download, ~25 MB)
  Delta: already cached by docs/setup/delta.md §5; run with HF_HUB_OFFLINE=1
Run:     uv run pytest -m integration tests/test_tokens_calibration.py -v
"""
import pytest

pytestmark = pytest.mark.integration
pytest.importorskip("tau2")
pytest.importorskip("jinja2")

from harness import budgets, tokens  # noqa: E402
from harness import tau2_adapter as t  # noqa: E402
from tests.chat_template_util import render_history  # noqa: E402

CASES = [("qwen3.5-9b", "qwen3.5-9b.jinja"), ("qwen3-8b", "qwen3-8b.jinja")]


def _cached_tokenizer(name: str) -> str:
    from huggingface_hub import hf_hub_download

    repo, rev = tokens.PINNED[name][3:].split("@")
    try:
        return hf_hub_download(repo_id=repo, filename="tokenizer.json", revision=rev, local_files_only=True)
    except Exception:
        pytest.skip(f"{repo}@{rev[:7]} tokenizer.json not cached; run: uv run python -m harness.tokens fetch")


def _histories():
    """Retail task 0: preload + each reference trial, whole and cut mid tool loop."""
    preload = budgets._build_preload("retail", "0")
    pre = budgets.strip_idx(t.to_dicts(preload))
    out = []
    for trial in budgets.reference_trials("retail")["0"]:
        live = budgets.live_dialogue(trial, set(), drop_refetch=False)
        out.append(pre + live)
        cut = next(i for i, m in enumerate(live) if m["role"] == "tool" and i > 4)
        out.append(pre + live[:cut + 1])   # a view as the agent sees it before a call
    return out


@pytest.fixture(autouse=True)
def _reset():
    yield
    tokens.reset()


@pytest.mark.parametrize("name,template", CASES)
def test_history_count_within_one_percent_of_chat_template(name, template):
    from tokenizers import Tokenizer

    path = _cached_tokenizer(name)
    tokens.configure(name)
    tok = Tokenizer.from_file(path)
    for hist in _histories():
        ref = len(tok.encode(render_history(template, hist), add_special_tokens=False).ids)
        ours = tokens.count_tokens(hist)
        assert abs(ours - ref) <= 0.01 * ref, (name, ours, ref)
```

- [ ] **Step 2: Run it before the tokenizers are cached**

Run: `uv run pytest -m integration tests/test_tokens_calibration.py -v -rs`
Expected: 2 skipped, reason `Qwen/Qwen3.5-9B@c202236 tokenizer.json not cached; run: uv run python -m harness.tokens fetch` (and the same for Qwen3-8B).

- [ ] **Step 3: Fetch the two tokenizer files (one time, ~24 MB) and run it offline**

Run: `uv run python -m harness.tokens fetch`
Expected: two lines `qwen3.5-9b -> …/snapshots/c202236…/tokenizer.json`, `qwen3-8b -> …/snapshots/b968826…/tokenizer.json`.
Run: `HF_HUB_OFFLINE=1 uv run pytest -m integration tests/test_tokens_calibration.py -v`
Expected: 2 passed.

- [ ] **Step 4: Run it on Delta (login node, no GPU)**

Run (Delta): `cd $FP4_REPO && HF_HUB_OFFLINE=1 uv run pytest -m integration tests/test_tokens_calibration.py -v`
Expected: 2 passed, from the snapshots downloaded in `docs/setup/delta.md` §5.

- [ ] **Step 5: Commit**

```bash
git add tests/test_tokens_calibration.py
git commit -m "Tokenizer calibration: within 1% of the pinned Qwen chat templates (integration)

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

### Task B4 (merge note: C3 already removed `budget_B` from `tests/test_episode_preload.py`; skip that edit and confirm the file no longer imports it): `run_one` reads B, the target and the step cap from the budgets file (defect 5)

**Files:**
- Modify: `harness/budgets.py` (append), `harness/config.py:21-24`, `harness/episode.py:13-19,85-122`, `harness/run.py:26,39`
- Create: `tests/test_episode_budgets.py`
- Modify tests: `tests/test_config.py`, `tests/test_episode_preload.py`, `tests/test_run_cli.py`

Sequencing: apply after part C's `episode.py` tasks. The edits below touch only the imports,
`budget_B` and `run_one`. Land it **after the Nov 21 smoke job has been submitted**: the smoke
test is meant to run the FP3 harness with only defects 3 and 9 fixed (spec §10), and after this
task an episode without `--budgets` uses a per-task computed B instead of the 1900-token stand-in.

- [ ] **Step 1: Write the failing tests**

`tests/test_episode_budgets.py`:
```python
"""run_one takes B, the target and the step cap from the budgets file (defect 5)."""
import json

import pytest

pytest.importorskip("tau2")

from harness import budgets, episode, tokens  # noqa: E402
from harness.config import RunConfig  # noqa: E402


@pytest.fixture(autouse=True)
def _default_tokenizer():
    tokens.reset()
    yield
    tokens.reset()


@pytest.fixture
def fake_episode(monkeypatch):
    seen = {}

    def fake_make_manager(policy, trigger_budget_B, r):
        seen.update(policy=policy, B=trigger_budget_B, r=r)
        return object()

    def fake_run_episode(domain, task, model, user_model, seed, manager, trace=None,
                         agent_args=None, user_args=None, max_steps=None):
        seen["max_steps"] = max_steps
        return {"messages": [], "agent_writes": [], "reward": 0.0, "termination": "agent_stop"}

    monkeypatch.setattr(episode, "make_manager", fake_make_manager)
    monkeypatch.setattr(episode.t, "run_episode", fake_run_episode)
    return seen


@pytest.fixture(scope="module")
def budgets_file(tmp_path_factory):
    tokens.reset()
    b = budgets.build_budgets({"retail": ["0"]}, "cl100k")
    b["header"]["max_steps"] = 37            # distinguishable from any default
    b["tasks"]["retail"]["0"]["B"] = 12_345  # proves B comes from the file, not a recount
    b["tasks"]["retail"]["0"]["targets"]["0.5"] = 6_172
    p = tmp_path_factory.mktemp("budgets") / "cl100k.json"
    p.write_text(json.dumps(b))
    return p


def test_run_one_reads_B_target_and_cap_from_the_file(fake_episode, budgets_file, tmp_path):
    cfg = RunConfig(task_id="0", policy="L1", r=0.5, budgets_file=str(budgets_file), out_dir=str(tmp_path))
    summary = episode.run_one(cfg)
    assert fake_episode == {"policy": "L1", "B": 12_345, "r": 0.5, "max_steps": 37}
    assert (summary["B"], summary["target"], summary["max_steps"]) == (12_345, 6_172, 37)
    assert summary["budget_source"] == f"file:{budgets_file}"


def test_explicit_max_steps_overrides_the_file(fake_episode, budgets_file, tmp_path):
    cfg = RunConfig(task_id="0", budgets_file=str(budgets_file), max_steps=50, out_dir=str(tmp_path))
    assert episode.run_one(cfg)["max_steps"] == 50 and fake_episode["max_steps"] == 50


def test_file_from_another_tokenizer_is_refused(fake_episode, budgets_file, tmp_path):
    b = json.loads(budgets_file.read_text())
    b["header"]["tokenizer_sha256"] = "0" * 64
    other = tmp_path / "other.json"
    other.write_text(json.dumps(b))
    with pytest.raises(budgets.BudgetMismatch, match="tokenizer"):
        episode.run_one(RunConfig(task_id="0", budgets_file=str(other), out_dir=str(tmp_path)))


def test_file_from_another_preload_is_refused(fake_episode, budgets_file, tmp_path):
    b = json.loads(budgets_file.read_text())
    b["tasks"]["retail"]["0"]["preload_sha256"] = "0" * 64
    other = tmp_path / "other.json"
    other.write_text(json.dumps(b))
    with pytest.raises(budgets.BudgetMismatch, match="preload"):
        episode.run_one(RunConfig(task_id="0", budgets_file=str(other), out_dir=str(tmp_path)))


def test_without_a_file_the_task_budget_is_computed(fake_episode, tmp_path):
    summary = episode.run_one(RunConfig(task_id="0", max_steps=40, out_dir=str(tmp_path)))
    assert summary["budget_source"] == "computed"
    assert summary["B"] == budgets.task_record("retail", "0")["B"] == fake_episode["B"]
    assert summary["max_steps"] == 40
```
In `tests/test_config.py`, replace the last assertion of `test_new_fields_have_defaults` with:
```python
    assert (cfg.max_steps, cfg.num_retries, cfg.timeout, cfg.user_api_base) == (None, 3, 300, None)
    assert (cfg.tokenizer, cfg.budgets_file) == ("cl100k", None)
```
Append to `tests/test_run_cli.py`:
```python


def test_cli_budget_flags():
    a = build_parser().parse_args(["--task", "0", "--tokenizer", "qwen3.5-9b",
                                   "--budgets", "budgets/qwen3.5-9b.json"])
    cfg = config_from_args(a)
    assert (cfg.tokenizer, cfg.budgets_file, cfg.max_steps) == ("qwen3.5-9b", "budgets/qwen3.5-9b.json", None)
```
In `tests/test_episode_preload.py`, `budget_B` goes away with the hard-coded D_ref: change the
import line to `from harness.episode import build_preload, assert_preload_matches  # noqa: E402`,
delete the line `from harness.tokens import count_tokens          # noqa: E402`, and delete the
final line `assert budget_B(preload, 1900) == count_tokens(t.to_dicts(preload)) + 475`. (If part C
has rewritten this file, make the same removal there.)

- [ ] **Step 2: Run them to verify they fail**

Run: `uv run pytest tests/test_episode_budgets.py tests/test_config.py tests/test_run_cli.py -v`
Expected: 7 failed: four `TypeError: RunConfig.__init__() got an unexpected keyword argument 'budgets_file'`,
`test_without_a_file_the_task_budget_is_computed` with `KeyError: 'budget_source'`,
`test_new_fields_have_defaults` with `assert (30, 3, 300, None) == (None, 3, 300, None)`, and
`test_cli_budget_flags` with `SystemExit: 2` (unrecognized arguments).

- [ ] **Step 3: Append `episode_budget` to `harness/budgets.py`**

Insert after `task_budget` (before the end of the file):
```python
def episode_budget(cfg, preload: list) -> dict:
    """B, target and step cap for one episode: from cfg.budgets_file, else computed now.

    With a file, the tokenizer and the preload must be the ones it was built with.
    """
    if cfg.budgets_file:
        b = load_budgets(cfg.budgets_file)
        h = b["header"]
        if h["tokenizer_sha256"] != tokens.tokenizer_sha256():
            raise BudgetMismatch(f"{cfg.budgets_file} was built with {h['tokenizer']}, "
                                 f"but the configured tokenizer is {tokens.current()['spec']}")
        row = b["tasks"][cfg.domain][str(cfg.task_id)]
        if row["preload_sha256"] != preload_sha256(preload):
            raise BudgetMismatch(f"{cfg.domain} task {cfg.task_id}: preload differs from {cfg.budgets_file}")
        cap, source = h["max_steps"], f"file:{cfg.budgets_file}"
    else:
        row = task_record(cfg.domain, cfg.task_id, preload)
        cap, source = None, "computed"
    max_steps = cfg.max_steps or cap or step_cap(study_task_ids())["max_steps"]
    return {
        "B": row["B"], "target": row["targets"].get(str(cfg.r), int(cfg.r * row["B"])),
        "P": row["P"], "D_ref": row["D_ref"], "max_steps": max_steps,
        "budget_source": source, "preload_sha256": row["preload_sha256"],
        "tokenizer_sha256": tokens.tokenizer_sha256(),
    }
```

- [ ] **Step 4: `RunConfig` fields (`harness/config.py`)**

Replace line 21 `    max_steps: int = 30` with:
```python
    max_steps: int | None = None        # None -> the budgets file's cap (p99 of reference steps)
```
and add after line 24 `    out_dir: str = "out"`:
```python
    tokenizer: str = "cl100k"           # tokens.configure spec, e.g. "qwen3.5-9b" or hf:<repo>@<sha>
    budgets_file: str | None = None     # budgets/<model-slug>.json; None -> computed for this task
```

- [ ] **Step 5: `run_one` (`harness/episode.py`)**

Exact edits (line numbers are today's; anchor on the text):
1. Imports: replace line 13 `from harness import tau2_adapter as t` with
   ```python
   from harness import budgets, tokens
   from harness import tau2_adapter as t
   ```
   and delete line 18 `from harness.tokens import count_tokens`.
2. Delete `budget_B` (lines 85–87) and its trailing blank lines.
3. Replace line 90 `def run_one(cfg: RunConfig, d_ref_tokens: int = 1900) -> dict:` and the
   following `task = …` line with:
   ```python
   def run_one(cfg: RunConfig) -> dict:
       tokens.configure(cfg.tokenizer)
       task = t.load_task(cfg.domain, cfg.task_id)
   ```
4. Replace line 104 `    B = budget_B(preload, d_ref_tokens)` with
   ```python
       bud = budgets.episode_budget(cfg, preload)   # B, target, max_steps (defect 5)
   ```
5. Line 108: `meta={**cfg.__dict__, "B": B, "preload_msgs": len(preload)}` becomes
   `meta={**cfg.__dict__, **bud, "preload_msgs": len(preload)}`.
6. Line 110: `trigger_budget_B=B` becomes `trigger_budget_B=bud["B"]`.
7. Line 115: `max_steps=cfg.max_steps` becomes `max_steps=bud["max_steps"]`.
8. Line 122 in `summary`: `"B": B,` becomes `**bud,` (keep it after `**cfg.__dict__,` so the
   resolved `max_steps` wins over the config's `None`).

- [ ] **Step 6: CLI flags (`harness/run.py`)**

Replace line 26 `    p.add_argument("--max-steps", type=int, default=30)` with:
```python
    p.add_argument("--max-steps", type=int, default=None,
                   help="default: the budgets file's cap (p99 of reference step counts)")
    p.add_argument("--tokenizer", default="cl100k", help="qwen3.5-9b | qwen3-8b | hf:<repo>@<sha> | cl100k")
    p.add_argument("--budgets", default=None, help="budgets/<model-slug>.json (default: compute for this task)")
```
and line 39 `        out_dir=a.out,` with:
```python
        out_dir=a.out, tokenizer=a.tokenizer, budgets_file=a.budgets,
```

- [ ] **Step 7: Run the tests, then the suite**

Run: `uv run pytest tests/test_episode_budgets.py tests/test_config.py tests/test_run_cli.py tests/test_episode_wiring.py tests/test_episode_preload.py -v`
Expected: all pass (`test_episode_wiring` passes `max_steps=50` explicitly and gets a computed B).
Run: `uv run pytest -q`
Expected: all pass. `harness/smoke.py` passes `--max-steps 50` explicitly, so it keeps working.

- [ ] **Step 8: Commit**

```bash
git add harness/budgets.py harness/config.py harness/episode.py harness/run.py tests/test_episode_budgets.py tests/test_config.py tests/test_episode_preload.py tests/test_run_cli.py
git commit -m "run_one takes B, target and step cap from the budgets file (defect 5)

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

### Task A7 (after B4: add the key to B4's new `run_one` summary): `run_one` reports `retryable`

The sweep needs to know which episodes to re-run, so `run_one`'s summary must carry `retryable`. This is the only change to `harness/episode.py`. If another part rewrites `run_one`, it should keep this key instead.

**Files:**
- Modify: `harness/episode.py` (`run_one` summary dict)
- Create: `tests/test_episode_retryable.py`

- [ ] **Step 1: Write the failing test**

`tests/test_episode_retryable.py`:
```python
"""run_one passes the agent's ending through to the episode summary (spec §6.6)."""
import pytest

pytest.importorskip("tau2")

from harness import episode  # noqa: E402
from harness.config import RunConfig  # noqa: E402


def test_summary_carries_termination_label_and_retryable(monkeypatch, tmp_path):
    def fake_run_episode(*args, **kwargs):
        return {"messages": [], "agent_writes": [], "reward": 0.0,
                "termination": "infrastructure_error", "retryable": True}

    monkeypatch.setattr(episode.t, "run_episode", fake_run_episode)
    summary = episode.run_one(RunConfig(task_id="0", out_dir=str(tmp_path)))
    assert summary["termination"] == "infrastructure_error"
    assert summary["retryable"] is True
```

- [ ] **Step 2: Run it to verify it fails**

Run: `uv run pytest tests/test_episode_retryable.py -q`
Expected: `1 failed` with `KeyError: 'retryable'`.

- [ ] **Step 3: Implement**

In `run_one`'s `summary` dict, directly below `        "termination": res["termination"],`, add:
```python
        "retryable": res.get("retryable", False),
```

- [ ] **Step 4: Run it and the wiring test**

Run: `uv run pytest tests/test_episode_retryable.py tests/test_episode_wiring.py -q`
Expected: `2 passed`.

- [ ] **Step 5: Commit**

```bash
git add harness/episode.py tests/test_episode_retryable.py
git commit -m "run_one summary carries retryable (spec §6.6)

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

### Task M1 (merge gap): `run_one` labels writes against the effective gold writes

No part owned this. Part C defines `episode.effective_gold_writes(domain, task)` (gold writes
minus `EXCLUDED_GOLD`), but `run_one` still labels against `t.gold_writes(...)`. The result is
that retail 64's excluded `exchange_delivered_order_items` is always labelled `missing`, and so
is retail 105's only write.

**Files:**
- Modify: `harness/episode.py` (one line in `run_one`)
- Create: `tests/test_episode_effective_labels.py`

- [ ] **Step 1: Write the failing test**

`tests/test_episode_effective_labels.py`:
```python
"""run_one labels only the effective gold writes (spec §6.5: EXCLUDED_GOLD)."""
import pytest

pytest.importorskip("tau2")

from harness import episode  # noqa: E402
from harness import tau2_adapter as t  # noqa: E402
from harness.config import RunConfig  # noqa: E402


def test_excluded_gold_write_is_not_labelled(monkeypatch, tmp_path):
    def fake_run_episode(*args, **kwargs):
        return {"messages": [], "agent_writes": [], "reward": 0.0,
                "termination": "user_stop", "retryable": False}

    monkeypatch.setattr(episode.t, "run_episode", fake_run_episode)
    task = t.load_task("retail", "64")
    effective = episode.effective_gold_writes("retail", task)
    assert len(effective) < len(t.gold_writes(task, "retail"))

    summary = episode.run_one(RunConfig(domain="retail", task_id="64", out_dir=str(tmp_path)))
    assert len(summary["labels"]) == len(effective)
    assert set(summary["labels"]) == {"missing"}
```

- [ ] **Step 2: Run it to verify it fails**

Run: `uv run pytest tests/test_episode_effective_labels.py -v`
Expected: `1 failed`, with the length assertion showing one label more than `len(effective)`.

- [ ] **Step 3: Implement**

In `run_one`, replace
```python
    labels = label_writes(t.gold_writes(task, cfg.domain), res["agent_writes"])
```
with
```python
    labels = label_writes(effective_gold_writes(cfg.domain, task), res["agent_writes"])
```
`effective_gold_writes` is defined in the same module (Task C2), so no import is needed.

- [ ] **Step 4: Run it with the neighbouring tests**

Run: `uv run pytest tests/test_episode_effective_labels.py tests/test_episode_retryable.py tests/test_episode_budgets.py tests/test_episode_wiring.py -v`
Expected: all pass.

- [ ] **Step 5: Commit**

```bash
git add harness/episode.py tests/test_episode_effective_labels.py
git commit -m "run_one labels writes against the effective gold writes (EXCLUDED_GOLD)

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```


---

## Phase 5: preflight, all-task checks, replay, scripted episodes

### Task C5: `harness/preflight.py` (all 129 tasks → `preflight.json`)

**Depends on:** the budgets part's `harness/budgets.py` (`d_ref`) and the tokens part's `tokens.configure`.

**Files:**
- Create: `harness/preflight.py`
- Modify: `harness/tau2_adapter.py` (add `pinned_prompt_dicts` after `read_tool_object`), `docs/DEVIATIONS.md` (entry C-c)
- Test: `tests/test_preflight.py`

- [ ] **Step 1: Write the failing test**

`tests/test_preflight.py`:
```python
"""Preflight (spec §6.5): per-task checks, the overflow check, the τ² clone check and
the sweep's refusal without a passing report. Read-only τ², no LLM calls."""
import json
import subprocess

import pytest

pytest.importorskip("tau2")

from harness import preflight  # noqa: E402
from harness import tau2_adapter as t  # noqa: E402
from harness.config import TAU2_SHA  # noqa: E402


@pytest.mark.parametrize("domain,tid", [("airline", "7"), ("retail", "64"), ("retail", "110")])
def test_check_task_passes(domain, tid):
    row = preflight.check_task(domain, t.load_task(domain, tid))
    assert row["errors"] == []
    assert (row["gold_reward"], row["preload_reward"]) == (1.0, 0.0)
    assert row["P"] > 0 and row["n_preload_calls"] >= 1


def test_check_task_reports_a_failing_gold_write(monkeypatch):
    monkeypatch.setattr(preflight, "excluded_tools", lambda domain, tid: set())
    row = preflight.check_task("retail", t.load_task("retail", "64"))
    assert len(row["errors"]) == 1
    assert row["errors"][0].startswith("gold: GoldReplayError")
    assert "Non-delivered order cannot be exchanged" in row["errors"][0]


def test_overflow_check_uses_d_ref(monkeypatch):
    monkeypatch.setattr(preflight.budgets, "d_ref", lambda domain, tid: {"1": 1000, "2": 3000}[tid])
    rows = [{"domain": "retail", "task_id": "1", "P": 20_000},
            {"domain": "retail", "task_id": "2", "P": 10_000},
            {"domain": "retail", "task_id": "3", "errors": ["preload: failed"]}]
    out = preflight.overflow_check(rows, {"retail": 5_000})
    assert [w["task_id"] for w in out["worst"]] == ["1", "2"]
    assert out["max_total"] == 20_000 + 5_000 + 2 * 1000
    assert out["max_P"]["task_id"] == "1"
    assert out["ok"] and out["decision"] is None and out["headroom"] == 40_960 - 27_000


def test_overflow_check_blocks_and_asks_the_user(monkeypatch):
    monkeypatch.setattr(preflight.budgets, "d_ref", lambda domain, tid: 8_000)
    out = preflight.overflow_check([{"domain": "retail", "task_id": "1", "P": 20_000}],
                                   {"retail": 5_000})
    assert not out["ok"] and "ask the user" in out["decision"]


def test_check_clone_accepts_the_pinned_clone():
    assert preflight.check_clone() == []


def test_check_clone_flags_wrong_sha_and_modified_files(tmp_path):
    def git(*args):
        subprocess.run(["git", "-c", "user.email=t@t", "-c", "user.name=t", *args],
                       cwd=tmp_path, check=True, capture_output=True)
    git("init", "-q")
    (tmp_path / "f.txt").write_text("a")
    git("add", "f.txt")
    git("commit", "-q", "-m", "x")
    (tmp_path / "f.txt").write_text("b")
    (tmp_path / "untracked.txt").write_text("ignored")
    errors = preflight.check_clone(tmp_path)
    assert len(errors) == 2
    assert f"expected {TAU2_SHA}" in errors[0]
    assert "modified tracked files" in errors[1] and "f.txt" in errors[1]
    assert "untracked" not in errors[1]


def test_require_preflight(tmp_path):
    path = tmp_path / "preflight.json"
    with pytest.raises(SystemExit, match="not found"):
        preflight.require_preflight(path)
    path.write_text(json.dumps({"ok": False, "errors": ["retail 64 gold: boom"]}))
    with pytest.raises(SystemExit, match="boom"):
        preflight.require_preflight(path)
    path.write_text(json.dumps({"ok": True, "tau2_sha": "0" * 40, "tokenizer": "cl100k"}))
    with pytest.raises(SystemExit, match="expected"):
        preflight.require_preflight(path)
    path.write_text(json.dumps({"ok": True, "tau2_sha": TAU2_SHA, "tokenizer": "cl100k"}))
    assert preflight.require_preflight(path, tokenizer="cl100k")["ok"]
    with pytest.raises(SystemExit, match="tokenizer"):
        preflight.require_preflight(path, tokenizer="hf:Qwen/Qwen3.5-9B@abc")


def test_main_writes_the_report(monkeypatch, tmp_path):
    seen = {}
    monkeypatch.setattr(preflight.tokens, "configure", lambda spec: seen.setdefault("spec", spec),
                        raising=False)
    monkeypatch.setattr(preflight, "run_preflight", lambda: {
        "ok": True, "seconds": 0.1, "counts": {}, "errors": [],
        "overflow": {"max_total": 1, "window": 40_960, "headroom": 40_959,
                     "worst": [{"domain": "retail", "task_id": "1"}]}})
    out = tmp_path / "p.json"
    assert preflight.main(["--out", str(out)]) == 0
    assert seen["spec"] == "cl100k"
    assert json.loads(out.read_text())["tokenizer"] == "cl100k"


@pytest.mark.integration
def test_preflight_passes_on_all_129_tasks(monkeypatch):
    """~45 s: the full preflight with a fixed D_ref (the real one is checked by the CLI)."""
    monkeypatch.setattr(preflight.budgets, "d_ref", lambda domain, tid: 3_000)
    report = preflight.run_preflight()
    assert report["errors"] == []
    assert report["ok"] and len(report["tasks"]) == 129
    assert report["counts"] == preflight.EXPECTED
```

- [ ] **Step 2: Run it to verify it fails**

Run: `uv run pytest tests/test_preflight.py -v`
Expected: collection ERROR, `ModuleNotFoundError: No module named 'harness.preflight'`.

- [ ] **Step 3: Implement**

**Merge note:** no `pyproject.toml` change here. Task B1 already registers the `integration`
marker and deselects it by default, so the all-129-task test uses that marker instead of a
separate `slow` one (two `markers =` keys would make the TOML invalid).

In `harness/tau2_adapter.py`, directly after `read_tool_object`, add:
```python
def pinned_prompt_dicts(domain: str) -> list[dict]:
    """The agent's never-compacted prefix as message dicts, for size estimates: τ²'s
    system prompt (agent instruction + domain policy) and the tool schemas as JSON, which
    the chat template renders into the system turn."""
    from tau2.agent.llm_agent import AGENT_INSTRUCTION, SYSTEM_PROMPT

    env = fresh_environment(domain)
    system = SYSTEM_PROMPT.format(domain_policy=env.get_policy(),
                                  agent_instruction=AGENT_INSTRUCTION)
    tools = json.dumps([tool.openai_schema for tool in env.get_tools()])
    return [{"role": "system", "content": system}, {"role": "system", "content": tools}]
```
Create `harness/preflight.py`:
```python
"""Preflight: every study-task check, run before any GPU job (spec §6.5, FP2 §2.2).

Inputs: the pinned τ² clone, harness.budgets.d_ref (median reference dialogue tokens),
the tokenizer configured with --tokenizer. Output: a JSON report (default preflight.json)
with a header, per-task rows, the overflow table, the error list and "ok". The sweep calls
require_preflight() and refuses to start unless the report exists, is ok, and matches the
pinned τ² SHA and the sweep's tokenizer.

Checks
  clone     τ² clone at TAU2_SHA with no modified tracked files
  tasks     26 airline + 103 retail tasks; 49 + 174 effective gold writes
  preload   every preloaded call is a READ tool (no identity lookup) and equals the live read
  gold      replayed after the preload, every effective gold write succeeds and changes the
            DB hash (NOOP_GOLD: succeeds, no change); every EXCLUDED_GOLD write errors
  reward    the gold trajectory scores 1.0 with strict replay; the preload alone scores 0.0
  overflow  max over tasks of P + pinned prompt + 2·D_ref < 40,960 tokens. A failure blocks
            the sweep and goes back to the user: the per-order retail preload is their call.

Run: uv run python -m harness.preflight --out preflight.json [--tokenizer cl100k]
"""
import argparse
import datetime
import json
import pathlib
import subprocess
import sys
import time

from harness import budgets, tokens
from harness import tau2_adapter as t
from harness.config import TAU2_SHA
from harness.episode import (
    _resolve_user_id,
    assert_preload_matches,
    build_preload,
    effective_gold_writes,
    excluded_tools,
    noop_tools,
    study_tasks,
)

WINDOW = 40_960  # vLLM --max-model-len (FP2 §2.3)
EXPECTED = {"airline": {"tasks": 26, "writes": 49}, "retail": {"tasks": 103, "writes": 174}}
ROOT = pathlib.Path(__file__).resolve().parents[1]


def _git(cwd, *args) -> str:
    return subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True,
                          check=True).stdout.strip()


def check_clone(clone=ROOT / "tau2bench") -> list[str]:
    """Errors if the τ² clone is not at TAU2_SHA or has modified tracked files.
    Untracked files are allowed (as in scripts/setup_tau2.sh)."""
    try:
        head = _git(clone, "rev-parse", "HEAD")
        dirty = _git(clone, "status", "--porcelain", "--untracked-files=no")
    except (OSError, subprocess.CalledProcessError) as e:
        return [f"clone: cannot read git state of {clone}: {e}"]
    errors = []
    if head != TAU2_SHA:
        errors.append(f"clone: {clone} is at {head}, expected {TAU2_SHA}")
    if dirty:
        errors.append(f"clone: {clone} has modified tracked files:\n{dirty}")
    return errors


def check_task(domain: str, task) -> dict:
    """All per-task checks. Never raises: failures go to row["errors"]."""
    tid = str(task.id)
    row = {"domain": domain, "task_id": tid, "errors": []}
    stage = "preload"
    try:
        env = t.fresh_environment(domain)
        row["user_id"] = _resolve_user_id(task, env)
        preload = build_preload(domain, task, env)
        assert_preload_matches(preload, t.fresh_environment(domain))
        row["n_preload_calls"] = sum(1 for m in preload if getattr(m, "tool_calls", None))
        row["P"] = tokens.count_tokens(t.to_dicts(preload))
        stage = "gold"
        replay = t.replay_gold(domain, task, preload,
                               expect_error=excluded_tools(domain, tid),
                               expect_noop=noop_tools(domain, tid))
        row["n_effective_writes"] = len(effective_gold_writes(domain, task))
        stage = "reward"
        row["gold_reward"] = t.env_reward(domain, task, replay["trajectory"], preload)
        row["preload_reward"] = t.env_reward(domain, task, preload, preload)
        if row["gold_reward"] != 1.0:
            row["errors"].append(f"reward: gold trajectory scored {row['gold_reward']}, not 1.0")
        if row["preload_reward"] != 0.0:
            row["errors"].append(f"reward: preload alone scored {row['preload_reward']}, not 0.0")
    except Exception as e:  # noqa: BLE001 - report every failure, keep checking other tasks
        row["errors"].append(f"{stage}: {type(e).__name__}: {e}")
    return row


def overflow_check(rows: list[dict], pinned: dict[str, int]) -> dict:
    """Worst case P + pinned prompt + 2·D_ref against the window, worst tasks first."""
    table = []
    for r in rows:
        if "P" not in r:
            continue
        d_ref = budgets.d_ref(r["domain"], r["task_id"])
        table.append({"domain": r["domain"], "task_id": r["task_id"], "P": r["P"],
                      "pinned": pinned[r["domain"]], "D_ref": d_ref,
                      "total": r["P"] + pinned[r["domain"]] + 2 * d_ref})
    table.sort(key=lambda x: -x["total"])
    worst = table[0]["total"] if table else None
    ok = worst is not None and worst < WINDOW
    return {
        "window": WINDOW,
        "ok": ok,
        "max_total": worst,
        "headroom": None if worst is None else WINDOW - worst,
        "max_P": max(table, key=lambda x: x["P"]) if table else None,
        "worst": table[:10],
        "decision": None if ok else (
            "Worst-case L0 history does not fit the window. Do not sweep: ask the user "
            "whether to keep the per-order retail preload (spec §2, §6.5)."),
    }


def run_preflight(clone=ROOT / "tau2bench") -> dict:
    """Run every check over all study tasks. Returns the report; writes nothing."""
    start = time.time()
    errors = check_clone(clone)
    rows, counts = [], {}
    for domain in ("airline", "retail"):
        tasks = study_tasks(domain)
        counts[domain] = {"tasks": len(tasks),
                          "writes": sum(len(effective_gold_writes(domain, x)) for x in tasks)}
        if counts[domain] != EXPECTED[domain]:
            errors.append(f"tasks: {domain} has {counts[domain]}, expected {EXPECTED[domain]}")
        rows += [check_task(domain, task) for task in tasks]
    errors += [f"{r['domain']} {r['task_id']} {e}" for r in rows for e in r["errors"]]
    pinned = {d: tokens.count_tokens(t.pinned_prompt_dicts(d)) for d in ("airline", "retail")}
    overflow = overflow_check(rows, pinned)
    if not overflow["ok"]:
        errors.append(f"overflow: worst case {overflow['max_total']} >= {WINDOW} tokens")
    try:
        git_sha = _git(ROOT, "rev-parse", "HEAD")
        git_dirty = bool(_git(ROOT, "status", "--porcelain", "--untracked-files=no"))
    except (OSError, subprocess.CalledProcessError):
        git_sha, git_dirty = None, None
    return {
        "ok": not errors,
        "created": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "seconds": round(time.time() - start, 1),
        "tau2_sha": TAU2_SHA,
        "git_sha": git_sha,
        "git_dirty": git_dirty,
        "counts": counts,
        "pinned_prompt_tokens": pinned,
        "overflow": overflow,
        "errors": errors,
        "tasks": rows,
    }


def require_preflight(path, tokenizer: str | None = None) -> dict:
    """For the sweep: the report at `path`, or SystemExit saying why no sweep may start."""
    p = pathlib.Path(path)
    if not p.exists():
        raise SystemExit(f"{p} not found: run `python -m harness.preflight --out {p}` first")
    report = json.loads(p.read_text())
    if not report.get("ok"):
        raise SystemExit(f"{p}: preflight failed: {report.get('errors', [])[:5]}")
    if report.get("tau2_sha") != TAU2_SHA:
        raise SystemExit(f"{p}: made with τ² {report.get('tau2_sha')}, expected {TAU2_SHA}")
    if tokenizer is not None and report.get("tokenizer") != tokenizer:
        raise SystemExit(f"{p}: made with tokenizer {report.get('tokenizer')}, "
                         f"sweep uses {tokenizer}")
    return report


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Preflight checks over all study tasks.")
    ap.add_argument("--out", default="preflight.json")
    ap.add_argument("--tokenizer", default="cl100k", help="spec passed to tokens.configure")
    a = ap.parse_args(argv)
    from loguru import logger  # τ² logs every tool call at DEBUG and swallowed gold errors
    logger.remove()
    logger.add(sys.stderr, level="ERROR")
    tokens.configure(a.tokenizer)
    report = run_preflight()
    report["tokenizer"] = a.tokenizer
    pathlib.Path(a.out).write_text(json.dumps(report, indent=1))
    o = report["overflow"]
    print(f"preflight {'OK' if report['ok'] else 'FAILED'} in {report['seconds']}s: "
          f"{report['counts']}")
    print(f"overflow: worst {o['max_total']} of {o['window']} tokens "
          f"({o['worst'][0]['domain'] if o['worst'] else '-'} "
          f"{o['worst'][0]['task_id'] if o['worst'] else '-'}), headroom {o['headroom']}")
    for e in report["errors"][:20]:
        print("  " + e)
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
```
Append entry **C-c** from "DEVIATIONS.md entries" below to `docs/DEVIATIONS.md`.

- [ ] **Step 4: Run the tests**

Run: `uv run pytest tests/test_preflight.py -v`
Expected: 10 passed, 1 deselected (≈2 s).

Run: `uv run pytest tests/test_preflight.py -v -m integration`
Expected: 1 passed in ≈45 s (measured 42.5 s on the Mac).

- [ ] **Step 5: Run the real preflight**

Run: `uv run python -m harness.preflight --out preflight.json`
Expected (cl100k, with the budgets part's real `d_ref`; numbers here used FP2's reference-trajectory D_ref):
```
preflight OK in ~41s: {'airline': {'tasks': 26, 'writes': 49}, 'retail': {'tasks': 103, 'writes': 174}}
overflow: worst 27595 of 40960 tokens (retail 55), headroom 13365
```
Exit code 0. If it prints `FAILED` with an `overflow:` error, stop: per spec §6.5 the per-order preload decision goes back to the user.

- [ ] **Step 6: Commit**

```bash
git add harness/preflight.py harness/tau2_adapter.py tests/test_preflight.py docs/DEVIATIONS.md
git commit -m "Preflight: all-129-task checks, overflow check, clone check; sweep gate

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```
(Whether `preflight.json` itself is committed is decided with the sweep task. It is regenerated for each tokenizer, and the sweep calls `require_preflight(path, tokenizer=...)`.)

### Task B5: Budgets CLI and the all-task checks (integration)

**Files:**
- Modify: `harness/budgets.py` (append the CLI)
- Create: `tests/test_budgets_cli.py`, `tests/test_budgets_integration.py`

- [ ] **Step 1: Write the failing tests**

`tests/test_budgets_cli.py`:
```python
"""python -m harness.budgets writes budgets/<model-slug>.json from a clean tree."""
import json

import pytest

pytest.importorskip("tau2")

from harness import budgets, tokens  # noqa: E402


@pytest.fixture(autouse=True)
def _one_task(monkeypatch):
    tokens.reset()
    monkeypatch.setattr(budgets, "study_task_ids", lambda: {"retail": ["0"]})
    yield
    tokens.reset()


def test_cli_writes_the_budgets_file(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(budgets, "_git", lambda: ("f" * 40, False))
    out = tmp_path / "budgets" / "cl100k.json"
    budgets.main(["--tokenizer", "cl100k", "--out", str(out)])
    b = json.loads(out.read_text())
    assert b["header"]["model_slug"] == "cl100k" and b["header"]["git_sha"] == "f" * 40
    assert list(b["tasks"]["retail"]) == ["0"]
    assert "max_steps" in capsys.readouterr().out


def test_cli_refuses_a_dirty_tree(tmp_path, monkeypatch):
    monkeypatch.setattr(budgets, "_git", lambda: ("f" * 40, True))
    with pytest.raises(SystemExit, match="dirty"):
        budgets.main(["--tokenizer", "cl100k", "--out", str(tmp_path / "b.json")])
    budgets.main(["--tokenizer", "cl100k", "--out", str(tmp_path / "b.json"), "--allow-dirty"])
    assert json.loads((tmp_path / "b.json").read_text())["header"]["git_dirty"] is True
```
`tests/test_budgets_integration.py` (B6 appends the replay test):
```python
"""All 129 study tasks (spec §6.2, §6.6). Integration: τ² clone, no GPU or LLM, about a minute.
Run: uv run pytest -m integration tests/test_budgets_integration.py -v   (laptop or Delta)
"""
import pytest

pytestmark = pytest.mark.integration
pytest.importorskip("tau2")

from harness import budgets, tokens  # noqa: E402


@pytest.fixture(scope="module")
def study():
    tokens.reset()
    ids = budgets.study_task_ids()
    return ids, budgets.build_budgets(ids, "cl100k")


def test_task_list_and_step_cap(study):
    ids, b = study
    assert {d: len(v) for d, v in ids.items()} == {"airline": 26, "retail": 103}
    s = b["header"]["steps"]
    # measured 2026-11-20 on the pinned τ² reference trajectories (4 trials per task)
    assert (s["n"], s["p99"], s["max"], s["max_steps"]) == (516, 42.7, 51, 44)


def test_every_task_has_a_budget_above_its_preload(study):
    _, b = study
    for domain, rows in b["tasks"].items():
        for tid, row in rows.items():
            assert row["P"] < row["B"] < row["P"] + row["D_ref"], (domain, tid)
            assert len(row["D_trials"]) == 4, (domain, tid)
```

- [ ] **Step 2: Run them to verify they fail**

Run: `uv run pytest tests/test_budgets_cli.py -v`
Expected: 2 failed, `AttributeError: module 'harness.budgets' has no attribute 'main'`.

- [ ] **Step 3: Append the CLI to `harness/budgets.py`**

```python
# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="Build the frozen per-task budgets file (spec §6.2).")
    p.add_argument("--tokenizer", required=True, help="qwen3.5-9b | qwen3-8b | hf:<repo>@<sha> | path | cl100k")
    p.add_argument("--family", default=None, help="qwen3 | qwen3.5 (inferred for Qwen specs)")
    p.add_argument("--out", default=None, help="default: budgets/<model-slug>.json")
    p.add_argument("--allow-dirty", action="store_true", help="build from a tree with uncommitted changes")
    a = p.parse_args(argv)
    tokens.configure(a.tokenizer, a.family)
    slug = tokens.slug(a.tokenizer)
    _, dirty = _git()
    if dirty and not a.allow_dirty:
        sys.exit("refusing to build budgets from a dirty tree (commit first, or --allow-dirty)")
    b = build_budgets(study_task_ids(), slug)
    out = Path(a.out or ROOT / "budgets" / f"{slug}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(b, indent=1, sort_keys=True) + "\n")
    h = b["header"]
    for d, rows in b["tasks"].items():
        Bs = [r["B"] for r in rows.values()]
        print(f"{d}: {len(rows)} tasks, B median {statistics.median(Bs):.0f} (min {min(Bs)}, max {max(Bs)})")
    print(f"max_steps {h['max_steps']} (p99 {h['steps']['p99']} over {h['steps']['n']} trials)")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Run the unit tests and the integration tests**

Run: `uv run pytest tests/test_budgets_cli.py -v`
Expected: 2 passed.
Run (needs part C's airline preload and `task_ids`): `uv run pytest -m integration tests/test_budgets_integration.py -v`
Expected: 2 passed in about 10 s. The step-cap values are pinned: n 516, p99 42.7, max 51,
max_steps 44. If part C's task list differs from 26 / 103, the first test says so before
anything else.

- [ ] **Step 5: Commit**

```bash
git add harness/budgets.py tests/test_budgets_cli.py tests/test_budgets_integration.py
git commit -m "Budgets CLI: python -m harness.budgets writes budgets/<model-slug>.json from a clean tree

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

### Task B6: Offline firing replay

**Files:**
- Create: `harness/replay.py`, `tests/test_replay.py`
- Modify: `tests/test_budgets_integration.py` (append)

**"Request stated" (PREREG item).** A first firing counts as after the request when some customer
turn before it matches the request lexicon of a state-changing action. Two variants are reported:
- `request_any` (proposed primary): the lexicon of **any** write tool of the domain. It asks the
  question the gate is about: has the customer asked for something to be changed?
- `request_gold`: only the lexicon of the task's **gold** write tools. It is stricter but misses
  customers whose request the policy turns into another write (airline 14, 19, 23, 29 ask for a
  change; gold is cancel + book), so it under-counts by design.

Both are regexes (`REQUEST_TERMS`), frozen in PREREG with the threshold. The first-fire CSV
carries every customer turn before the firing so that 30 random rows can be checked by hand
(B7 Step 4). Episodes that never fire are excluded from this share (they are in the firing rate).

- [ ] **Step 1: Write the failing tests**

`tests/test_replay.py`:
```python
"""Offline firing replay (spec §6.2, §11 G2). A stub manager keeps these independent of L1."""
import csv
import json

import pytest

pytest.importorskip("tau2")

from harness import budgets, replay, tokens  # noqa: E402
from harness.tokens import count_tokens  # noqa: E402


class StubManager:
    """Fires when the history it is given exceeds B (the shared trigger), counts rounds."""

    def __init__(self, policy, B, r):
        assert policy == "L1"
        self.B, self.r, self.rounds, self.calls = B, r, 0, []

    def compact(self, history):
        self.calls.append(len(history))
        assert [m["_idx"] for m in history] == list(range(len(history)))
        if count_tokens(history) > self.B:
            self.rounds += 1
            return history, {"rule": "truncate"}
        return history, None


@pytest.fixture(autouse=True)
def _stub(monkeypatch):
    tokens.reset()
    monkeypatch.setattr(replay, "make_manager", StubManager)
    yield
    tokens.reset()


PRE = [{"role": "assistant", "content": "Hi, how can I help?"}]
LIVE = [
    {"role": "user", "content": "Hello, I need help with my email address."},
    {"role": "assistant", "content": "Sure, what do you need?"},
    {"role": "user", "content": "I want to return the lamp from order #W1. " + "It flickers. " * 40},
    {"role": "assistant", "content": "Let me look."},
    {"role": "user", "content": "###STOP###"},
]


def test_request_lexicon():
    assert replay.request_match(["My email address is a@b.c"], ["modify_user_address"]) is None
    assert replay.request_match(["I moved last week"], ["modify_user_address"]) == "moved"
    assert replay.request_match(["I'd like to return a lamp"], ["return_delivered_order_items"]) == "return"
    assert set(replay.REQUEST_TERMS) == set().union(*replay.t.WRITE_TOOLS.values())


def test_first_firing_after_the_request():
    B = count_tokens(PRE + LIVE[:2]) + 5        # crossed only once the long request is in
    e = replay.replay_trial(PRE, LIVE, B, 0.5, ["return_delivered_order_items", "cancel_pending_order"],
                            ["cancel_pending_order"])
    assert e["fired"] and e["rounds"] == 1
    f = e["first"]
    assert (f["live_msgs"], f["user_turns"]) == (3, 2)
    assert f["request_any"] == "return" and f["request_gold"] is None
    assert "flickers" in f["user_text"]


def test_never_fires_under_a_large_budget():
    e = replay.replay_trial(PRE, LIVE, 10**6, 0.5, ["return_delivered_order_items"], [])
    assert not e["fired"] and e["first"] is None and e["rounds"] == 0


def test_main_writes_report_and_first_fire_csv(tmp_path):
    b = budgets.build_budgets({"retail": ["0"]}, "cl100k")
    bf = tmp_path / "cl100k.json"
    bf.write_text(json.dumps(b))
    replay.main(["--budgets", str(bf), "--out", str(tmp_path / "rep" / "qwen3.5-9b")])
    rep = json.loads((tmp_path / "rep" / "qwen3.5-9b.json").read_text())
    pooled = rep["results"]["no_refetch"]["0.5"]["pooled"]
    assert pooled["episodes"] == 4 and pooled["firing_rate"] == pooled["fired"] / 4
    assert set(rep["results"]) == {"no_refetch", "raw"}
    rows = list(csv.DictReader(open(tmp_path / "rep" / "qwen3.5-9b.first_fire.csv")))
    assert len(rows) == rep["results"]["no_refetch"]["0.3"]["pooled"]["fired"] + rep["results"]["raw"]["0.3"]["pooled"]["fired"]
```

- [ ] **Step 2: Run them to verify they fail**

Run: `uv run pytest tests/test_replay.py -v`
Expected: collection error `ImportError: cannot import name 'replay' from 'harness'`.

- [ ] **Step 3: Implement**

`harness/replay.py`:
```python
"""Offline firing replay: does compaction fire, and after the customer's request? (FP2 §2.7; spec §6.2, §11 G2)

No GPU and no LLM. Each reference trial is replayed as an episode would see it: the task's
preload, then the trial's live dialogue appended message by message. Before every assistant
message (one agent LLM call) the history so far goes through make_manager("L1", B, r).compact,
exactly as CompactingAgent calls it. Per episode we record whether it fired, and at the
first firing how many customer turns had been said and whether a request had been stated.

The first firing depends only on B (every policy shares the trigger), so firing rate and
request-before-first-fire are the same for every r; r changes only the later rounds.

"Request stated" (PREREG item): some customer turn before the first firing matches the
request lexicon of a state-changing action.
  request_any   any WRITE action of the domain (primary)
  request_gold  one of this task's gold WRITE actions (stricter: misses customers who ask
                for a change the policy turns into another write)
Both are regexes over the customer's text, so the CSV of first firings is checked by hand.

CLI:  python -m harness.replay --budgets budgets/qwen3.5-9b.json [--out results/replay/qwen3.5-9b]
"""
import argparse
import csv
import json
import re
import statistics
from pathlib import Path

from harness import budgets
from harness import tau2_adapter as t
from harness import tokens
from harness.context_manager import make_manager

FIRING_THRESHOLD = 0.70        # FP2 §2.7
VARIANTS = ("no_refetch", "raw")   # primary: no_refetch, the dialogue B was built from
CSV_FIELDS = ["variant", "domain", "task", "trial", "B", "live_msgs", "user_turns",
              "history_tokens", "request_any", "request_gold", "user_text"]

REQUEST_TERMS = {
    # retail
    "cancel_pending_order": r"\bcancel",
    "exchange_delivered_order_items": r"\b(exchang|swap|switch|replac|trade)",
    "return_delivered_order_items": r"\b(return|refund|send (it|them) back)",
    "modify_pending_order_address": r"(?<!email )\baddress|\bship(ping)? (it )?to\b",
    "modify_user_address": r"(?<!email )\baddress|\bmoved\b",
    "modify_pending_order_items": r"\b(chang|modif|swap|switch|exchang|instead|upgrad"
                                  r"|different (size|colou?r|option|version|model))",
    "modify_pending_order_payment": r"\b(payment|pay (with|using|by)|paypal|gift card|credit card)",
    # airline
    "book_reservation": r"\b(book|new (flight|reservation|trip))",
    "cancel_reservation": r"\b(cancel|refund)",
    "update_reservation_flights": r"\b(chang|modif|switch|reschedul|rebook|upgrad|downgrad"
                                  r"|mov(e|ing)|cabin|class|later flight|earlier flight)",
    "update_reservation_baggages": r"\b(bag|baggage|luggage|suitcase)",
    "update_reservation_passengers": r"\b(passenger|travell?er|name)",
    "send_certificate": r"\b(compensat|certificate|voucher|refund|reimburs|delay|cancell?ed)",
}


def request_match(user_turns: list[str], write_tools) -> str | None:
    """The first lexicon hit for any of `write_tools` in the customer's turns, else None."""
    for text in user_turns:
        for w in write_tools:
            m = re.search(REQUEST_TERMS[w], text or "", re.I)
            if m:
                return m.group(0)
    return None


def replay_trial(pre: list[dict], live: list[dict], B: int, r: float,
                 domain_writes, gold_writes) -> dict:
    """Replay one trial through a fresh L1 manager; report the first firing and the rounds."""
    mgr = make_manager("L1", B, r)
    hist = list(pre)
    first = None
    for d in live:
        if d["role"] == "assistant":
            _view, event = mgr.compact([dict(m, _idx=i) for i, m in enumerate(hist)])
            if event is not None and first is None:
                users = [m.get("content") or "" for m in hist[len(pre):] if m["role"] == "user"]
                first = {
                    "live_msgs": len(hist) - len(pre), "user_turns": len(users),
                    "history_tokens": tokens.count_tokens(hist),
                    "request_any": request_match(users, domain_writes),
                    "request_gold": request_match(users, gold_writes),
                    "user_text": " || ".join(u.replace("\n", " ") for u in users),
                }
        hist.append(d)
    return {"fired": first is not None, "first": first, "rounds": mgr.rounds}


def _summary(eps: list[dict]) -> dict:
    fired = [e for e in eps if e["fired"]]
    n, k = len(eps), len(fired)
    share = (lambda key: round(sum(e["first"][key] is not None for e in fired) / k, 4) if k else None)
    return {
        "episodes": n, "fired": k, "firing_rate": round(k / n, 4) if n else None,
        "firing_gate_pass": (k / n >= FIRING_THRESHOLD) if n else None,
        "request_any_before_first_fire": share("request_any"),
        "request_gold_before_first_fire": share("request_gold"),
        "user_turns_before_first_fire_median": statistics.median(e["first"]["user_turns"] for e in fired) if k else None,
        "rounds_mean": round(statistics.mean(e["rounds"] for e in eps), 3) if n else None,
    }


def replay_all(b: dict, rs=budgets.RS) -> tuple[dict, list[dict]]:
    """Replay every task in budgets file `b`; returns (report, first-firing rows)."""
    eps: dict = {}
    rows = []
    for domain, tasks in b["tasks"].items():
        dom_writes = sorted(t.WRITE_TOOLS[domain])
        for tid, row in tasks.items():
            task = t.load_task(domain, tid)
            preload = budgets._build_preload(domain, tid)
            if budgets.preload_sha256(preload) != row["preload_sha256"]:
                raise budgets.BudgetMismatch(f"{domain} {tid}: preload differs from the budgets file")
            pre = budgets.strip_idx(t.to_dicts(preload))
            calls = budgets.preload_calls(pre)
            gold = sorted({w["name"] for w in t.gold_writes(task, domain)})
            for k, trial in enumerate(budgets.reference_trials(domain)[tid]):
                for variant in VARIANTS:
                    live = budgets.live_dialogue(trial, calls, drop_refetch=variant == "no_refetch")
                    for r in rs:
                        e = replay_trial(pre, live, row["B"], r, dom_writes, gold)
                        eps.setdefault((variant, r), {}).setdefault(domain, []).append(e)
                        if r == rs[0] and e["fired"]:
                            rows.append({"variant": variant, "domain": domain, "task": tid, "trial": k,
                                         "B": row["B"], **e["first"]})
    report = {"header": {k: b["header"][k] for k in ("model_slug", "tokenizer", "tokenizer_sha256",
                                                      "factor", "git_sha")},
              "firing_threshold": FIRING_THRESHOLD, "results": {}}
    for (variant, r), by_dom in eps.items():
        res = {d: _summary(v) for d, v in by_dom.items()}
        res["pooled"] = _summary([e for v in by_dom.values() for e in v])
        report["results"].setdefault(variant, {})[str(r)] = res
    return report, rows


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="Offline firing replay of the reference trajectories.")
    p.add_argument("--budgets", required=True, help="budgets/<model-slug>.json")
    p.add_argument("--out", default=None, help="output stem (default results/replay/<model-slug>)")
    a = p.parse_args(argv)
    b = budgets.load_budgets(a.budgets)
    tokens.configure(b["header"]["tokenizer"], b["header"]["tokenizer_family"])
    if tokens.tokenizer_sha256() != b["header"]["tokenizer_sha256"]:
        raise budgets.BudgetMismatch("tokenizer differs from the one the budgets were built with")
    report, rows = replay_all(b)
    stem = str(a.out or budgets.ROOT / "results" / "replay" / b["header"]["model_slug"])
    Path(stem).parent.mkdir(parents=True, exist_ok=True)
    Path(stem + ".json").write_text(json.dumps(report, indent=1) + "\n")
    with open(stem + ".first_fire.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        w.writeheader()
        w.writerows(rows)
    for variant, by_r in report["results"].items():
        s = by_r[str(budgets.RS[0])]["pooled"]
        print(f"{variant}: firing {s['firing_rate']:.1%} (gate {'PASS' if s['firing_gate_pass'] else 'FAIL'}), "
              f"request before first fire: any {s['request_any_before_first_fire']:.1%}, "
              f"gold {s['request_gold_before_first_fire']:.1%}")
    print(f"wrote {stem}.json and {stem}.first_fire.csv")


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Run the unit tests**

Run: `uv run pytest tests/test_replay.py -v`
Expected: 4 passed.

- [ ] **Step 5: Append the integration test with the real, stateful L1 (needs part A)**

Append to `tests/test_budgets_integration.py`:
```python


def test_replay_with_the_stateful_L1(study):
    """Needs the stateful context manager (P1b part A): later rounds depend on r."""
    from harness import replay

    _, b = study
    small = {"header": b["header"],
             "tasks": {d: dict(list(rows.items())[:3]) for d, rows in b["tasks"].items()}}
    report, rows = replay.replay_all(small)
    res = report["results"]["no_refetch"]
    assert res["0.5"]["pooled"]["episodes"] == 24
    assert res["0.3"]["pooled"]["firing_rate"] == res["0.7"]["pooled"]["firing_rate"]
    assert res["0.3"]["pooled"]["rounds_mean"] <= res["0.7"]["pooled"]["rounds_mean"]
    assert rows
```
Run: `uv run pytest -m integration tests/test_budgets_integration.py -v`
Expected: 3 passed. The last assertion is the sawtooth (spec §6.3): with (1 − r)·B tokens between
firings, r = 0.3 fires no more often than r = 0.7. With FP3's stateless L1 every call after the first
firing counts as a round, so this check only means something once part A has landed.

- [ ] **Step 6: Commit**

```bash
git add harness/replay.py tests/test_replay.py tests/test_budgets_integration.py
git commit -m "Offline firing replay: firing rate and request-before-first-fire on reference trials

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

### Task C6 (merge fix: `termination` is now the plain value `user_stop`, see A5): Scripted-LLM episodes (gold replay + two mutated replays)

**Files:**
- Test: `tests/test_scripted_gold_episode.py`

This is an integration test over C1–C4 and the real orchestrator, `CompactingAgent`, `run_episode` and evaluator. No production code changes, so it passes on its first run once C1–C4 are in. Before C1/C3 it failed with `KeyError: 'airline'` and `AssertionError: preload builder is retail-only`. The two mutated replays are its negative controls. The third mutated replay in spec §14, "wrong order", is **deferred to P5**. Under today's greedy `label_writes` it would come out as `wrong-argument`. Spec §2.5 requires a matched pair to target the same order, which makes it `missing` plus an extra write. That rule arrives with P5's Hungarian matcher.

- [ ] **Step 1: Write the test**

`tests/test_scripted_gold_episode.py`:
```python
"""Scripted-LLM episodes (spec §14): a fake `generate` replays the gold calls through the
real orchestrator, preload, CompactingAgent (L0) and evaluator. A gold replay must score
1.0 with every effective gold write labelled correct. No LLM calls."""
import pytest

pytest.importorskip("tau2")

import tau2.user.user_simulator as user_simulator  # noqa: E402
from tau2.data_model.message import AssistantMessage, ToolCall  # noqa: E402
from tau2.data_model.tasks import InitialState  # noqa: E402

import harness.agent  # noqa: E402
from harness import tau2_adapter as t  # noqa: E402
from harness.context_manager import make_manager  # noqa: E402
from harness.episode import build_preload, effective_gold_writes  # noqa: E402
from harness.evaluator import label_writes  # noqa: E402


def _scripted(replies):
    """A fake generate that returns the next reply, built at call time: τ² orders the
    trajectory by message timestamps, so messages must not be created in advance."""
    replies = iter(replies)

    def generate(**kwargs):
        reply = next(replies)
        if isinstance(reply, str):
            return AssistantMessage(role="assistant", content=reply)
        name, args, call_id = reply
        return AssistantMessage(role="assistant", content=None, tool_calls=[
            ToolCall(id=call_id, name=name, arguments=args, requestor="assistant")])
    return generate


def _run(monkeypatch, domain, tid, mutate=lambda calls: calls):
    """Preload + scripted agent replaying the (mutated) gold calls + scripted user."""
    task = t.load_task(domain, tid)
    task.initial_state = InitialState(
        message_history=build_preload(domain, task, t.fresh_environment(domain)))
    calls = mutate([(a.name, dict(a.arguments), f"gold_{i}")
                    for i, a in enumerate(task.evaluation_criteria.actions)])
    monkeypatch.setattr(harness.agent, "generate", _scripted(calls + ["All done."]))
    monkeypatch.setattr(user_simulator, "generate", _scripted(["Hi, I need help.", "###STOP###"]))
    res = t.run_episode(domain, task, "scripted", "scripted", seed=0,
                        manager=make_manager("L0", trigger_budget_B=10**9, r=0.5),
                        max_steps=200)
    assert res["termination"] == "user_stop"
    labels = label_writes(effective_gold_writes(domain, task), res["agent_writes"])
    return res["reward"], [l["label"] for l in labels]


@pytest.mark.parametrize("domain,tid", [("airline", "7"), ("retail", "64")])
def test_gold_replay_scores_1_with_all_writes_correct(monkeypatch, domain, tid):
    reward, labels = _run(monkeypatch, domain, tid)
    assert reward == 1.0
    assert labels and labels == ["correct"] * len(labels)


def test_dropped_write_scores_0_and_is_missing(monkeypatch):
    # airline 7: update_reservation_flights, then two cancel_reservation writes.
    def drop_first_write(calls):
        i = next(i for i, c in enumerate(calls) if c[0] in t.WRITE_TOOLS["airline"])
        return calls[:i] + calls[i + 1:]
    reward, labels = _run(monkeypatch, "airline", "7", drop_first_write)
    assert reward == 0.0
    assert labels == ["missing", "correct", "correct"]


def test_swapped_payment_scores_0_and_is_wrong_argument(monkeypatch):
    # retail 20: modify_pending_order_items paid by gift_card_4332117; the customer
    # also has paypal_3798357 (a same-customer confusion).
    def swap_payment(calls):
        return [(n, {**a, "payment_method_id": "paypal_3798357"} if n == "modify_pending_order_items"
                 else a, i) for n, a, i in calls]
    reward, labels = _run(monkeypatch, "retail", "20", swap_payment)
    assert reward == 0.0
    assert labels == ["wrong-argument"]
```

- [ ] **Step 2: Run it**

Run: `uv run pytest tests/test_scripted_gold_episode.py -v`
Expected: 4 passed (≈2 s). If it errors with `ValueError: Tool message expected. Got AssistantMessage`, the fake `generate` is returning messages built in advance. τ² orders the trajectory by timestamp, so `_scripted` must build each reply when it is called.

- [ ] **Step 3: Run the full suite**

Run: `uv run pytest -q` then `uv run pytest -q -m integration`
Expected: all pass. (Part C alone measured 86 fast + 1 integration test; the merged suite has more.)

- [ ] **Step 4: Commit**

```bash
git add tests/test_scripted_gold_episode.py
git commit -m "Scripted-LLM episodes: gold replay scores 1.0, dropped write and swapped payment score 0.0

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```


---

## Phase 6: freeze budgets and close out

### Task B7: Generate and commit the frozen budgets (before the pilot)

**When:** after parts A and C are merged and preflight passes 129/129 (the budgets file hashes the
preload, so the preload must be final), on a clean tree, before P3's pilot. Built on the Mac (no
GPU; network only for `fetch`). Both candidate agents get a file now, so G1 (Nov 22) can pick
either without another build. PREREG (P2) then pins the chosen file's sha256 and its
`header.max_steps`.

**Files:**
- Create: `budgets/qwen3.5-9b.json`, `budgets/qwen3-8b.json`, `results/replay/qwen3.5-9b.{json,first_fire.csv}`, `results/replay/qwen3-8b.{json,first_fire.csv}`
- Modify: `docs/DEVIATIONS.md`

- [ ] **Step 1: Build both budgets files from a clean tree**

```bash
git status --porcelain --untracked-files=no      # must print nothing
uv run python -m harness.tokens fetch
HF_HUB_OFFLINE=1 uv run python -m harness.budgets --tokenizer qwen3.5-9b
HF_HUB_OFFLINE=1 uv run python -m harness.budgets --tokenizer qwen3-8b
```
Expected for each (numbers near the measured ones above):
```
airline: 26 tasks, B median ~2566 (min ~1433, max ~4719)
retail: 103 tasks, B median ~12523 (min ~1648, max ~22920)
max_steps 44 (p99 42.7 over 516 trials)
wrote …/budgets/qwen3.5-9b.json
```

- [ ] **Step 2: Replay both**

```bash
HF_HUB_OFFLINE=1 uv run python -m harness.replay --budgets budgets/qwen3.5-9b.json
HF_HUB_OFFLINE=1 uv run python -m harness.replay --budgets budgets/qwen3-8b.json
```
Expected (Qwen3.5-9B, measured with a prototype preload):
```
no_refetch: firing 100.0% (gate PASS), request before first fire: any 98.6%, gold 91.1%
raw: firing 100.0% (gate PASS), request before first fire: any 92.6%, gold 81.0%
wrote …/results/replay/qwen3.5-9b.json and …/results/replay/qwen3.5-9b.first_fire.csv
```
If the firing gate fails, stop: G2 says to lower the 0.25 factor and rebuild as a new file,
which is a user decision.

- [ ] **Step 3: Check the budgets against preflight's overflow check**

Run: `uv run python -c "import json; b=json.load(open('budgets/qwen3.5-9b.json')); print(max(r['P']+2*r['D_ref'] for d in b['tasks'].values() for r in d.values()))"`
Expected: about 29,300, so P + 2·D_ref + the ~4.8k pinned prompt stays under 40,960.

- [ ] **Step 4: Hand-check the request lexicon (user, 15 minutes)**

```bash
uv run python - <<'EOF'
import csv, random
rows = [r for r in csv.DictReader(open("results/replay/qwen3.5-9b.first_fire.csv")) if r["variant"] == "no_refetch"]
for r in random.Random(20261207).sample(rows, 30):
    print(r["domain"], r["task"], r["trial"], "| any:", r["request_any"] or "-", "| gold:", r["request_gold"] or "-")
    print("   ", r["user_text"][:400], "\n")
EOF
```
For each row, decide whether the customer had stated a request for a change. Record "agree k/30"
for `request_any` in the commit message below and in the PREREG draft.

- [ ] **Step 5: Add the DEVIATIONS entries (below) and commit**

```bash
git add budgets/ results/replay/ docs/DEVIATIONS.md
git commit -m "Freeze budgets for qwen3.5-9b and qwen3-8b; offline replay (firing 100%, request-any k/30 hand-agreed)

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

### Task A8: Record Part A deviations; full suite (last task)

**Files:**
- Modify: `docs/DEVIATIONS.md`

- [ ] **Step 1: Append the entries below** (from "DEVIATIONS.md entries"). Number them after the last entry in the file. The text assumes D2–D5; renumber if other parts landed entries first, and replace `2026-11-2x` with the commit date.

- [ ] **Step 2: Run the whole suite**

Run: `uv run pytest -q`
Expected: all pass, then `uv run pytest -q -m integration` (needs cached tokenizers; run `uv run python -m harness.tokens fetch` once) also all pass.

- [ ] **Step 3: Commit**

```bash
git add docs/DEVIATIONS.md
git commit -m "DEVIATIONS: sawtooth compaction, user-query stub, protected units, placeholder format

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```


---

## Appendix: reference material from the three parts

### Part A — Compaction correctness and agent robustness (defects 1, 2, 6, 7, 8) (scope)

**Scope.** This part rewrites `harness/context_manager.py` as a stateful, per-episode manager. It fires only when the *visible* history exceeds B and compacts to ≤ r·B, which gives the FP2 sawtooth (defect 1). L2's fallback now always truncates to ≤ r·B, and the event's rule says what actually happened (defect 2). Assistant tool calls and all of their results form atomic units that are never split, and the newest unit is protected (defect 6). Views never carry a system message, and a view with no user turn gets one neutral stub (defect 7). On the agent side (defect 8), an empty reply is retried with seed + k and then ends the episode as `agent_empty`. LiteLLM errors are classified: context overflow becomes τ²'s `CONTEXT_WINDOW_EXCEEDED`, infrastructure errors are retryable, and malformed model output is final. `run_episode` closes such runs itself and keeps the trajectory, because at the pinned SHA τ² lets agent exceptions escape `Orchestrator.run()` with no `SimulationRun`. Agent `max_tokens = 2048`; the orchestrator timeout is 1200 s. L3/L4 are out of scope; `ContextManager._compact_round`, `summarized` and `summary_block()` are the hooks P2 fills in.

**Facts verified in τ² @ `96a3ef9`** (they drive the design; nothing in `tau2bench/` is edited):
- `Orchestrator.run()` (`orchestrator.py:260-291`) has no `except`. An exception from `agent.generate_next_message` escapes after `_cleanup()`, so no `SimulationRun` exists. Only `runner/progress.run_with_retry` turns exceptions into `INFRASTRUCTURE_ERROR`, and it does so with `messages=[]`. We call `run_simulation` directly, so today any agent exception crashes `run_one`.
- `TerminationReason.CONTEXT_WINDOW_EXCEEDED` exists (`data_model/simulation.py:1290`), but nothing in τ² sets it.
- `generate()` (`utils/llm_utils.py:355-511`) returns an `AssistantMessage` with `content=None, tool_calls=None` on an empty reply. The orchestrator's `agent_msg.validate()` then raises `ValueError` (`orchestrator.py:861`, `message.py:284-289`). LiteLLM's `num_retries` never sees it.
- Malformed tool-call arguments raise `json.JSONDecodeError` inside `generate()` (`llm_utils.py:479-486`).
- `evaluate_simulation` returns reward 0.0 for any reason other than `agent_stop`/`user_stop` (`evaluator/evaluator.py:119-129`).
- After an agent exception the orchestrator still has `to_role == AGENT`, so `orch._finalize()` builds a valid `SimulationRun` from the kept trajectory (pinned by `tests/test_agent_termination.py`).
- LiteLLM 1.82.6 maps vLLM's "This model's maximum context length is …" to `ContextWindowExceededError`, but not newer vLLM wording ("… is longer than the maximum model length …"). We match both.

### File map (Part A)

| File | Status | Responsibility |
|---|---|---|
| `harness/context_manager.py` | rewrite | Stateful per-episode manager; `units`, `protected`, L0/L1/L2, user-query guard, events; P2 hooks |
| `harness/errors.py` | create | `AgentTermination` family (`label`, τ² `reason`, `retryable`); `classify_llm_error` |
| `harness/agent.py` | rewrite | `CompactingAgent`: empty-reply retry with seed + k, error mapping, `model_call` trace record |
| `harness/tau2_adapter.py` | modify | `from_dicts` turns the stub into a `UserMessage`; `close_early`; `run_episode` catches endings, sets orchestrator timeout, returns plain termination + `retryable` |
| `harness/config.py` | modify | `RunConfig.agent_max_tokens = 2048`; agent `llm_args` gains `max_tokens` (2 lines) |
| `harness/episode.py` | modify (1 line, flagged) | `run_one` summary carries `retryable` |
| `docs/DEVIATIONS.md` | modify | Entries for the sawtooth, the stub, the protected set, the placeholder format |
| `tests/test_context_manager_state.py` | create | Defects 1, 2, 6: sawtooth, state, events, L2 fallback, units |
| `tests/test_context_manager_guard.py` | create | Defect 7 on dicts: no system message, stub |
| `tests/test_bridge_guard.py` | create | Defect 7 through the τ² bridge and the agent |
| `tests/test_errors.py` | create | Error classification |
| `tests/test_agent_robustness.py` | create | Empty-reply retry, error mapping in the agent |
| `tests/test_agent_termination.py` | create | `run_episode` closes runs ended by exceptions (agent and simulator) |
| `tests/test_episode_retryable.py` | create | `run_one` passes `retryable` through |
| `tests/test_config.py` | modify | Exact-dict assertion gains `max_tokens`; new cap test |

All commands run from the worktree root `/Users/kushalkrishnappa/Playground/context-compaction-bench/.claude/worktrees/fp4`. No test needs a GPU, an LLM or the network. Tests that touch τ² use `pytest.importorskip("tau2")`, and every LLM call is replaced by a fake. The termination tests also point both endpoints at `http://127.0.0.1:9/v1`, so a regression fails offline instead of calling out.

### Part B: Tokenizer, frozen budgets, step cap, offline firing replay (scope)

**Scope.** This part makes every token count and every budget come from the agent model's own
tokenizer, freezes the per-task trigger budgets in a committed file, and checks offline (no GPU)
that compaction will fire, and fire after the customer has said what they want.
- **Tokenizer (spec §6.2):** `tokens.configure(spec)` takes `cl100k` (default, tests), a local
  `tokenizer.json`, or `hf:<repo>@<sha>` (cached; offline on Delta). Each message is rendered the
  way the model's chat template renders it (ChatML; Qwen3 tool calls as JSON, Qwen3.5 as XML) and
  then tokenized. The rendering is checked character for character against the two real chat
  templates (committed as small fixtures), and the counts against the real tokenizers (±1%).
- **Defect 5 + frozen budgets (spec §6.1–6.2):** `harness/budgets.py` builds
  `budgets/<model-slug>.json` (B = P + 0.25·D_ref per task, the three targets, hashes). `run_one`
  stops hard-coding `d_ref_tokens=1900` and `max_steps=30`; it reads B, the target and the step
  cap from `RunConfig.budgets_file` and refuses a file built with another tokenizer or preload.
- **Step cap (spec §6.6):** `max_steps` = p99 of the reference step counts, rounded up, plus one
  (τ²'s off-by-one; see Open question 1). Computed by `budgets.py` and recorded in the file header.
- **Offline firing replay (spec §6.2, §11 G2):** `harness/replay.py` replays every reference trial
  through `make_manager("L1", B, r)` and reports the firing rate (gate ≥ 70%) and the share of
  firings that come after the customer's request, plus a CSV of every first firing for hand
  checking.

**Out of scope (other P1b parts):** the stateful context manager (part A), airline preload,
`_resolve_user_id`, `task_ids` and preflight (part C), trace logging of our count beside vLLM's
`usage.prompt_tokens` (P2 trace format).

### Facts verified for this part (2026-11-20, read-only experiments in the scratch dir)

- **Reference trajectories:** `tau2bench/data/tau2/results/final/gpt-4.1-2025-04-14_{airline,retail}_default_gpt-4.1-2025-04-14_4trials.json`.
  Airline 50 tasks × 4 trials = 200 simulations, retail 114 × 4 = 456; every one ends `user_stop`.
  `messages[0]` is τ²'s greeting `"Hi! How can I help you today?"`. Both files load with
  `tau2.data_model.simulation.Results.load`, so `tau2_adapter.to_dicts` applies unchanged.
- **Study trials:** 26 airline + 103 retail tasks = 129 tasks, 516 trials.
- **τ² step semantics** (`tau2bench/src/tau2/orchestrator/orchestrator.py`): the greeting and an
  injected `message_history` are not steps; each agent message, user message, or batch of tool
  results from one assistant message is one step (`step_count += 1`, line 895).
  `_check_termination` (line 744) sets `MAX_STEPS` once `step_count >= max_steps`, **even after the
  user's `###STOP###`**, and the evaluator scores any non-stop termination 0 (`evaluator.py:119`).
  So a cap of S lets only trajectories of ≤ S − 1 steps end normally.
- **Step counts:** median 23, p99 42.7 (`statistics.quantiles(..., method="inclusive")`), max 51
  (airline p99 42.88, retail 41.0). Spec rule → 43; with the off-by-one → **44**.
- **Installed:** `tokenizers` 0.23.3, `huggingface_hub` 1.33.0, `jinja2` 3.1.6 (all transitive
  today), `tiktoken` 0.14.0. `transformers` is **not** installed and is not needed.
- **Pinned HF revisions** (match `docs/setup/delta.md` §5): Qwen/Qwen3.5-9B
  `c202236235762e1c871ad0ccb60c8ee5ba337b9a` (`tokenizer.json` sha256 `5f9e4d49…cb42`),
  Qwen/Qwen3-8B `b968826d9c46dd6066d109eabc6255188de91218` (`tokenizer.json` sha256 `aeb13307…dae4`).
  Qwen3.5-9B ships `chat_template.jinja` (7,756 B); Qwen3-8B keeps it in `tokenizer_config.json`.
- **Rendering and calibration:** the renderer below reproduces both templates' history text
  exactly (a fixture with parallel calls, nested/bool/float/None arguments, empty results,
  unicode, padded text). With the real tokenizers, our count equals the template's token count
  exactly on retail task 0 preload + full reference trials, and is 4 tokens low per assistant
  turn after the last user turn on mid-tool-loop views for Qwen3.5 (empty `<think>` block),
  at most −0.06%. Qwen/cl100k ratio on these histories is 1.16–1.20.
- **Budgets measured with a scratch prototype of the per-order preload** (part C builds the real
  one, so the committed numbers will differ slightly), Qwen3.5-9B tokenizer:

  | Domain | P median / max | D_ref median | B median (IQR) | targets r = 0.3 / 0.5 / 0.7 (median) |
  |---|---|---|---|---|
  | Airline (26) | 1.9k / 3.9k | 2.4k | 2.6k (2.2–3.7k) | 0.8k / 1.3k / 1.8k |
  | Retail (103) | 12.2k / 22.0k | 2.0k | 12.5k (8.9–15.3k) | 3.8k / 6.3k / 8.8k |

  Qwen3-8B values are 1–3% lower (B median 12.4k retail, 2.5k airline). Worst case P + 2·D_ref is 29.3k (retail 55) and 19.0k
  (airline 18); with the ~4.8k pinned prompt this stays under 40,960.
- **Replay** (first firing is identical under any policy and any r, so it was measured with
  today's L1): firing rate 516/516 = 100% in both dialogue variants. Request stated before the
  first firing, no-refetch variant: any-write lexicon 98.6% (airline 100%, retail 98.3%),
  gold-write lexicon 91.1% (85.6% / 92.5%); raw variant 92.6% and 81.0%. Median customer turns
  before the first firing: 4 (no-refetch), 3 (raw).
- **Speed (Mac):** budgets for 129 tasks ≈ 6 s; full replay ≈ 22 s.
- **Found for part C:** today's `_resolve_user_id` raises `ValueError: Order not found` on retail
  46 and 47 (their first gold `get_order_details` argument, `#9502126`, does not exist).

### Interfaces

**Provided by this part (other parts may call these):**
- `harness.tokens`: `count_tokens(messages) -> int` (unchanged signature), `configure(spec, family=None)`,
  `count_text(s) -> int`, `tokenizer_sha256() -> str`, `current() -> {"spec","family","sha256"}`,
  `reset()`, `render(messages, family=None) -> list[str]`, `PINNED`, `slug(spec)`.
  Default when never configured: cl100k with Qwen3.5 rendering.
- `harness.budgets`: `load_budgets(path) -> dict`, `task_budget(budgets, domain, task_id) -> {"P","D_ref","B","targets"}`,
  `d_ref(domain, task_id) -> int`, `preload_sha256(preload) -> str` (use this one hash in
  preflight and trace `meta`), `episode_budget(cfg, preload) -> dict`, `step_cap(task_ids) -> dict`,
  `BudgetMismatch`.

**Assumed from the other parts (not changed here):**
- Part A: `harness.context_manager.make_manager(policy, trigger_budget_B, r)` returns a fresh
  stateful manager; `manager.compact(history) -> (view, event | None)` is called with the full
  history so far (dicts as from `to_dicts`, with `_idx`), and `manager.rounds` counts firings.
  Its target must be `int(r * B)`, the value this part writes as `targets[str(r)]`.
- Part C: `episode.build_preload(domain, task, env)` works for `"retail"` and `"airline"` and is
  deterministic (same messages every call, so `preload_sha256` is stable); `episode.task_ids(domain)`
  returns 26 airline / 103 retail ids; `tau2_adapter.WRITE_TOOLS["airline"]` exists (the six
  airline write tools), which `task_ids` and `gold_writes` need anyway.
- Unit tests in this part use only retail tasks 0 and 1, so they pass before part C lands; the
  integration tests and the CLIs need part C, and the replay integration test needs part A.

### File map (part B)

| File | Status | Responsibility |
|---|---|---|
| `harness/tokens.py` | rewrite | Tokenizer selection (cl100k / local file / `hf:<repo>@<sha>`), chat-format rendering, counts, sha256, `fetch` |
| `harness/budgets.py` | create | Reference trials, re-fetch removal, P / D / D_ref / B / targets, step cap, budgets file build / load / lookup, `episode_budget`, CLI |
| `harness/replay.py` | create | Offline firing replay through `make_manager("L1", B, r)`, request lexicon, report + first-fire CSV, CLI |
| `harness/config.py` | modify | `RunConfig.max_steps` default `None`; new `tokenizer`, `budgets_file` |
| `harness/episode.py` | modify | `run_one`: configure the tokenizer, B / target / cap from `budgets.episode_budget`; remove `budget_B` |
| `harness/run.py` | modify | `--tokenizer`, `--budgets`; `--max-steps` default `None` |
| `pyproject.toml`, `uv.lock` | modify | Direct deps `tokenizers`, `huggingface_hub`; dev dep `jinja2`; `integration` marker, deselected by default |
| `tests/fixtures/chat_templates/qwen3-8b.jinja`, `qwen3.5-9b.jinja`, `sources.json` | create | The two pinned chat templates, verbatim, with repo / revision / sha256 |
| `tests/chat_template_util.py` | create | Renders a committed template like transformers / vLLM (test helper) |
| `tests/test_tokens.py` | rewrite | Tokenizer unit tests (keeps the three existing tests) |
| `tests/test_tokens_calibration.py` | create | Integration: ±1% against the real template + tokenizer |
| `tests/test_budgets.py`, `tests/test_budgets_cli.py` | create | Budgets unit tests |
| `tests/test_episode_budgets.py` | create | `run_one` reads the budgets file (defect 5) |
| `tests/test_replay.py` | create | Replay unit tests with a stub manager |
| `tests/test_budgets_integration.py` | create | Integration: all 129 tasks, step cap, replay with the real L1 |
| `tests/test_config.py`, `tests/test_episode_preload.py`, `tests/test_run_cli.py` | modify | New defaults; drop `budget_B`; new CLI flags |
| `budgets/qwen3.5-9b.json`, `budgets/qwen3-8b.json` | generate, commit | Frozen budgets (before the pilot) |
| `results/replay/<slug>.json`, `results/replay/<slug>.first_fire.csv` | generate, commit | Replay report and first-fire rows |
| `docs/DEVIATIONS.md` | modify | Entries listed below |

All commands run from the worktree root `/Users/kushalkrishnappa/Playground/context-compaction-bench/.claude/worktrees/fp4`.

### Part C: Domains and preload, task list, gold replay (defect 4), preflight (scope)

**Scope.** This part makes the harness run both domains and proves, before any GPU hour is spent, that every one of the 129 study tasks is sound. Concretely:
- **Airline preload and per-order retail preload** (ticket fp4-kz1.10). Airline gets the profile followed by every reservation. Retail gets the profile, then each order followed by that order's products, deduplicated *within* the order. Today's code deduplicates *across* orders, which contradicts FP2 §2.2 and spec §6.5, so 58 of the 103 retail tasks get a different preload. Neither domain preloads an identity lookup. A rewritten `_resolve_user_id` reads the airline reservation's owner, and it also fixes a live bug: today it crashes on retail 46 and 47, and `select_tasks` hides the crash.
- **Task list** (ticket fp4-kz1.11): `task_ids(domain)`, `EXCLUDED_GOLD`, and a new `NOOP_GOLD` for retail 110 (see Verified facts).
- **Defect 4** (ticket fp4-kz1.4): `tau2_adapter.replay_gold` replays the gold actions and raises if any gold write misbehaves, instead of swallowing the error as τ²'s evaluator does. `tau2bench/` is not edited.
- **`harness/preflight.py`** (ticket fp4-kz1.11): runs every spec §6.5 check over all 129 tasks, writes `preflight.json`, and provides `require_preflight()`, which the sweep calls before it starts.
- **Scripted-LLM integration tests** (spec §14): the gold replay plus two of the three mutated replays. The third, "wrong order", is deferred to P5, because its expected label depends on P5's primary-record matching rule.

**Out of scope (other parts):**
- `run_one`'s budget lines, `budget_B` and `harness/budgets.py`
- `harness/tokens.py`
- `harness/context_manager.py`, `harness/agent.py` and `tau2_adapter.compact_view`

**Ordering and dependencies.**
- C1 → C2 → C3 → C4 have no dependency on the other parts.
- **C5 (preflight) must run after the budgets part's task that creates `harness/budgets.py` (`budgets.d_ref(domain, task_id) -> int`) and the tokens task that adds `tokens.configure(spec)`.** `preflight.py` imports `harness.budgets` at module level and calls `tokens.configure` in `main`. The unit tests monkeypatch both.
- C6 (scripted episodes) should run after the agent and context-manager tasks. It patches `harness.agent.generate` (the name `CompactingAgent` calls) and builds the manager with `make_manager("L0", trigger_budget_B=10**9, r=0.5)`. If those names or that signature change, update the two lines in `_run`.

All commands run from the worktree root `/Users/kushalkrishnappa/Playground/context-compaction-bench/.claude/worktrees/fp4`. All code below was run in a scratch copy of the repo against the pinned τ² clone, and every test passed (C1–C6: 40 fast tests plus the slow test, which takes ≈42 s).

### File map (Part C)

| File | Status | Responsibility |
|---|---|---|
| `harness/tau2_adapter.py` | modify | `WRITE_TOOLS["airline"]`; `tool_type`; `read_tool_output` raises on error; `pinned_prompt_dicts`; `GoldReplayError`, `replay_gold`, `env_reward` (defect 4) |
| `harness/episode.py` | modify | module docstring; `EXCLUDED_GOLD`, `NOOP_GOLD`, `excluded_tools`, `noop_tools`, `effective_gold_writes`, `study_tasks`, `task_ids`; `RECORD_OWNER`, `IDENTITY_LOOKUPS`, `_resolve_user_id`, `preload_calls`, `build_preload` (both domains, same signature), `assert_preload_matches` (READ check), `select_tasks`. **Not** `run_one`/`budget_B`. |
| `harness/preflight.py` | create | All-129-task checks → `preflight.json`; `require_preflight()` for the sweep; CLI `python -m harness.preflight` |
| `pyproject.toml` | (merged) | No change: uses B1's `integration` marker |
| `docs/DEVIATIONS.md` | modify | Entries C-a, C-b, C-c below |
| `tests/test_adapter_tools.py` | create | WRITE tools match τ²; failing reads raise |
| `tests/test_task_ids.py` | create | Pinned task lists and write counts; exclusions |
| `tests/test_episode_preload.py` | rewrite | Both preloads, per-order dedup, resolver, READ-only check. Drops the `budget_B` assertion (budget_B belongs to the budgets part) |
| `tests/test_gold_replay.py` | create | Defect 4: τ² swallows, `replay_gold` raises; gold = 1.0, preload alone = 0.0 |
| `tests/test_preflight.py` | create | Per-task checks, overflow, clone check, `require_preflight`, CLI; all-129 test (`integration` marker) |
| `tests/test_scripted_gold_episode.py` | create | Scripted `generate`: gold replay → 1.0 and all correct; dropped write; swapped payment |

### Verified facts (measured 2026-11-20 on τ² `96a3ef92329baf908ffe9dfe188cea34e8701d2a`, no LLM calls)

Scripts: `.../scratchpad/p1b/scratch-C/{counts,replay,preload,defect4,dups,resolve}.py`.

**Task and write counts match the spec.**

| | airline | retail |
|---|---|---|
| tasks (`base` split = all) | 50 | 114 |
| tasks with a gold write | 26 | 104 |
| gold writes | 49 | 176 |
| after `EXCLUDED_GOLD` | **26 tasks / 49 writes** | **103 tasks / 174 writes** |

- Airline writes by tool: `update_reservation_flights` 20, `cancel_reservation` 11, `book_reservation` 10, `update_reservation_baggages` 5, `update_reservation_passengers` 3.
- Every gold action in both domains has requestor `assistant`.
- Retail 105 has exactly one gold write. Removing it and 64's exchange gives 176 − 2 = 174.

**Gold replay on a fresh DB, every action in order:**
- All 49 airline gold writes return `error=False` and change the DB hash.
- Retail: **3 writes behave unexpectedly, not 2.**
  - 64 `exchange_delivered_order_items` → `Error: Non-delivered order cannot be exchanged` (excluded, as expected).
  - 105 `exchange_delivered_order_items` → `Error: Insufficient gift card balance to pay for the price difference` (excluded, as expected).
  - **110 `modify_user_address` → `error=False` but the DB hash is unchanged.** It sets Sophia Martin's default address to `760 Elm Avenue, Suite 564, Houston TX 77034`, which is already her address. The task's instructions say she "moved", but the DB already holds the new address. Spec §6.5's check "every effective gold write ... changes the DB hash" therefore **fails as written** on this write. Proposed resolution, implemented above:
    - `NOOP_GOLD` lists the write.
    - Preflight asserts the exact behaviour: success and no change.
    - The write stays effective, so the counts stay 174.
    - The alternative is in Open questions.
- Some gold *reads* fail on purpose and are not checked: retail 2/3/4 `get_product_details`, 35/37/38/54/55 `find_user_id_by_email`, 39 `find_user_id_by_name_zip`, 46/47 `get_order_details`.

**Defect 4 evidence.** `EnvironmentEvaluator.calculate_reward(..., strict_replay=True)` returns:
- retail 105, empty trajectory (agent did nothing): **1.0**. Log: `WARNING ... Error in golden actions exchange_delivered_order_items(...): Insufficient gift card balance ...`
- retail 105, trajectory with the failing gold write: 1.0
- retail 64, trajectory that skips the exchange: 1.0

The `try/except Exception: logger.warning` at `evaluator_env.py:104-113` swallows the error. The gold env therefore never changes for that write, and both DB hashes match.

**With the per-order preload, across all 129 tasks (`run_preflight`):**
- Every preloaded call is a READ tool and matches the live read.
- The gold trajectory (preload + gold calls) scores **1.0 on 129/129**.
- The preload alone scores **0.0 on 129/129**, including 110, whose other two writes change the DB.
- Runtime ≈41 s.

**Customer resolution.**
- All 129 tasks resolve to exactly one user, and every source agrees.
- Airline: 9 tasks have a `user_id` argument. **14 are reservation-only**: 7, 11, 12, 15, 16, 17, 18, 19, 21, 22, 30, 33, 37, 40. They resolve through `get_reservation_details(...).user_id`.
- Retail: today's resolver **crashes on 46 and 47** (`ValueError: Order not found`, gold looks up `#9502126`), and `select_tasks` silently skips them. The new resolver skips the failing lookup and gets `daiki_johnson_9523` from the other orders. That agrees with `find_user_id_by_name_zip` for Daiki Johnson, 80273.

**Preload sizes and overflow headroom** (cl100k via `harness.tokens.count_tokens`; pinned prompt = τ² system prompt + JSON tool schemas):

| | airline | retail (per order, within-order dedup) | retail (today: across-order dedup) |
|---|---|---|---|
| P median / max | 1,556 / 3,205 (task 40) | **9,384 / 16,854 (tasks 54, 55; 24 calls)** | 8,648 / 15,398 |
| pinned prompt | 4,684 | 4,671 | |

- Within-order dedup changes 58 of the 103 retail tasks (82 cross-order repeats); 23 tasks also contain a product twice within one order.
- FP2 §2.2's table (median 10.9k, max 19.4k Qwen-est.) came from cross-order dedup: cl100k 8,583 / 15,245.
- Worst cases of P + pinned + 2·D_ref (D_ref = FP2 reference median with re-fetches removed, cl100k):

| task | P | D_ref | total |
|---|---|---|---|
| retail 55 | 16,854 | 3,035 | **27,595** |
| retail 104 | 16,190 | 3,216 | 27,293 |
| retail 103 | 16,190 | 2,567 | 25,995 |
| retail 54 | 16,854 | 2,134 | 25,793 |
| airline 18 | 2,204 | 6,797 | 20,482 |

- Against the 40,960-token window, cl100k leaves **13,365 tokens of headroom (67% used)**.
- Qwen estimate for retail 55 (digit-adjusted, as FP2): P ≈ 21,479 (×1.274) + pinned ≈ 4,793 + 2·3,035·1.2 ≈ 7,284 → **≈ 33.6k, ≈ 7.4k headroom (82% used)**.
- The per-order preload is therefore expected to pass. The real check reruns with the agent's tokenizer.

**Other:**
- The τ² clone has an untracked `out/` directory. The clean-tree check ignores untracked files, as `scripts/setup_tau2.sh` does.
- `tau2bench` in the worktree is a symlink to the main checkout's clone.

### Existing tests under the new design

All FP3 context-manager tests still pass unchanged. This was checked by running them against both the A1 and the final module.
- `test_context_manager.py::test_l0_is_identity`: L0 never fires; the history has a user turn, so no stub is added and no system message is present; `out == HIST`.
- `test_l1_no_fire_under_budget`: the visible view ≤ B returns `(history, None)`.
- `test_l1_truncates_to_target_and_keeps_newest`: the newest pair is the newest unit, which is protected. Since A2, `view[0]` is the stub because the only user turn (`"start"`) is dropped, but the test only checks `out[-1]`/`out[-2]` and `≤ target or overshoot`.
- `test_l2_masks_old_tool_results_keeps_args`: the newest result is protected; the placeholder keeps the tool name.
- `test_context_manager_pairing.py` (both): whole-unit dropping cannot orphan a result; the stub has no tool fields.
- `test_bridge.py`: L0 still round-trips the same objects. In the L2 case the fallback now also truncates and drops the only user turn, so a stub `UserMessage` leads the view. The test asserts only element types, at least one masked copy, and `view[-1] is msgs[-1]`, so it still passes. Before A2's `from_dicts` change this would `KeyError: '_idx'`, which is why A2 changes both files together.
- `test_config.py::test_llm_args_wires_endpoints_and_temperatures` **must change** (A6): its exact-dict assertion gains `"max_tokens": 2048`.
- `test_smoke.py::test_norm_termination`: unchanged and passing. `run_episode` now returns `"agent_stop"` instead of `"TerminationReason.AGENT_STOP"`; `norm_termination` handles both.

### Interfaces Part A relies on (for the merge)

- **`harness.tokens.count_tokens(messages)`** (Part B's tokenizer). The views it receives contain dicts with extra keys `_idx` and `_stub`, a stub `{"role": "user", "content": STUB_USER_TEXT, "_stub": True}`, assistant tool-call messages with `content: None`, and masked tool messages whose `content` is the placeholder. It must ignore keys starting with `_` and accept `content=None`. Part A's own tests monkeypatch `harness.context_manager.count_tokens` with a character counter, so they do not depend on the tokenizer. The existing FP3 tests use only relative sizes.
- **Offline firing replay** (Part B). `make_manager("L1", B, r).compact(prefix)` must be called with growing prefixes at the points where τ² calls the agent: after a user message, and after the last tool result of a unit (see `agent_call_points` in `tests/test_context_manager_state.py`). Calling it after every message changes the count. Firings are the non-`None` events; `mgr.rounds` equals their number. Calling it with a shorter history raises `ValueError`, so the replay needs a new manager per trajectory.
- **Manager API:** `make_manager(policy, trigger_budget_B, r)` returns a new manager. Its attributes are `.B`, `.target`, `.rounds`, `.stub_inserts`, `.dropped`, `.masked`, `.summarized` and `.view(history)`; the last rebuilds the current view without side effects, which is useful for `measures.reconstruct_view`. Event keys: `round, policy, rule, B, target, tokens_before, tokens_after, overshoot, dropped, masked, summarized, view_idx, stub, history_len`. `rule` ∈ {`truncate`, `mask`, `mask+truncate`, `none`}. The `dropped`/`masked`/`summarized` lists hold only the indices changed in *that* round, and `view_idx` is the full set of visible indices after it.
- **Trace records written by Part A** (the frozen §6.7 format may rename them):
  - `model_call`: `call, history_len, view_len, compaction, stub, retries`
  - `early_end`: `label, retryable, error`, from `run_episode`
- **`run_episode` return:** `termination` is now the plain value. τ²'s reason value is used for normal ends; our label is used for `agent_empty`, `context_window_exceeded`, `agent_error` and `infrastructure_error`. The new key `retryable` is added. In τ²'s `SimulationRun`, `agent_empty` appears as `termination_reason = agent_error`, with `info.harness_termination = "agent_empty"` (τ² has no such reason). The evaluator in layer 2 should read `info.harness_termination` first.
- **`config.py`:** Part A adds only `agent_max_tokens` and the `max_tokens` key. Part B/C's `tokenizer` and `budgets_file` fields are independent.

### Hook for P2 (L3/L4), not implemented here

An L3/L4 class subclasses `ContextManager` and:
- sets `policy` and `compacts = True`;
- implements `_compact_round(history, all_units)`: it moves folded indices into `self.summarized` (which hides them from the view, like `dropped`), may fall back to `self._truncate_oldest`, and returns its rule string;
- overrides `summary_block()` to return the delimited summary text.

P2 then wires `summary_block()` into `CompactingAgent._generate_next_message`, appending it to the single leading system message (spec §6.4). `protected()`, `units()`, the guard and the event already cover the summarized indices.

### Merge notes (interfaces this part assumes)

- `harness.budgets.d_ref(domain: str, task_id: str) -> int`, in the configured tokenizer's units. Imported at module level by `preflight.py`.
- `harness.tokens.configure(spec: str)`, plus the existing `count_tokens(list[dict]) -> int`. Preflight's `main` calls `configure(--tokenizer)` and stores the spec in the report. `require_preflight(path, tokenizer=...)` refuses a report made with another tokenizer.
- The pinned-prompt size comes from `tau2_adapter.pinned_prompt_dicts(domain)`, which uses τ²'s `SYSTEM_PROMPT` and the tool schemas. If the tokens or budgets part defines the pinned prompt differently (e.g. rendered with the chat template), preflight should call that instead.
- `build_preload(domain, task, env) -> list[Message]` keeps its signature. `_resolve_user_id(task, env)` keeps its signature and reads the domain from `env.get_domain_name()`.
- C6 patches `harness.agent.generate` and `tau2.user.user_simulator.generate`, and calls `t.run_episode(domain, task, model, user_model, seed=, manager=, max_steps=)` and `make_manager("L0", trigger_budget_B=, r=)`.
- `tests/test_episode_preload.py` is rewritten here and no longer imports `budget_B`. If the budgets part also edits that file, keep this version and move any budget assertion into the budgets part's tests.
- Not done here (owned by `run_one`'s owner): `run_one`'s summary labels use `t.gold_writes` (raw), so retail 64's excluded exchange is always labelled `missing`. It should call `episode.effective_gold_writes(cfg.domain, task)`.
- The sweep (P4) must call `preflight.require_preflight(path, tokenizer=cfg.tokenizer)` before submitting any episode.

### DEVIATIONS.md entries

```markdown
## D2 (2026-11-2x): Compaction is a sawtooth on the visible history (spec §16.1 takes effect)

- **FP3 did:** compared the full history to B on every call, so after the first firing
  compaction fired every call (a sliding window at r·B).
- **Now:** one stateful manager per episode fires only when the visible history exceeds B
  and compacts it to <= r·B, as FP2 §2.3 states. Rounds are counted per episode.
- **Effect on results:** FP3 dry-run numbers are not comparable; rounds now mean firings.

## D3 (2026-11-2x): Neutral stub user message when no user turn is visible

- **FP2 says:** nothing; the Qwen3.5 chat template raises on a view with no user query.
- **Done:** if a compacted view holds no user turn, `[Earlier messages in this
  conversation are not shown.]` is inserted as the first view message. It is identical under every
  policy, never stored in the trajectory, and counted toward the view's tokens. Calls
  that needed it are counted (`stub_inserts`, trace `stub`). L0 never needs it.
- **Effect on results:** a few tokens; possible small cue that history was cut. Reported
  as a per-policy count.

## D4 (2026-11-2x): Protected set = newest unit plus newest tool unit

- **FP2 §2.3:** "the newest tool call and its result are never compacted"; spec §6.3:
  "the newest unit is never compacted". They differ when the agent is called after a
  customer turn (the newest unit is then the customer's message).
- **Done:** both are protected; units between them may be compacted. If the protected
  units alone exceed r·B, the target is overshot and `overshoot` is logged.
- **Effect on results:** the record the agent just looked up survives the customer's reply.

## D5 (2026-11-2x): L2 placeholder shows the arguments as JSON

- **FP2 example:** `[output hidden: get_order_details(order_id="#W2378156")]`.
- **Done:** `[output hidden: get_order_details({"order_id": "#W2378156"})]` (the FP3
  format: the arguments string τ² sends to the model). The IDs stay visible either way.
- **Effect on results:** none intended.
```

### DEVIATIONS.md entries (part B)

Numbers `D?` are assigned when the three parts are merged.

```markdown
## D? (2026-11-2x): Step cap is p99 + 1, not p99

- **Spec §6.6 planned:** `max_steps` = p99 of reference step counts, rounded up (43).
- **Done instead:** `max_steps` = ceil(p99) + 1 = 44 (p99 = 42.7 over the 516 reference
  trials of the 129 study tasks; max 51).
- **Why:** τ² sets the termination reason to `max_steps` as soon as `step_count >= max_steps`,
  even when that step was the user's stop message (`orchestrator.py:744`), and scores every
  non-stop termination 0. With a cap of 43, a 43-step conversation that ended normally
  would be scored as a failure.
- **Effect on results:** one more step is allowed; 3 of the 516 reference trials
  (0.6%) would hit the cap, against 6 (1.2%) at 43. Hitting the cap is a recorded outcome (spec §6.6).

## D? (2026-11-2x): Budgets recomputed with the agent tokenizer in chat format

- **FP2 §2.2/§2.4 planned:** budgets recomputed with the agent's own tokenizer before the sweep
  (the FP2 table used cl100k × 1.12–1.25 estimates).
- **Done:** every history count renders each message as the model's chat template does
  (ChatML; Qwen3 JSON / Qwen3.5 XML tool calls; tool `name` not counted) and tokenizes it
  with the pinned `tokenizer.json`. Calibrated against the real templates: exact on whole
  reference histories, at most 0.06% low on mid-tool-loop views (Qwen3.5's empty `<think>`
  block after the last user turn is not counted).
- **Effect on results:** with the per-order retail preload, median B is about 12.5k (retail)
  and 2.6k (airline) Qwen3.5 tokens, against FP2's 11.4k and 2.4k estimates. Frozen in
  `budgets/<model>.json` before the pilot.

## D? (2026-11-2x): Re-fetch removal matches the exact preloaded call

- **FP2 §2.4 / feasibility analysis:** a reference tool call counted as a re-fetch when its
  first argument, without `#`, named any preloaded record.
- **Done instead:** a re-fetch is a call whose tool name and full arguments equal a preloaded
  call. A call with a malformed id (e.g. no `#`) returned an error, not the record, so it is
  now kept as dialogue.
- **Effect on results:** D_ref changes by a few tokens on a handful of tasks.

## D? (2026-11-2x): Request-before-first-fire defined by a request lexicon

- **Spec §9/§11 (new gate, §16 item 5):** share of episodes whose customer request is stated
  before the first firing.
- **Done:** a first firing is "after the request" when a customer turn before it matches the
  write-request lexicon of the domain (`harness/replay.py: REQUEST_TERMS`, primary) or of the
  task's gold writes (stricter, reported). Hand-checked on 30 sampled first firings.
- **Effect on results:** none on outcomes; it defines a gate.
```

### DEVIATIONS.md entries

Renumber at merge (after the last `D<n>`), and replace `2026-11-2x` with the commit date.

```markdown
## C-a (2026-11-2x): Retail preload deduplicates products within each order

- **FP2 §2.2 / spec §6.5:** each order is followed by the product details of that order's products.
- **Done:** as specified. A product that appears in two orders is fetched after each of them. The FP3 harness and FP2's feasibility numbers deduplicated across orders, so FP2's preload table understates retail P.
- **Effect:** retail P (cl100k) median 8.6k → 9.4k and max 15.4k → 16.9k. Retail B rises with it, and so does the realism of the "other orders" distractors. The worst case P + pinned + 2·D_ref is 27.6k cl100k (≈33.6k Qwen estimate), under the 40,960 window. Preflight enforces this.

## C-b (2026-11-2x): Retail 110's address write is a no-op; preflight accepts it

- **Spec §6.5:** every effective gold write, replayed after the preload, returns error=False and changes the DB hash.
- **Done instead:** retail 110's `modify_user_address` sets the address the user already has, so it succeeds without changing the DB. It is listed in `NOOP_GOLD`, and preflight asserts exactly that behaviour (success, no change). The write stays an effective gold write, so the counts stay 49 + 174.
- **Effect:** an agent that notices the address is already current and skips the call still scores task success, but that gold write is labelled *missing*. That is one write out of 174.

## C-c (2026-11-2x): Defect 4 is fixed beside τ², not inside it; the clean-tree check ignores untracked files

- **Spec §4/§6.5:** gold replay must fail loudly; the τ² clone must be at the pinned SHA with a clean tree.
- **Done:** τ²'s evaluator still scores the episodes. It still swallows gold-action errors, and the pinned clone is not edited. `tau2_adapter.replay_gold` and preflight prove, once per DB and before any sweep, that every effective gold write succeeds and changes the DB, and that the excluded writes fail. The DB and gold are fixed, so this covers every episode. The clean-tree check uses `git status --untracked-files=no`, like `scripts/setup_tau2.sh`. The clone has an untracked `out/` directory.
- **Effect:** none on results.
```

