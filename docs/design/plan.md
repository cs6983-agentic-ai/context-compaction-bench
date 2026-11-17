# FP3 Agentic Harness — Implementation Plan

> **Note:** paths in this document predate the 2026-11-17 repo restructure. `00-project/research/fp3/` is now the repo root, and the course PDFs are in `docs/handouts/` and `docs/submissions/`. See the root `README.md` for the current layout.

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a working FP3 agentic harness that runs retail τ²-bench episodes under three context-compaction policies (L0/L1/L2) through a local Ollama model, labels each gold write correct/wrong-argument/missing, logs JSONL traces, and renders them to HTML.

**Architecture:** A `CompactingAgent` subclasses τ²-bench's LLM agent and runs a `ContextManager` over the history before each model call. All τ²-bench-specific calls are isolated behind `tau2_adapter.py`; every other module (`context_manager`, `evaluator`, `trace`, `viewer`) operates on plain OpenAI-format message dicts and is fully unit-testable without τ²-bench or a GPU.

**Tech Stack:** Python 3.11+, `uv`, τ²-bench (pinned `96a3ef9`), LiteLLM, Ollama + Qwen2.5-7B-Instruct, `tiktoken`, `pytest`.

---

## Message format (the contract between modules)

Every module exchanges **OpenAI/LiteLLM-style message dicts**:

```python
# role == "system" | "user" | "assistant" | "tool"
{"role": "assistant", "content": None,
 "tool_calls": [{"id": "call_1", "type": "function",
                 "function": {"name": "get_order_details",
                              "arguments": '{"order_id": "#W123"}'}}]}
{"role": "tool", "tool_call_id": "call_1", "name": "get_order_details",
 "content": '{"order_id": "#W123", "status": "..."}'}
```

`ContextManager.compact()` receives **only the compactable history** (the pinned
system prompt + policy + tool schemas are concatenated by the agent *after*
compaction and never passed in).

## File structure

```
00-project/research/fp3/
  tau2bench/                 # pinned clone (reuse fp2 clone if present)
  harness/
    __init__.py
    config.py                # RunConfig dataclass
    tokens.py                # count_tokens() — tiktoken proxy
    trace.py                 # TraceLogger / read_trace  (no tau2 dep)
    context_manager.py       # ContextManager, L0, L1, L2  (no tau2 dep)
    evaluator.py             # label_writes()  (no tau2 dep)
    tau2_adapter.py          # ALL tau2-specific calls live here
    agent.py                 # CompactingAgent(subclass)  (depends on adapter)
    episode.py               # preload builder + single-episode runner
    run.py                   # CLI
    dryrun.py                # 15-episode matrix
    viewer.py                # JSONL -> HTML  (no tau2 dep)
  tests/
    test_tokens.py
    test_trace.py
    test_context_manager.py
    test_evaluator.py
    test_viewer.py
    test_episode_preload.py
  out/
  docs/{spec.md, plan.md, tau2-api-notes.md}
  README.md
```

**Parallelizable (no τ²-bench dependency):** Tasks 2–6, 11. **Sequential (discovery-gated):** Tasks 0, 1, 7, 8, 9, 10.

---

## Task 0: Environment spike + τ²-bench API discovery

**Goal:** prove the agent loop runs on local Ollama and document the exact τ²-bench API the adapter will wrap. This is not TDD — it is a spike that ends in written notes.

**Files:**
- Create: `00-project/research/fp3/docs/tau2-api-notes.md`
- Create: `00-project/research/fp3/harness/__init__.py` (empty)

- [ ] **Step 1: Locate or clone τ²-bench at the pinned commit**

```bash
cd 00-project/research/fp3
# Reuse the fp2 clone if present, else clone fresh:
if [ -d ../fp2/tau2 ]; then ln -s ../fp2/tau2 tau2bench; \
else git clone https://github.com/sierra-research/tau2-bench tau2bench && \
     cd tau2bench && git checkout 96a3ef9 && cd ..; fi
ls tau2bench/src/tau2
```
Expected: a `tau2` package with `domains/`, `agent/` (or similar), `registry.py`.

- [ ] **Step 2: Sync deps and install the websockets shim**

```bash
cd 00-project/research/fp3/tau2bench
uv sync
uv pip install --python .venv/bin/python websockets
```
Expected: venv builds; `uv run python -c "import tau2.registry"` prints nothing (no error).

- [ ] **Step 3: Install Ollama and pull the dev model**

```bash
# Install Ollama from https://ollama.com/download (or: brew install ollama)
ollama serve &            # starts local server on :11434
ollama pull qwen2.5:7b-instruct
ollama list
```
Expected: `qwen2.5:7b-instruct` listed. If the Mac has <16 GB RAM, also `ollama pull llama3.2:3b` as fallback.

- [ ] **Step 4: Verify LiteLLM reaches Ollama with tool calling**

Run:
```bash
cd 00-project/research/fp3/tau2bench
uv run python -c "
import litellm
r = litellm.completion(model='ollama_chat/qwen2.5:7b-instruct',
  messages=[{'role':'user','content':'Call get_time with no args.'}],
  tools=[{'type':'function','function':{'name':'get_time','description':'now','parameters':{'type':'object','properties':{}}}}])
print(r.choices[0].message.tool_calls)"
```
Expected: a non-empty `tool_calls` list. If `None`, the model is not tool-calling — switch model string to a tool-capable tag and re-run before proceeding.

- [ ] **Step 5: Run ONE unmodified retail task through τ²-bench's stock agent**

Use the repo's own CLI/runner (read `tau2bench/README.md` for the exact command; it is typically `uv run tau2 run ...` or `python -m tau2 ...`). Configure the agent **and** user-simulator model to `ollama_chat/qwen2.5:7b-instruct`, domain `retail`, a single task id, 1 episode.
Expected: the episode terminates and prints a reward. Save the console output to `docs/tau2-api-notes.md`.

- [ ] **Step 6: Document the API in `docs/tau2-api-notes.md`**

Record, by reading the source, the exact answers to:
1. The agent class to subclass and **the one method that builds the message list sent to the LLM** (name, signature, file:line).
2. The in-memory message/history format the agent uses (does it match our OpenAI dict format? note any conversion needed).
3. How a task's **gold actions** are represented (`task.evaluation_criteria` / `actions`? each action's `name` + `arguments`), and how to read the **initial database** and call a domain **read tool** programmatically.
4. How `task.initial_state.message_history` is consumed (to inject the preload).
5. How to call the environment evaluator / `calculate_reward` on a trajectory.
6. The exact run command and config object used in Step 5.

- [ ] **Step 7: Commit**

```bash
git checkout -b project/fp3-harness
git add 00-project/research/fp3/docs/tau2-api-notes.md 00-project/research/fp3/harness/__init__.py
git commit -m "FP3: tau2 env spike + API discovery notes"
```

---

## Task 1: Harness scaffolding + config

**Files:**
- Create: `00-project/research/fp3/harness/config.py`
- Create: `00-project/research/fp3/pyproject.toml`
- Create: `00-project/research/fp3/tests/__init__.py` (empty)

- [ ] **Step 1: Create `pyproject.toml`**

```toml
[project]
name = "fp3-harness"
version = "0.1.0"
requires-python = ">=3.11"
dependencies = ["litellm>=1.0", "tiktoken>=0.7", "pytest>=8.0"]

[tool.pytest.ini_options]
testpaths = ["tests"]
```

- [ ] **Step 2: Write `config.py`**

```python
from dataclasses import dataclass

@dataclass(frozen=True)
class RunConfig:
    domain: str = "retail"
    task_id: str = ""
    policy: str = "L0"          # L0 | L1 | L2
    r: float = 0.5              # kept fraction of B
    seed: int = 1
    model: str = "ollama_chat/qwen2.5:7b-instruct"
    user_model: str = "ollama_chat/qwen2.5:7b-instruct"
    api_base: str | None = None  # e.g. http://localhost:11434 (Ollama default via litellm)
    out_dir: str = "out"
```

- [ ] **Step 3: Install and smoke-test**

Run:
```bash
cd 00-project/research/fp3 && uv venv && uv pip install -e . && uv run pytest -q
```
Expected: `no tests ran` (0 collected) — environment is wired.

- [ ] **Step 4: Commit**

```bash
git add 00-project/research/fp3/harness/config.py 00-project/research/fp3/pyproject.toml 00-project/research/fp3/tests/__init__.py
git commit -m "FP3: harness scaffolding and RunConfig"
```

---

## Task 2: Token counting (`tokens.py`)

**Files:**
- Create: `harness/tokens.py`
- Test: `tests/test_tokens.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/test_tokens.py
from harness.tokens import count_tokens

def test_empty_history_is_zero():
    assert count_tokens([]) == 0

def test_counts_grow_with_content():
    short = [{"role": "user", "content": "hi"}]
    long = [{"role": "user", "content": "hello " * 100}]
    assert count_tokens(long) > count_tokens(short) > 0

def test_counts_tool_calls_and_results():
    msgs = [
        {"role": "assistant", "content": None,
         "tool_calls": [{"id": "c1", "type": "function",
             "function": {"name": "get_order_details",
                          "arguments": '{"order_id": "#W1"}'}}]},
        {"role": "tool", "tool_call_id": "c1", "name": "get_order_details",
         "content": '{"status": "delivered"}'},
    ]
    assert count_tokens(msgs) > 0
```

- [ ] **Step 2: Run to verify it fails**

Run: `cd 00-project/research/fp3 && uv run pytest tests/test_tokens.py -v`
Expected: FAIL — `ModuleNotFoundError: harness.tokens`.

- [ ] **Step 3: Implement `tokens.py`**

```python
# harness/tokens.py
import json
import tiktoken

_ENC = tiktoken.get_encoding("cl100k_base")  # proxy; swap to Qwen tokenizer for FP4

def _message_text(m: dict) -> str:
    parts = [m.get("role", ""), m.get("name", "") or "", m.get("content") or ""]
    for tc in m.get("tool_calls") or []:
        fn = tc.get("function", {})
        parts.append(fn.get("name", ""))
        parts.append(fn.get("arguments", "") or "")
    return "\n".join(p if isinstance(p, str) else json.dumps(p) for p in parts)

def count_tokens(messages: list[dict]) -> int:
    if not messages:
        return 0
    return sum(len(_ENC.encode(_message_text(m))) for m in messages)
```

- [ ] **Step 4: Run to verify it passes**

Run: `uv run pytest tests/test_tokens.py -v`
Expected: PASS (3 passed).

- [ ] **Step 5: Commit**

```bash
git add harness/tokens.py tests/test_tokens.py
git commit -m "FP3: token counting (cl100k proxy)"
```

---

## Task 3: Trace logger (`trace.py`)

**Files:**
- Create: `harness/trace.py`
- Test: `tests/test_trace.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/test_trace.py
from harness.trace import TraceLogger, read_trace

def test_roundtrip(tmp_path):
    path = tmp_path / "ep.jsonl"
    log = TraceLogger(str(path), meta={"task_id": "37", "policy": "L1"})
    log.step(kind="model_call", tokens_before=100, tokens_after=60,
             compaction={"policy": "L1", "rule": "truncate"})
    log.step(kind="tool_result", name="get_order_details")
    log.close(reward=1.0)
    records = read_trace(str(path))
    assert records[0]["kind"] == "meta"
    assert records[0]["task_id"] == "37"
    assert records[1]["tokens_after"] == 60
    assert records[-1]["kind"] == "end" and records[-1]["reward"] == 1.0
```

- [ ] **Step 2: Run to verify it fails**

Run: `uv run pytest tests/test_trace.py -v`
Expected: FAIL — `ModuleNotFoundError: harness.trace`.

- [ ] **Step 3: Implement `trace.py`**

```python
# harness/trace.py
import json, os

class TraceLogger:
    def __init__(self, path: str, meta: dict):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        self._f = open(path, "w")
        self._write({"kind": "meta", **meta})

    def _write(self, rec: dict):
        self._f.write(json.dumps(rec) + "\n")
        self._f.flush()

    def step(self, **fields):
        self._write(fields)

    def close(self, reward: float):
        self._write({"kind": "end", "reward": reward})
        self._f.close()

def read_trace(path: str) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]
```

- [ ] **Step 4: Run to verify it passes**

Run: `uv run pytest tests/test_trace.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add harness/trace.py tests/test_trace.py
git commit -m "FP3: JSONL trace logger"
```

---

## Task 4: ContextManager base + L0 (`context_manager.py`)

**Files:**
- Create: `harness/context_manager.py`
- Test: `tests/test_context_manager.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/test_context_manager.py
from harness.context_manager import make_manager

HIST = [
    {"role": "user", "content": "I want to return order W1"},
    {"role": "assistant", "content": None, "tool_calls": [
        {"id": "c1", "type": "function",
         "function": {"name": "get_order_details", "arguments": '{"order_id":"W1"}'}}]},
    {"role": "tool", "tool_call_id": "c1", "name": "get_order_details",
     "content": "x" * 400},
]

def test_l0_is_identity():
    mgr = make_manager("L0", trigger_budget_B=10, r=0.5)
    out, event = mgr.compact(HIST)
    assert out == HIST
    assert event is None
```

- [ ] **Step 2: Run to verify it fails**

Run: `uv run pytest tests/test_context_manager.py -v`
Expected: FAIL — `ModuleNotFoundError`.

- [ ] **Step 3: Implement the base + L0**

```python
# harness/context_manager.py
from harness.tokens import count_tokens

class ContextManager:
    def __init__(self, trigger_budget_B: int, r: float):
        self.B = trigger_budget_B
        self.r = r
        self.target = int(r * trigger_budget_B)

    def compact(self, messages: list[dict]):
        """Return (compacted_messages, event|None)."""
        raise NotImplementedError

    def _should_fire(self, messages):
        return count_tokens(messages) > self.B

class L0(ContextManager):
    def compact(self, messages):
        return messages, None

def make_manager(policy: str, trigger_budget_B: int, r: float) -> ContextManager:
    return {"L0": L0}[policy](trigger_budget_B, r)
```

- [ ] **Step 4: Run to verify it passes**

Run: `uv run pytest tests/test_context_manager.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add harness/context_manager.py tests/test_context_manager.py
git commit -m "FP3: ContextManager base + L0"
```

---

## Task 5: L1 truncation

**Files:**
- Modify: `harness/context_manager.py`
- Modify: `tests/test_context_manager.py`

- [ ] **Step 1: Add failing tests**

```python
# append to tests/test_context_manager.py
from harness.context_manager import make_manager  # already imported
from harness.tokens import count_tokens

def _big_history(n_pairs=6):
    msgs = [{"role": "user", "content": "start"}]
    for i in range(n_pairs):
        msgs.append({"role": "assistant", "content": None, "tool_calls": [
            {"id": f"c{i}", "type": "function",
             "function": {"name": "get_order_details",
                          "arguments": f'{{"order_id":"W{i}"}}'}}]})
        msgs.append({"role": "tool", "tool_call_id": f"c{i}",
                     "name": "get_order_details", "content": "y" * 300})
    return msgs

def test_l1_no_fire_under_budget():
    mgr = make_manager("L1", trigger_budget_B=10_000, r=0.5)
    hist = _big_history()
    out, event = mgr.compact(hist)
    assert out == hist and event is None

def test_l1_truncates_to_target_and_keeps_newest():
    hist = _big_history()
    B = count_tokens(hist) - 50          # force a fire
    mgr = make_manager("L1", trigger_budget_B=B, r=0.5)
    out, event = mgr.compact(hist)
    assert event is not None and event["policy"] == "L1"
    assert count_tokens(out) <= mgr.target or event.get("overshoot")
    assert out[-1] == hist[-1] and out[-2] == hist[-2]   # newest pair kept
```

- [ ] **Step 2: Run to verify they fail**

Run: `uv run pytest tests/test_context_manager.py -v`
Expected: FAIL — `KeyError: 'L1'` in `make_manager`.

- [ ] **Step 3: Implement L1**

```python
# add to harness/context_manager.py
class L1(ContextManager):
    def compact(self, messages):
        if not self._should_fire(messages):
            return messages, None
        before = count_tokens(messages)
        protected = messages[-2:] if len(messages) >= 2 else messages[:]
        head = messages[:len(messages) - len(protected)]
        while head and count_tokens(head + protected) > self.target:
            head = head[1:]
        out = head + protected
        event = {"policy": "L1", "rule": "truncate",
                 "tokens_before": before, "tokens_after": count_tokens(out),
                 "overshoot": count_tokens(out) > self.target}
        return out, event

# update the registry:
def make_manager(policy, trigger_budget_B, r):
    return {"L0": L0, "L1": L1}[policy](trigger_budget_B, r)
```

- [ ] **Step 4: Run to verify they pass**

Run: `uv run pytest tests/test_context_manager.py -v`
Expected: PASS (all).

- [ ] **Step 5: Commit**

```bash
git add harness/context_manager.py tests/test_context_manager.py
git commit -m "FP3: L1 truncation policy"
```

---

## Task 6: L2 observation masking

**Files:**
- Modify: `harness/context_manager.py`
- Modify: `tests/test_context_manager.py`

- [ ] **Step 1: Add failing tests**

```python
# append to tests/test_context_manager.py
def test_l2_masks_old_tool_results_keeps_args():
    hist = _big_history()
    B = count_tokens(hist) - 50
    mgr = make_manager("L2", trigger_budget_B=B, r=0.5)
    out, event = mgr.compact(hist)
    assert event is not None and event["policy"] == "L2"
    # at least one old tool result is now a placeholder keeping the tool name
    masked = [m for m in out if m["role"] == "tool"
              and isinstance(m["content"], str) and m["content"].startswith("[output hidden:")]
    assert masked
    assert "get_order_details" in masked[0]["content"]
    # newest tool result stays verbatim
    assert out[-1]["content"] == hist[-1]["content"]
```

- [ ] **Step 2: Run to verify it fails**

Run: `uv run pytest tests/test_context_manager.py::test_l2_masks_old_tool_results_keeps_args -v`
Expected: FAIL — `KeyError: 'L2'`.

- [ ] **Step 3: Implement L2**

```python
# add to harness/context_manager.py
import copy

def _args_for(messages, tool_call_id):
    for m in messages:
        for tc in m.get("tool_calls") or []:
            if tc.get("id") == tool_call_id:
                return tc["function"].get("arguments", "")
    return ""

class L2(ContextManager):
    def compact(self, messages):
        if not self._should_fire(messages):
            return messages, None
        before = count_tokens(messages)
        out = copy.deepcopy(messages)
        # indices of tool-result messages, oldest first, excluding the newest pair
        tool_idx = [i for i, m in enumerate(out[:-2]) if m["role"] == "tool"]
        for i in tool_idx:
            if count_tokens(out) <= self.target:
                break
            name = out[i].get("name", "tool")
            args = _args_for(out, out[i].get("tool_call_id"))
            out[i]["content"] = f"[output hidden: {name}({args})]"
        rule = "mask"
        if count_tokens(out) > self.target:          # fall back to truncation
            out, _ = L1(self.B, self.r).compact(out)
            rule = "mask+truncate"
        event = {"policy": "L2", "rule": rule,
                 "tokens_before": before, "tokens_after": count_tokens(out),
                 "overshoot": count_tokens(out) > self.target}
        return out, event

def make_manager(policy, trigger_budget_B, r):
    return {"L0": L0, "L1": L1, "L2": L2}[policy](trigger_budget_B, r)
```

- [ ] **Step 4: Run to verify it passes**

Run: `uv run pytest tests/test_context_manager.py -v`
Expected: PASS (all).

- [ ] **Step 5: Commit**

```bash
git add harness/context_manager.py tests/test_context_manager.py
git commit -m "FP3: L2 observation masking policy"
```

---

## Task 7: Evaluator (`evaluator.py`)

**Files:**
- Create: `harness/evaluator.py`
- Test: `tests/test_evaluator.py`

A **gold write** and an **agent write** are both `{"name": str, "arguments": dict}`.
`label_writes(gold, agent)` returns a list of `{"gold": ..., "label": ..., "matched": ...}`.

- [ ] **Step 1: Write failing tests**

```python
# tests/test_evaluator.py
from harness.evaluator import label_writes

GOLD = [
    {"name": "return_delivered_order_items",
     "arguments": {"order_id": "W1", "item_ids": ["i1", "i2"]}},
    {"name": "modify_pending_order_address",
     "arguments": {"order_id": "W2", "zip": "02115"}},
]

def test_all_correct_on_gold_replay():
    labels = label_writes(GOLD, [dict(g) for g in GOLD])
    assert [l["label"] for l in labels] == ["correct", "correct"]

def test_wrong_argument_detected():
    agent = [dict(GOLD[0]),
             {"name": "modify_pending_order_address",
              "arguments": {"order_id": "W2", "zip": "99999"}}]
    labels = label_writes(GOLD, agent)
    assert {l["label"] for l in labels} == {"correct", "wrong-argument"}

def test_missing_detected():
    labels = label_writes(GOLD, [dict(GOLD[0])])
    assert [l["label"] for l in labels] == ["correct", "missing"]

def test_item_ids_order_insensitive():
    agent = [{"name": "return_delivered_order_items",
              "arguments": {"order_id": "W1", "item_ids": ["i2", "i1"]}}]
    labels = label_writes([GOLD[0]], agent)
    assert labels[0]["label"] == "correct"
```

- [ ] **Step 2: Run to verify they fail**

Run: `uv run pytest tests/test_evaluator.py -v`
Expected: FAIL — `ModuleNotFoundError`.

- [ ] **Step 3: Implement `evaluator.py`**

```python
# harness/evaluator.py
def _norm(v):
    if isinstance(v, list):
        return sorted((_norm(x) for x in v), key=repr)
    if isinstance(v, dict):
        return {k: _norm(v[k]) for k in sorted(v)}
    return v

def _args_equal(a: dict, b: dict) -> bool:
    return _norm(a) == _norm(b)

def label_writes(gold: list[dict], agent: list[dict]) -> list[dict]:
    """Greedy match agent writes to gold writes of the same tool."""
    remaining = list(agent)
    out = []
    for g in gold:
        exact = next((a for a in remaining
                      if a["name"] == g["name"] and _args_equal(a["arguments"], g["arguments"])), None)
        if exact is not None:
            remaining.remove(exact)
            out.append({"gold": g, "matched": exact, "label": "correct"})
            continue
        same_tool = next((a for a in remaining if a["name"] == g["name"]), None)
        if same_tool is not None:
            remaining.remove(same_tool)
            out.append({"gold": g, "matched": same_tool, "label": "wrong-argument"})
        else:
            out.append({"gold": g, "matched": None, "label": "missing"})
    return out
```

- [ ] **Step 4: Run to verify they pass**

Run: `uv run pytest tests/test_evaluator.py -v`
Expected: PASS (4 passed).

- [ ] **Step 5: Commit**

```bash
git add harness/evaluator.py tests/test_evaluator.py
git commit -m "FP3: gold-write evaluator (correct/wrong-argument/missing)"
```

---

## Task 8: τ²-bench adapter (`tau2_adapter.py`)

**Goal:** isolate every τ²-bench-specific call behind one module, using the facts recorded in `docs/tau2-api-notes.md` (Task 0). Signatures are fixed here; bodies are filled from the notes.

**Files:**
- Create: `harness/tau2_adapter.py`

- [ ] **Step 1: Define the adapter interface (fill bodies from Task 0 notes)**

```python
# harness/tau2_adapter.py
"""All tau2-bench-specific access lives here. See docs/tau2-api-notes.md."""
from typing import Any

def load_task(domain: str, task_id: str) -> Any:
    """Return the tau2 Task object for (domain, task_id)."""
    ...

def gold_writes(task: Any) -> list[dict]:
    """Return gold WRITE actions as [{'name','arguments'}], write tools only."""
    ...

WRITE_TOOLS = {  # from fp2 inventory; confirm names in notes
    "retail": {"return_delivered_order_items", "modify_pending_order_items",
               "exchange_delivered_order_items", "cancel_pending_order",
               "modify_pending_order_address", "modify_user_address",
               "modify_pending_order_payment"},
}

def fresh_environment(domain: str, task: Any, seed: int) -> Any:
    """Return a tau2 environment on the task's initial DB."""
    ...

def read_tool_output(env: Any, tool_name: str, arguments: dict) -> str:
    """Call a READ tool on the environment; return its serialized output."""
    ...

def run_episode(env: Any, agent: Any, user_model: str, seed: int) -> dict:
    """Run agent<->user<->env to termination.
    Return {'messages': list[dict], 'agent_writes': list[dict], 'reward': float}."""
    ...

def calculate_reward(task: Any, messages: list[dict]) -> float:
    """Call tau2's EnvironmentEvaluator on a trajectory."""
    ...
```

- [ ] **Step 2: Fill each body from the Task 0 notes; verify by a scratch script**

Run:
```bash
cd 00-project/research/fp3 && uv run python -c "
from harness import tau2_adapter as t
task = t.load_task('retail', '<a real retail task id with gold writes>')
print('gold:', t.gold_writes(task))"
```
Expected: a non-empty list of `{'name','arguments'}` whose names are in `WRITE_TOOLS['retail']`.

- [ ] **Step 3: Commit**

```bash
git add harness/tau2_adapter.py
git commit -m "FP3: tau2 adapter isolating all benchmark-specific calls"
```

---

## Task 9: Preload episode builder + assertion (`episode.py`, part 1)

**Files:**
- Create: `harness/episode.py`
- Test: `tests/test_episode_preload.py`

- [ ] **Step 1: Write the failing assertion test**

```python
# tests/test_episode_preload.py
from harness import tau2_adapter as t
from harness.episode import build_preload, assert_preload_matches

def test_preload_outputs_match_read_tools():
    task = t.load_task("retail", "<a real retail task id>")
    env = t.fresh_environment("retail", task, seed=1)
    preload = build_preload("retail", task, env)          # list[dict] messages
    # every tool message in the preload equals the read tool's live output
    assert_preload_matches(preload, env)                  # raises on mismatch
    assert any(m["role"] == "tool" for m in preload)
```

- [ ] **Step 2: Run to verify it fails**

Run: `uv run pytest tests/test_episode_preload.py -v`
Expected: FAIL — `ModuleNotFoundError: harness.episode`.

- [ ] **Step 3: Implement `build_preload` + `assert_preload_matches`**

```python
# harness/episode.py  (part 1)
import json
from harness import tau2_adapter as t

def build_preload(domain: str, task, env) -> list[dict]:
    """Retail: profile -> each order -> each order's product details,
    as assistant tool_call + tool result pairs, ending with a greeting."""
    msgs, cid = [], 0
    def pair(name, args):
        nonlocal cid; cid += 1
        call_id = f"pre_{cid}"
        out = t.read_tool_output(env, name, args)
        return [
            {"role": "assistant", "content": None, "tool_calls": [
                {"id": call_id, "type": "function",
                 "function": {"name": name, "arguments": json.dumps(args)}}]},
            {"role": "tool", "tool_call_id": call_id, "name": name, "content": out},
        ]
    user_id = _resolve_user_id(task)                 # from gold/known_info; see notes
    msgs += pair("get_user_details", {"user_id": user_id})
    for order_id in _user_order_ids(env, user_id):
        msgs += pair("get_order_details", {"order_id": order_id})
        for item in _order_item_ids(env, order_id):
            msgs += pair("get_product_details", {"product_id": item})
    msgs.append({"role": "assistant",
                 "content": "Hi, thanks for calling support. How can I help?"})
    return msgs

def assert_preload_matches(preload: list[dict], env) -> None:
    for i, m in enumerate(preload):
        if m["role"] != "tool":
            continue
        call = preload[i - 1]["tool_calls"][0]["function"]
        live = t.read_tool_output(env, call["name"], json.loads(call["arguments"]))
        assert m["content"] == live, f"preload mismatch at {i}: {call['name']}"

# Helpers below read structured data from env; implement per docs/tau2-api-notes.md
def _resolve_user_id(task): ...
def _user_order_ids(env, user_id): ...
def _order_item_ids(env, order_id): ...
```

- [ ] **Step 4: Run to verify it passes**

Run: `uv run pytest tests/test_episode_preload.py -v`
Expected: PASS. If a mismatch fires, fix the helper that builds `args` until the preload reproduces the live read output exactly (this is the feasibility guarantee).

- [ ] **Step 5: Commit**

```bash
git add harness/episode.py tests/test_episode_preload.py
git commit -m "FP3: retail account-preload builder with correctness assertion"
```

---

## Task 10: CompactingAgent (`agent.py`)

**Files:**
- Create: `harness/agent.py`

- [ ] **Step 1: Implement the subclass (base class + method name from Task 0 notes)**

```python
# harness/agent.py
from harness.context_manager import make_manager
# from tau2... import <AgentBaseClass>   # exact import from docs/tau2-api-notes.md

class CompactingAgent(<AgentBaseClass>):
    """Runs a ContextManager over the compactable history before each model call."""
    def __init__(self, *args, policy="L0", trigger_budget_B=10_000, r=0.5,
                 trace=None, n_pinned=0, **kwargs):
        super().__init__(*args, **kwargs)
        self._mgr = make_manager(policy, trigger_budget_B, r)
        self._trace = trace
        self._n_pinned = n_pinned   # count of pinned prefix messages to exclude

    def <build_messages_method>(self, *a, **k):      # the one method from the notes
        messages = super().<build_messages_method>(*a, **k)
        pinned, history = messages[:self._n_pinned], messages[self._n_pinned:]
        compacted, event = self._mgr.compact(history)
        if event and self._trace:
            self._trace.step(kind="compaction", **event)
        return pinned + compacted
```

- [ ] **Step 2: Integration check — L0 equals stock behavior**

Run a single retail task twice through `run_episode` (Task 11): once with the stock
agent, once with `CompactingAgent(policy="L0")`. With a fixed seed and temperature 0,
the sequence of agent tool calls must be identical.
Run: `uv run python -m harness.run --task <id> --policy L0 --seed 1` (after Task 11)
Expected: same tool-call sequence as the stock run from Task 0 Step 5.

- [ ] **Step 3: Commit**

```bash
git add harness/agent.py
git commit -m "FP3: CompactingAgent subclass with ContextManager seam"
```

---

## Task 11: Single-episode runner + CLI (`episode.py` part 2, `run.py`)

**Files:**
- Modify: `harness/episode.py`
- Create: `harness/run.py`

- [ ] **Step 1: Implement `run_one` in `episode.py`**

```python
# harness/episode.py  (part 2) — append
import os
from harness import tau2_adapter as t
from harness.agent import CompactingAgent
from harness.trace import TraceLogger
from harness.evaluator import label_writes
from harness.tokens import count_tokens
from harness.config import RunConfig

def budget_B(preload: list[dict], d_ref_tokens: int) -> int:
    return count_tokens(preload) + int(0.25 * d_ref_tokens)

def run_one(cfg: RunConfig, d_ref_tokens: int = 1900) -> dict:
    task = t.load_task(cfg.domain, cfg.task_id)
    env = t.fresh_environment(cfg.domain, task, cfg.seed)
    preload = build_preload(cfg.domain, task, env)
    assert_preload_matches(preload, env)
    B = budget_B(preload, d_ref_tokens)
    trace_path = os.path.join(cfg.out_dir,
        f"{cfg.domain}_{cfg.task_id}_{cfg.policy}_r{cfg.r}_s{cfg.seed}.jsonl")
    log = TraceLogger(trace_path, meta={**cfg.__dict__, "B": B})
    agent = CompactingAgent(policy=cfg.policy, trigger_budget_B=B, r=cfg.r,
                            trace=log, model=cfg.model)   # extra kwargs per notes
    result = t.run_episode(env, agent, cfg.user_model, cfg.seed)
    # inject the preload at session start via task.initial_state.message_history
    # (done inside fresh_environment/run_episode per notes)
    labels = label_writes(t.gold_writes(task), result["agent_writes"])
    log.close(reward=result["reward"])
    summary = {**cfg.__dict__, "B": B, "reward": result["reward"],
               "labels": [l["label"] for l in labels], "trace": trace_path}
    with open(trace_path.replace(".jsonl", ".result.json"), "w") as f:
        import json; json.dump(summary, f, indent=2)
    return summary
```

- [ ] **Step 2: Implement `run.py` CLI**

```python
# harness/run.py
import argparse
from harness.config import RunConfig
from harness.episode import run_one

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--domain", default="retail")
    p.add_argument("--task", required=True)
    p.add_argument("--policy", default="L0", choices=["L0", "L1", "L2"])
    p.add_argument("--r", type=float, default=0.5)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--model", default="ollama_chat/qwen2.5:7b-instruct")
    p.add_argument("--out", default="out")
    a = p.parse_args()
    cfg = RunConfig(domain=a.domain, task_id=a.task, policy=a.policy, r=a.r,
                    seed=a.seed, model=a.model, user_model=a.model, out_dir=a.out)
    print(run_one(cfg))

if __name__ == "__main__":
    main()
```

- [ ] **Step 3: Run one real episode end-to-end**

Run: `cd 00-project/research/fp3 && uv run python -m harness.run --task <id> --policy L2 --r 0.5 --seed 1`
Expected: prints a summary dict; `out/retail_<id>_L2_r0.5_s1.jsonl` and `.result.json` exist.

- [ ] **Step 4: Commit**

```bash
git add harness/episode.py harness/run.py
git commit -m "FP3: single-episode runner and CLI"
```

---

## Task 12: Dry-run matrix (`dryrun.py`)

**Files:**
- Create: `harness/dryrun.py`

- [ ] **Step 1: Implement the 15-episode loop**

```python
# harness/dryrun.py
import csv, os
from harness.config import RunConfig
from harness.episode import run_one

TASKS = ["<id1>", "<id2>", "<id3>", "<id4>", "<id5>"]   # retail tasks with gold writes
POLICIES = ["L0", "L1", "L2"]

def main(out_dir="out"):
    rows = []
    for task in TASKS:
        for policy in POLICIES:
            cfg = RunConfig(task_id=task, policy=policy, r=0.5, seed=1, out_dir=out_dir)
            s = run_one(cfg)
            rows.append({"task": task, "policy": policy, "reward": s["reward"],
                         "correct": s["labels"].count("correct"),
                         "wrong": s["labels"].count("wrong-argument"),
                         "missing": s["labels"].count("missing")})
    path = os.path.join(out_dir, "dryrun_results.csv")
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    print(f"wrote {path} ({len(rows)} episodes)")

if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Run the dry run**

Run: `cd 00-project/research/fp3 && uv run python -m harness.dryrun`
Expected: `out/dryrun_results.csv` with 15 rows; L0 should show the most `correct`.

- [ ] **Step 3: Commit**

```bash
git add harness/dryrun.py
git commit -m "FP3: 15-episode dry-run matrix"
```

---

## Task 13: Trace viewer (`viewer.py`)

**Files:**
- Create: `harness/viewer.py`
- Test: `tests/test_viewer.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/test_viewer.py
from harness.viewer import render_html

def test_render_contains_compaction_and_reward():
    records = [
        {"kind": "meta", "task_id": "37", "policy": "L2", "B": 5000},
        {"kind": "compaction", "policy": "L2", "rule": "mask",
         "tokens_before": 6000, "tokens_after": 2400},
        {"kind": "end", "reward": 1.0},
    ]
    html = render_html(records)
    assert "<html" in html.lower()
    assert "task_id" in html and "37" in html
    assert "6000" in html and "2400" in html
    assert "1.0" in html
```

- [ ] **Step 2: Run to verify it fails**

Run: `uv run pytest tests/test_viewer.py -v`
Expected: FAIL — `ModuleNotFoundError`.

- [ ] **Step 3: Implement `viewer.py`**

```python
# harness/viewer.py
import html, json, sys
from harness.trace import read_trace

def render_html(records: list[dict]) -> str:
    rows = []
    for r in records:
        kind = r.get("kind", "")
        body = html.escape(json.dumps({k: v for k, v in r.items() if k != "kind"}))
        css = {"compaction": "#fde", "end": "#dfd"}.get(kind, "#eef")
        rows.append(f'<tr style="background:{css}"><td><b>{html.escape(kind)}</b></td>'
                    f'<td><pre>{body}</pre></td></tr>')
    return ("<!doctype html><html><head><meta charset='utf-8'>"
            "<title>FP3 trace</title></head><body>"
            "<h1>FP3 episode trace</h1><table border=1 cellpadding=6>"
            + "".join(rows) + "</table></body></html>")

def main():
    path = sys.argv[1]
    out = path.replace(".jsonl", ".html")
    with open(out, "w") as f:
        f.write(render_html(read_trace(path)))
    print(f"wrote {out}")

if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Run to verify it passes, then render a real trace**

Run: `uv run pytest tests/test_viewer.py -v && uv run python -m harness.viewer out/retail_<id>_L2_r0.5_s1.jsonl`
Expected: test PASS; an `.html` file opens in a browser showing each step.

- [ ] **Step 5: Commit**

```bash
git add harness/viewer.py tests/test_viewer.py
git commit -m "FP3: JSONL trace -> HTML viewer"
```

---

## Task 14: README + FP3 writeup

**Files:**
- Create: `00-project/research/fp3/README.md`

- [ ] **Step 1: Write the README**

Include: one-paragraph purpose; setup (`uv sync`, Ollama pull); the one-command
demo (`uv run python -m harness.run --task <id> --policy L2 --r 0.5`); how to run
tests (`uv run pytest -q`); the dry-run command; what each `harness/` module does;
the FP3→FP4 scope boundary (what is deferred); the Delta-access status line.

- [ ] **Step 2: Run the full test suite + demo once more**

Run: `cd 00-project/research/fp3 && uv run pytest -q && uv run python -m harness.run --task <id> --policy L2 --r 0.5`
Expected: all tests pass; demo produces trace + result + HTML.

- [ ] **Step 3: Commit**

```bash
git add 00-project/research/fp3/README.md
git commit -m "FP3: README and run instructions"
```

---

## Self-review (completed)

- **Spec coverage:** retail (Tasks 8–12) ✓; L0/L1/L2 (Tasks 4–6) ✓; evaluator labels (Task 7) ✓; preload + assertion (Task 9) ✓; runner (Task 11) ✓; JSONL traces (Task 3) ✓; viewer (Task 13) ✓; dry run 5×3 (Task 12) ✓; tests (every module) ✓; deferred items are not implemented ✓.
- **Placeholders:** `<...>` markers in Tasks 8–12 are external τ²-bench names that only exist after the Task 0 spike; each is pinned by `docs/tau2-api-notes.md` and isolated in `tau2_adapter.py`. These are discovery-gated, not vague TODOs.
- **Type consistency:** message-dict schema, `make_manager(policy, B, r)`, `label_writes(gold, agent)`, `RunConfig`, and `TraceLogger.step/close` are used identically across tasks.

## Parallelization note (for subagent-driven execution)

Tasks **2, 3, 4→5→6, 7, 13** depend only on plain message dicts and can be built in
parallel immediately. Tasks **0 → 8 → 9 → 10 → 11 → 12** are the sequential
τ²-bench-integration spine and must wait on the Task 0 discovery notes.
