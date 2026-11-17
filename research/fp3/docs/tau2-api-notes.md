# τ²-bench API notes (FP3 Task 0)

*Discovered 2026-11-14 on the pinned clone `96a3ef9`. Everything here is verified by reading source and by running one live retail episode on Ollama. These notes are the contract `harness/tau2_adapter.py` wraps.*

## Smoke test result (the agent loop works)

Ran one stock retail episode through τ²-bench on `ollama_chat/qwen2.5:7b-instruct`
(agent **and** user simulator), no API keys:

- 114 retail tasks load; ran task id `0`.
- Loop ran agent ↔ user-sim ↔ env to termination (`MAX_STEPS` at 20), 22 messages,
  agent made real `get_order_details` tool calls, evaluator returned a DB reward (0.0).
- The 7B model called `get_order_details("W2378156")` without the gold `#` prefix, so
  it failed the task. **Model quality, not a harness problem** — FP3 does not judge it.

Conclusion: the environment, agent loop, tool calling, user simulator, and DB
evaluator all run locally. Track B is unblocked.

## 1. Agent seam (the one method to override)

- Subclass **`tau2.agent.llm_agent.LLMAgent`**.
- Override **`_generate_next_message(self, message, state)`** (`agent/llm_agent.py:115-135`).
  It appends the incoming `message` to `state.messages`, builds
  `messages = state.system_messages + state.messages`, then calls
  `generate(model=self.llm, tools=self.tools, messages=messages, call_name="agent_response", **self.llm_args)`.
- **`state.system_messages`** = the pinned prefix (one `SystemMessage` with policy +
  instructions). **`state.messages`** = the compactable history (preload + dialogue + tool msgs).
- `state.messages` is the *full* stored trajectory and must stay complete (τ²-bench reuses
  it). We compact only the **view** passed to `generate`, never `state.messages` itself.
- Override plan:
  ```python
  class CompactingAgent(LLMAgent):
      def _generate_next_message(self, message, state):
          if isinstance(message, MultiToolMessage):
              state.messages.extend(message.tool_messages)
          else:
              state.messages.append(message)
          view = self._compact(state.messages)          # list[tau2 Message]
          messages = state.system_messages + view
          return generate(model=self.llm, tools=self.tools, messages=messages,
                          call_name="agent_response", **self.llm_args)
  ```
- Constructor (via `LLMConfigMixin` + `HalfDuplexAgent`):
  `LLMAgent(tools: list[Tool], domain_policy: str, llm: str, llm_args: dict|None)`.

## 2. Message types (the dict↔Message bridge)

`data_model/message.py`. Pydantic objects, **not** dicts:
- `SystemMessage(role, content)`
- `AssistantMessage(role, content, tool_calls: list[ToolCall]|None)`; `ToolCall(id, name, arguments: dict, requestor)`
- `UserMessage(role, content)`
- `ToolMessage(id, role, content, requestor, error)` — **no `name` field**; the tool
  name lives on the matching `AssistantMessage.tool_calls[*].name` (match by `id`).
- `MultiToolMessage(role, tool_messages: list[ToolMessage])`

**Bridge strategy for the ContextManager (keeps our tested dict logic authoritative):**
1. Project `state.messages` → our dict format, carrying `"_idx"` = original position,
   and resolving each `ToolMessage`'s tool name from the matching `ToolCall.id`.
2. Run our existing `context_manager.make_manager(...).compact(dicts)` (unchanged).
3. Map each result dict back by `"_idx"`: kept → original tau2 Message; masked tool dict
   (content starts with `"[output hidden:"`) → `deepcopy` the `ToolMessage` and set `.content`.
   (L1 passes dicts by reference, L2 deep-copies, so `"_idx"` survives both.)

`generate()` converts tau2 Messages → litellm dicts internally
(`utils/llm_utils.to_litellm_messages`), so we must hand it tau2 Message objects.

## 3. Tasks and gold writes

`data_model/tasks.py`:
- `task.evaluation_criteria.actions: list[Action]` is the reference trajectory.
  `Action(action_id, requestor, name, arguments: dict, compare_args)`.
- **Gold writes** = actions with `requestor == "assistant"` and `name` in the retail
  WRITE tools. (The reference trajectory also contains read actions like
  `find_user_id_by_name_zip`, `get_order_details`, `get_product_details` — exclude those.)
- Example (task 0): gold assistant actions were `find_user_id_by_name_zip`,
  `get_order_details`, `get_product_details` ×2, `exchange_delivered_order_items`.
  Only `exchange_delivered_order_items` is a write.
- **Preload injection:** `task.initial_state.message_history: list[Message]`
  (`InitialState`, `tasks.py:506`). "Last message must be from the user or the agent."
  The orchestrator deep-copies it, replays its mutating tool calls on the env, and
  seeds both agent and user init states from it.

Retail write tools (from FP2 inventory; confirm against `domains/retail/tools.py`):
`return_delivered_order_items, modify_pending_order_items, exchange_delivered_order_items,
cancel_pending_order, modify_pending_order_address, modify_user_address,
modify_pending_order_payment`.

## 4. Environment, tools, DB, reads

`environment/environment.py`, `registry.py`, `domains/retail/environment.py`:
- Fresh env: `from tau2.registry import registry; env = registry.get_env_constructor("retail")()`
  (or `from tau2.domains.retail.environment import get_environment; env = get_environment()`).
- `env.get_policy() -> str` (pinned policy text), `env.get_tools() -> list[Tool]`,
  `env.tools.db` is the `RetailDB`.
- **Call a READ tool:**
  `env.get_response(ToolCall(id="r1", name="get_order_details", arguments={"order_id": "#W..."}, requestor="assistant"))`
  → `ToolMessage` with JSON-string `.content`. (Raw object instead:
  `env.make_tool_call("get_order_details", requestor="assistant", **args)`.)
- DB hash: `env.get_db_hash()`; compare: `env.check_db(reference_db)`.
- `env.set_state(initialization_data, initialization_actions, message_history, strict=True)`
  replays mutating calls; **reads are skipped** on rebuild (so our read-only preload does
  not change the graded DB — matches the method's claim). `strict=True` raises if a
  replayed output differs from the recorded `ToolMessage`.

## 5. Running an episode programmatically

`tau2.runner` exports the pieces (verified working):
```python
from tau2.runner import get_tasks, build_text_orchestrator, run_simulation
from tau2.data_model.simulation import TextRunConfig
from tau2.evaluator.evaluator import EvaluationType

tasks = get_tasks("retail", task_split_name="base")        # list[Task]; .id is "0".."113"
config = TextRunConfig(domain="retail", agent="llm_agent",
                       llm_agent=MODEL, llm_user=MODEL,
                       llm_args_agent={"temperature": 0.0},
                       llm_args_user={"temperature": 0.7},
                       max_steps=20)
orch = build_text_orchestrator(config, task, seed=1)
sim  = run_simulation(orch, evaluation_type=EvaluationType.ENV)   # ENV = DB only, no LLM judge
sim.messages            # list[Message] trajectory (includes the injected preload)
sim.reward_info.reward  # float
sim.termination_reason
```
- **Use `evaluation_type=EvaluationType.ENV`** to get the DB reward without the
  NL-assertion LLM judge (retail's default basis is `[DB, NL_ASSERTION]`, and the judge
  would also need an API model). Our own gold-write labels come from `harness/evaluator.py`.
- To inject our `CompactingAgent` instead of the stock agent, build the orchestrator by
  hand (`Orchestrator(domain, agent, user, environment, task, max_steps=..., seed=...)`,
  `orchestrator/orchestrator.py:394`) with our agent instance, or register a factory via
  `registry.register_agent_factory`. Hand-wiring is simpler for FP3.
- Results on CLI runs land in `tau2bench/data/simulations/<run_name>/results.json`.

## 6. Gold DB target (for reference)

`EnvironmentEvaluator.calculate_reward(environment_constructor, task, full_trajectory, ...)`
(`evaluator/evaluator_env.py`) builds the gold DB by replaying
`task.evaluation_criteria.actions` on a fresh env (`make_tool_call(name, requestor, **args)`),
then compares `get_db_hash()`. We rely on τ²-bench's DB reward for task success and on our
own `label_writes()` for per-write provenance labels.

## Implications for the remaining Track B tasks

- **`tau2_adapter.py`**: `load_task`, `gold_writes` (filter actions by requestor+write-tool),
  `fresh_environment` (registry), `read_tool_output` (`env.get_response`), `run_episode`
  (hand-wired `Orchestrator` with our agent), plus `to_dicts`/`from_dicts` bridge + the
  `_compact` helper for the agent.
- **Preload**: build `AssistantMessage`(tool_calls)+`ToolMessage` pairs whose outputs equal
  `env.get_response(...)`, set `task.initial_state.message_history`, end with an assistant
  greeting (last message from agent is allowed).
- **Model string** stays config-driven: `ollama_chat/qwen2.5:7b-instruct` now,
  `hosted_vllm/<model>` on Delta later — no code change.
