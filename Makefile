# One command per step (spec §8). Laptop targets need no GPU and no LLM; `sweep` and `smoke`
# run on a Delta login node. MODEL picks budgets/, preflight/ and manifests/core-<MODEL>.json.
#   make test | make reproduce | make preflight MODEL=qwen3.5-9b | make sweep SEEDS=1
MODEL ?= qwen3-8b
MANIFEST ?= manifests/core-$(MODEL).json
SEEDS ?= 1
OUT ?= out
LIMIT ?= 2
API_BASE ?= http://127.0.0.1:8000/v1
LOCAL_MODEL ?=
RUN ?=
PY := uv run python
R := $(OUT)/reproduce

.PHONY: help setup test test-integration preflight budgets replay reproduce sweep-local \
        sweep smoke collect eval analysis

help: ## list the targets
	@awk -F ':.*## ' '/^[a-z-]+:.*## /{printf "%-17s %s\n", $$1, $$2}' Makefile

setup: ## pinned τ² clone, uv environment, pinned tokenizers (needs the network once)
	scripts/setup_tau2.sh
	uv sync
	$(PY) -m harness.tokens fetch

test: ## unit tests: no GPU, no LLM, no network
	uv run pytest -q

test-integration: ## tokenizer calibration and all-129-task checks (cached HF tokenizers)
	uv run pytest -q -m integration

preflight: ## all-129-task preflight -> preflight/$(MODEL).json (commit it: the sweep needs it)
	@mkdir -p preflight
	$(PY) -m harness.preflight --tokenizer $(MODEL) --out preflight/$(MODEL).json

budgets: ## rebuild the budgets into out/reproduce/ and compare with frozen budgets/$(MODEL).json
	@mkdir -p $(R)
	$(PY) -m harness.budgets --tokenizer $(MODEL) --allow-dirty --out $(R)/budgets-$(MODEL).json > $(R)/budgets-$(MODEL).log 2>&1
	$(PY) -m harness.reproduce budgets $(R)/budgets-$(MODEL).json budgets/$(MODEL).json

replay: budgets ## firing replay on the rebuilt budgets; compare with results/replay/$(MODEL)
	$(PY) -m harness.replay --budgets $(R)/budgets-$(MODEL).json --out $(R)/replay-$(MODEL) > $(R)/replay-$(MODEL).log 2>&1
	$(PY) -m harness.reproduce replay $(R)/replay-$(MODEL) results/replay/$(MODEL)

reproduce: ## every committed number that exists now, end to end: budgets -> firing replay
	$(MAKE) replay MODEL=qwen3-8b
	$(MAKE) replay MODEL=qwen3.5-9b
	@echo "reproduce: budgets and firing-replay numbers match the committed files."
	@echo "reproduce: eval and analysis numbers join in P5/P6 (make eval, make analysis)."

sweep-local: ## first $(LIMIT) episodes against $(API_BASE); LOCAL_MODEL=hosted_vllm/<name> to override
	$(PY) -m harness.sweep run --manifest $(MANIFEST) --out $(OUT)/sweep-local --api-base $(API_BASE) --seeds $(SEEDS) --limit $(LIMIT) --workers 1 --retries 0 $(if $(LOCAL_MODEL),--model $(LOCAL_MODEL))

sweep: ## Delta login node: submit the 10-shard array for one seed (SEEDS=1; SEEDS=2 after gate G3)
	@command -v sbatch >/dev/null || { echo "make sweep runs on a Delta login node (no sbatch here)" >&2; exit 1; }
	sbatch --export=ALL,MANIFEST=$(MANIFEST),SEEDS=$(SEEDS) slurm/sweep.sbatch

smoke: ## Delta login node: the spec §10 smoke job
	@command -v sbatch >/dev/null || { echo "make smoke runs on a Delta login node (no sbatch here)" >&2; exit 1; }
	sbatch slurm/smoke.sbatch

collect: ## merge a sweep run (RUN=results/sweep/<name>) into run.json + attempts.csv; progress, SU
	@test -n "$(RUN)" || { echo "usage: make collect RUN=results/sweep/<name> [MODEL=...]" >&2; exit 2; }
	$(PY) -m harness.sweep collect --out $(RUN) --manifest $(MANIFEST)

eval: ## P5: grade a run (not built yet)
	@echo "make eval: the evaluator (harness/evaluation, phase P5) is not built yet" >&2; exit 2

analysis: ## P6: figures, tables, hypotheses (not built yet)
	@echo "make analysis: analysis.study (phase P6) is not built yet" >&2; exit 2
