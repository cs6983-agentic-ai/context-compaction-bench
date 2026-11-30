# One command per step (spec §8). Laptop targets need no GPU and no LLM; `sweep` and `smoke`
# run on a Delta login node. MODEL picks budgets/, preflight/ and manifests/core-<MODEL>.json;
# only qwen3.5-9b has manifests (qwen3-8b keeps budgets/preflight/replay for `make reproduce`).
#   make test | make reproduce | make preflight MODEL=qwen3.5-9b | make pilot MODEL=qwen3.5-9b
#   make sweep SEEDS=1 N_SHARDS=<from the pilot's throughput, docs/setup/delta.md>
#   make eval RUN=results/sweep/<name> | make analysis RUN=results/sweep/<name>
MODEL ?= qwen3.5-9b
MANIFEST ?= manifests/core-$(MODEL).json
SEEDS ?= 1
OUT ?= out
LIMIT ?= 2
API_BASE ?= http://127.0.0.1:8000/v1
LOCAL_MODEL ?=
RUN ?=
TOKENIZER ?=
EXCLUSIONS ?=
N_BOOT ?=
# the demo's runs, in page order; add a seed's run folder here when it lands
DEMO_RUNS ?= results/2026-11-25-core-qwen3.5-9b-seed1-dtai results/2026-11-25-core-qwen3.5-9b-seed2 \
             results/2026-11-26-core-qwen3.5-9b-seed3-dtai
N_SHARDS ?= 10
N_WORKERS ?= 10
SWEEP_TIME ?= 06:00:00
PILOT_TIME ?= 02:00:00
SUBMIT ?=
SHA := $(shell git rev-parse HEAD 2>/dev/null)
LAST_SHARD = $(shell expr $(N_SHARDS) - 1)
PILOT_CMD = sbatch --array=0 --time=$(PILOT_TIME) --job-name=fp4-pilot --export=ALL,EXPECT_SHA=$(SHA),MANIFEST=manifests/pilot-$(MODEL).json,SEEDS=0,N_SHARDS=1,N_WORKERS=$(N_WORKERS),CANARY=1 slurm/sweep.sbatch
PY := uv run python
R := $(OUT)/reproduce

.PHONY: help setup test test-integration preflight budgets replay reproduce sweep-local \
        pilot sweep smoke collect prompts eval analysis a2 demo demo-build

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

reproduce: ## budgets -> firing replay; with RUN=results/<run> also eval -> analysis on its traces
	$(MAKE) replay MODEL=qwen3-8b
	$(MAKE) replay MODEL=qwen3.5-9b
	@echo "reproduce: budgets and firing-replay numbers match the committed files."
ifneq ($(RUN),)
	$(MAKE) eval RUN=$(RUN)
	$(MAKE) analysis RUN=$(RUN)
	@echo "reproduce: $(RUN)/eval and $(RUN)/analysis rebuilt from the committed traces."
else
	@echo "reproduce: add RUN=results/<run> to rebuild its eval CSVs and analysis too."
endif

sweep-local: ## first $(LIMIT) episodes against $(API_BASE); LOCAL_MODEL=hosted_vllm/<name> to override
	$(PY) -m harness.sweep run --manifest $(MANIFEST) --out $(OUT)/sweep-local --api-base $(API_BASE) --seeds $(SEEDS) --limit $(LIMIT) --workers 1 --retries 0 $(if $(LOCAL_MODEL),--model $(LOCAL_MODEL))

pilot: ## print the pilot + canary sbatch command for MODEL (SUBMIT=1 on a Delta login node submits it)
	@echo '$(PILOT_CMD)'
ifneq ($(SUBMIT),)
	@command -v sbatch >/dev/null || { echo "make pilot SUBMIT=1 runs on a Delta login node (no sbatch here)" >&2; exit 1; }
	$(PILOT_CMD)
endif

sweep: ## Delta login node: submit N_SHARDS shards of one seed (SEEDS=1, 2 or 3; any order, G3 waived by PREREG A2)
	@command -v sbatch >/dev/null || { echo "make sweep runs on a Delta login node (no sbatch here)" >&2; exit 1; }
	sbatch --array=0-$(LAST_SHARD) --time=$(SWEEP_TIME) --export=ALL,EXPECT_SHA=$(SHA),MANIFEST=$(MANIFEST),SEEDS=$(SEEDS),N_SHARDS=$(N_SHARDS),N_WORKERS=$(N_WORKERS) slurm/sweep.sbatch

smoke: ## Delta login node: the spec §10 smoke job
	@command -v sbatch >/dev/null || { echo "make smoke runs on a Delta login node (no sbatch here)" >&2; exit 1; }
	sbatch --export=ALL,EXPECT_SHA=$(SHA) slurm/smoke.sbatch

collect: ## merge a sweep run (RUN=results/sweep/<name>) into run.json + attempts.csv; progress, SU; fails on a trace without exactly one meta/end or two done/timeout rows for an episode (D52)
	@test -n "$(RUN)" || { echo "usage: make collect RUN=results/sweep/<name> [MODEL=...]" >&2; exit 2; }
	$(PY) -m harness.sweep collect --out $(RUN) --manifest $(MANIFEST)

prompts: ## render the run's prompts -> <run>/prompts/ (spec §8), checked against its trace meta [COMMIT= if no traces yet]
	@test -n "$(RUN)" || { echo "usage: make prompts RUN=results/<run> [COMMIT=<sha>]" >&2; exit 2; }
	$(PY) scripts/dump_prompts.py --run $(RUN) $(if $(COMMIT),--commit $(COMMIT))

eval: ## grade a run (RUN=results/<run>) -> <run>/eval/*.csv; no GPU, no LLM [TOKENIZER= EXCLUSIONS=]
	@test -n "$(RUN)" || { echo "usage: make eval RUN=results/<run> [TOKENIZER=...] [EXCLUSIONS=...]" >&2; exit 2; }
	$(PY) -m harness.evaluation.run_eval --run $(RUN) $(if $(TOKENIZER),--tokenizer $(TOKENIZER)) $(if $(EXCLUSIONS),--exclusions $(EXCLUSIONS))

analysis: ## figures, tables, numbers.tex, report from <run>/eval; RUN="a b c" merges seed folders; KEEP_A2=1 = sensitivity [ANALYSIS_OUT= COMPARE_WITH= N_BOOT= HUMAN_LABELS=]
	@test -n "$(RUN)" || { echo "usage: make analysis RUN=\"results/<run> [results/<run2> ...]\" [ANALYSIS_OUT=...] [KEEP_A2=1 [COMPARE_WITH=<primary out>]] [N_BOOT=...] [EXCLUSIONS=...] [PLANNED_SEEDS=1,2,3] [HUMAN_LABELS=<human_labels.csv>]" >&2; exit 2; }
	$(PY) -m analysis.study $(foreach r,$(RUN),--run $(r)) $(if $(ANALYSIS_OUT),--out $(ANALYSIS_OUT)) $(if $(filter 1,$(KEEP_A2)),--keep-a2) $(if $(COMPARE_WITH),--compare-with $(COMPARE_WITH)) $(if $(N_BOOT),--n-boot $(N_BOOT)) $(if $(EXCLUSIONS),--exclusions $(EXCLUSIONS)) $(if $(PLANNED_SEEDS),--planned-seeds $(PLANNED_SEEDS)) $(if $(HUMAN_LABELS),--human-labels $(HUMAN_LABELS))

a2: ## regenerate exclusion rule A2 (zero-call blocks) from RUN="<run> ..." -> analysis/study/exclusions.json
	@test -n "$(RUN)" || { echo "usage: make a2 RUN=\"results/<run> [results/<run2> ...]\"" >&2; exit 2; }
	$(PY) -m analysis.study.first_turn $(foreach r,$(RUN),--run $(r)) --write

demo-build: ## rebuild demo/data.js from DEMO_RUNS (airline task 7); checks every view hash against the traces
	$(PY) demo/build_data.py --repo . $(foreach r,$(DEMO_RUNS),--run $(r)) --domain airline --task 7

demo: ## open the demo page on the data demo-build last made
	@test -f demo/data.js || { echo "no demo/data.js yet: run make demo-build" >&2; exit 1; }
	@if command -v open >/dev/null; then open demo/index.html; else xdg-open demo/index.html; fi
