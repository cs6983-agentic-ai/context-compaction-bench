# FP3 status: done and pending

*Group 3, CS 6983. Written 2026-11-23, at FP3 submission.*

The FP3 deadline moved to 2026-11-30, so this submission carries all of the FP4 harness work.
The harness, runner, evaluator and analysis are built and tested. No GPU episodes have run yet,
because the Delta smoke job is still queued. Every departure from FP2 is logged in
[`DEVIATIONS.md`](DEVIATIONS.md) (D1–D44).

## Done

**1. Agentic system**
- τ²-bench (pinned commit) airline + retail, 129 tasks (26 + 103), with LLM agent, tools and user simulator.
- Compaction layer `harness/context_manager.py`: L0 full history, L1 truncation, L2 observation
  masking, L3 LLM summarization, L4 mask-and-summarize.
- Runs end to end locally (Ollama) and against a vLLM server (`--api-base`).
- Both study models pass the Delta serve check (A100 40 GB, 2026-11-22):
  `Qwen/Qwen3-8B@b968826`, `Qwen/Qwen3.5-9B@c202236`
  ([`results/2026-11-22-serve-check/run.json`](../results/2026-11-22-serve-check/run.json)).

**2. Experimental conditions**
- Selected by flags: `--policy L0..L4 --r {0.3,0.5,0.7}`. 13 conditions (L0 + L1–L4 × 3 r).
- Manipulated: policy and kept fraction r. Held fixed: model, tokenizer, per-task budget B
  (frozen in `budgets/`), tasks, seeds, step cap, user simulator, sampling settings.

**3. Experiment runner**
- `harness.sweep` runs manifests (`manifests/`): pilot (20 episodes per model) and core
  (3,354 episodes per model), with shards, resume, per-episode locks and retries.
- Delta job scripts in `slurm/`; the same scripts run on a rented GPU via `cloud/`.

**4. Logging and measurement**
- Per episode: trace (schema v1, `.trace.jsonl.gz`) and `result.json`. Per run: `run.json` and `attempts.csv`.
- Failures are outcomes: wall-clock timeouts are final; infra failures are retried and kept in `episodes/infra/`.
- Token usage (agent, summarizer, retries) and timings are recorded.
- Metrics: `make eval` → `eval/*.csv` (write matching, leaf scoring, provenance, re-lookups,
  re-asks, tokens per success). `make analysis` → figures, tables, `hypotheses.json` and `numbers.tex`.
- Hypotheses, metrics and decision rules are frozen in `analysis/study/PREREG.md` (2026-11-20).
- `harness.viewer` renders a trace as HTML, showing context before and after each compaction.

**5. Evaluation checks**
- No LLM judge; scoring is deterministic matching against gold writes.
- Firing replay on τ² reference trajectories: compaction fires on 516/516 episodes for both
  models at every r (gate ≥ 70%) ([`results/replay/`](../results/replay/)).
- Human-label tooling built: annotation sample (150 leaves, 40 failures), sheets, Cohen's κ
  (`analysis/annotate/`).
- 1,024 unit tests pass (`make test`, no GPU or network).

## Pending

- **Smoke test on Delta**: job 24350412, queued since 2026-11-21 (`Priority`). Balance: 82 of 100 SU.
- **Queue vs rented GPU**: we decide by 2026-11-26. The rented-GPU route is scripted (`cloud/`, `docs/setup/cloud.md`).
- **Gate G1**: model choice and sweep cost, after the smoke test.
- **Pilot**: 20 L0 episodes (10 airline + 10 retail, seed 0); manifests ready, not run.
  The pilot design is L0 only, not every condition.
- **Gate G2**: accuracy floor and firing rate on the pilot.
- **No saved run records yet** beyond the serve check and replay. Smoke and pilot traces get
  committed under `results/` once they run.
- **Human checks**: annotation + κ (needs teammates), the 30-row request-lexicon hand-check
  (`results/replay/qwen3.5-9b.handcheck.md`), and hand-grading one episode against the code.
- **Open decisions**: summary cap C = min(512, 0.25·r·B) may be too small for airline; check
  summarizer `finish_reason=length` on vLLM.

## Plan for FP4

- Core sweep: 13 conditions × 129 tasks × 2 seeds = 3,354 episodes, on the model gate G1 picks.
- Time and SU cost will be estimated from the pilot; gate G3 checks there is enough SU for seed 2.
- Then evaluation, analysis and the paper (FP4 deadline 2026-12-07).
