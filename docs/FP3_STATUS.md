# FP3 status: done and pending

*Group 3, CS 6983. Written 2026-11-23, at FP3 submission; status updated 2026-11-26.*

The FP3 deadline moved to 2026-11-30, so this submission carries all of the FP4 harness work.
The harness, runner, evaluator and analysis are built and tested. The Qwen3.5-9B smoke test ran
on Delta on 2026-11-23 and passed gate G1; the pilot and canary ran on 2026-11-24 and passed
gate G2. Core sweep seed 2 finished on DeltaAI on 2026-11-25 and seed 1 on 2026-11-26; seed 3
is queued (DeltaAI job 3684152, pending since 2026-11-26 17:34 CST); A4 stop 2026-12-01 12:00
CST. Every departure from FP2 is logged in [`DEVIATIONS.md`](DEVIATIONS.md) (D1–D58), and
PREREG has four amendments (A1–A4, `analysis/study/PREREG.md` §14).

**2026-11-28: protocol frozen.** No new amendments, hypotheses, verdict rules or review rounds;
only bug fixes that leave `hypotheses.json` byte-identical, and write-up work. Rules and the
A4-stop checklist: [`PROTOCOL-FREEZE.md`](PROTOCOL-FREEZE.md).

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

- **Smoke test on Delta: done 2026-11-23** ([`results/2026-11-23-smoke-qwen3.5-9b/`](../results/2026-11-23-smoke-qwen3.5-9b/)).
  Qwen3.5-9B as agent and simulator, 10 retail tasks × {L0, L2 r 0.5}: 20/20 episodes complete,
  0 errors or parse failures, reward 5/10 (L0) and 7/10 (L2), projected sweep 8.8 A100 GPU-hours.
  The batch job waited about 40 h, so it ran on the interactive partition (D46).
- **Gate G1: passed** (`gates/g1.md` in that folder): agent model Qwen3.5-9B, also the user
  simulator (D42, D45). Qwen3-8B was not smoke-tested.
- **Queue vs rented GPU: decided.** Neither: the sweep moved to NCSA DeltaAI (GH200), on a
  separate allocation (D53, D54). The rented-GPU route stays scripted but unused (`cloud/`).
- **Pilot + canary: done 2026-11-24** ([`results/2026-11-24-pilot-qwen3.5-9b/`](../results/2026-11-24-pilot-qwen3.5-9b/)).
  20 L0 episodes (10 airline + 10 retail, seed 0): 20/20 complete, L0 accuracy 75% (airline 80%,
  retail 70%), 0 crashes, overflows or timeouts. Canary (airline task 7 under all 13 conditions,
  one run per level L0-L4): 13/13 complete, 0 summarizer failures. One 24 min job on interactive
  A40 (D47). Some airline agent replies stop at the 2,048-token cap (D48). The canary was re-run
  after D49 changed the summarizer (`canary-d49/` in that folder; outcome in D49).
- **Gate G2: passed** (`gates/g2.md` in that folder): firing rate 100%, request before first
  fire 100%, projected sweep about 31 SU at the interactive A40 rate (39 SU with margin).
- **Core sweep seed 2: done 2026-11-25** ([`results/2026-11-25-core-qwen3.5-9b-seed2/`](../results/2026-11-25-core-qwen3.5-9b-seed2/)).
  1,677/1,677 episodes, one 2 h job (3678714) on a DeltaAI GH200, 3.51 SU (D53).
- **Core sweep seed 1: done 2026-11-26** ([`results/2026-11-25-core-qwen3.5-9b-seed1-dtai/`](../results/2026-11-25-core-qwen3.5-9b-seed1-dtai/)).
  1,677/1,677 episodes, one 2 h job (3679358) on a DeltaAI GH200, 3.38 SU (D54). The 113
  seed-1 episodes first run on a Delta A40 (`results/2026-11-24-core-qwen3.5-9b/`) are kept
  apart as a cross-check.
- **Core sweep seed 3: queued** (DeltaAI job 3684152, pending since 2026-11-26 17:34 CST; A4 stop
  2026-12-01 12:00 CST; D56, PREREG A2). Its folder will be
  `results/2026-11-26-core-qwen3.5-9b-seed3-dtai/` (planned name).
- **PREREG amendments**: A1 (one summarizer request per round, D49), A2 (zero-call blocks
  excluded, a third seed, seed order and gate G3, D56), A3 (request-lexicon hand-check recorded), A4 (seed-3 stop at 2026-12-01 12:00 CST or
  completion, interim looks disclosed, D58).
- **Saved run records**: the serve check, replay, smoke test, pilot, canary and the core sweep
  folders above.
- **Human checks**: the 30-row request-lexicon hand-check is done (A3). Still pending: annotation
  + κ (needs teammates) and hand-grading one episode against the code.
- **Summary cap**: settled by D49 / A1. The cap C = min(512, 0.25·r·B) is unchanged; one
  summarizer request per round, and summaries cut at C are counted (`summary_length_cuts`).

## Plan for FP4

- Core sweep: 13 conditions × 129 tasks × 3 seeds = 5,031 episodes on Qwen3.5-9B (seed 3 added
  by PREREG A2). Seeds 1 and 2 are done; seed 3 is queued (DeltaAI job 3684152,
  pending since 2026-11-26 17:34 CST); A4 stop 2026-12-01 12:00 CST.
- Runs as 2 h interactive jobs on one DeltaAI GH200 each (D53, D54, D56), not the 1 h A40 jobs
  first planned (D47). Gate G3 no longer applies (A2).
- The final analysis runs at 2026-12-01 12:00 CST or when seed 3 is complete, whichever comes
  first; seed 3 counts only if complete then (A4). The seeds-1+2 verdicts are reported as an
  interim look.
- Then evaluation, analysis (`make eval`, `make analysis`; see the README) and the paper (FP4
  deadline 2026-12-07).
