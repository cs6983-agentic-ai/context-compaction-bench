# context-compaction-bench

Group 3, CS 6983 (Agentic AI, Fall 2026).

When an agent's chat history is compacted to fit a token budget, does it still call tools with
the right arguments?

We ran 129 τ²-bench customer-service tasks (26 airline, 103 retail) with Qwen3.5-9B as both the
agent and the simulated customer. Each task ran with the full history and under four compaction
policies at three budget levels, with three seeds. For every write the task expects, such as
booking a flight, we labelled what the agent did: **correct**, **wrong argument**, or **missing**
(never made).

| Policy | What it does to the history |
|---|---|
| L0 | Nothing: full history (the baseline) |
| L1 | Truncation: drops the oldest turns |
| L2 | Observation masking: replaces old tool outputs with a one-line placeholder |
| L3 | Summarization: a summary by the same 9B model, capped at min(512, 0.25·r·B) tokens |
| L4 | Mask, then summarize |

Compaction fires when the history exceeds the task's budget B and cuts it to r·B, with
r = 0.3, 0.5 or 0.7. In practice this tests early, tight-window compaction of short service
dialogues: the kept windows r·B were 0.4k to 16k tokens (median 1.3k in airline, 5.6k in retail;
[`budgets/qwen3.5-9b.json`](budgets/qwen3.5-9b.json)), against the model's 40,960-token context.

## What we found

The numbers come from the [registered final analysis](results/final-2026-11-28/) (T-numbers are
its tables in `analysis-primary/tables/`) or from the frozen budgets file. *Post hoc* marks results
added after the data were seen.

**Airline loses a lot; retail barely, if at all.** Under compaction the agent made 23.1 pp fewer
of airline's expected writes correctly (95% CI 13.9 to 33.2); retail drops 3.4 pp (CI −0.5 to
7.1). These per-domain drops are descriptive (T19), added under amendment A4 after the seed 1–2
looks. The pooled drop, 68.2% → 60.7% (7.5 pp, CI 4.1 to 11.4), is exploratory and post hoc:
episode-weighted, and added after unblinding. Retail compaction is mostly one deletion of the
preloaded records: in every retail task the kept window r·B is smaller than the preloaded
records at every r (`budgets/qwen3.5-9b.json`), so the first round removes preloaded records,
and a compacted retail episode has 1.17 rounds on average (T20).

**In airline, the 44-step cap matters.** Of the compacted airline episodes with a missing write,
57.9% ended at τ²-bench's 44-step cap (retail 4.2%; `numbers.tex`, `MissingEndMaxSteps`). Being
capped is itself an outcome of compaction. So the agent fails to reach or make writes; whether it
lost the information or just needs more steps is open.

**Mostly missing writes; misfilling not ruled out.** The share of expected writes with no
matching write rises 8.9 pp (CI 5.3 to 13.2); the share with a wrong argument moves +0.2 pp
(CI −2.9 to 3.2). A write never made cannot be wrong, so that share understates misfilling.
Among writes the agent did make, wrong arguments go from 15.8% to 18.0%, +2.2 pp (CI −1.5 to
5.7; T20 and T19 D8, descriptive); in airline +8.1 pp (CI −3.5 to 19.0).

**No policy was shown to beat another.** No family-A or RQ3 contrast was Holm-significant. The
two registered margin tests were: L3 does not beat L2 by 10 pp or more at r = 0.5 (E1, Holm
p = 0.006), and L4 falls short of the best single policy by less than 10 pp (E2, Holm p < 0.001)
(T1). Smaller differences cannot be ranked; the study was not powered for them. Of six
hypotheses, one (H2, a masking/summarization crossover) is disconfirmed and five are
inconclusive. L3 means capped 9B summaries: 82% of L3 summaries (1,705 of 2,076) and 65% of L4
summaries stopped at their cap of min(512, 0.25·r·B) tokens (T12).

**Tokens.** At the pre-registered full price (every token counted), compaction did not lower
tokens per success: L1–L3 are +12.4k to +15.3k over L0 (CIs include 0), L4 +28.8k (CI 7.1k to
52.7k) (T19 D4–D7). Tokens per success also rises when fewer tasks succeed, so it partly counts
the accuracy loss a second time. Sensitivity only (T22, descriptive): pricing cached prompt
tokens at 0.1×, every policy costs more than L0, as compaction breaks the prompt cache.

**Memory.** 3.9% (CI 2.5 to 5.6) of needed high-information values were last seen more than 4k
tokens before the write, below the pre-registered 5% (T15). By domain it is 3.1% in retail but
5.8% (CI 2.2 to 9.7) in airline, and the 4k threshold is larger than 23 of the 26 airline budgets
B, so it says little about airline. "Recovery cost, not lost memory" fits retail, not airline.

**What this study does not show:** that compaction of long conversations hurts; which policy is
best (differences under 10 pp cannot be ranked); that the tasks never solved, even under L0, say
anything about compaction; that airline loses no memory (the 4k threshold exceeds 23 of 26
airline budgets); or that these effects hold for other agents, user simulators or step caps
(every run is Qwen3.5-9B as both agent and simulator, at a 44-step cap).

Hypothesis table, CIs and caveats: [`docs/STUDY.md`](docs/STUDY.md#findings).

## Layout

```
context-compaction-bench/
├── harness/                 the agent under test: runs τ²-bench episodes and writes traces
│   ├── context_manager.py   the policies L0–L4 (POLICIES) and when compaction fires
│   ├── agent.py             the agent loop around the policy
│   ├── summarizer.py        the L3/L4 summarizer
│   ├── episode.py           one episode end to end: budgets, τ² run, trace, result.json
│   ├── run.py               CLI: one episode (python -m harness.run)
│   ├── sweep.py             CLI: a manifest's condition grid, resumable (python -m harness.sweep)
│   ├── viewer.py            a trace as an HTML page
│   └── evaluation/          the grader: traces -> eval/*.csv, no model calls
│       ├── run_eval.py      the grader's CLI (make eval); not the root run_eval.py
│       ├── matching.py      expected (gold) writes vs agent writes: correct / wrong / missing
│       ├── measures.py      per-episode measures, rebuilt from the trace
│       └── provenance.py    where each argument value came from (records vs dialogue)
├── analysis/study/          statistics, hypothesis verdicts, figures, tables, report.pdf
│   ├── PREREG.md            the pre-registration and its amendments
│   └── exclusions.json      pre-registered exclusions (rule A2 zero-call blocks)
├── manifests/               condition grids: core (129 tasks × 13 conditions) and pilot
├── budgets/, preflight/     frozen per-task budgets B and preflight checks the sweep reads
├── slurm/                   Delta job scripts, vLLM flags, vllm-lock.txt
├── tests/                   unit tests (make test): no GPU, no LLM, no network
├── run_eval.py              run the agent on tasks and save the records (scores nothing)
├── score_eval.py            score saved records: per-condition summary (no model calls)
├── example.env              optional environment variables (no API keys needed)
├── requirements.txt         pinned dependencies for pip (uv.lock is the source of truth)
├── results/<run>/           saved records of every run, tracked in git (frozen)
├── paper/                   FP2 method and the FP4 paper (LaTeX)
└── docs/                    study details, architecture, deviations, Delta guide
```

## Three rules behind this layout

1. **The evaluation tests the harness's own code.** The grader in `harness/evaluation/`
   rebuilds what the agent saw with the policies' own `render_view` (`harness/context_manager.py`),
   reads traces with `harness/trace.py`, and takes the expected writes from
   `harness/episode.py` (`effective_gold_writes`). There is no second copy of a policy to drift
   out of date.
2. **Running and scoring are separate.** `run_eval.py` (`harness.run` / `harness.sweep`) saves
   a trace and the τ² simulation per episode. `score_eval.py` and `make eval` read the saved
   records and make no model calls, so a fixed check is a re-grade in seconds, not a re-run.
   (Each `result.json` carries quick write labels for monitoring; every reported number comes
   from the offline grader.)
3. **A condition is a setting.** The policies live in one dictionary, `POLICIES` in
   `harness/context_manager.py`; a condition is `--policy L0..L4 --r 0.3|0.5|0.7` on the command
   line, and a grid of conditions is the `conditions` list of a manifest in `manifests/`.

`run_eval.py` and `score_eval.py` at the root follow the course example's names. The grader's
own CLI is also called `run_eval`, `harness/evaluation/run_eval.py`; it writes the eval CSVs
that `score_eval.py` reads (and calls when they are missing).

## Dependencies

- Python 3.12 or 3.13, and [uv](https://docs.astral.sh/uv/).
- τ²-bench at the pinned commit `96a3ef9`, cloned to `./tau2bench` by `make setup`
  (`scripts/setup_tau2.sh`).
- Python packages: [`pyproject.toml`](pyproject.toml) and [`uv.lock`](uv.lock) (the source of
  truth); [`requirements.txt`](requirements.txt) has the same pins for pip, with the pip steps in
  its header.
- **Running episodes** needs a model server: vLLM (the study used `vllm==0.34.0`, pinned in
  [`slurm/vllm-lock.txt`](slurm/vllm-lock.txt), on NCSA Delta) or, for local episodes,
  Ollama with `qwen3.5:9b`.
- **Scoring and analysis** need no GPU, no model server and no network after setup.

## Setup

Needs network access once.

```bash
make setup    # τ²-bench at the pinned commit, the Python env (uv sync), the Qwen tokenizers
make test     # unit tests: no GPU, no LLM, no network
make help     # every other target
```

Prefix the commands below with `uv run` (or activate `.venv`); run them from the repo root.

## Running each condition

These need a model server (see [Dependencies](#dependencies)); records go to `out/`.
`run_eval.py` forwards its arguments unchanged to the existing entry points, so the flags are
those of `python -m harness.run --help` and `python -m harness.sweep run --help`.

One episode per condition, on the study's settings (`--study`: tokenizer, frozen budgets and step
cap from `manifests/core-qwen3.5-9b.json`). The default model is Ollama's `qwen3.5:9b`:

```bash
uv run python run_eval.py --study --domain retail --task 0 --seed 1 --policy L0            # full history
uv run python run_eval.py --study --domain retail --task 0 --seed 1 --policy L1 --r 0.3    # truncation
uv run python run_eval.py --study --domain retail --task 0 --seed 1 --policy L2 --r 0.5    # masking
uv run python run_eval.py --study --domain retail --task 0 --seed 1 --policy L3 --r 0.7    # summarization
uv run python run_eval.py --study --domain retail --task 0 --seed 1 --policy L4 --r 0.5    # mask + summarize
```

The pattern is `--policy L1|L2|L3|L4 --r 0.3|0.5|0.7` (12 compacting conditions) plus `--policy
L0` (no `--r`): 13 conditions. `--domain airline|retail` and `--task <τ² task id>` pick the task.
The same thing without the wrapper is `uv run python -m harness.run` with the same flags.

Against a vLLM server (the study's setup), add the model and endpoint:

```bash
uv run python run_eval.py --study --domain airline --task 7 --seed 1 --policy L3 --r 0.5 \
    --model hosted_vllm/qwen3.5-9b --api-base http://127.0.0.1:8000/v1
```

`--user-api-base` points the simulated customer at a second server (default: the same one). For
Ollama, `brew install ollama && ollama serve &` then `ollama pull qwen3.5:9b`; a laptop takes
minutes per episode, and Ollama's 4-bit build can give different outcomes from the study's vLLM
runs ([`docs/STUDY.md`](docs/STUDY.md#running-episodes-and-the-study)).

The full 13-condition grid comes from a manifest (resumable; one trace per episode under
`<out>/episodes/`):

```bash
uv run python run_eval.py --manifest manifests/core-qwen3.5-9b.json --seeds 1 \
    --out out/sweep --api-base http://127.0.0.1:8000/v1      # 129 tasks × 13 conditions = 1,677 episodes
uv run python run_eval.py --manifest manifests/core-qwen3.5-9b.json --seeds 1 --limit 2 \
    --out out/sweep --api-base http://127.0.0.1:8000/v1 --workers 1   # first 2 episodes only
uv run python run_eval.py sweep list --manifest manifests/core-qwen3.5-9b.json --seeds 1   # list, run nothing
```

The same without the wrapper: `uv run python -m harness.sweep run --manifest ...`, or
`make sweep-local API_BASE=http://127.0.0.1:8000/v1 LIMIT=2`. The study's seeds ran on NCSA Delta
(`make sweep`, `slurm/sweep.sbatch`; see [`docs/setup/delta.md`](docs/setup/delta.md) and
[`scripts/deltaai/README.md`](scripts/deltaai/README.md)).

## Metric summaries

`score_eval.py` prints one row per condition from a run's eval CSVs: episodes, episodes the
customer ended, task success, required-write accuracy (mean per episode), missing and
wrong-argument shares (pooled over expected writes), compaction rounds, wall time and tokens
(agent plus summarizer). It applies the pre-registered exclusions in
`analysis/study/exclusions.json` and says how many episodes they removed.

```bash
uv run python score_eval.py results/2026-11-24-pilot-qwen3.5-9b                # the pilot: 20 L0 episodes
uv run python score_eval.py results/2026-11-25-core-qwen3.5-9b-seed1-dtai      # one seed: 1,677 episodes
uv run python score_eval.py results/2026-11-25-core-qwen3.5-9b-seed1-dtai \
    --tasks-from results/2026-11-24-pilot-qwen3.5-9b                           # seed 1 on the pilot's tasks (Table 5)
uv run python score_eval.py out/sweep                                          # your own run (grades it first)
```

It reads the committed `eval/*.csv` and never writes into `results/`. When a run has no eval
CSVs, or `--out DIR` is given, it grades the traces again (`harness.evaluation.run_eval`) into
`DIR/<run name>/eval/` (default `out/score_eval/`). `make eval RUN=<run>` is the grader alone; it
writes into `<run>/eval/`, so use it on your own runs, not on the committed ones.

The full confirmatory analysis (hypothesis verdicts, bootstrap CIs, figures, tables,
`report.pdf`) runs on the three seed folders:

```bash
SEEDS="results/2026-11-25-core-qwen3.5-9b-seed1-dtai results/2026-11-25-core-qwen3.5-9b-seed2 results/2026-11-26-core-qwen3.5-9b-seed3-dtai"
make analysis RUN="$SEEDS" ANALYSIS_OUT=out/final-check                 # from the committed eval CSVs, under a minute
uv run python score_eval.py $SEEDS --analysis --out out/final-check     # the same after re-grading every trace
```

Compare `out/final-check/` with the frozen output in
[`results/final-2026-11-28/analysis-primary/`](results/final-2026-11-28/analysis-primary/)
(`report.pdf`, `tables/` with the verdicts in `T9_verdicts.md`, `figures/`, `numbers.tex`). The
frozen results were made at commit `a91ca57`; the current code reproduces every table, figure,
verdict and `report.pdf` byte for byte. Only `numbers.tex` gains eight seed-3 overshoot macros,
and `regime.json`, `scope.json` and `cache_cost.json` differ in run time and code commit. (After
re-grading with `--out`, a few labels name the `out/` copies of the seed folders instead of
`results/`.)

## Saved run records

[`results/2026-11-24-pilot-qwen3.5-9b/`](results/2026-11-24-pilot-qwen3.5-9b/) is the small
sample: 20 L0 episodes (10 airline and 10 retail tasks, pilot seed 0) on the study's vLLM setup,
plus `canary-d49/`, airline task 7 under all 13 conditions on the sweep code (`canary/` is the
same block before the summarizer-prompt change of DEVIATIONS D49). `score_eval.py` works on both
before you run anything. The full seed folders (1,677 episodes each) are committed too:
[`results/2026-11-25-core-qwen3.5-9b-seed1-dtai/`](results/2026-11-25-core-qwen3.5-9b-seed1-dtai/),
[`results/2026-11-25-core-qwen3.5-9b-seed2/`](results/2026-11-25-core-qwen3.5-9b-seed2/),
[`results/2026-11-26-core-qwen3.5-9b-seed3-dtai/`](results/2026-11-26-core-qwen3.5-9b-seed3-dtai/).

| File | What |
|---|---|
| `episodes/<id>.trace.jsonl.gz` | the trace: a `meta` record (config), one `model_call` per agent call (what the agent saw, tokens, latency), compaction and summarizer events, an `end` record |
| `episodes/<id>.sim.json.gz` | τ²'s full simulation: every message and tool call, and the reward |
| `episodes/<id>.result.json` | the episode's config, budget, termination, reward and quick write labels |
| `eval/episodes.csv` | one row per graded episode: success, accuracy, correct / wrong / missing counts, tokens, rounds ([column dictionary](docs/evaluation-csv.md)) |
| `eval/gold_writes.csv` | one row per expected write and its label |
| `eval/agent_writes.csv`, `eval/leaves.csv` | every write the agent made; every argument value of an expected write |
| `eval/exclusions.json` | the exclusions the grader saw |
| `attempts.csv` | one row per attempt: status, termination, wall time, host |
| `run.json` | provenance: command, code commit, manifest, model revision, server, SU used |

Episode ids read `<domain>_<task>_<policy>_r<r>_s<seed>`, e.g. `airline_7_L3_r0.5_s1`. To read a
trace:

```bash
zcat < results/2026-11-24-pilot-qwen3.5-9b/canary-d49/episodes/airline_7_L3_r0.5_s1.trace.jsonl.gz | head -3
mkdir -p out && uv run python -m harness.viewer \
    results/2026-11-24-pilot-qwen3.5-9b/canary-d49/episodes/airline_7_L3_r0.5_s1.trace.jsonl.gz \
    -o out/airline_7_L3_r0.5_s1.html                     # the conversation as an HTML page
```

Pass `-o`: without it the viewer writes the page next to the trace, inside `results/`.

## No API keys

Every model is self-hosted (vLLM or Ollama), so nothing needs a key and nothing reads a `.env`
file. [`example.env`](example.env) lists the few optional variables that are read (the Hugging
Face cache, LiteLLM's offline cost map, Ollama's address); the model server is the `--api-base`
flag.

## Where to look

- **Paper:** [`paper/fp4/`](paper/fp4/)
- **Final results:** [`results/final-2026-11-28/`](results/final-2026-11-28/) (report at
  `analysis-primary/report.pdf`, tables, figures; verdicts in
  `analysis-primary/tables/T9_verdicts.md`)
- **Pre-registration:** [`analysis/study/PREREG.md`](analysis/study/PREREG.md)
- **Deviations from the plan:** [`docs/DEVIATIONS.md`](docs/DEVIATIONS.md)
- **Code tour:** [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md), one episode end to end
- **Study details:** [`docs/STUDY.md`](docs/STUDY.md), full findings, the study pipeline step
  by step, and every run folder
