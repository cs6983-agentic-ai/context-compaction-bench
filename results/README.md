# results/

FP4 requires the repo to be reproducible: configs, seeds, model versions, raw traces and
outputs all have to be in git. Runs go to one of two places:

| Where | What | Tracked? |
|---|---|---|
| `out/` | Scratch: smoke tests, debugging, half-finished sweeps. This is the harness default (`--out out`). | No (gitignored) |
| `results/<run-name>/` | Finished runs that a figure, table or claim in the paper depends on. | **Yes** |

## Adding a run

1. Write the run straight to its final home: pass `--out results/<run-name>` to
   `harness.run` or `harness.smoke`.
   Name runs `<YYYY-MM-DD>-<what>`, e.g. `2026-11-28-retail-L0-L2-qwen3-8b`.
2. Next to the traces, add `run.json` recording everything needed to reproduce it:

   ```json
   {
     "command": "uv run python -m harness.smoke --n-tasks 10 --max-steps 50 --out results/<run-name>",
     "git_commit": "<output of git rev-parse HEAD>",
     "tau2_commit": "96a3ef9",
     "model": "hosted_vllm/Qwen/Qwen3-8B",
     "user_model": "hosted_vllm/Qwen/Qwen3-8B",
     "tokenizer": "cl100k_base (proxy)",
     "policies": ["L0", "L1", "L2"],
     "r": [0.5],
     "seeds": [1],
     "hardware": "NCSA Delta A100 / local Ollama",
     "notes": ""
   }
   ```

3. Commit the whole directory: `*.jsonl` traces, `*.result.json`, the results CSV and
   `run.json`. Leave out the HTML viewer output, because it can be regenerated from the JSONL.
4. A run is immutable once it is committed. To re-run, create a new `<run-name>`.

Large sweeps: if a run directory goes over about 50 MB, discuss Git LFS or a compressed archive
with the team before committing. Two core folders are just over this and are committed as plain
git files (no LFS): `du -sh` gives 51 MB for `2026-11-25-core-qwen3.5-9b-seed2/` and 52 MB for
`2026-11-25-core-qwen3.5-9b-seed1-dtai/` (about 43 MB of file data each, `du -A`; 2026-11-26).

## Sweep runs

On the cluster, `slurm/sweep.sbatch` writes to `~/ccb-results/sweep/<RUN_NAME>/` (default: the
manifest name) and keeps adding to it, resubmission after resubmission. Each seed is copied here
as `results/<date>-<RUN_NAME>/`. The study's sweep folders (manifest `core-qwen3.5-9b`):

| Folder | Seed | Job, GPU | Episodes | Deviations |
|---|---|---|---|---|
| `2026-11-25-core-qwen3.5-9b-seed1-dtai/` | 1 | 3679358, DeltaAI GH200 | 1,677 | D54, D56 |
| `2026-11-25-core-qwen3.5-9b-seed2/` | 2 | 3678714, DeltaAI GH200 | 1,677 | D53, D56 |
| `2026-11-26-core-qwen3.5-9b-seed3-dtai/` (planned name; will be added) | 3 | DeltaAI GH200; running | | D56 |
| `2026-11-24-core-qwen3.5-9b/` | 1 | 24488165, Delta A40 | 113 (cross-check, not analysed) | D47, D54 |

Each folder has a README with how to evaluate and analyse it. Layout of a sweep folder:

| Path | What |
|---|---|
| `episodes/<id>.sim.json.gz`, `<id>.trace.jsonl.gz`, `<id>.result.json` | one episode, id `{domain}_{task}_{policy}_r{r}_s{seed}` (L0: `r1.0`); complete iff the trace has its `end` record |
| `episodes/infra/<id>.a<n>.*` | attempt n of an episode that hit an infrastructure error |
| `runs/<run key>/run.json`, `attempts.csv` | one sweep invocation: provenance, counts, SU; every attempt |
| `run.json`, `attempts.csv` | all invocations merged by `make collect RUN=results/<run> MODEL=qwen3.5-9b` (the core folders each hold one invocation, under `runs/`) |
| `logs/<job>_<shard>/` | `vllm.log`, `server.json` (what was served), `git.txt` |
| `slurm-*.out` | the job's Slurm log |
| `eval/`, `analysis/` | written by `make eval` and `make analysis` |

Rsync from the cluster (`docs/setup/delta.md` step 8), run `make collect`, then commit the whole
directory.
