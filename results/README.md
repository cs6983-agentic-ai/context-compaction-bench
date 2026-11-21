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
with the team before committing.

## Sweep runs (`results/sweep/<manifest name>/`)

`slurm/sweep.sbatch` writes one directory per manifest and keeps adding to it, seed after
seed and resubmission after resubmission, so a run name is the manifest name
(e.g. `core-qwen3-8b`), not a date. Layout:

| Path | What |
|---|---|
| `episodes/<id>.sim.json.gz`, `<id>.trace.jsonl.gz`, `<id>.result.json` | one episode, id `{domain}_{task}_{policy}_r{r}_s{seed}` (L0: `r1.0`); complete iff the trace has its `end` record |
| `episodes/infra/<id>.a<n>.*` | attempt n of an episode that hit an infrastructure error |
| `runs/<run key>/run.json`, `attempts.csv` | one sweep invocation: provenance, counts, SU; every attempt |
| `run.json`, `attempts.csv` | all invocations merged by `make collect RUN=results/sweep/<name>` |
| `logs/<job>_<shard>/` | `vllm.log`, `server.json` (what was served), `git.txt` |

Rsync from Delta (`docs/setup/delta.md` step 8), run `make collect`, then commit the whole
directory.
