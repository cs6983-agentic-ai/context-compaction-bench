# Core sweep, seed 1, first 113 episodes (Delta A40): cross-check only

The first 113 seed-1 episodes of `manifests/core-qwen3.5-9b.json`, run on Delta before seed 1
moved to DeltaAI. **Not used in the analysis** (D54): all of seed 1 was re-run on DeltaAI
(`results/2026-11-25-core-qwen3.5-9b-seed1-dtai/`). This folder stays as an A40 cross-check of
the same 113 episode ids.

| | |
|---|---|
| Slurm job | 24488165, one job on `gpuA40x4-interactive` (1 h limit) |
| GPU | `NVIDIA A40` (48 GB), host gpub060, NCSA Delta |
| Code | `5792e68` (clean tree); this folder was committed in `4f8c804` |
| Ran | 2026-11-25, 04:00–04:52 UTC |
| Episodes | 113 of 1,677 done, then the job stopped at `STOP_AFTER=3000` as planned |
| Cost | `run.json` says 1.79 SU at factor 2.0; the A40 interactive rate is half that (D47) |
| Deviations | D47 (interactive A40), D54 (kept apart, not pooled) |

## Files

| Path | What |
|---|---|
| `episodes/` | one `.sim.json.gz`, `.trace.jsonl.gz` and `.result.json` per episode |
| `runs/20261125T040041Z-j24488165_0/` | `run.json` (provenance, counts, SU) and `attempts.csv` |
| `logs/24488165_0/` | `vllm.log`, `server.json` (what was served), `git.txt` |
| `slurm-fp4-core-s1-24488165_0.out` | Slurm log |

## Evaluate

```bash
make eval RUN=results/2026-11-24-core-qwen3.5-9b              # -> eval/*.csv
```

Do not pass this folder to `make analysis` with the seed folders: it is a partial seed 1, and
the analysis uses the DeltaAI seed-1 folder. To cross-check, compare its `eval/episodes.csv`
with the same 113 episode ids in the DeltaAI seed-1 folder.
