# Core sweep, seed 1 (DeltaAI)

All 1,677 seed-1 episodes of `manifests/core-qwen3.5-9b.json` (129 tasks × 13 conditions).
Qwen3.5-9B is both the agent and the user simulator. This is the seed-1 run the analysis uses;
the 113 earlier A40 episodes in `results/2026-11-24-core-qwen3.5-9b/` are kept apart (D54).

| | |
|---|---|
| Slurm job | 3679358, one job on `ghx4-interactive` (2 h limit) |
| GPU | `NVIDIA GH200 120GB` (H100 96 GB), host gh152, NCSA DeltaAI |
| Code | `5792e68` (clean tree); this folder was committed in `115dd4c` |
| Ran | 2026-11-26, 17:56–19:36 UTC |
| Episodes | 1,677 of 1,677 done; 0 timeouts, exceptions or retries (`runs/*/run.json`) |
| New episodes start until | 6,900 s after job start (the sweep's `STOP_AFTER=6629` counts from its own start, after the first-turn probe) |
| Cost | 3.38 SU (interactive GH200, 2 SU per GPU-hour) |
| Deviations | D54 (all of seed 1 on DeltaAI), D55 (simulator sampling), D56 (zero-call blocks; first-turn probe, output in `probe/`, committed late on 2026-11-27) |

Size: 57 MB on disk (52 MB before `eval/` was added) (`du -sh`), just over the 50 MB guide in `results/README.md`.

## Files

| Path | What |
|---|---|
| `episodes/` | one `.sim.json.gz`, `.trace.jsonl.gz` and `.result.json` per episode |
| `runs/20261126T175625Z-j3679358_0/` | `run.json` (provenance, counts, SU) and `attempts.csv` |
| `run.json`, `attempts.csv` | `make collect RUN=results/2026-11-25-core-qwen3.5-9b-seed1-dtai MANIFEST=manifests/core-qwen3.5-9b.json` (2026-11-27, offline from `runs/`); its `progress` counts every seed of the manifest, and only seed 1 is in this folder |
| `eval/` | `make eval` output (2026-11-27): the four CSVs of `docs/evaluation-csv.md` and `exclusions.json`, whose `git` field is the code commit that wrote them; the CSVs are byte-identical to the uncommitted 2026-11-26 grading behind the interim look |
| `logs/3679358_0/` | `vllm.log`, `server.json` (what was served), `git.txt` |
| `slurm-fp4-core-s1-3679358_0.out` | Slurm log (it also shows the first-turn probe) |
| `probe/` | first-turn probe output, copied from DeltaAI on 2026-11-27 (see `probe/README.md`) |

## Evaluate and analyse

```bash
make eval RUN=results/2026-11-25-core-qwen3.5-9b-seed1-dtai   # -> eval/*.csv
```

Analyse it together with the other seeds (`make eval` each folder first). Primary analysis
(A2 zero-call blocks excluded), then the sensitivity with those blocks kept:

```bash
SEEDS="results/2026-11-25-core-qwen3.5-9b-seed1-dtai results/2026-11-25-core-qwen3.5-9b-seed2"
make analysis RUN="$SEEDS" ANALYSIS_OUT=results/<merged>/analysis
make analysis RUN="$SEEDS" KEEP_A2=1 ANALYSIS_OUT=results/<merged>/analysis-keepA2 \
    COMPARE_WITH=results/<merged>/analysis
```

Add the seed-3 folder to `SEEDS` once it is committed.
