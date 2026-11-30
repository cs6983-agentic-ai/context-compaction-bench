# Core sweep, seed 2 (DeltaAI)

All 1,677 seed-2 episodes of `manifests/core-qwen3.5-9b.json` (129 tasks × 13 conditions).
Qwen3.5-9B is both the agent and the user simulator.

| | |
|---|---|
| Slurm job | 3678714, one job on `ghx4-interactive` (2 h limit) |
| GPU | `NVIDIA GH200 120GB` (H100 96 GB), host gh095, NCSA DeltaAI |
| Code | `5792e68` (clean tree); this folder was committed in `ddfc5ee` |
| Ran | 2026-11-25, 19:54–21:34 UTC |
| Episodes | 1,677 of 1,677 done; 0 timeouts, exceptions or retries (`runs/*/run.json`) |
| New episodes start until | 6,600 s after job start (`STOP_AFTER=6600`) |
| Cost | 3.51 SU (interactive GH200, 2 SU per GPU-hour) |
| Deviations | D53 (DeltaAI), D55 (simulator sampling), D56 (zero-call blocks; seed 2 ran before seed 1) |

Size: 56 MB on disk (51 MB before `eval/` was added) (`du -sh`), just over the 50 MB guide in `results/README.md`.

## Files

| Path | What |
|---|---|
| `episodes/` | one `.sim.json.gz`, `.trace.jsonl.gz` and `.result.json` per episode |
| `runs/20261125T195431Z-j3678714_0/` | `run.json` (provenance, counts, SU) and `attempts.csv` |
| `run.json`, `attempts.csv` | `make collect RUN=results/2026-11-25-core-qwen3.5-9b-seed2 MANIFEST=manifests/core-qwen3.5-9b.json` (2026-11-27, offline from `runs/`); its `progress` counts every seed of the manifest, and only seed 2 is in this folder |
| `eval/` | `make eval` output (2026-11-27): the four CSVs of `docs/evaluation-csv.md` and `exclusions.json`, whose `git` field is the code commit that wrote them; the CSVs are byte-identical to the uncommitted 2026-11-26 grading behind the interim look |
| `logs/3678714_0/` | `vllm.log`, `server.json` (what was served), `git.txt` |
| `slurm-fp4-core-s2-3678714_0.out` | Slurm log |

## Evaluate and analyse

```bash
make eval RUN=results/2026-11-25-core-qwen3.5-9b-seed2        # -> eval/*.csv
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
