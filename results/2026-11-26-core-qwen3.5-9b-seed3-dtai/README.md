# Core sweep, seed 3 (DeltaAI)

All 1,677 seed-3 episodes of `manifests/core-qwen3.5-9b.json` (129 tasks × 13 conditions).
Qwen3.5-9B is both the agent and the user simulator. Seed 3 was added by PREREG A2 (D56).

| | |
|---|---|
| Slurm job | 3684152, one job on `ghx4-interactive` (2 h limit) |
| GPU | `NVIDIA GH200 120GB` (H100 96 GB), host gh003, NCSA DeltaAI |
| Code | `7a71618` (clean tree; `5792e68` plus the manifest change that adds seed 3, D56); this folder was committed in `9ad1e3c` |
| Ran | 2026-11-28, 14:14–15:52 UTC |
| Episodes | 1,677 of 1,677 done; 0 timeouts, exceptions or retries (`runs/*/run.json`) |
| New episodes start until | 6,900 s after job start (`STOP_AFTER=6900`) |
| Cost | 3.34 SU (interactive GH200, 2 SU per GPU-hour) |
| Deviations | D55 (simulator sampling), D56 (third seed, zero-call blocks), D58 (fixed stop for seed 3), D65 (`server.json` has no resolved engine settings; `vllm.log` does) |

Size: 57 MB on disk (52 MB before `eval/` was added) (`du -sh`), just over the 50 MB guide in `results/README.md`.

## Files

| Path | What |
|---|---|
| `episodes/` | one `.sim.json.gz`, `.trace.jsonl.gz` and `.result.json` per episode |
| `runs/20261128T141420Z-j3684152_0/` | `run.json` (provenance, counts, SU) and `attempts.csv` |
| `run.json`, `attempts.csv` | `make collect RUN=results/2026-11-26-core-qwen3.5-9b-seed3-dtai MANIFEST=manifests/core-qwen3.5-9b.json` (2026-11-28, offline from `runs/`); its `progress` counts every seed of the manifest, and only seed 3 is in this folder |
| `prompts/` | `make prompts` output (2026-11-28): the prompts rendered from `7a71618`, checked against all 1,677 trace metas |
| `eval/` | `make eval` output (2026-11-28): the four CSVs of `docs/evaluation-csv.md` and `exclusions.json`, whose `git` field is the code commit that wrote them |
| `logs/3684152_0/` | `vllm.log`, `server.json` (what was served), `git.txt` |
| `slurm-fp4-core-s3-3684152_0.out` | Slurm log |

## Evaluate and analyse

```bash
make eval RUN=results/2026-11-26-core-qwen3.5-9b-seed3-dtai   # -> eval/*.csv
```

Analyse it together with the other seeds (`make eval` each folder first). Primary analysis
(A2 zero-call blocks excluded), then the sensitivity with those blocks kept:

```bash
SEEDS="results/2026-11-25-core-qwen3.5-9b-seed1-dtai results/2026-11-25-core-qwen3.5-9b-seed2 results/2026-11-26-core-qwen3.5-9b-seed3-dtai"
make analysis RUN="$SEEDS" ANALYSIS_OUT=results/<merged>/analysis
make analysis RUN="$SEEDS" KEEP_A2=1 ANALYSIS_OUT=results/<merged>/analysis-keepA2 \
    COMPARE_WITH=results/<merged>/analysis
```
