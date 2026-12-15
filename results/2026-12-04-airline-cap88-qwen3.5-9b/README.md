# Airline at step cap 88, seeds 4–6 (DeltaAI, PREREG A5)

All 1,014 episodes of `manifests/airline-cap88-qwen3.5-9b.json` (26 airline tasks × 13
conditions × seeds 4, 5, 6) at `max_steps` 88. Qwen3.5-9B is both the agent and the user
simulator. The run and its analysis are registered in `analysis/study/PREREG-A5-DRAFT.md` (A5).

| | |
|---|---|
| Slurm jobs | 3715794 (953 episodes, 2026-12-04) and 3742080 (the 61 left, 2026-12-08), both `ghx4-interactive` (2 h limit), `SEEDS="4 5 6"` |
| GPU | NVIDIA GH200, hosts gh060 and gh066, NCSA DeltaAI |
| Code | `73bb326f` (clean tree) for both jobs |
| Episodes | 1,014 of 1,014 done; 0 timeouts, failures or retries; no U14-exhausted block |
| Terminations | 887 user_stop, 105 max_steps, 21 too_many_errors, 1 context_window_exceeded (`airline_44_L0_r1.0_s6`, before step 44, so the same at both caps; kept as an outcome, PREREG §11 rule 5) |
| Cost | 4.19 SU (3.857 + 0.333) |
| Exclusions | rule A2: 2 blocks (seed 5, airline tasks 18 and 21; 26 episodes) in `analysis/study/exclusions-cap88.json`, dropped by the analysis |

## Files

| Path | What |
|---|---|
| `episodes/` | one `.sim.json.gz`, `.trace.jsonl.gz` and `.result.json` per episode |
| `runs/*/` | `run.json` (provenance, counts, SU) and `attempts.csv` per job |
| `run.json`, `attempts.csv` | `make collect RUN=results/2026-12-04-airline-cap88-qwen3.5-9b MANIFEST=manifests/airline-cap88-qwen3.5-9b.json` |
| `eval/` | `make eval` at cap 88 |
| `eval-cap44/` | the same transcripts re-scored as τ² would have ended them at cap 44 |
| `cap-compare/` | `cap_compare.md` and `cap_compare.csv`: the A5 result |
| `logs/<job>/` | `vllm.log`, `server.json`, `git.txt`, `startup_s.txt` |
| `slurm-*.out` | Slurm logs |

## Reproduce the analysis

```bash
R=results/2026-12-04-airline-cap88-qwen3.5-9b
X=analysis/study/exclusions-cap88.json
.venv/bin/python -m analysis.study.first_turn --run $R --write --exclusions $X
make eval RUN=$R EXCLUSIONS=$X
.venv/bin/python -m harness.evaluation.run_eval --run $R --max-steps 44 --exclusions $X --out $R/eval-cap44
.venv/bin/python -m analysis.study.cap_compare --cap44 $R/eval-cap44 --cap88 $R/eval \
  --reference results/2026-11-25-core-qwen3.5-9b-seed1-dtai/eval \
              results/2026-11-25-core-qwen3.5-9b-seed2/eval \
              results/2026-11-26-core-qwen3.5-9b-seed3-dtai/eval \
  --out $R/cap-compare --exclusions $X
```
