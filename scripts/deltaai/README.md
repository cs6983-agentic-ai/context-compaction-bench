# Seed-3 sweep driver (DeltaAI)

The laptop-side loop that runs core sweep seed 3 (PREREG A2, D56) on DeltaAI GH200 nodes, one
2-hour `ghx4-interactive` job at a time, and copies each job's results into the fp4 worktree.
Seeds 2 and 1 ran with earlier copies of the same loop.

The live loop started on 2026-11-26 from a Claude session scratchpad under `/private/tmp`
(`.../scratchpad/sweep4/`, `drive.sh` with child `cycle.sh cycle`). macOS wipes `/private/tmp` on
reboot, so these are the committed copies (fp4-35k.12). They match the live scripts except that
the folder paths are variables:

- `SEED3_DIR`: the folder that holds the scripts and the loop state. Default: the scripts' own
  folder. Run the loop from a copy outside the repo, never from `scripts/deltaai/` itself.
- `CCB_FP4_WORKTREE`: your local checkout of branch `fp4`. `sync.sh` commits the results there
  and pushes `origin fp4`. Required.
- Results on DeltaAI: `~/ccb-results/sweep/core-qwen3.5-9b-seed3-dtai`. The live copy spells out
  the absolute home path.

## Files

| File | What it does |
|---|---|
| `drive.sh` | The loop. If `state.gh` has no job yet, it runs `cycle.sh first`. Then it repeats `cycle.sh cycle` and `sync.sh JOB`. Exit codes: 10 done, 11 handed off, 20 stop, 30 SSH problem, 40 three failed syncs in a row. |
| `cycle.sh` | `first`: submits the first job. `cycle`: polls `squeue`/`sacct` every 2 min until the job leaves the queue, checks it (pre-start checks, exit code, episodes run, remaining episodes), then submits the next job or stops. Cap: 5 jobs; stops after 2 failed jobs or 2 jobs with no progress. Pins `RUN_NAME=core-qwen3.5-9b-seed3-dtai` and `EXPECT_SHA=7a71618`, and stops if the environment sets either one to anything else. |
| `left.sh` | Sent to DeltaAI over ssh. Prints how many seed-3 episodes are left and how many can still run (`RUNNABLE`). |
| `sync.sh` | rsyncs `deltaai:ccb-results/sweep/core-qwen3.5-9b-seed3-dtai/` and the job's `.out` file into `results/2026-11-26-core-qwen3.5-9b-seed3-dtai/` in `$CCB_FP4_WORKTREE`, commits only that folder and pushes `fp4`. |
| `state.gh` (not committed) | One line, `JOB NJOBS FAILS STALL PREV`. `JOB` is the job being watched; `-` means no job yet. |
| `loop.log` (not committed) | The loop's log. |
| `*.snapshot-2026-11-27` | `loop.log` and `state.gh` as of 2026-11-27, for the record: job 3684152, PENDING since 2026-11-26 17:34 CST. |

## Rules while seed 3 runs

- **No `git pull` or `git checkout` in DeltaAI `~/ccb` until seed 3 ends.** `~/ccb` must stay at
  `7a71618` (branch `sweep-seed3`). A pending job reads the code when it starts. If HEAD has
  moved, the `EXPECT_SHA` guard in `slurm/sweep.sbatch` refuses to start, and the loop stops
  with "pre-start checks failed".
- **A4 stop: 2026-12-01 12:00 CST.** The final analysis runs then, or as soon as seed 3 is
  complete, whichever comes first. Seed 3 counts only if it is complete at that moment
  (PREREG A4, D58). Do not submit seed-3 jobs after the stop.
- The loop needs an open SSH ControlMaster for host `deltaai`. You open it with an interactive
  `ssh deltaai` (Duo). The loop uses `BatchMode=yes`, so it cannot log in by itself. If the
  master drops, the loop retries for 10 min, then exits 30.
- Only one loop at a time. Each loop's submit lock lives in its own `SEED3_DIR`, so two loops
  would not see each other.
- Any manual resubmit must pass both `RUN_NAME` and `EXPECT_SHA`. Without `RUN_NAME`, results go
  to `~/ccb-results/sweep/core-qwen3.5-9b/` (the seed-1/2 folder name). Without `EXPECT_SHA`,
  the job runs whatever `~/ccb` holds.

## Restart after a reboot (or after the loop died)

A durable copy is kept outside `/tmp` at `~/ccb-seed3-driver-backup/`. Its top level holds these
committed scripts plus `state.gh` and `loop.log`, and `original-sweep4/` holds a verbatim copy of
the live folder. If you rebuild that copy from the repo, copy `scripts/deltaai/*.sh` into a new
folder and add `state.gh`. You can take `state.gh` from the snapshot, then update it as in step 3.

1. Make sure no loop is running: `pgrep -fl 'drive.sh|cycle.sh'` prints nothing.
2. Open the ControlMaster: `ssh deltaai true` (Duo).
3. Bring `state.gh` up to date. The backup copy is only as fresh as its last refresh. Find the
   live job with `ssh deltaai 'squeue -u $USER -n fp4-core-s3 -o "%i %T"'` (and `sacct -n -X
   --name=fp4-core-s3 -S 2026-11-26` for jobs that ended). Then write that job id as the first
   field of `state.gh`. Write the number of seed-3 jobs submitted so far as the second field.
   If the job in `state.gh` has ended and nothing is queued, leave the file as it is: the loop
   checks that job and then submits the next one.
4. Start the loop (from zsh or bash; it keeps running after the terminal closes):

   ```bash
   cd ~/ccb-seed3-driver-backup && \
   RUN_NAME=core-qwen3.5-9b-seed3-dtai EXPECT_SHA=7a71618 \
   CCB_FP4_WORKTREE=/path/to/your/fp4/worktree \
   nohup ./drive.sh </dev/null >>nohup.out 2>&1 &
   ```

5. Watch it with `tail -f ~/ccb-seed3-driver-backup/loop.log`.

To refresh the backup's state while the original loop is still alive (read-only on the original;
replace `<live sweep4 folder>` with that folder's path):

```bash
cp "<live sweep4 folder>/state.gh" "<live sweep4 folder>/loop.log" ~/ccb-seed3-driver-backup/
```

Manual resubmit without the loop (on DeltaAI). This is the same command `cycle.sh` sends:

```bash
cd ~/ccb && git rev-parse --short HEAD   # must print 7a71618
sbatch --parsable --account=bjff-dtai-gh --partition=ghx4-interactive --time=02:00:00 --array=0 \
  --job-name=fp4-core-s3 \
  --export=ALL,EXPECT_SHA=7a71618,MANIFEST=manifests/core-qwen3.5-9b.json,RUN_NAME=core-qwen3.5-9b-seed3-dtai,SEEDS=3,N_SHARDS=1,N_WORKERS=10,STOP_AFTER=6900 \
  slurm/sweep.sbatch
```

If a loop runs later, then at its next submit it adopts a job already queued under the name
`fp4-core-s3` instead of submitting a second one. Putting the new job id in `state.gh` is still
cleaner.
