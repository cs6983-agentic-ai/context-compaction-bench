# Working with GPU jobs on Delta

`slurm/fp4jobs.sh` wraps the Slurm commands we use. Run it on a Delta **login node**.
GPU work only ever happens inside a submitted job.

## Install (one time)

On the Mac (one Duo prompt):
```bash
scp /Users/kushalkrishnappa/Playground/context-compaction-bench/.claude/worktrees/fp4/slurm/fp4jobs.sh ssura1@login.delta.ncsa.illinois.edu:~/
```
On Delta:
```bash
mkdir -p ~/bin
mv ~/fp4jobs.sh ~/bin/fp4jobs
chmod +x ~/bin/fp4jobs
grep -q 'HOME/bin' ~/.bashrc || echo 'export PATH=$HOME/bin:$PATH' >> ~/.bashrc
source ~/.bashrc
fp4jobs
```
The last command prints the help text. Once the repo is cloned on Delta, the same script
also lives at `~/ccb/slurm/fp4jobs.sh`.

Optional email when a job ends or fails: run
`echo 'export FP4_MAIL=your-address@example.edu' >> ~/.bashrc`, putting your own address in
place of the example.

## Everyday commands

| Command | Use it to |
|---|---|
| `fp4jobs status` | See the SU balance, your jobs, and estimated start times |
| `fp4jobs watch` | Check every 2 minutes until all your jobs end; each finished job prints its state and the tail of its output |
| `fp4jobs watch 300` | The same, checking every 5 minutes |
| `fp4jobs submit slurm/smoke.sbatch --export=ALL,EXPECT_SHA=$(git rev-parse HEAD)` | Submit a job (prints the balance first); sbatch options go after the file, `EXPECT_SHA` pins the commit ([delta.md](delta.md)) |
| `fp4jobs gpucheck` | Submit the 5-minute GPU check |
| `fp4jobs out 24220517` | Show the end of job 24220517's output |
| `fp4jobs info 24220517` | See how job 24220517 ended |
| `fp4jobs history` | List your jobs from the last 3 days (`fp4jobs history 7` for a week) |
| `fp4jobs cancel 24220517` | Cancel one job |
| `fp4jobs cancel pending` | Cancel all your waiting jobs |

## Typical loop

```bash
fp4jobs gpucheck     # or: fp4jobs submit <file>
fp4jobs watch        # leave it running; Ctrl-C stops watching, the job keeps going
```

## Keep watching after you disconnect (tmux)

```bash
hostname                 # note the node, e.g. dt-login02
tmux new -s fp4          # start a session
fp4jobs watch 300
# detach: press Ctrl-b, then d. Now you can log out.
```
Later, log back in to **the same login node** and reattach:
```bash
ssh ssura1@dt-login02.delta.ncsa.illinois.edu
tmux attach -t fp4
```

## Reading the queue

| ST / REASON | Meaning | What to do |
|---|---|---|
| `PD (Priority)` | Other jobs are ahead of yours | Wait. Short 1-GPU jobs start sooner; preempt partitions help |
| `PD (Resources)` | You're next, waiting for a free GPU | Wait |
| `PD (QOS…)` / `PD (Assoc…Limit)` | A per-user or per-account limit is reached | Wait for your other jobs, or cancel some |
| `PD (AssocGrpBilling…)` | **The account is out of SU** | Stop and tell the team; nothing will start |
| `R` | Running and being billed | `fp4jobs out JOBID` to peek at the output |
| `CG` | Finishing | — |

## What a job costs

SU = hours the job runs × GPUs held × partition factor. You pay for the time it actually runs,
not the time limit you asked for, and nothing while it waits.

| Partition | Factor |
|---|---|
| `gpuA40x4` | 0.5 |
| `gpuA100x4` | 1.0 |
| `*-preempt` | 0.5 (a higher-priority job can stop it) |
| `*-interactive` | 2.0 (avoid) |

Example: a 1-GPU job running 40 minutes on an A100 costs 0.67 SU.
