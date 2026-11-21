# Running on NCSA Delta

What runs where:

```
Mac (this repo)  --git push-->  Delta login node  --sbatch-->  Delta GPU node
  edit, test, commit             ~/ccb (code)                   vLLM server + harness
  commit results  <--rsync--     ~/ccb-results  <--------------  job outputs
```

- **Login node:** install, download, submit. **Never run models on the login node.**
- **GPU node:** only reached through `sbatch` jobs. Account: `bjff-delta-gpu`. It is shared,
  so run `accounts` before every submission.
- **Job outputs** go to `~/ccb-results`, outside the code checkout. That keeps `git pull` on
  Delta from colliding with results you have committed on the Mac.

Day-to-day job commands (`fp4jobs status`, `fp4jobs watch`, ...) are in
[`delta-jobs.md`](delta-jobs.md).

## 0. SSH that asks for Duo once (Mac, one time)

Check whether you already have a `delta` entry:
```bash
grep -n "Host delta" ~/.ssh/config
```
If that prints nothing, add one:
```bash
cat >> ~/.ssh/config <<'EOF'

Host delta
  HostName login.delta.ncsa.illinois.edu
  User ssura1
  ControlMaster auto
  ControlPath ~/.ssh/cm-%C
  ControlPersist 12h
  ServerAliveInterval 60
  ServerAliveCountMax 10
EOF
```
Then log in once:
```bash
ssh delta
```
After this first login (password + Duo), `ssh delta`, `git push delta` and `rsync delta:...`
reuse the same connection with no new prompts. What the lines do:

- `ControlPath ~/.ssh/cm-%C` names the shared connection's socket with a short hash, which
  stays under macOS's socket path length limit.
- `ControlPersist 12h` keeps the connection open for 12 hours after the last session closes.
- `ServerAliveInterval 60` with `ServerAliveCountMax 10` sends a keep-alive every minute, so an
  idle connection isn't dropped. It only gives up after about 10 minutes without an answer.

To check or close the connection:
```bash
ssh -O check delta    # "Master running" means no Duo needed
ssh -O exit delta     # close it
```
Duo can't be turned off. Every *new* connection needs it, and SSH keys don't skip it. You get
one new prompt after 12 idle hours, after the Mac sleeps or changes network, or after Delta
restarts its login node.

While the connection is open, Claude Code on the Mac can run the Delta steps below for you
with `ssh delta '...'`.

## 1. Storage (Delta, one time)

```bash
quota
```
Model weights (about 35 GB) and the vLLM environment (about 10 GB) are too big for home. Use the
project's `/work/hdd` area that `quota` lists for `bjff`:
```bash
echo 'export FP4_STORE=/work/hdd/bjff/$USER' >> ~/.bashrc
echo 'export HF_HOME=$FP4_STORE/hf' >> ~/.bashrc
echo 'export UV_CACHE_DIR=$FP4_STORE/uv-cache' >> ~/.bashrc
echo 'export UV_LINK_MODE=copy' >> ~/.bashrc
source ~/.bashrc
mkdir -p "$FP4_STORE"
echo "$FP4_STORE"
```
If `quota` shows a different `bjff` path (for example under `/projects`), use that path in
the first line instead. `UV_LINK_MODE=copy` stops uv warning that it can't hard-link between
the cache on `/work` and the code in your home directory.

On 2026-11-20, `quota` listed home `/u/ssura1` (100 GB), `/projects/bjff` (500 GB),
`/work/nvme/bjff` (500 GB) and `/work/hdd/bjff` (1 TB). Delta had already created
`/work/hdd/bjff/ssura1`, so `mkdir -p` only confirms it exists. That folder belongs to the
`delta_bjff` group with full access, so project teammates can read the model weights there,
and could also change or delete them.

## 2. Code (one time, then one command per update)

On Delta:
```bash
git init --bare ~/ccb.git
```
On the Mac:
```bash
cd /Users/kushalkrishnappa/Playground/context-compaction-bench/.claude/worktrees/fp4
git remote add delta delta:ccb.git
git push delta fp4
```
On Delta:
```bash
git clone -b fp4 ~/ccb.git ~/ccb
mkdir -p ~/bin
ln -sf ~/ccb/slurm/fp4jobs.sh ~/bin/fp4jobs
```
The last line makes `fp4jobs` point at the copy in the repo, so it updates with every pull.
If you installed `fp4jobs` earlier by following [`delta-jobs.md`](delta-jobs.md), this replaces
that copy with the link. `git init` may print a hint about the default branch being named
`master`; ignore it, because only `fp4` is used.

To update later: on the Mac `git push delta fp4`, then on Delta `cd ~/ccb && git pull`.
This copies code to your Delta account only. Nothing goes to GitHub.

## 3. Harness environment (Delta login node, one time)

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
source ~/.bashrc
uv --version
cd ~/ccb
scripts/setup_tau2.sh
uv sync
uv run pytest -q
```
Expected: a uv version, then `tau2bench OK at 96a3ef9...`, then all tests pass with **none
skipped** (47 passed on 2026-11-20). `uv sync` takes about 3 minutes.

**Python must be 3.12.** τ²-bench imports `audioop`, which Python 3.13 removed. The repo's
`.python-version` file pins 3.12, so `uv sync` picks it automatically. If an older checkout
built `.venv` with 3.13, tests that need τ²-bench are *skipped* rather than failed, with
`could not import 'tau2': No module named 'audioop'`. Check and fix it with:
```bash
.venv/bin/python --version
uv sync --python 3.12
uv run pytest -q
```

## 4. vLLM environment (Delta login node, one time)

**Wait until the GPU check's driver version has been read** (it decides whether these wheels
can run on Delta's GPUs). The GPU check is a 5-minute job: submit it with `fp4jobs gpucheck`
(see [`delta-jobs.md`](delta-jobs.md)), and its output lands in `~/fp4-checks/`. With our
low queue priority it can wait hours to a day, so submit it early and only once. Step 5 does
not depend on this step, so you can do it while you wait. Then:

vLLM gets its own environment, separate from the harness, because the two need different
library versions.
```bash
uv venv "$FP4_STORE/vllm-venv" --python 3.12
uv pip install --python "$FP4_STORE/vllm-venv/bin/python" "vllm==0.34.0"
"$FP4_STORE/vllm-venv/bin/python" -c "import vllm; print(vllm.__version__)"
mkdir -p ~/ccb-results/env
uv pip freeze --python "$FP4_STORE/vllm-venv/bin/python" > ~/ccb-results/env/delta-vllm.txt
```
This takes 5–15 minutes and should end by printing `0.34.0`.

- **Don't use `vllm --version` on the login node.** The login node has no GPU, so the `vllm`
  command fails with `RuntimeError: Failed to infer device type`. That's expected, not a
  broken install. The command works on a GPU node.
- **Harmless warnings on the login node.** `Can't initialize NVML`,
  `No module named 'vllm._C'` (0.34 ships `_C_stable_libtorch.abi3.so` instead) and
  `FlashInfer kernels are disabled` all show up there. Check the FlashInfer warning again
  in step 6, on a GPU.
- **Result on 2026-11-20:** GPU check job 24220517 found an A100-SXM4-40GB with driver
  595.71.05 (CUDA 13.2), and the compute node has internet access. The install got
  vllm 0.34.0, torch 2.14.0, transformers 5.22.2, triton 3.8.0 and flashinfer-python 0.7.3.

Step 6 is the real test of whether it works on a GPU. If step 6 fails with a CUDA or driver
error, stop and share the log.

## 5. Model weights (Delta login node, one time)

This step doesn't need the vLLM environment from step 4, so it can run first. `uvx` fetches a
temporary copy of the Hugging Face downloader:
```bash
uvx --from huggingface_hub hf download Qwen/Qwen3.5-9B
uvx --from huggingface_hub hf download Qwen/Qwen3-8B
du -shL "$HF_HOME"/hub/models--Qwen--*/snapshots/*
```
Expected: about 19 GB for Qwen3.5-9B (4 weight files) and 16 GB for Qwen3-8B (5 weight
files). Delta's link to Hugging Face is fast, so both finished in about a minute on 2026-11-20.

Use `du -shL`, not `du -sh`. The snapshot folders hold links to the weight files rather than
the files themselves, so a plain `du` on a model folder shows only a few MB. Revisions
downloaded on 2026-11-20:

| Model | Revision |
|---|---|
| Qwen/Qwen3.5-9B | `c202236235762e1c871ad0ccb60c8ee5ba337b9a` |
| Qwen/Qwen3-8B | `b968826d9c46dd6066d109eabc6255188de91218` |

Jobs then run with `HF_HUB_OFFLINE=1`, so they never download and always load these
revisions. The serve check prints the revision into its log.

## 6. Serve check (at most 20 min each, about 0.2 SU each on an A40)

```bash
cd ~/ccb
accounts
sbatch slurm/serve_check.sbatch
sbatch --export=ALL,PROFILE=qwen3-8b slurm/serve_check.sbatch
fp4jobs watch
```
`fp4jobs watch` checks every 2 minutes and prints the end of each job's output when it
finishes. To read the outputs again later:
```bash
tail -n 30 ~/ccb/slurm-fp4-serve-check-*.out
```
Pass: each file ends with `SERVE CHECK PASSED: qwen3.5-9b` (or `qwen3-8b`), right after a
ping that shows `"ok": true` and a `get_order_details` tool call. If one fails, its server
log is `~/ccb/vllm-<model>-<job number>.log`, for example
`~/ccb/vllm-qwen3-8b-24300001.log`.

## 7. Smoke test (at most 1.5 h; at most 0.75 SU on an A40, 1.5 SU on an A100)

```bash
cd ~/ccb && git pull
accounts
sbatch slurm/smoke.sbatch
fp4jobs watch
```
If only one model passed step 6, run the smoke test with that model only, for example:
```bash
sbatch --export=ALL,PROFILES=qwen3-8b slurm/smoke.sbatch
```
Results land in `~/ccb-results/smoke/` in a folder named after the job number. Each model
folder has `smoke_summary.json` (read this first), `episodes.csv`, `server.txt` and
`vllm.log`. The job folder also records the GPU, the git commit and the vLLM package list.

## 8. Bring results back (Mac)

```bash
cd /Users/kushalkrishnappa/Playground/context-compaction-bench/.claude/worktrees/fp4
rsync -av delta:ccb-results/smoke/ results/smoke/
rsync -av delta:ccb-results/env/ env/
rsync -av delta:ccb-results/sweep/ results/sweep/     # after step 9
git status
```
Then commit them on the Mac.

## 9. Sweep (one seed per submission; at most 2 h per shard)

Before the first submission: the pilot passed gate G2, `analysis/study/PREREG.md` is
committed, and the chosen model's manifest (`manifests/core-<model>.json`) and preflight
report (`preflight/<model>.json`) are committed and pulled. The sweep refuses to start
without them.

```bash
cd ~/ccb && git pull
accounts
sbatch --export=ALL,MANIFEST=manifests/core-qwen3-8b.json,SEEDS=1 slurm/sweep.sbatch
fp4jobs watch
```
- This submits 10 array tasks (shards 0-9). Each shard is about 13 tasks x 13 conditions,
  served by its own vLLM on one GPU, 8 episodes at a time. No new episode starts after
  95 minutes, so the shard ends before the 2-hour limit.
- Output goes to `~/ccb-results/sweep/core-qwen3-8b/`:
  - `episodes/`: one `.sim.json.gz` and one `.trace.jsonl.gz` per episode
    (`episodes/infra/` keeps attempts that hit an infrastructure error)
  - `runs/<start>-j<job>_<shard>/run.json` and `attempts.csv`: one folder per array task
  - `logs/<job>_<shard>/`: `vllm.log`, `server.json`, `git.txt`
- **Resume.** If a shard timed out, was preempted, or exited 1 (episodes left), submit the
  same command again: finished episodes are skipped. To resubmit some shards only:
  `sbatch --array=3,7 --export=ALL,MANIFEST=manifests/core-qwen3-8b.json,SEEDS=1 slurm/sweep.sbatch`.
- **Half price.** Add `--partition=gpuA100x4-preempt,gpuA40x4-preempt`; a preempted shard
  resumes like a timed-out one.
- **Progress and SU.** After the rsync in step 8:
  `make collect RUN=results/sweep/core-qwen3-8b MODEL=qwen3-8b` prints episodes done per
  seed and the SU used (an estimate; `accounts` is the authority).
- **Seed 2** only after gate G3 (spec §11): the same command with `SEEDS=2`.

## Useful commands

See [`delta-jobs.md`](delta-jobs.md) for `fp4jobs`. The raw Slurm commands underneath:

| Command | What it tells you |
|---|---|
| `accounts` | SU balance of `bjff-delta-gpu` |
| `squeue -u $USER` | your jobs; `PD` = waiting, `R` = running |
| `squeue -j 12345678 --start` | Slurm's estimated start time for job 12345678 |
| `sacct -j 12345678 --format=JobID,State,Elapsed,ExitCode` | how a finished job ended |
| `scancel 12345678` | cancel job 12345678 |

## Pilot runbook (P3: seed 0, L0, gate G2)

The pilot is spec §10's: L0 only, pilot seed 0 (never used in the sweep), 10 airline + 10
retail tasks, 20 episodes, one GPU job (about 1 h; at most 2 SU on an A100, 1 SU on an A40).
The examples use Qwen3-8B. If gate G1 chose Qwen3.5-9B, replace every `qwen3-8b` below
with `qwen3.5-9b`.

**Before submitting:** gate G1 is recorded in `docs/DEVIATIONS.md`; the approved
`analysis/study/PREREG.md` is committed (its thresholds are fixed before the pilot runs,
spec §9.3); `manifests/pilot-qwen3-8b.json` is committed; the Mac has pushed
(`git push delta fp4`).

**1. Submit (Delta login node).** One shard, so vLLM starts once:
```bash
cd ~/ccb && git pull
accounts
uv run python -m harness.sweep list --manifest manifests/pilot-qwen3-8b.json --seeds 0 > /dev/null
sbatch --array=0 --job-name=fp4-pilot --export=ALL,MANIFEST=manifests/pilot-qwen3-8b.json,SEEDS=0,N_SHARDS=1 slurm/sweep.sbatch
```
The `list` line must end with `20 episodes in 20 task blocks`.

**2. Watch.**
```bash
fp4jobs watch
```
The job's output (`~/ccb/slurm-fp4-pilot-*.out`) ends with `SWEEP SHARD OK` and a line
like `... 20 run now (0 wall-clock timeouts ...), 0 left; SU used 0.9`. If episodes are
left, submit the same `sbatch` line again: finished episodes are skipped.

**3. Bring it back (Mac).**
```bash
cd /Users/kushalkrishnappa/Playground/context-compaction-bench/.claude/worktrees/fp4
mkdir -p results/pilot
rsync -av delta:ccb-results/sweep/pilot-qwen3-8b/ results/pilot/pilot-qwen3-8b/
make collect RUN=results/pilot/pilot-qwen3-8b MANIFEST=manifests/pilot-qwen3-8b.json
```
`collect` prints `seed 0: 20/20 episodes done` and the SU used.

**4. Grade, replay, gate (Mac, no GPU).** Put today's `accounts` balance after `--balance`
(80 is an example):
```bash
make eval RUN=results/pilot/pilot-qwen3-8b
uv run python -m harness.replay --traces results/pilot/pilot-qwen3-8b
uv run python -m harness.gates g2 --run results/pilot/pilot-qwen3-8b --balance 80 --out results/pilot/pilot-qwen3-8b/gates/g2
```
- `replay` writes `results/pilot/pilot-qwen3-8b/replay/l0.json` (firing rate, request
  before first fire) and `l0.first_fire.csv` (one row per firing episode, to hand-check).
- `gates g2` prints the decision record and writes `gates/g2.md` and `gates/g2.json`. It
  exits 0 when the pilot passes and 1 when it fails. A dagger (†) marks a threshold that
  `analysis/study/PREREG.md` does not fix (proposed by `harness/gates.py`).
- The SU figure comes from `run.json`, which counts the whole job including vLLM startup,
  so the projected sweep cost is on the high side. To use another figure, add
  `--pilot-su 0.6` (an example value).

**5. Commit and send to Claude.**
```bash
git add results/pilot/pilot-qwen3-8b
git commit -m "pilot: qwen3-8b seed 0 L0 (gate G2)"
cat results/pilot/pilot-qwen3-8b/gates/g2.md
```
Paste into the chat: the `cat` output, the last 20 lines of the job's `.out` file, and the
`accounts` line. If G2 failed, its "Next" list names the remedy:
- **L0 accuracy below 40%:** run the pilot for the next model in spec §10 (steps 1-5 with
  `qwen3.5-9b` swapped for `qwen3-8b`, or the reverse).
- **Firing rate or request-before-first-fire:** no GPU needed. The budget factor changes and
  the replay is re-run on the same traces with `--budgets` pointing at the rebuilt file.
  `harness/budgets.py` has no factor option yet, so ask Claude to add it first.
- **Crash, overflow or missing episodes:** the sweep is blocked until the cause is found.
  Send the `.out` file and `results/pilot/pilot-qwen3-8b/attempts.csv`.
