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
  ControlPath ~/.ssh/cm-%r@%h:%p
  ControlPersist 8h
EOF
```
Then log in once:
```bash
ssh delta
```
After this first login (password + Duo), `ssh delta`, `git push delta` and `rsync delta:...`
reuse the connection for 8 hours with no new prompts.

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
Expected: a uv version, then `tau2bench OK at 96a3ef9...`, then all tests pass.

## 4. vLLM environment (Delta login node, one time)

**Wait until the GPU check's driver version has been read** (it decides whether these wheels
can run on Delta's GPUs). Then:

vLLM gets its own environment, separate from the harness, because the two need different
library versions.
```bash
uv venv "$FP4_STORE/vllm-venv" --python 3.12
uv pip install --python "$FP4_STORE/vllm-venv/bin/python" "vllm==0.34.0" "huggingface_hub[cli]"
"$FP4_STORE/vllm-venv/bin/vllm" --version
mkdir -p ~/ccb-results/env
uv pip freeze --python "$FP4_STORE/vllm-venv/bin/python" > ~/ccb-results/env/delta-vllm.txt
```
This takes 5–15 minutes and should end by printing `0.34.0`. Step 6 is the real test of
whether it works on a GPU. If step 6 fails with a CUDA or driver error, stop and share the log.

## 5. Model weights (Delta login node, one time)

```bash
"$FP4_STORE/vllm-venv/bin/hf" download Qwen/Qwen3.5-9B
"$FP4_STORE/vllm-venv/bin/hf" download Qwen/Qwen3-8B
du -sh "$HF_HOME"
```
Expected: about 35 GB in total. Jobs then run with `HF_HUB_OFFLINE=1` and never download.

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
git status
```
Then commit them on the Mac.

## Useful commands

See [`delta-jobs.md`](delta-jobs.md) for `fp4jobs`. The raw Slurm commands underneath:

| Command | What it tells you |
|---|---|
| `accounts` | SU balance of `bjff-delta-gpu` |
| `squeue -u $USER` | your jobs; `PD` = waiting, `R` = running |
| `squeue -j 12345678 --start` | Slurm's estimated start time for job 12345678 |
| `sacct -j 12345678 --format=JobID,State,Elapsed,ExitCode` | how a finished job ended |
| `scancel 12345678` | cancel job 12345678 |
