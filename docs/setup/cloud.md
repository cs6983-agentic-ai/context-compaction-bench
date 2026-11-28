# Rented GPU (fallback to Delta)

Use this if the Delta queue still hasn't run the smoke test by about 26 November 2026 (the
date Kushal gave Prof. Yildirim on 22 November). Nothing here has been run on a rented
machine yet. The scripts were tested on the Mac against a fake GPU and a fake vLLM server,
which covered the server check, sweep shards and the preflight guards.

**How it works.** `cloud/run.sh` runs the same job scripts Delta runs (`slurm/*.sbatch`), with
Slurm's variables filled in and the jobs detached from SSH. `cloud/setup.sh` installs the
**exact** package versions Delta used (`cloud/vllm-lock.txt`, copied from Delta's NVMe venv) and
the pinned model revisions. The models, flags, harness code and results layout are therefore
identical to Delta's. Only the hardware changes, and that goes in `docs/DEVIATIONS.md`
(step 8).

## 0. Pick a machine

Prices checked on 2026-11-22. "A100-eq h" means A100-40GB GPU-hours: the full sweep is about
**55** (range 17–82) for Qwen3.5-9B, plus about 2 for the pilot.

| Provider | GPU | $/GPU-h | Cost for 57 A100-eq h | Notes |
|---|---|---|---|---|
| **Vast.ai** (verified hosts) | A100 40GB | 0.48–0.85 (US) | **$27–48** | Docker container with SSH. Shows each host's driver before you rent. Billed per second. Disk is billed until you destroy the instance. |
| Jarvislabs | A100 40GB | 0.89 | ~$51 | Container, or VM with root. Driver not listed: check with `nvidia-smi`. |
| RunPod Community | A100 80GB / H100 PCIe | 1.19 / 1.99 | ~$65–68 | Container. SSH goes through a proxy with no scp, so rsync is awkward. |
| Lambda | A100 40GB | 1.99 | ~$113 | Full VM, often sold out. |
| GCP / AWS / DigitalOcean | A100 or H100 | 3.7–6.9 | $145–225 | New accounts need a GPU quota request. |

**Recommendation: Vast.ai, verified hosts, 1×A100 40GB per machine.**

- **Search filters:** `verified`, `reliability > 0.98`, `cuda_max_good >= 13.0` (the driver
  must be ≥ 580), a US or EU datacenter, and **≥ 100 GB disk**.
- **Image:** any recent Ubuntu image, e.g. the plain Ubuntu 22.04/24.04 or PyTorch template.
  The pinned wheels bring their own CUDA libraries, so only the host driver matters.
- **Avoid interruptible/spot instances.** A run resumes after an interruption, but you pay
  vLLM's startup again each time.

How many machines:

| Machines (1 GPU each) | Sweep time, both seeds |
|---|---|
| 1 | about 55 h, about 2.5 days at the central estimate |
| 2–3 | about 1–1.5 days |

Cost is the same either way, because billing is per GPU-hour. Sources: vast.ai live API,
runpod.io/pricing (12 Nov 2026), jarvislabs.ai/pricing, lambda.com/pricing,
digitalocean.com/pricing/gpu-droplets.

## 1. Get the code onto the machine

The `fp4` branch is not on GitHub, so push it over SSH exactly as for Delta (`delta.md` step 2).
Put the host's SSH details in `~/.ssh/config` on the Mac:
```
Host fp4cloud
  HostName <ip from the provider>
  Port <ssh port>
  User root
```
On the machine:
```bash
apt-get update && apt-get install -y git curl build-essential rsync tmux
git init --bare ~/ccb.git
```
On the Mac:
```bash
git remote add cloud fp4cloud:ccb.git     # once
git push cloud fp4
```
On the machine:
```bash
git clone -b fp4 ~/ccb.git ~/ccb && cd ~/ccb
```
To update later: on the Mac `git push cloud fp4`, then on the machine `cd ~/ccb && git pull`.
Never copy `.env` or any other secret to the machine. The models are public, so no
Hugging Face token is needed.

## 2. Set up (one time, about 20–30 min)

```bash
cd ~/ccb
cloud/setup.sh --check     # 10 s: driver >= 580, >= 40 GB per GPU, >= 70 GB disk, tools, internet
cloud/setup.sh             # installs everything; safe to re-run
```
`setup.sh` does the following:

1. Installs uv and τ²-bench at the pinned commit, then the harness `.venv` (Python 3.12).
2. Builds the vLLM venv from `cloud/vllm-lock.txt` with precompiled bytecode, and **fails if
   any installed version differs from the lock**.
3. Downloads both models at the pinned revisions and points `refs/main` at them. Jobs serve
   offline, so they load exactly those snapshots, as on Delta.

Everything lives under `FP4_HOME` (default `~/fp4`): venvs, weights, compile caches,
`results/` and `logs/`. Set `FP4_HOME` to the big disk if `/root` is small.

## 3. Server checks

```bash
cloud/run.sh serve-check qwen3.5-9b
cloud/run.sh status        # repeat until it says finished
cloud/run.sh serve-check qwen3-8b
```
Pass: the log ends with `SERVE CHECK PASSED: <model>`. Delta's numbers for comparison: ready
after 225 s (9B) and 165 s (8B). On another GPU the KV-cache size line will differ; record it.

## 4. Smoke test → gate G1

```bash
cloud/run.sh smoke                     # at most 1 h 45 min; GPU 0; both models in turn
```
On the Mac:
```bash
rsync -a fp4cloud:fp4/results/smoke/ results/smoke/
```
Then commit, and run G1 as in the pilot runbook in `delta.md`.

**Units.** The smoke charges 1.0 per GPU-hour on anything that is not an A40, so its
`projected_sweep_su` is **GPU-hours on this GPU**. Multiply by the hourly price to get dollars.
G1's SU budget does not apply to a rented GPU, so agree a dollar cap before the sweep and
record it with the hardware deviation (step 8).

## 5. Pilot → gate G2

```bash
cloud/run.sh pilot qwen3.5-9b          # pilot + canary on GPU 0, like `make pilot`
```
On the Mac:
```bash
rsync -a fp4cloud:fp4/results/sweep/ results/sweep/
```
Then run G2 as in `delta.md`'s pilot runbook.

## 6. Sweep

One seed per launch (1, 2 or 3). Gate G3 no longer applies (PREREG A2, 2026-11-26), so the
seeds can run in any order.
```bash
cloud/run.sh sweep manifests/core-qwen3.5-9b.json 1          # one shard per GPU on this machine
HOURS=10 cloud/run.sh sweep manifests/core-qwen3.5-9b.json 1 # start no episode after 10 h
```
**Several machines.** Give each machine the same `SHARDS_TOTAL` and its own `SHARD_BASE`.
For example, three 1-GPU machines:
```bash
SHARDS_TOTAL=3 SHARD_BASE=0 cloud/run.sh sweep manifests/core-qwen3.5-9b.json 1   # machine A
SHARDS_TOTAL=3 SHARD_BASE=1 cloud/run.sh sweep manifests/core-qwen3.5-9b.json 1   # machine B
SHARDS_TOTAL=3 SHARD_BASE=2 cloud/run.sh sweep manifests/core-qwen3.5-9b.json 1   # machine C
```
Every shard of a split must run, or part of the seed is never covered.

**If something stops early,** re-run the same command. This covers a machine restart, a
shard that stopped at `HOURS`, or one that failed. Episodes with a complete trace are skipped.

**Watch progress** with `cloud/run.sh status`. It shows each shard's last progress line, e.g.
`541/832 finished`.

## 7. Bring results back and shut down

Note (2026-11-26): the cloud route was not used; the study's committed runs are in dated folders such as `results/2026-11-25-core-qwen3.5-9b-seed2/`, not `results/sweep/` (list in `results/README.md`).

On the Mac:
```bash
rsync -a fp4cloud:fp4/results/sweep/ results/sweep/
make collect RUN=results/sweep/core-qwen3.5-9b
```
With several machines, rsync from each into the same folder; their episode files don't
overlap. Also copy `fp4/results/cloud-jobs.log` and `fp4/results/env/cloud-vllm.txt` into the
run folder, because they record what ran where and the exact packages. Then **destroy** the
instance. Stopping it is not enough: providers bill the disk until the instance is destroyed.

## 8. Deviation record

Add a `docs/DEVIATIONS.md` entry before the first sweep shard on rented hardware. It must say:

- the provider, GPU model and driver (from `cloud-jobs.log` and the server check);
- the date, and why: the Delta queue did not run the smoke test by 26 November;
- that the models, revisions, vLLM flags, package versions (`cloud-vllm.txt`, identical to
  `cloud/vllm-lock.txt`) and harness commit are unchanged;
- the dollar cap that replaces G1's SU budget;
- that results do not depend on hardware apart from speed. The agent runs at T = 0, but GPU
  kernels can differ in the last bits, so a rerun on another GPU type may not reproduce a
  trace token for token.

## What can go wrong

| Problem | What happens / what to do |
|---|---|
| Driver < 580 (CUDA 12.x host) | `setup.sh --check` stops before installing anything. Rent another host. |
| Disk < 70 GB free, or `/root` small | `setup.sh --check` stops. Set `FP4_HOME` to the big volume. |
| SSH drops | Jobs keep running (`setsid nohup`). Reconnect and run `cloud/run.sh status`. |
| Instance restarts or is reclaimed | Re-run the same `cloud/run.sh` command. Finished episodes are skipped. |
| Code changed while a job runs | Jobs pin the commit they started at (`EXPECT_SHA`). Don't `git pull` until all jobs have finished. |
| Two shards on one GPU | `run.sh` gives each shard its own GPU (`CUDA_VISIBLE_DEVICES`) and port (8100 + i). |
| `HOURS=0` | Becomes 1 s, so nothing starts. 0 would mean "no deadline" to the harness. |
| Forgot to destroy the instance | Disk keeps billing. Destroy it after step 7. |
