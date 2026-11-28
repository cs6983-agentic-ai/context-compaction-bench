# First-turn probe (D54, D56)

This is the output of the first-turn probe that ran at the start of Slurm job 3679358
(GH200, host gh152, 2026-11-26 17:50–17:55 UTC), before the seed-1 sweep in the same job.
DEVIATIONS D56 reports its result.

It was copied unchanged from DeltaAI `/u/ssura1/probe/out/3679358/` on 2026-11-27 with
`scp -p` (review ticket fp4-35k.3). Before that it existed only on DeltaAI. The SHA-256 of
every file matched on both ends.

| File | What |
|---|---|
| `probe.jsonl` | 234 replies: 101 seed-2 first turns one at a time (`affected-seq`), the same 101 batched (`affected-batch`), and 32 other task and seed draws (`seq`) |
| `phase1.json` | job id, start and end times, exit code |
| `server.json` | what vLLM served (model revision, serve command, versions) |
| `git.txt` | checkout and commit (`5792e68`) |
| `vllm.log`, `port.txt`, `startup_s.txt` | server log, port, startup seconds |
