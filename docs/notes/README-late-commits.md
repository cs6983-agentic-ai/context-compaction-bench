# Notes committed late

PREREG amendment A2 (§14, "Data seen when the change was made") cites three files in this
folder to show when its decisions were made. On 2026-11-27 none of the three was on `fp4`.
Two had never been committed. The third was only on branch `analysis-a2`.

They were committed on 2026-11-27 under review ticket fp4-35k.3. Their content is unchanged.
Each file was written on the date in its name. The times below are the file modification
times on the author's laptop (`stat`, Pacific time), read just before the copy. The commit date
does not show when a file was written; the modification time and hash do.

| File | Modified | SHA-256 |
|---|---|---|
| `2026-11-25-seed2-direction-review.md` | 2026-11-25 15:50 PST | `7879af611acb8e675e34ecab310197fb4bc142903bb998581524e742724f9d82` |
| `interim-results.pdf` | 2026-11-25 23:39 PST | `16d1e82ac782adb0ced17487891b06079d8bd69bc730fc41ab678a4ec14bc676` |
| `2026-11-26-figures-and-seed-merge.md` | 2026-11-26 01:23 PST | `1a7713180e8faa592c7c3872fc90d2f664fdda75d8325796f7c4aff444aade6c` |

The times match the ones A2 quotes (15:50 and 23:39).

The 11-26 note is the version first committed on `analysis-a2` in `1d7ea87` (2026-11-26 17:30
PST); the hashes match. Commit `41aa7a2` on `analysis-a2` later edited that note (seed 3, whole
seeds, rule A2). The file here is the earlier version, the one that existed when A2 was
approved.

The D56 first-turn probe output (job 3679358) was also only on DeltaAI. It is now in
`results/2026-11-25-core-qwen3.5-9b-seed1-dtai/probe/`; see the README there.
