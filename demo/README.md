# Compaction replay demo

A static page that replays recorded Qwen3.5-9B episodes of τ²-bench airline task 7 under all
13 conditions (policies L0–L4 × cut target r), for seeds 1–3. No model, GPU or network needed.

    make setup        # once
    make demo-build   # writes demo/data.js (git-ignored) from the runs in DEMO_RUNS
    make demo         # opens demo/index.html; works offline from file://

When a new seed's results land, add its folder to `DEMO_RUNS` in the Makefile and rebuild.
The order there is the page's run order; the first run is the default.

Press `?` on the page for keys. Deep link: `index.html#L3,0.3,21,0` is policy, r, step, run
index (0 = seed 1). `PRESENTER.md` is the talk track.

## The build checks

`demo/build_data.py` reads the traces through the study's own measurement code and fails
rather than show anything the study would not measure:
- each model call's view is rebuilt and must match the `view_sha256` logged during the run;
- repeated reads must equal `measures.relookups`;
- the database match must equal the result file's reward.

## Reading it honestly

- **One run is an anecdote.** The same condition can match in one seed and not another; the
  comparison table shows this. Its totals cover task 7 only. The study's claims come from the
  full sweep.
- **Database match is not study success.** The page reports τ²'s database check. Study success
  is that times τ²'s communication check (`analysis/study/PREREG.md` §3). Task 7 passes the
  communication check in 1 of 39 runs, one whose database did not match (`docs/DEVIATIONS.md`
  D51), so its study success is 0 in all 39.
- **A repeated read** is the same read tool with the same arguments as an earlier successful
  read (D33). It is a lower bound.
- **The harness does not label hallucination.** Write values found nowhere earlier in the
  conversation are flagged as unsourced; check the customer's actual request before calling one
  a hallucination.
