# Compaction replay demo (stage 1)

A static page that replays **real recorded Qwen3.5-9B episodes** of one τ²-bench task under
every compaction policy, side by side across runs (seeds). No model, GPU, server or network
is needed to present it.

Open `demo/index.html` in a browser (works from `file://`). Choose a run, a policy and r, then
step with Next / Back / Auto or the arrow keys. Deep link: `index.html#L3,0.5,24,1` = policy,
r, message position, run index (0 = first run). Invalid values fall back to a valid choice.

Panels:
- **Conversation**, with a marker where compaction fired; the newest message is outlined.
- **What the model saw** when it wrote the newest message: kept, dropped, output hidden, or
  folded into the summary, plus the summary text itself (L3/L4) and the inserted stub user
  message when the harness added one.
- **Tool calls**, with repeated reads in red and what compaction had done to the earlier result.
- **Comparison table**: every condition (rows) in every run (columns). Click a cell to open it.

## Building `data.js`

`data.js` is generated and not tracked (like the HTML viewer output, see `results/README.md`).
Build it with the checkout whose harness wrote the traces, because it reads them through that
checkout's own evaluation code. The sweep runs currently live in the fp4 worktree:

    W=.claude/worktrees/fp4
    $W/.venv/bin/python demo/build_data.py --repo $W \
      --run "$W/results/2026-11-25-core-qwen3.5-9b-seed2=DeltaAI GH200, seed 2 (analysed)" \
      --run "$W/results/2026-11-24-core-qwen3.5-9b=Delta A40, seed 1 (cross-check, not pooled)" \
      --domain airline --task 7

Add the DeltaAI seed-1 run as another `--run` when it finishes. The build fails rather than
show something the study would not measure:
- each model call's view is rebuilt with `measures.reconstruct_view` and must match the
  `view_sha256` logged during the run;
- repeated reads must sum to `measures.relookups` (D33), including the after-write and
  previously-hidden counts.

## Reading it honestly

- These are recorded runs, replayed. One run is an anecdote: the same condition can pass in
  one seed and fail in another, which the comparison table shows. The study's claims come
  from the full sweep.
- The A40 seed-1 run is kept apart and not pooled in the analysis (DEVIATIONS D54). The page
  labels it as a cross-check.
- A "repeated read" is the same read tool with the same arguments as an earlier successful
  read (D33). It is a lower bound.
- The harness does not label hallucination. The page shows the model's own summaries and the
  write labels (wrong-argument, missing, extra writes) so you can point at errors. Check the
  customer's actual request in the conversation before calling something a hallucination.
