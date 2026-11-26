# Compaction replay demo (stage 1)

A static page that replays **real recorded Qwen3.5-9B episodes** of one τ²-bench task under
every compaction policy, side by side across runs (seeds). No model, GPU, server or network
is needed to present it.

Open `demo/index.html` in Chrome (works from `file://`, offline). It opens on a four-page
preface (the problem, the task, the five policies, how to read the page); `Enter` opens the
transcript. **`PRESENTER.md` is a seven-minute talk track** built from real events in these runs.

The page sets the conversation like a critical edition:
- **Transcript** with numbered lines (§). Lines the model can no longer see are struck
  (dropped), bracketed (output hidden) or faded (summarized), updated at every step; a
  double rule marks each compaction. Red notes flag re-fetches; a red wavy mark flags an
  **unsourced** write value (one that occurs nowhere earlier in the conversation).
- **Spine** (left): one bead per message, its state as a mark, a red tick at each compaction.
  Click to jump.
- **Apparatus** (right): working-memory tokens against the budget; the facts the correct
  writes need and whether each is in the model's view; the model's own summary (L3/L4); the
  lookup ledger; the outcome at the end.
- **Every recorded copy**: all conditions × runs for this task. Click a cell to open it.

Keys: `→`/Space next, `←` back, `Shift →`/`Shift ←` next/previous event (compaction,
re-fetch, write), `1`–`5` policy, `[` `]` r, `R` run, `A` play, `Home`/`End`, `P` preface,
`?` keys, `F` full screen. Deep link: `index.html#L3,0.5,24,1` = policy, r, message, run index.

Files: `index.html`, `style.css`, `app.js`, `fonts/` (Alegreya, Alegreya SC, JetBrains Mono;
SIL Open Font License, bundled for offline use), `data.js` (generated, not tracked).

## Building `data.js`

`data.js` is generated and not tracked (like the HTML viewer output, see `results/README.md`).
Build it with the checkout whose harness wrote the traces, because it reads them through that
checkout's own evaluation code. The sweep runs currently live in the fp4 worktree:

    W=.claude/worktrees/fp4
    $W/.venv/bin/python demo/build_data.py --repo $W \
      --run "$W/results/2026-11-25-core-qwen3.5-9b-seed2=DeltaAI GH200 · seed 2 · analysed" \
      --run "$W/results/2026-11-24-core-qwen3.5-9b=Delta A40 · seed 1 · cross-check, not pooled" \
      --domain airline --task 7

Add the DeltaAI seed-1 run as another `--run` when it finishes. The build fails rather than
show something the study would not measure:
- each model call's view is rebuilt with `measures.reconstruct_view` and must match the
  `view_sha256` logged during the run;
- repeated reads must sum to `measures.relookups` (D33), including the after-write and
  previously-hidden counts.

It also records, per model call, which task facts (high-information gold-write values, from
`provenance`) are in the view (`EpisodeMeasures.in_context`), and marks write values that
occur in no earlier message as unsourced, and checks whether the task's own value for that
argument was in the model's view at that call (the page says so only when the check holds).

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
