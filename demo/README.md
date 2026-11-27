# Compaction replay demo (stage 1)

A static page that replays **real recorded Qwen3.5-9B episodes** of one τ²-bench task under
every compaction policy, side by side across runs (two seeds, plus a hardware cross-check of
seed 1). No model, GPU, server or network is needed to present it.

Open `demo/index.html` in Chrome. It works offline from `file://`. The page opens on a
four-page preface (title page with a real excerpt, the task, the five policies, how to read
the page); `→`/`←` move between pages, and `Enter`, `Esc` or "Open the transcript" on the
last page opens the transcript. The key list is in the `?` dialog, not the preface.
`PRESENTER.md` is a seven-minute talk track built from real events in these runs.

The page is laid out like a critical edition:
- **Masthead.** The title (click it for the preface), the five policies L0–L4 as a line of
  sigla with the chosen one underlined, then the task, the Run menu and the cut target r.
- **Transcript.** Each message is a numbered line; the gutter shows the bare number, and
  prose refers to it as §n. At every step the gutter marks the lines the model can no longer
  see: *om.* for dropped (the text is also struck through), *hid.* for output hidden (the
  text is set in ochre), *sum.* for summarized (the text is set in blue italic). Three or
  more consecutive lines dropped at the same compaction fold into one line reading "N
  messages dropped at the compaction before §n", with a "show" toggle. A double red rule
  marks each compaction. Values the correct actions need are highlighted in yellow while still
  in view. Red margin notes flag re-fetches, and a red wavy underline flags an **unsourced**
  write value, one that occurs nowhere earlier in the conversation.
- **Headnote.** Under the step controls (Back, Next, Next event, Play, and a "Message n of N"
  counter), a large narration says what happened at the current step.
- **Spine** (left, hidden on narrow screens). One bead per message: filled for kept, a red
  ring struck through for dropped, a dashed ochre ring for hidden, a blue double ring for
  summarized, a small grey dot for messages not reached yet. A red bar with a diamond marks
  each compaction, a flag marks the newest message, and every tenth bead is numbered. Click a
  bead (from the greeting on) to jump there; the advance-lookup beads are not links.
- **Apparatus** (right), top to bottom: "How the run ended" (at the last message: whether the
  final database matched, a line saying the study counts success only when the communication
  check also passes, the re-fetch count, a mark per correct write, and any unsourced values
  or extra writes); "The model's own summary" (L3/L4, once there is one); "Working memory"
  (tokens against the budget and cut target); "Values the correct actions need", grouped
  under "Said by the customer" and "Only in the database records", each marked in or out of
  the model's view; "Lookups" (a count, and each re-fetched lookup with ×n).
- **Every recorded copy.** One row per condition and one column per run for this task. By
  default only the current condition's row is shown (one cell for each of the three runs); a
  toggle shows all 13 conditions. There are no totals. Each cell shows whether the final database matched
  ("matched" or "no match"), the re-fetch count, a mark for each of the three correct writes
  (filled dot correct, red struck ring wrong argument, hollow ring missing) and notes (extra
  writes, unsourced values, step limit, rejected writes). Click a cell to open that run.

Outcome wording: the page reports τ²'s reward, which is the database match only ("Database
matched" / "Database did not match"). The study's success is the database match times τ²'s
communication check (PREREG §3), and the page says so. Task 7's communication check fails in
every recording on the page (fp4 DEVIATIONS D51).

Keys: `→`/Space next, `←` back, `Shift →`/`Shift ←` next/previous event (compaction,
re-fetch, write), `1`–`5` policy, `[` `]` r, `R` run, `A` play, `Home`/`End`, `P` preface,
`?` opens the keys dialog, `F` full screen. `R` steps through the runs in build order and
keeps the policy and r. Deep link: `index.html#L3,0.3,21,0` means policy, r, step (the n in
"Message n of N"), run index, where 0, 1 and 2 are the three runs in build order (DeltaAI
seed 1, DeltaAI seed 2, Delta A40 seed 1). Seed 1 is the default. The example opens seed 1's
L3 run at r 0.3 at the compaction before §20.

Files: `index.html`, `style.css`, `app.js`, `fonts/` (Alegreya with a Greek subset for the τ,
Alegreya SC, JetBrains Mono; SIL Open Font License, bundled for offline use), `data.js`
(generated, not tracked).

## Building `data.js`

`data.js` is generated and not tracked (like the HTML viewer output, see `results/README.md`).
Build it with the checkout whose harness wrote the traces, because it reads them through that
checkout's own evaluation code. The sweep runs currently live in the fp4 worktree:

    W=.claude/worktrees/fp4
    $W/.venv/bin/python demo/build_data.py --repo $W \
      --run "$W/results/2026-11-25-core-qwen3.5-9b-seed1-dtai=DeltaAI GH200 · seed 1 · analysed" \
      --run "$W/results/2026-11-25-core-qwen3.5-9b-seed2=DeltaAI GH200 · seed 2 · analysed" \
      --run "$W/results/2026-11-24-core-qwen3.5-9b=Delta A40 · seed 1 · cross-check, not pooled" \
      --domain airline --task 7

The `--run` order is the page's run order (run index 0, 1, 2), and the first run is the
default. The build fails rather than show something the study would not measure:
- each model call's view is rebuilt with `measures.reconstruct_view` and must match the
  `view_sha256` logged during the run;
- repeated reads must sum to `measures.relookups` (D33), including the after-write and
  previously-hidden counts;
- the outcome comes from `measures.task_success`, and its database match must equal the
  result file's reward. Its communication check and the study's success are recorded too.

It also records, per model call, which task facts (high-information gold-write values, from
`provenance`) are in the view (`EpisodeMeasures.in_context`), and marks write values that
occur in no earlier message as unsourced, and checks whether the task's own value for that
argument was in the model's view at that call (the page says so only when the check holds).

## Reading it honestly

- These are recorded runs, replayed. One run is an anecdote: the database can match in one
  run of a condition and not in another (L4 at r 0.3 matched in seed 2 and in neither seed-1
  run), which the comparison table shows. The study's claims come from the full sweep.
- The A40 seed-1 run is kept apart and not pooled in the analysis (DEVIATIONS D54); the
  analysed seed 1 is the DeltaAI GH200 run. The page labels the A40 run as a cross-check.
- A "repeated read" is the same read tool with the same arguments as an earlier successful
  read (D33). It is a lower bound.
- The harness does not label hallucination. The page shows the model's own summaries and the
  write labels (wrong-argument, missing, extra writes) so you can point at errors. Check the
  customer's actual request in the conversation before calling something a hallucination.
