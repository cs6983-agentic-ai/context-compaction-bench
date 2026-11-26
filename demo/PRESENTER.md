# Presenter script (about 7 minutes)

Open `demo/index.html` in Chrome, full screen (`F`). Everything below is a real recorded
event in the runs named; message numbers (§) are what the page shows. Keys: `→` next,
`Shift →` next event, `Home`/`End`, `1`–`5` policy, `[` `]` r, `R` switch run, `P` preface.

## 0. Preface (1 min) — the page opens on it

- **Title.** "An agent's working memory is its context window. When the conversation outgrows
  it, a compaction policy decides what to forget. We replay real recorded runs of Qwen3.5-9B
  and show, at every step, exactly what the model could still see."
- **The task.** Read the customer's instructions aloud. Point at the correct actions: the
  upgrade needs flight numbers `HAT005`, `HAT178`, two dates and `credit_card_2408938`.
  "The customer never says these. They exist only in database records the agent was given at
  the start — exactly what compaction cuts first."
- **Five ways to forget.** One line per row. "Production APIs ship these families today."
- **How to read.** Strike = dropped, brackets = hidden, faded = summarized, red note =
  re-fetch, red wavy = unsourced (a value that appears nowhere earlier). `Enter` opens the transcript.

## 1. The control: L0, DeltaAI seed 2 (30 s)

Press `1`, then `End`. "Nothing is ever cut. The agent makes the three correct writes
(§24, §26, §28), zero re-fetches, task passed." The apparatus shows all 7 facts in view.

## 2. Truncation: L1, r = 0.3, DeltaAI seed 2 (2 min)

Press `2`, `Home`, then `Shift →` through the events:

- **§20 — first compaction.** 3,831 → 740 tokens; 17 messages dropped. Watch every preloaded
  record get struck. In the same reply the agent **re-fetches 59XX6W**, which it had at §7.
- **§22 — an extra write.** The agent upgrades 59XX6W as well. The customer asked for both,
  but the benchmark's correct actions upgrade only XEHM4B, so the evaluator counts an extra
  write. The final database no longer matches, and the task fails even though all three
  expected writes are right.
- **§29–§38.** The customer asks about other flights. The agent re-fetches the profile and
  four reservations, **every one of which compaction had dropped**.
- **Compaction before §32.** The facts panel: `HAT005`, `HAT178` and both dates go out of view.
- **End.** Failed: 6 re-fetches, all of something compaction removed.

## 3. Summarization: L3, r = 0.3, DeltaAI seed 2 (1.5 min)

Press `4`, `Home`, `Shift →`:

- **§20.** 18 messages folded into a summary; open "The model's own summary". It keeps the card
  (`credit_card_2408938`) but stops mid-record ("Amelia Kim (1978-04-") at its length cap,
  before it reaches a single reservation: the flight numbers never make it in.
- **§22–§26.** It re-fetches XEHM4B, 59XX6W and the profile, records it had at §5, §7 and §1
  and that are now only in its own summary.
- **From §34.** It loops: 7WPL39 fetched again at §34, §42, §48, §56. Compaction before §40
  drops `HAT005`, `2024-05-20`, `HAT178` from view.
- **End.** Ran out of steps; the cancel of XEHM4B is **missing**; 15 re-fetches.

## 4. The hallucination: L1, r = 0.3, Delta A40 seed 1 (1.5 min)

Press `R` (run switches to the A40 cross-check; say it is a hardware cross-check of the same
episodes, kept apart from the analysis). Policy stays L1, r 0.3. `Home`, `Shift →`:

- **§18 — compaction** drops 15 messages; 5 of the 7 facts leave the model's view.
- **§18–§28.** Six re-fetches in a row.
- **§32 — unsourced values.** The agent upgrades XEHM4B with flights **HAT001 and HAT002**.
  The page notes: "HAT001, HAT002 appear nowhere earlier in the conversation. The task's
  real values, HAT005 and HAT178, were out of the model's view." Say it plainly: with the
  real flight numbers cut, the model produced flight numbers it never saw and wrote them to
  the database: a hallucinated argument. The
  evaluator labels this write *wrong-argument*.
- **§55.** The customer pushes back: "Stop. I didn't ask about any other reservations."

## 5. Close (30 s)

Scroll to **Every recorded copy of this task**. "The same condition can pass in one run and
fail in another — L4 at r 0.3 failed in one run and passed in the other — which is why the
study runs a full sweep; these are examples, not results." Then the colophon: "Nothing is
staged. Every view on screen was rebuilt by our harness and matched the hash logged when the
model was called."

## Questions you may get

- **Cherry-picked?** Task 7 was picked for the demo from the A40 cross-check run because its
  failures are visible; the analysed seed-2 outcomes were not looked at to choose it. All 26
  recorded runs of the task are on the page, passes included.
- **Why no aggregate numbers?** The analysis is pre-registered and still blind; we show
  mechanisms on examples only until it runs.
- **Is "unsourced" a judgement call?** No: a write value is marked when it occurs in no earlier
  message, tool output or tool call. Enums, booleans and numbers are not checked.
- **Why do runs differ before any compaction?** The customer is an LLM simulator; it words
  things differently each run (τ²-bench reports simulator errors in its own airline domain).
- **Is every unsourced value caused by compaction?** No, and the page says so. In seed-2 L2
  at r 0.7 the agent tried to cancel reservation `8JX2WO`, which appears nowhere earlier, while
  the real IDs XEHM4B and 59XX6W were still in its view.
