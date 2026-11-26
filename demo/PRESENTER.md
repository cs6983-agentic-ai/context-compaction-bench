# Presenter script (about 7 minutes)

Open `demo/index.html` in Chrome and go full screen with `F`. Everything below is a real
recorded event in the runs named. Message numbers (§) match the line numbers in the page's
gutter, which the page prints bare. The counter above the headnote ("Message n of N") counts
the lines shown, so it reads one more than the newest line's number. Keys: `→` next,
`Shift →` next event, `Home`/`End`, `1`–`5` policy, `[` `]` r, `R` switch run, `P` preface,
`?` for the full list.

## 0. Preface (1 min)

The page opens on the preface: four pages (title, the task, five policies, how to read),
stepped with `→` or the Next button.

- **Title.** "An agent's working memory is its context window. When the conversation outgrows
  it, a compaction policy decides what to forget. We replay real recorded runs of Qwen3.5-9B
  and show, at every step, exactly what the model could still see." Beside the title is a
  real excerpt from L1, r 0.3, DeltaAI seed 2: §6 and §7 struck, the compaction, and the
  agent asking for the same record again at §20.
- **The task.** Read the customer's instructions aloud, then point at the correct actions. The
  upgrade needs flight numbers `HAT005` and `HAT178`, two dates and `credit_card_2408938`.
  "The customer never says these. They exist only in database records the agent was given at
  the start, and those are the first thing compaction cuts."
- **Five ways to forget.** One line per row. "Production APIs ship these families today."
- **How to read.** The gutter marks each line the model has lost: *om.* for dropped (the text
  is also struck through), *hid.* for output hidden (the text turns ochre), *sum.* for
  summarized (the text turns blue italic). Three or more lines dropped together fold into one
  line ("17 messages dropped at the compaction before §20") with a "show" toggle. A red note
  marks a re-fetch, and a red wavy underline marks an unsourced value, one that appears
  nowhere earlier. `Enter` (or "Open the transcript" on the last page) opens the transcript.

## 1. The control: L0, DeltaAI seed 2 (30 s)

Press `1`, then `End`. "Nothing is ever cut. The agent makes the three correct writes
(§24, §26, §28), with zero re-fetches, and the task passes." The apparatus panel "Values
the correct actions need" shows all 7 in view.

## 2. Truncation: L1, r = 0.3, DeltaAI seed 2 (2 min)

Press `2`, `Home`, then `Shift →` through the events. The headnote under the step controls
narrates each one.

- **§20, first compaction.** 3,831 → 740 tokens; 17 messages dropped. Every record the agent
  was given at the start gets struck, then §0–§16 fold into one line. In the same reply the
  agent **re-fetches 59XX6W**, which it had at §7.
- **§22, an extra write.** The agent upgrades 59XX6W as well. The customer asked for both,
  but the benchmark's correct actions upgrade only XEHM4B, so the evaluator counts an extra
  write. The final database no longer matches, and the task fails even though all three
  expected writes are right.
- **§29–§38.** The customer asks about other flights. The agent re-fetches the profile and
  four reservations, **every one of which compaction had dropped**.
- **Compaction before §32.** Under "Only in the database records", `HAT005`, `HAT178` and
  both dates go out of view.
- **End.** Failed, with 6 re-fetches, all of something compaction removed.

## 3. Summarization: L3, r = 0.3, DeltaAI seed 2 (1.5 min)

Press `4`, `Home`, `Shift →`:

- **§20.** 18 messages are folded into a summary, which now appears at the top of the
  apparatus as "The model's own summary". It keeps
  the card (`credit_card_2408938`) but hits its length cap mid-record ("Amelia Kim
  (1978-04-") before it reaches a single reservation, so the flight numbers never make it in.
- **§22–§26.** It re-fetches XEHM4B, 59XX6W and the profile. It had these records at §5, §7
  and §1, and now they exist only in its own summary.
- **From §34.** It loops, fetching 7WPL39 again at §34, §42, §48 and §56. Compaction before
  §40 drops `HAT005`, `2024-05-20` and `HAT178` from view.
- **End.** It ran out of steps. The cancel of XEHM4B is **missing**, and there were 15
  re-fetches.

## 4. The hallucination: L1, r = 0.3, Delta A40 seed 1 (1.5 min)

Press `R` (or use the Run menu in the masthead) to switch to the A40 run. Say that it is a hardware cross-check of the same
episodes and is kept apart from the analysis. The policy stays L1, r 0.3. `Home`, `Shift →`:

- **§18, compaction.** 15 messages dropped; 5 of the 7 facts leave the model's view.
- **§18–§28.** Six re-fetches in a row.
- **§32, unsourced values.** The agent upgrades XEHM4B with flights **HAT001 and HAT002**.
  The margin note reads: "Unsourced: HAT001, HAT002 appear nowhere earlier in the
  conversation. The task's real values, HAT005 and HAT178, were out of the model's view."
  Out loud, call it what it is: with the real flight numbers cut, the model produced flight
  numbers it never saw and wrote them to the database, a hallucinated argument. Then explain
  why the page says "unsourced" instead. That word has a definition anyone can check (the
  value occurs in no earlier message, tool output or tool call), and "hallucination" does
  not. The evaluator labels this write *wrong-argument*.
- **§55.** The customer pushes back: "Stop. I didn't ask about any other reservations."

## 5. Close (30 s)

Scroll to **Every recorded copy of this task**. Each cell shows the result, the re-fetch
count, a mark for each of the three correct writes (filled dot correct, red struck ring wrong
argument, hollow ring missing) and short notes such as "step limit" or "1 extra write". "The same condition can pass in one
run and fail in another (L4 at r 0.3 failed in one run and passed in the other), which is
why the study runs a full sweep. These are examples, not results." Then the colophon:
"Nothing is staged. Every view on screen was rebuilt by our code and matched the hash logged
when the model was called."

## Questions you may get

- **Cherry-picked?** Task 7 was picked for the demo from the A40 cross-check run because its
  failures are visible. The analysed seed-2 outcomes were not looked at to choose it. All 26
  recorded runs of the task are on the page, passes included.
- **Why no aggregate numbers?** The analysis is pre-registered and still blind, so until it
  runs we only show mechanisms on examples.
- **Is "unsourced" a judgement call?** No. A write value is marked when it occurs in no
  earlier message, tool output or tool call. Enums, booleans and numbers are not checked.
- **Why do runs differ before any compaction?** The customer is an LLM simulator, and it
  words things differently each run (τ²-bench reports simulator errors in its own airline
  domain).
- **Is every unsourced value caused by compaction?** No, and the page says so. In seed-2 L2
  at r 0.7 the agent tried to cancel reservation `8JX2WO`, which appears nowhere earlier,
  while the real IDs XEHM4B and 59XX6W were still in its view.
