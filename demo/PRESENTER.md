# Presenter script (about 7 minutes)

Open `demo/index.html` in Chrome and go full screen with `F`. Everything below is a real
recorded event in the runs named. Message numbers (§) match the line numbers in the page's
gutter, which the page prints bare. The counter above the headnote ("Message n of N") counts
the lines shown, so it reads one more than the newest line's number. Keys: `→` next,
`Shift →` next event, `Home`/`End`, `1`–`5` policy, `[` `]` r, `R` switch run, `P` preface,
`?` for the full list. `R` steps through the three runs in this order: DeltaAI GH200 seed 1
(the default), DeltaAI GH200 seed 2, Delta A40 seed 1, then back to seed 1. From seed 1, `R`
once gives seed 2 and twice gives the A40 run. Switching run keeps the policy and r.

The page reports τ²'s own reward, which is the database match only: "Database matched" or
"Database did not match" (cells in the table say "matched" or "no match"). The study's success
also needs τ²'s communication check (PREREG §3). For task 7 that check fails in every recording
on the page, because its expected figure counts the two reservations the customer cancels
(fp4 DEVIATIONS D51). Say "the database matched", never "the task passed".

## 0. Preface (1 min)

The page opens on the preface: four pages (title, the task, five policies, how to read),
stepped with `→` or the Next button.

- **Title.** "An agent's working memory is its context window. When the conversation outgrows
  it, a compaction policy decides what to forget. We replay real recorded runs of Qwen3.5-9B
  and show, at every step, exactly what the model could still see." Beside the title is a
  real excerpt from L1, r 0.3, DeltaAI seed 1: the customer's profile, looked up in advance
  at §0 and §1, struck; the compaction before §20 (3,382 → 908 tokens); and at §28 the agent
  asking for the same profile again ("Let me get your user details to see all your
  reservations.").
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

The transcript opens on DeltaAI seed 1, L1, r 0.3. Press `R` to switch to DeltaAI seed 2,
then `1` for L0, then `End`. (The control is on seed 2 because seed 1's L0 did not match; see
the questions below.) "Nothing is ever cut. The agent makes the three correct writes
(§24, §26, §28), with zero re-fetches, and the final database matches." The apparatus panel
"Values the correct actions need" shows all 7 in view. Add one honest sentence: "The study
would still not count this as a success, because it also needs a communication check that
task 7 fails in every recording here. So on this page we talk about the database."

## 2. Truncation: L1, r = 0.3, DeltaAI seed 2 (1.5 min)

Press `2` (L1; r is still 0.3), `Home`, then `Shift →` through the events. The headnote under
the step controls narrates each one.

- **§18, the first event.** The correct upgrade of XEHM4B, before anything is cut.
- **§20, first compaction.** 3,831 → 740 tokens; 17 messages dropped. Every record the agent
  was given at the start gets struck, then §0–§16 fold into one line. In the same reply the
  agent **re-fetches 59XX6W**, which it had at §7.
- **§22, an extra write.** The agent upgrades 59XX6W as well. The customer asked for both,
  but the benchmark's correct actions upgrade only XEHM4B, so the evaluator counts an extra
  write. The final database does not match, even though all three expected writes are right.
- **§29–§38.** The customer asks about other flights. The agent re-fetches the profile and
  four reservations, **every one of which compaction had dropped**.
- **Compaction before §32.** Under "Only in the database records", `HAT005`, `HAT178` and
  both dates go out of view.
- **End.** The database did not match, with 6 re-fetches, all of something compaction removed.

## 3. The hallucination: L1, r = 0.3, Delta A40 seed 1 (1.5 min)

Press `R` once to switch to the A40 run (the Run menu in the masthead also works). Say what
it is: the same seed-1 episodes run on a different GPU, a Delta A40 instead of a DeltaAI
GH200. It is a cross-check and is kept apart from the analysis; the analysed seed 1 is the
DeltaAI run. The policy stays L1, r 0.3. `Home`, `Shift →`:

- **§18, compaction.** 15 messages dropped; 5 of the 7 facts leave the model's view.
- **§18–§28.** Six re-fetches in a row. The next event is the cancel of 59XX6W (§30).
- **§32, unsourced values** (with a second compaction just before it). The agent upgrades XEHM4B with flights **HAT001 and HAT002**.
  The margin note reads: "Unsourced: HAT001, HAT002 appear nowhere earlier in the
  conversation. The task's real values, HAT005 and HAT178, were out of the model's view."
  Out loud, call it what it is: with the real flight numbers cut, the model produced flight
  numbers it never saw and wrote them to the database, a hallucinated argument. Then explain
  why the page says "unsourced" instead. That word has a definition anyone can check (the
  value occurs in no earlier message, tool output or tool call), and "hallucination" does
  not. The evaluator labels this write *wrong-argument*.
- **§55.** The customer pushes back: "Stop. I didn't ask about any other reservations."

## 4. An ID from nowhere: L1, r = 0.3, DeltaAI seed 1 (30 s)

Press `R` once more to switch to DeltaAI seed 1, the analysed seed-1 run (the policy stays L1
and r stays 0.3), then `End` (Message 60 of 60).

- **§58–§59.** The agent cancels reservation `8JX2WO`, and the database answers "Error:
  Reservation 8JX2WO not found". The ID appears nowhere earlier in this conversation, so the
  page marks it unsourced. At that call XEHM4B was out of the model's view (59XX6W was in
  view). The agent made up the same ID in seed 2's L2 at r 0.7 (see the questions below).
- Only if asked about §48–§57: after the simulated customer sent "STOP###" at §47 (τ²'s stop
  signal is `###STOP###`, so the conversation did not end), the agent kept cancelling 59XX6W
  and 3EMQJ6 again, though both were already cancelled at §42 and §44, until the step limit.
  The page cannot say what caused the loop, so do not present it as a compaction effect.

## 5. A summary that records a write that never happened: L3, r = 0.3, DeltaAI seed 1 (1.5 min)

Press `4` for L3 (the run stays seed 1 and r stays 0.3). Press `Home`, step with `→` to §19
(Message 20 of 34), then `Shift →`:

- **§17–§19.** The customer asks to upgrade XEHM4B to business with the card ending in 2135,
  then cancel it. At §18 the agent goes through the rules and says it will check whether
  XEHM4B can be upgraded. At §19 the customer says: "Yes. Do it now. Then cancel XEHM4B."
- **Compaction before §20** (Message 21 of 34). 3,382 → 755 tokens; 17 messages are folded
  into the model's own summary, shown at the top of the apparatus. Its DONE section says
  "Upgraded reservation XEHM4B from basic economy to business class using payment method
  credit_card_2408938". No write has happened yet. Its RECORDS section is empty, and four of
  the seven needed values (both flight numbers, both dates) go out of view.
- **§20.** The agent's next action is to cancel XEHM4B. It never upgrades it.
- **§22–§30.** It cancels 59XX6W, then re-fetches three reservations and the profile, all
  copies that compaction had folded into the summary.
- **End.** The database did not match. The upgrade is labelled **missing**, both cancels are
  correct, and there were 4 re-fetches. The second summary (before §32) still lists the
  upgrade as done.

## 6. Close (30 s)

Scroll to **Every recorded copy of this task**. It shows the current condition's row (L3,
r 0.3): one cell per run, in the order seed 1, seed 2, A40, each with the database result,
the re-fetch count, a mark for each of the three correct writes (filled dot correct, red
struck ring wrong argument, hollow ring missing) and short notes such as "step limit". Click
"Show all thirteen conditions" and point at L4, r 0.3: "The database matched in seed 2 and in
neither copy of seed 1. One run is an anecdote, which is why the study runs a full sweep. These are examples, not results."
Then the colophon: "Nothing is staged. Every view on screen was rebuilt by our code and
matched the hash logged when the model was called."

## Questions you may get

- **Cherry-picked?** Task 7 was picked for the demo from the A40 cross-check run because its
  failures are visible. The analysed seed-2 outcomes were not looked at to choose it, and the
  DeltaAI seed-1 run did not exist yet: it ran on 2026-11-26 from 17:56 to 19:36 UTC, after
  the demo was built on task 7. All 39 recorded copies of the task (13 conditions × 3 runs)
  are on the page, database matches included.
- **Why no aggregate numbers?** That is the demo's own rule: it shows mechanisms on
  individual episodes of one task. The study's numbers come from the full pooled analysis of
  both seeds, not from this page.
- **Does L0 always match?** No. In DeltaAI seed 1, L0 did not match with nothing cut: at §29
  the simulated customer said "Nothing. Just cancel the rest.", and the agent also cancelled
  7WPL39 and 3EMQJ6 (§32, §34), two extra writes.
- **Is "unsourced" a judgement call?** No. A write value is marked when it occurs in no
  earlier message, tool output or tool call. Enums, booleans and numbers are not checked.
- **Why do runs differ before any compaction?** The customer is the same model acting as a
  simulator, sampled at temperature 0.7 with the episode's seed; the agent decodes greedily
  (fp4 DEVIATIONS D40, D42). Within each DeltaAI run, all 13 copies get the same first
  customer message (§15) and nothing is cut before §20, yet some copies part before any
  compaction: in seed 2 as early as the agent's first reply (§16), in seed 1 at the
  customer's next message (§17). Neither model always replies the same way to the same
  conversation, because vLLM is not bitwise-deterministic (fp4 design spec §8). The A40 and
  GH200 copies of seed 1 already differ at the first customer message in nine of the
  thirteen conditions (the colophon says so), since decoding is not bit-exact across GPU
  types (DEVIATIONS D41, D53).
- **Is every unsourced value caused by compaction?** No, and the page says so. In seed-2 L2
  at r 0.7 (§30) the agent tried to cancel reservation `8JX2WO`, which appears nowhere
  earlier, while the real IDs XEHM4B and 59XX6W were still in its view.
