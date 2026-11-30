# Presenter script (about 7 minutes)

`make demo`, then `F` for full screen. Every beat below is a recorded event; step numbers were
checked against `data.js`.

- **Links.** `index.html#<policy>,<r>,<step>,<run>`. Step is the n in "Message n of N" (the
  newest line on screen is §n−1). Run 0, 1, 2 = seed 1, 2, 3.
- **Keys.** `→` next, `Shift →` next event, `End`, `1`–`5` policy, `[` `]` r, `R` next seed
  (keeps policy and r), `P` preface, `?` all keys.
- **Wording.** The page reports the database match. Say "the database matched", never "the
  task passed": study success also needs a communication check, and on task 7 that is 0 of 39.

## 0. Preface (1 min)

`→` through the four pages.

- **Title.** "An agent's working memory is its context window. When the conversation outgrows
  it, a compaction policy decides what to forget. We replay recorded runs of Qwen3.5-9B and
  show, at every step, what the model could still see." Point at the excerpt: a profile looked
  up in advance, dropped, then asked for again.
- **The task.** "The upgrade needs two flight numbers, two dates and a card ID. The customer
  never says them. They live only in records fetched at the start, which is the first thing
  compaction cuts."
- **Five ways to forget.** One line per policy. Then `Enter`.

## Seed 1

### 1. Truncation copies the wrong flights (45 s)

Open the page, press Next event once (`#L1,0.3,21,0`).

- **Compaction before §20.** Only the last record fetched, reservation 9MRJD4, survives. Both
  of XEHM4B's flight numbers are gone.
- **§20.** "It upgrades XEHM4B with HAT009 and HAT273. Those are 9MRJD4's flights, the only
  ones it could still see." `→`: the database accepts it. XEHM4B, a Las Vegas–Atlanta booking,
  now flies Phoenix–San Francisco–Los Angeles.
- `#L1,0.3,28,0`, §27, the customer: "stop talking about 9MRJD4."

### 2. An ID from nowhere (20 s)

`End` (`#L1,0.3,60,0`).

- **§58.** "It cancels 8JX2WO. That ID occurs nowhere earlier in the conversation; the page
  calls it unsourced. The database says: not found." Remember the ID.

### 3. The summary that lies (1.5 min)

`4` for L3, then Next event (`#L3,0.3,21,0`).

- **Compaction before §20.** Open the model's own summary. "DONE: upgraded XEHM4B. No write has
  happened yet. RECORDS is empty; four of the seven needed values are out of view."
- **§20.** "So it cancels XEHM4B without upgrading it." At the end the upgrade is missing; the
  next summary still lists it as done.

`]` for r 0.5, then Next event (`#L3,0.5,21,0`).

- **Same point, a looser cut.** "This summary has a record for XEHM4B, and it stops
  mid-line: 'flights HAT005 (20'. HAT178 is gone."
- **§20.** "It upgrades with HAT005 and HAT006. HAT006 was never in the conversation." `→`:
  "Not enough seats on flight HAT006." The upgrade and the first cancel are both missing.

## Seed 2

### 4. The control (30 s)

`R`, `1`, `End` (`#L0,,36,1`).

- "Nothing is ever cut. All seven values stay in view, three correct writes (§24, §26, §28),
  zero re-fetches, and the database matches."

### 5. The same ID, again (30 s)

`3`, `]` `]` for L2 r 0.7, then Next event five times (`#L2,0.7,31,1`).

- **§30.** "8JX2WO again: a different seed, a different policy. Here the real IDs were both in
  view, so this one is not compaction's fault." `End`: "And the database matched anyway,
  because a failed write changes nothing. A match does not mean a clean run."

## Seed 3

### 6. The customer, not the memory (45 s)

`R`, `1`, Next event twice (`#L0,,21,2`).

- **§17.** The simulated customer: "They are basic economy, so first upgrade them." Only XEHM4B
  is.
- **§20.** "With nothing cut, the agent upgrades 59XX6W too. The benchmark counts an extra
  write." At §27 the same customer objects: "59XX6W was economy, not basic economy."
- "All thirteen seed-3 copies made that extra upgrade."

## 7. Close: the comparison table (1 min)

Scroll to the table and show all thirteen conditions. "One task, three runs: examples, not
results."

- **Per seed.** "Database matched 3, 5 and 0 of 13. Seed 3's zero is the customer, not
  compaction. Seed 1's misses are different: six copies wrote wrong flight numbers right after
  the first cut, and seeds 2 and 3 have none."
- **Per condition.** "No-compaction matched once in three; both misses were extra writes the customer
  asked for. Its re-fetches: zero in all three seeds. Every compacted condition re-fetched in at least two
  seeds, 12 to 34 per condition. Compaction reliably costs re-reads. Whether the database
  matches depends as much on the customer, which is why the study runs many tasks."
- Colophon: "Nothing is staged. Every view was rebuilt by our code and matched the hash logged
  when the model was called."

## If asked

- **Cherry-picked?** All 39 copies (13 conditions × 3 seeds) are in the table, matches and all.
- **Why 0 of 39 study successes?** The communication check expects a total of $1,628, which includes
  the two reservations being cancelled (`docs/DEVIATIONS.md` D51). It passed in one
  copy (seed 3, L1 r 0.5), whose database did not match.
- **Is "unsourced" a judgement call?** No: a written value that occurs in no earlier message,
  tool output or tool call. Enums, booleans and numbers are not checked. The HAT009 write in
  beat 1 is not unsourced (9MRJD4's record had it); the evaluator labels it wrong-argument.
- **Why do seeds differ before any cut?** The customer is an LLM sampled at temperature 0.7 per
  seed; the agent decodes greedily, but vLLM is not bitwise-deterministic (`docs/DEVIATIONS.md` D40,
  D42; design spec §8). Within a seed, all copies share the customer's first message (§15).
- **Seed 1, L1 r 0.3, §47–§57?** The customer sent "STOP###", not τ²'s `###STOP###`, so the run
  went on; the agent re-cancelled 59XX6W and 3EMQJ6 (first cancelled at §42, §44) until the
  step limit. Nothing shows compaction caused the loop.
