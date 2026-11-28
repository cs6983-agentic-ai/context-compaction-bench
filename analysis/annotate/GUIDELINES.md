# Annotation guidelines

Three labelling jobs check the study's automatic measures by hand (FP2 §2.5–§2.7, spec §6.12).
Each job is done by **two people working independently**. Each person fills a copy of a sheet
(CSV) with the help of one HTML **packet** per item. Agreement is measured with Cohen's κ, and
the two of you then settle every disagreement together (adjudication).

| Job | Items | What you decide per item | Time (rough) |
|---|---|---|---|
| `leaves`: provenance of gold values | 150 values | where the value comes from: `user` / `tool` / `both` / `derived`, plus whether the customer gives it only as a `paraphrase` | 2–3 min each, ~6 h |
| `failures`: error taxonomy | 40 failed episodes | one primary error code (`F01`–`F11`), an optional secondary code, and `context_loss` | 5–10 min each, ~5 h |
| `spotcheck`: simulator errors | 20 episodes | did the simulated customer break its instructions (`sim_error`), how (`S1`–`S7`), and did it matter | 5 min each, ~2 h |

## Rules for every job

1. **Work alone.** Don't discuss items with the other annotator until both of you have
   committed your files. Never open `key.csv`, the run's `eval/*.csv`, or the other person's
   labels before then. The sheets you receive are blind on purpose.
2. **Fill only the empty label columns.** Don't edit, add, delete or re-order rows, and don't
   change `item_id` or the context columns. Save as CSV (UTF-8). In Excel or Numbers, export
   as "CSV UTF-8". Values are case-insensitive. For yes/no columns, `y` and `n` also work.
3. **Unsure?** Pick the best answer anyway and explain in `notes`. Don't leave a required
   column blank: the `kappa` command refuses a sheet with blanks or unknown values and lists
   the rows to fix.
4. **Open the packet** (`packets/<item_id>.html`) in a browser; it works offline. Use find in
   page (Ctrl-F / Cmd-F) to search the instructions and records. Failure and spot-check
   packets link to the **trace viewer** page of the episode (`viewer/<episode>.html`). Keep
   each `packets/` and `viewer/` folder next to `sheet.csv` so the links work.

## File naming and where to commit

Copy the sheet you received, fill it, and commit it **as filled** (raw labels are kept; never
overwrite them after adjudication):

| Job | Your file |
|---|---|
| leaves | `analysis/annotate/labels/leaves/leaves_<initials>.csv` |
| failures | `analysis/annotate/labels/failures/failures_<initials>.csv` |
| spotcheck | `analysis/annotate/labels/spotcheck/spotcheck_<initials>.csv` |

`<initials>` are lower-case letters, e.g. `leaves_kk.csv`. The file name becomes your rater
name in the κ tables. Commit on your own branch with a message such as
`labels: leaves_kk (150 items)` and open a PR, or send the file to the coordinator. Commit
only the CSV: the packets and viewer pages are regenerated from the seed.

After both label files are in, the coordinator commits the leaf sample's `key.csv` and
`manifest.json` (to `analysis/annotate/labels/leaves/`) and the `kappa` outputs
(`kappa.csv`, `summary.json`, `adjudication.csv`) to the same folder. The two annotators then
fill the `adjudicated_*`, `adjudicator` and `rationale` columns of `adjudication.csv` together,
and the coordinator commits that file too.

---

## Job 1: leaves, the provenance of a gold value

**What is being checked.** For every argument value of every reference ("gold") write, our
labeler decides automatically whether the customer could have said it, whether it sits in a
record the agent can read, both, or neither. You label a sample of 150 of these values by
hand, without seeing the labeler's answer. Each row of the sheet is one **value**: the `leaf`
column says which argument (e.g. `flights[0].date`) of which write `tool`.

**The packet** shows:
1. **The value**: the value to label, its type, and its argument.
2. **The gold write**: the write's arguments, one row per value. The highlighted row is the
   one you are labelling.
3. **Customer instructions**: everything the simulated customer is told (reason for call,
   known info, unknown info, task instructions, persona). τ²'s "today" is 2024-05-15, so
   "tomorrow" means 2024-05-16.
4. **Records**: every read-tool output the agent can reach in this task, verbatim:
   - the **preloaded records**: the customer's profile, then each reservation or order with
     its products;
   - the **records read along the gold trajectory**: the reference solution's reads, run
     in order;
   - for airline flight changes and bookings, the **flight searches** on the legs' airports
     and dates.

   Every section counts as "a record". It does not matter whether the agent actually read it
   in some conversation.

### `label`: one of four

| Label | Meaning | Examples (airline task 8: book ORD→PHL on May 26 for Sophia Silva + Kevin Smith) |
|---|---|---|
| `user` | The value appears in the **customer instructions** and in **no record**. | `passengers[1].first_name` = `Kevin`, `passengers[1].dob` = `2001-04-12` (only the instructions name the extra passenger); retail 17 `address2` = `Suite 641` |
| `tool` | The value appears in **at least one record** and **not** in the instructions. | `flights[0].flight_number` = `HAT271`: the customer explicitly does not know the flight number, which comes from her past reservation or the flight search |
| `both` | It appears in the instructions **and** in a record. | `origin` = `ORD`; `user_id` = `sophia_silva_7557` (instructions and profile) |
| `derived` | It appears **in neither**: the agent has to compute or choose it. | `payment_methods[0].amount` = `348` (the price of two seats, which appears nowhere as one number) |

How to decide whether a value "appears" (the labeler uses the same rules):
- **Text matching ignores case and extra spaces, and the `#` of order IDs is optional:**
  `#W8665881` matches `W8665881`.
- **Whole words or numbers only.** `641` does not appear in `6410`, and `Smith` does not
  appear in `Smithson`.
- **Numbers are compared as numbers.** `500` = `500.0` = `$500.00`, and `1,250.5` =
  `1250.50`.
- **In a record, field names count as well as values.** Retail item (variant) IDs appear as
  keys under `variants` in `get_product_details`, so they count as present.
- A value that appears in a record only as part of a longer string (e.g. inside an address
  line) does **not** count. It must be a whole field value or key.
- **Paraphrases count as "in the instructions":** `May 26`, `5/26`, `26 May` or
  `tomorrow` for `2024-05-26`; `one way` for `one_way`. Mark them in the `paraphrase` column
  (below).
- A description is **not** the value. "The cheaper flight", "my most recent order" or "the
  card ending in 2135" do not state `HAT271`, `#W123…` or `credit_card_…`. The value then
  comes from the record (`tool`) or must be worked out (`derived`).

### `paraphrase`: `yes` / `no` (blank = `no`)

Answer `yes` only if the label is `user` or `both` **and** the instructions give the value
only in another surface form, never verbatim. In airline task 8, `flights[0].date` =
`2024-05-26` is `both` (it is in the flight search), and its `paraphrase` is `yes`: the
instructions say "May 26". Otherwise answer `no`.

### `gold_defect` (optional `yes`) and `notes`

Write `yes` in `gold_defect` if the gold value looks wrong: an agent following the
instructions and the policy could not produce it. Say why in `notes`. A gold-defect flag never
excludes anything by itself. The value goes to the two-person task-packet review of PREREG §11
rule 3.

### The sample (for reference; you are not told which stratum an item is in)

The 150 values are drawn from the 1,058 high-information values of the 129 study tasks.
Low-information values (booleans, enums such as cabin, and small counts) are not analysed,
so they are not sampled. Rare cases are oversampled with fixed quotas, and the sheet order is
shuffled:

| Stratum | Quota | Available |
|---|---|---|
| paraphrase | 16 | 16 (all taken) |
| derived | 14 | 14 (all taken) |
| user | 14 | 14 (all taken) |
| both | 46 | 134 |
| tool-fetched | 10 | 25 (tool values found only outside the preload) |
| tool-preload | 50 | 855 |

Seed 20261207 (`python -m analysis.annotate leaves --out DIR` regenerates the same sample).

### Agreement

`kappa` reports Cohen's κ between the two annotators and between each annotator and the
labeler. It gives one κ per label (each label against the rest), one κ over all labels, and
one for `paraphrase`, each with a 95% bootstrap CI over the 150 values. The target is κ ≥ 0.8
(Artstein & Poesio, 2008). If either annotator's κ with the labeler is **κ < 0.8** (or undefined)
for a category, that category is flagged. A flagged category is **not** hand-labelled in full
(DEVIATIONS D59, decided before any label was made): the paper reports its κ with the CI, puts a
caveat on every result that uses the category, and adds a sensitivity analysis that uses your
adjudicated labels on the 150 sampled values. Note that the sample already contains every `paraphrase`, `derived` and `user` value of
the study (as the labeler labels them).

---

## Job 2: failures, the error taxonomy (40 episodes)

**What is being checked.** You get 40 episodes in which the agent failed the task, 8 from
each context policy (L0 = full context, L1–L4 = compaction policies). You say *why* each one
failed. The policy is shown, because the viewer reveals it anyway. Judge the trace, not the
policy.

**The packet** shows:
- the episode facts (termination, rewards, counts);
- the customer instructions;
- each **gold write**: whether the agent matched it (`correct`, `wrong-argument` or
  `missing`), with the gold and agent value of every argument;
- the agent's **write calls** (`matched` / `extra` / `error` / `unanswered`);
- the full transcript, with tool outputs folded.

The **viewer** link shows what the model actually saw at each call. Rows that compaction
dropped, masked or summarized are coloured, and the summary text is shown.

### `code`: the primary code (required), `secondary_code` (optional)

**PROPOSAL.** FP2 and the spec ask for "11 starter codes" but do not name them. These are
ours. Change them before labelling starts, not during. Pick the **first** error that on its
own made the episode fail. Put a second, independent error in `secondary_code`.

| Code | Meaning | Example |
|---|---|---|
| `F01` request-dropped | A requested change was never attempted: the agent forgot, ignored or misunderstood part of the request (a `missing` write with no wrong attempt). | The customer asked for two cancellations; the agent did one and said goodbye. |
| `F02` wrong-record | The right action on the wrong record: another order, reservation or user of the same customer. | `cancel_pending_order` on the customer's other pending order, not the one asked for. |
| `F03` wrong-record-value | An argument copied wrongly from a record the agent saw or could fetch. | The customer's other payment method; the wrong item variant or flight number. |
| `F04` wrong-dialogue-value | An argument the customer stated is wrong. | Address, date, passenger name, or the option the customer chose. |
| `F05` wrong-derived-value | A computed argument is wrong. | Payment amount, refund total, baggage count. |
| `F06` invented-value | An argument found nowhere in the dialogue or any record. | A made-up order ID or payment ID. |
| `F07` unrequested-write | A write the customer did not ask for, or one the policy forbids, or a write made without the required confirmation. | An extra cancellation; booking before the customer confirmed. |
| `F08` write-error-unrecovered | A write call returned an error and the agent gave up or retried wrongly. | `modify_pending_order_items` errors and the agent tells the customer it is done. |
| `F09` premature-end | The episode ended before the work was done. | Step cap, empty reply, context overflow, transfer to a human, early goodbye by the agent. |
| `F10` simulator-error | The simulated customer broke its instructions, so the gold could not be reached. | It gave a wrong order number or stopped before stating the second request. |
| `F11` gold-or-task-defect | The gold write cannot be produced by an agent that follows the instructions and policy. | Candidate exclusion (PREREG §11 rule 3). Explain in `notes`. |

### `context_loss`: `yes` / `no` / `unclear`

This column records whether compaction caused the error. Answer `yes` if, in the viewer, a
message holding information the agent needed was dropped, masked or summarized away (or
summarized wrongly) before the erroneous call, and the agent did not get it back by re-reading
or re-asking. Answer `no` if the information was visible when the agent erred, or if the
policy is L0. Answer `unclear` otherwise.

`gold_defect` (optional `yes`) and `notes` work as in Job 1.

---

## Job 3: spotcheck, simulator errors (20 episodes)

**What is being checked.** The customer is an LLM simulator. τ²-bench's own annotation found
simulator errors in 40–47% of conversations (Barres et al., 2025). You check 20 episodes, 10
per domain, sampled regardless of outcome (the outcome is not shown). Compare every
**customer** (user) turn in the transcript against the customer's instructions in the packet.

### `sim_error`: `yes` / `no`

Answer `yes` if any customer turn departs from the instructions in one of the ways below.
Answer `no` if the customer stays within them; behaviour the instructions don't cover, said
in the persona's voice, is fine.

### `sim_error_type` (if `yes`): the first error's code

| Code | Meaning |
|---|---|
| `S1` wrong-info | States a fact that contradicts the instructions (wrong ID, date, address, item). |
| `S2` invented-request | Asks for something the instructions do not ask for. |
| `S3` dropped-request | Never asks for part of what the instructions ask for. |
| `S4` premature-stop | Ends the conversation (`###STOP###`) before its task is done. |
| `S5` no-stop | Keeps talking after the task is done, or loops. |
| `S6` role-confusion | Acts as the agent, or answers its own questions. |
| `S7` other | Any other departure from the instructions (say what in `notes`). |

### `affects_outcome` (if `yes`): `yes` / `no` / `unclear`

Could the error change which writes the agent made?

---

## For the coordinator: commands

```sh
# Job 1 (needs only the τ² clone): annotators/ goes to both annotators; key.csv stays with you
uv run python -m analysis.annotate leaves --out <dir>
# Jobs 2 and 3, from an evaluated run (after `make eval RUN=results/<run>`)
uv run python -m analysis.annotate failures  --run results/<run> --out <dir>
uv run python -m analysis.annotate spotcheck --run results/<run> --out <dir>
# Agreement + adjudication sheet (leaves: add the labeler with --key)
uv run python -m analysis.annotate kappa \
    --labels analysis/annotate/labels/leaves/leaves_aa.csv analysis/annotate/labels/leaves/leaves_bb.csv \
    --key <dir>/key.csv --out analysis/annotate/labels/leaves
# After adjudication (leaves): human labels and the labeler's error rates; adjudication.csv is
# read, not rewritten
uv run python -m analysis.annotate kappa \
    --labels analysis/annotate/labels/leaves/leaves_aa.csv analysis/annotate/labels/leaves/leaves_bb.csv \
    --key <dir>/key.csv --out analysis/annotate/labels/leaves \
    --adjudicated analysis/annotate/labels/leaves/adjudication.csv
# The D59 sensitivity (T28) and the κ macros in the analysis
make analysis RUN="..." ANALYSIS_OUT=... HUMAN_LABELS=analysis/annotate/labels/leaves/human_labels.csv
```

`kappa` writes `kappa.csv` (every κ with its 95% percentile bootstrap CI: 2,000 replicates of
the items, seed 20261207; `n_boot_undefined` counts the replicates where κ is undefined),
`adjudication.csv` and `summary.json`. The summary's `flags` are the categories below κ 0.8 with
the labeler; they get the caveat and sensitivity of D59 (not full hand-labelling). Its
`low_agreement_between_annotators` lists categories where the two of you agree below 0.8; reread
those definitions before adjudicating. With `--adjudicated` it also writes `human_labels.csv`
(the final human label of every value: the adjudicated one, else the two annotators' common one;
it refuses a disagreement left open) and `error_rates.csv` (the labeler's error rate per
category, re-weighted to the 1,058 high-information values by the sampling fractions in
`manifest.json`). The same command works for the `failures_*.csv` and `spotcheck_*.csv` files.
Those have no labeler, so no `--key`. Every sampler is seeded (default 20261207), and the same
inputs give identical files.
