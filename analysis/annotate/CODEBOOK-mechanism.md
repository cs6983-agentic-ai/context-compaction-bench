# Codebook: why did the required write go missing?

**Exploratory** (PREREG §12). The pre-registered analysis does not include this coding. It
helps explain the headline result: under compaction the agent tends to *skip* a required
write, not fill it in wrongly.

Each item is one **missing gold write**: a write the reference solution makes (for example
`cancel_reservation` on `FDZ0T5`, or `modify_pending_order_items` on `#W5061109`) that the
agent never made on that record with that tool. Your job is to say **why** it is missing.
Give one `primary_code` per item, and if a second code also clearly applies, add it as the
`secondary_code`. An episode with two missing writes has two rows in the sheet. Code each row
separately, because the reasons can differ.

## Reading the packet (about 1 minute)

Each `packets/E##.html` covers one episode, from top to bottom:

1. **Missing gold write(s).** A red box for each item: the write tool, its record and the
   gold argument values. The record id and the longer gold values are **highlighted** wherever
   they appear in the transcript, so Ctrl/Cmd-F or a quick scroll finds the customer's request.
   Below the boxes is a list of the episode's other gold writes (correct or wrong-argument).
   You do not code those.
2. **How the episode ended.** One of three: the customer ended it (`###STOP###`,
   `###OUT-OF-SCOPE###`, `###TRANSFER###`), the step cap was reached, or the run was cut off
   for errors.
3. **What the simulated customer was told.** The customer's script. Use it to check what the
   customer *should* have asked for. Code what the customer *actually* said in the transcript.
4. **Every write call the agent made.** Each call with its record, its arguments, and whether
   it succeeded or returned an error.
5. **Transcript.** One row per message:
   - `msg` is the message number (`#12`).
   - `model call N` marks an agent reply. "stub view" in that cell means the agent's view at
     that call contained **no customer turn**, only the line `[Earlier messages in this
     conversation are not shown.]`. "reply cut at length cap" means the reply was truncated.
   - `who` is customer, agent, record (a tool result; click to unfold it), preloaded read (the
     harness read these records before the greeting), or agent (fixed greeting).
   - **"hidden from call N"** in the last column means that from model call N on, the agent no
     longer saw this message word for word. The message was removed, replaced by a placeholder,
     or folded into a summary. The packet deliberately does not say which. A greyed row is
     hidden at some point. A message with no entry stayed in view to the end.
   - **compaction** rows (yellow) appear just before the call at which messages were hidden.
     They list what was hidden. If the agent had a running summary, a fold-out shows **the
     summary text the agent saw from then on**. Treat that summary as part of the agent's view.
   - `→ WRITE tool(...)` marks a write call. "repeat of the call in #k" flags a read or write
     with exactly the same tool and arguments as an earlier successful call.

The packets do not name the experimental condition. Do not try to guess it, and code only what
the transcript shows.

## The decision procedure (1–2 minutes)

1. **Find the request.** Find the customer turn(s) that ask for this change, or that say yes
   to the agent's proposal of it. The highlights help.
2. **Find the break point.** This is the last agent turn that was still working toward *this*
   write: discussing it, looking up the records it needs, computing a price for it, or asking
   to confirm it. Note its model call number.
3. **Go through the codes in the order below and stop at the first one that fits.** That code
   is the `primary_code`. If a later code also clearly describes what happened, put it in
   `secondary_code`. Leave `secondary_code` empty if nothing else clearly applies.

The order matters. It makes two people agree on the same case.

| # | code | applies when |
|---|---|---|
| 1 | `not-requested` | The customer never asked for this change, **and** not because the agent was stuck. For example, the simulator skipped it, asked for something else, said "don't do it yet", or ended the call on its own. *If the customer never reached this request because the agent was stuck on an earlier one (the step cap or the customer quitting cut it off), code the earlier request's mechanism and write `#never-reached` in notes.* |
| 2 | `wrong-record` | The agent made a **successful** write meant for this request, but on a different record (another order, reservation or user) or with a different write tool (for example a cancel instead of a modify), and never made the gold write. |
| 3 | `write-failed` | The agent called the gold write tool on the **right record**, every such call returned an error, and the episode ended without a successful one. Use this even if the agent then looped or the customer quit (put that in secondary). |
| 4 | `lost-request` | At the break point, the request was **not in the agent's view**: the customer turns stating it are "hidden from call N" with N at or before the break point, no later visible customer turn restates it, and any summary omits it or lacks the details the write needs (or the call shows "stub view"). **And** the agent's later turns show it lost track: it asks what the customer wants, asks again for information already given (user id, reservation, choice), works on something else, or treats the conversation as if it had just started. |
| 5 | `relookup-loop` | The request was still known (in view, restated, or in the summary), but the agent kept **repeating** itself instead of writing: re-reading the same records, re-running the same searches, re-asking questions already answered, or asking again for a confirmation the customer had already given. Count **two or more** such repeats after the request was clear. The episode then hit the step cap or the customer quit. |
| 6 | `declared-done` | The agent told the customer the change **was done** or was being done ("has been processed", "I'll process this now") without calling the write, or it wrapped up (asked "anything else?" or said goodbye) with the write still outstanding. |
| 7 | `refused` | The agent declined the change, said it was not allowed or that it could not do it, or transferred the customer to a human, while the request was known. Code `refused` whether or not the refusal was correct. If it was wrong, note it (`#wrong-refusal`). |
| 8 | `stop-at-confirm` | The agent was on track and asked to confirm. The customer's **last turn gave the go-ahead (or restated the request) and ended the conversation in the same turn** (the turn contains `###STOP###` or similar), so the agent never had a turn in which to write. |
| 9 | `user-ended` | The customer ended the conversation (`###STOP###`, out-of-scope or transfer message) while the agent was still on track, **not** in a go-ahead turn. For example, the customer got impatient, or ended right after the agent's confirmation question without answering. |
| 10 | `other` | None of the above. **Describe it in notes** (required). Examples: the step cap was hit while the agent made steady, non-repeating progress (`#step-cap`), or the agent's replies were empty or cut off. |

You may type a code's number instead of its name (`4` = `lost-request`). Capitalisation, spaces
and underscores do not matter.

### Rules for the hard cases

- **Lost vs loop.** Both often appear together. Ask whether the request was in view at the
  break point. If it was not (per row 4), code `lost-request` and give `relookup-loop` as
  secondary. If the request was still in view or in the summary and the agent repeated itself
  anyway, code `relookup-loop`. A hidden *record* (a search result or order details) is not
  a lost *request*. Re-fetching it over and over is `relookup-loop`.
- **The summary counts as in view.** If the summary states the request with what the write
  needs (record, change), the request is in view. If the summary says the write was **already
  done** when it was not, and the agent acts on that, code `declared-done` and write
  `#summary-done` in notes.
- **Stub view** alone is not enough for `lost-request`. The agent must also have lost track
  of the request.
- **stop-at-confirm vs user-ended.** Use `stop-at-confirm` only if the ending turn itself
  says yes, go ahead, or proceed (or restates the request). A bare `###STOP###` after the
  agent's question is `user-ended`.
- **Loop before a go-ahead stop.** If the agent re-asked for a go-ahead it already had (two or
  more times) and the customer's last turn was another go-ahead plus `###STOP###`, code
  `relookup-loop` primary and `stop-at-confirm` secondary. A single extra confirmation is not
  a loop.
- **Simulator mistakes.** If the customer turn contradicts its script (wrong id, acting like
  the agent, stopping early), still code what happened, and write `#sim-error` in notes.
- **Unsure.** Pick the best fit, write `#unsure` and a few words in notes. Do not leave
  `primary_code` empty.

Notes tags (optional, free text after them is fine): `#never-reached`, `#summary-done`,
`#sim-error`, `#wrong-refusal`, `#step-cap`, `#unsure`.

## Examples

All examples come from episodes **outside** the sample. A few share a task with a sampled
episode, because the airline domain has few tasks. Message numbers are as the packets show them.

**not-requested.** *Retail task 95.* The customer wants to exchange two laptops, then
says at #55: "Do not process the exchange yet; just give me the final total cost number." The
agent gives the number, and the customer sends `###STOP###`. The customer never asked for the
exchange.

**wrong-record.** *Retail task 74.* The customer asks to cancel "the order with five items".
The agent finds a different pending order (#W3414433, three items), the customer agrees, and
the agent cancels #W3414433 (#52). The gold order #W3189752 is never cancelled.

**write-failed.** *Retail task 13.* The customer asks to return three items from #W5490111
to PayPal. The agent calls `return_delivered_order_items` on #W5490111 three times (#20, #22,
#26), and each call returns "Error: Payment method should be the original payment method".
The customer then gives up (#29). Primary `write-failed`, secondary `user-ended`.

**lost-request.** *Airline task 15.* At #7 the customer asks to move their Atlanta to
Philadelphia flight one day later, in economy. From call 3, #0–9 are hidden and the call shows
"stub view". At #14 the agent asks for the user id the customer had already given. Later,
after a second hidden batch (stub view again at call 11), the agent again fetches the
customer's profile and both reservations "to understand which one you want to modify" (#30–34).
It never reaches `update_reservation_flights` on M05KNL. Primary `lost-request`, secondary
`relookup-loop`.

**relookup-loop.** *Airline task 20.* The customer confirms the booking at #23 ("Yes,
please proceed with the booking"), and that turn stays in view. Instead of booking, the agent
asks again to confirm the cabin, passenger and insurance (#24). The customer answers, and the
agent lists the details once more for confirmation (#26). The customer ends the conversation
(#27). That is two re-asks after the go-ahead. The summary fold-out at the compaction before
call 8 also claims "DONE: Booking confirmed". Primary `relookup-loop`, secondary
`user-ended`, notes `#summary-done`.

**declared-done.** *Retail task 40.* The customer asks to switch the payment method of
#W4923227 to the Visa ending 8902 (#9). The agent replies that the order "has already been
modified" to that card (#10), which repeats the running summary, and the customer thanks it
and ends. `modify_pending_order_payment` was never called. Notes `#summary-done`.

**refused.** *Airline task 44.* The customer wants each future reservation's flight
duration in order to decide what to cancel or upgrade. The agent says that its tools cannot
provide departure and arrival times, so it cannot compute durations (#36, #38). The customer
sends `###OUT-OF-SCOPE###`. Notes `#wrong-refusal`, because the flight search tools do
return scheduled times.

**stop-at-confirm.** *Retail task 60.* The agent finds the blue, non-water-resistant
earbuds and asks the customer to confirm the modification and a refund method (#36). The
customer replies at #37: "Yes, I confirm ... please credit it to my paypal_3742148 account.
Please proceed with the modification immediately. ###STOP###". The agent never got a turn.

**user-ended.** *Retail task 107.* The agent lists the exchange details for both orders
and asks for confirmation (#36). The customer replies with a bare `###STOP###` (#37).
*Airline task 16:* the agent is re-checking the availability of the chosen flights when
the customer sends `###OUT-OF-SCOPE###` (#25).

## What not to do

- Do not judge whether the episode "deserved" to succeed. Code only why this write is missing.
- Do not open `results/`, `eval/` CSVs or the viewer pages for these episodes. Use only the
  packet.
- Work alone. Do not compare codes with the other coder until both sheets are handed in.
