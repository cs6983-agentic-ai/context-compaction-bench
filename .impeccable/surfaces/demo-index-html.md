---
version: 1
slug: "demo-index-html"
primary_target: "demo/index.html"
related_targets: []
---

# Surface: compaction replay demo (demo/index.html)

Mode: Read (an interactive explainer the presenter steps through; audience understands).
Audience: course professor and classmates on a projector or screen share; presenter drives
by keyboard and narrates. Job: see what a context-compaction policy removed, what the model
saw afterwards, and the consequence (re-fetches, wrong/extra writes, a final database that
does not match). Outcome words are database-match words ("Database matched" / "Database did
not match"); the study's success also needs τ²'s communication check, and the page says so.
Constraints: replay only; stay blind (no aggregates by condition); offline from file://;
nothing staged (each view hash-checked by the harness). Each policy is its own recorded run:
within each analysed run every policy's conversation opens the same way, down to the
customer's first message, and they part between §16 and §26, some before any compaction,
because neither model always replies the same way to the same conversation; so no fake fork.
Three runs: DeltaAI GH200 seed 2 and seed 1 (analysed), and a Delta A40 cross-check of the
same seed-1 episodes on a different GPU, kept apart from the analysis.

Unresolved: venue; whether to add a live mode later (stage 2).

## Direction contract

THESIS: The agent's conversation is set as a critical edition: the full transcript is the text, each policy is a witness that loses lines, and the apparatus records exactly what the model still had. Refuses the category default: a dark three-panel chat dashboard.

OWN-WORLD: Oxford-cloth binding blue field owns masthead and spine; cool white text paper; ink near-black; one vermilion for editorial marks (strikes, re-fetch notes). Charter/Iowan reading serif, small-caps speaker labels, monospace only for tool calls. Line numbers in the outer margin; sigla L0–L4 as witness marks. State by mark, never hue alone: kept plain, hidden ⟦ ⟧, dropped struck, summarized ‖ epitome.

STORY: Preface frames the task and the five witnesses; the presenter steps message by message; at each compaction earlier lines are struck in place and the apparatus updates; a red marginal note flags every re-fetch; the colophon proves nothing is staged.

FIRST VIEWPORT: Blue masthead band: title, witness sigla L0–L4, r, run. Left: chain spine scrubber of numbered message links. Center: transcript column at ~68ch with margin line numbers. Right: apparatus: budget gauge, facts-the-task-needs list, epitome. Next action: the step control and → key.

FORM: candidate 5 of my grounded list (critical edition with apparatus); seed:6b38785c62bf5f7d. Raises: from the slide-rack timetable (state as a mark in a fixed cell, filled/hollow/struck); from the Coptic binding (structure shown: a chain spine whose links count messages and knot at compactions); from the jackfield (state by stroke pattern, not colour); from the cutting bench (removed lines stay readable, struck, never deleted).

FINISH: unreviewed and undocumented is unfinished; this build ends with the finish review, the verdict, DESIGN.md, and every shipping raster carrying its provenance
