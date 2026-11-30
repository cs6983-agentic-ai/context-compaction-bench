---
name: What the Agent Still Remembers
description: Recorded agent conversations set as a critical edition, showing what each compaction policy left in the model's view.
colors:
  binding-blue: "#1b3358"
  binding-blue-deep: "#12243f"
  cloth-ink: "#e8eef7"
  cloth-soft: "#b9c7dc"
  cool-paper: "#f7f8f6"
  paper-well: "#eef0ec"
  ink: "#16181d"
  ink-secondary: "#4a505c"
  ink-tertiary: "#5a6070"
  rule-grey: "#d6d9d2"
  rule-grey-strong: "#c5c9c1"
  editors-vermilion: "#b8321c"
  vermilion-wash: "#f6e3dc"
  hidden-ochre: "#8a5a00"
  summary-wash: "#e3e9f2"
  fact-highlight: "#f2df94"
typography:
  body:
    fontFamily: "Alegreya, Iowan Old Style, Palatino Linotype, Georgia, serif"
    fontSize: "18px"
    fontFeature: "lnum"
  label:
    fontFamily: "Alegreya SC, Alegreya, Georgia, serif"
    fontWeight: 700
    letterSpacing: "0.04em"
  mono:
    fontFamily: "JetBrains Mono, ui-monospace, SF Mono, Menlo, monospace"
rounded:
  sm: "4px"
  md: "6px"
---

# Design System: What the Agent Still Remembers

`demo/style.css` is the source of truth for sizes and layout; this file records the decisions
behind it.

## North star: the critical edition

The conversation is a text; each compaction policy is a manuscript copy that loses lines; the
page is the edition recording what each copy kept. Numbered lines (cited §n), a margin
apparatus, policies as sigla, controls as words rather than boxes. Not a dark chat dashboard.

## Rules

- **State is a mark, colour only reinforces.** Out-of-view lines carry *om.* (dropped, struck
  through), *hid.* (output hidden, ochre) or *sum.* (summarized, blue italic) in the gutter.
  No pills or badges on transcript lines.
- **One pen.** Vermilion means the editor marked this: a cut, a re-fetch, an unsourced value, a
  database that did not match, or keyboard focus. Anything else in vermilion is wrong.
- **Frame, not column.** Binding blue fills the masthead, preface ground and colophon; in the
  reading column it is only ink (summarized text, write calls), never a fill behind text.
- **No white.** The lightest surface is Cool Paper.
- **Lining figures everywhere.** Alegreya's old-style figures turn L0 into "Lo". They are
  forced globally, because the `font` shorthand resets them.
- **Small caps in two places only:** apparatus heads and speaker labels.
- **Shadows only where paper lies over cloth** or content scrolls under a pinned bar.
- **Strike, then fold.** A fresh drop draws the pen stroke across the line; a run of dropped
  lines then folds into one lacuna line with a "show" toggle. Reduced motion folds at once.
- **Projected.** Body 18px, no label under 13.5px; the page never scrolls sideways.

## Comparison table ("Every recorded copy")

Rows are the 13 conditions, columns the seeds, in `DEMO_RUNS` order. Each cell opens that run
and shows its database result, re-fetches, a mark per correct write, and short notes. Totals:
a right-hand column per condition across seeds and a bottom row per seed across conditions,
each with database matched k/n, study success k/n and re-fetches summed. They cover task 7
only. The condition column stays sticky so wide tables scroll inside their own box.
