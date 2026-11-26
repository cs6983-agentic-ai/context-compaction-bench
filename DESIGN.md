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
  ink-tertiary: "#6a7080"
  rule-grey: "#d6d9d2"
  editors-vermilion: "#b8321c"
  vermilion-wash: "#f6e3dc"
  hidden-ochre: "#8a5a00"
  summary-wash: "#e3e9f2"
  fact-highlight: "#f2df94"
typography:
  display:
    fontFamily: "Alegreya, Iowan Old Style, Palatino Linotype, Georgia, serif"
    fontSize: "clamp(48px, 7vw, 92px)"
    fontWeight: 800
    lineHeight: 0.95
    letterSpacing: "-0.025em"
  headline:
    fontFamily: "Alegreya, Georgia, serif"
    fontSize: "clamp(26px, 2.4vw, 36px)"
    fontWeight: 700
    lineHeight: 1.05
    letterSpacing: "-0.01em"
  body:
    fontFamily: "Alegreya, Georgia, serif"
    fontSize: "18px"
    fontWeight: 400
    lineHeight: 1.5
    fontFeature: "lnum"
  label:
    fontFamily: "Alegreya SC, Alegreya, Georgia, serif"
    fontSize: "14px"
    fontWeight: 700
    lineHeight: 1.2
    letterSpacing: "0.05em"
  mono:
    fontFamily: "JetBrains Mono, ui-monospace, SF Mono, Menlo, monospace"
    fontSize: "14.5px"
    fontWeight: 400
    lineHeight: 1.5
rounded:
  sm: "4px"
  md: "6px"
  lg: "8px"
spacing:
  xs: "6px"
  sm: "10px"
  md: "16px"
  lg: "24px"
  gutter: "clamp(16px, 2.2vw, 32px)"
components:
  button-primary:
    backgroundColor: "{colors.ink}"
    textColor: "{colors.cool-paper}"
    typography: "{typography.label}"
    rounded: "{rounded.md}"
    padding: "10px 16px"
  button-primary-hover:
    backgroundColor: "{colors.binding-blue}"
  button-outline:
    backgroundColor: "transparent"
    textColor: "{colors.ink}"
    typography: "{typography.label}"
    rounded: "{rounded.md}"
    padding: "10px 16px"
  siglum:
    backgroundColor: "transparent"
    textColor: "{colors.cloth-ink}"
    rounded: "{rounded.md}"
    padding: "7px 10px 6px"
  siglum-selected:
    backgroundColor: "{colors.cool-paper}"
    textColor: "{colors.ink}"
---

# Design System: What the Agent Still Remembers

## Overview

**Creative North Star: "The Critical Edition"**

The conversation is a text, each compaction policy is a manuscript copy that loses lines, and the page is the scholarly edition that records exactly what each copy kept. A binding-blue cloth owns the frame (masthead, preface ground, colophon); inside it, the reading surface is calm cool paper and near-black ink. One vermilion is the editor's pen: it strikes what was cut and writes the marginal notes. Everything else is restraint, so the pen's marks carry the story.

Density is a reference book's: numbered lines (§), a margin apparatus, small-caps labels, tight tables. Motion is a single authored moment, the pen stroke drawn across a line the instant compaction removes it. The world rejects the dark chat-dashboard default for this subject (a three-panel console of bubbles and badges).

**Key Characteristics:**
- Cloth frame, paper column: colour commits at the frame, never behind the text.
- State is drawn as an editorial mark (strike, ⟦ ⟧, ‖, om.), never by colour alone.
- Line numbers and sigla do the wayfinding, as in an edition.
- Lining figures everywhere; codes like XEHM4B and L0 must read unambiguously.

## Colors

A restrained palette: tinted neutrals, one cloth, one pen.

### Primary
- **Binding Blue** (binding-blue): masthead, preface ground, colophon, summary references, the selected-row tint in tables. It is the book's cloth, not an accent.
- **Editor's Vermilion** (editors-vermilion): strikes on dropped lines, re-fetch and unsourced notes, compaction rules and spine knots, the out-of-view fact mark, failure results. Nothing decorative is ever vermilion.

### Secondary
- **Hidden Ochre** (hidden-ochre): text of tool outputs the model saw only as "[output hidden]", with their ⟦ ⟧ brackets.

### Neutral
- **Cool Paper** (cool-paper): the reading ground; deliberately not cream.
- **Paper Well** (paper-well): hairline rules between lines, raw-output wells, bar tracks.
- **Ink** (ink): text and primary buttons. **Secondary Ink** (ink-secondary) for supporting copy; **Tertiary Ink** (ink-tertiary) for line numbers and struck text (4.9:1 on paper).
- **Cloth Ink / Cloth Soft** (cloth-ink, cloth-soft): primary and secondary text on binding blue, tinted from the cloth.
- **Fact Highlight** (fact-highlight): a low marker-pen underlay on values the correct actions depend on.

### Named Rules
**The One Pen Rule.** Vermilion means "the editor marked this": a cut, a re-fetch, an unsourced value, a failure. If an element is vermilion and is not one of those, it is wrong.

**The Frame Not Column Rule.** Binding blue fills the frame regions; it never sits behind running text in the transcript.

## Typography

**Display Font:** Alegreya (with Iowan Old Style, Palatino, Georgia)
**Body Font:** Alegreya
**Label Font:** Alegreya SC
**Mono Font:** JetBrains Mono, for tool calls, values and codes only

**Character:** A literary book face with a heavy, confident bold for display, paired with its own true small caps for every label, the way an edition sets running heads and sigla.

### Hierarchy
- **Display** (800, clamp(48px, 7vw, 92px), 0.95): the preface title only.
- **Headline** (700, clamp(26px, 2.4vw, 36px), 1.05): the masthead title; preface page heads use 700 at clamp(30px, 3.4vw, 44px).
- **Body** (400, 18px, 1.5): transcript lines at a measure of about 72ch; customer turns in italic; tool results 15.5px in secondary ink.
- **Label** (Alegreya SC 700, 14–16px, 0.05em, lowercase source rendered as small caps): speakers, apparatus heads, sigla names, buttons. Never below 13.5px on a projected surface.
- **Mono** (400, 13.5–14.5px): tool calls, fact values, ledger entries.

### Named Rules
**The Lining Figures Rule.** Alegreya defaults to old-style figures, which turn L0 into "Lo"; lining figures are pinned globally and every `font` shorthand must respect it.

**The Small Caps Label Rule.** Labels are true small caps from Alegreya SC, never faux uppercase with wide tracking.

## Layout

A three-part desk at wide widths: a 64px chain spine (one bead per message), the transcript column, and a 320–400px apparatus, separated by clamp(20px, 2.5vw, 40px), inside a gutter of clamp(16px, 2.2vw, 32px). The masthead, the cue (controls plus the one-sentence narration), the spine and the apparatus are sticky; only the transcript scrolls under them, and stepping lands the newest line just below the cue. At 1400px and up, marginal notes take a 230px right column beside their line; below 1180px the apparatus drops under the transcript in two columns; below 760px everything is one column and the spine is hidden. Each transcript line is a grid of number gutter (58px), text, and notes.

## Elevation & Depth

Flat paper and cloth, with depth used only to say "this sits above the page": the sticky masthead (0 2px 10px of binding blue at 25%), the cue's soft bottom shadow, the preface sheet lying on the cloth (0 30px 60px at 35%), and the newest line, which gets a 1.5px ink outline plus a faint lift. Nothing else casts a shadow.

### Named Rules
**The Sheet On Cloth Rule.** Shadows exist only where paper lies over cloth or content scrolls under a pinned bar.

## Shapes

Gently squared: 4px on bars and samples, 6px on buttons, sigla and wells, 8px on the narration box and the newest line. Rules do the structural work: a double rule (3px double) opens each apparatus section and marks every compaction; single hairlines separate lines and rows.

## Components

### Buttons
- **Shape:** 6px corners, 1.5px ink border.
- **Primary:** solid ink with paper text ("Next"); hover turns binding blue.
- **Outline / Ghost:** transparent with ink or rule-grey border; hover fills with paper well.
- **Pressed toggle:** Play fills vermilion while running.
- **Focus:** 3px vermilion outline, 2px offset.

### Sigla (policy selector)
Five witness marks on the cloth, each a bold numeral siglum (L0–L4) over its small-caps name; the selected one inverts to a paper plate with ink text. Disabled sigla drop to 35% opacity.

### Transcript line (signature)
Number gutter with § numeral and, when the line is out of view, its editorial mark: *om.* in vermilion (dropped), ⟦ ⟧ in ochre (hidden), ‖ in binding blue (summarized). Dropped text is struck through in vermilion; a fresh drop animates the pen stroke across the line (0.6s, expo-out, staggered 25ms). Summarized lines fade to 62% in binding blue. Tool results show a one-line record reading, clamped, with a "more" toggle for the raw output.

### Compaction rule
A full-width break in the transcript: double vermilion rule above, hairline below, small-caps head and a sentence with the before and after token counts in bold lining figures.

### Apparatus
Sections opened by a double ink rule: the working-memory bar (binding blue fill, dashed vermilion ghost of the pre-compaction size, budget and cut ticks), the facts table (filled dot in view, struck vermilion ring out of view, source in small caps), the model's summary in a double-bordered paper box, and the lookup ledger with re-fetch counts in vermilion.

## Do's and Don'ts

### Do:
- **Do** draw every state as a mark (strike, ⟦ ⟧, ‖, om.) and keep colour as reinforcement.
- **Do** keep vermilion for the editor's marks only (The One Pen Rule).
- **Do** keep labels at 13.5px or more and body at 18px; the surface is projected.
- **Do** set codes, IDs and tool calls in JetBrains Mono and everything else in Alegreya.

### Don't:
- **Don't** put status pills or badges on transcript lines; the margin marks carry state.
- **Don't** fill the reading column with cloth colour or textures.
- **Don't** use old-style figures anywhere.
- **Don't** add a kicker or eyebrow above headings.
