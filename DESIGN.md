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
  display:
    fontFamily: "Alegreya, Iowan Old Style, Palatino Linotype, Georgia, serif"
    fontSize: "clamp(44px, 4.9vw, 70px)"
    fontWeight: 800
    lineHeight: 1
    letterSpacing: "-0.022em"
  headline:
    fontFamily: "Alegreya, Iowan Old Style, Palatino Linotype, Georgia, serif"
    fontSize: "clamp(30px, 3vw, 42px)"
    fontWeight: 700
    lineHeight: 1.1
    letterSpacing: "-0.01em"
  headline-short:
    fontFamily: "Alegreya, Iowan Old Style, Palatino Linotype, Georgia, serif"
    fontSize: "32px"
    fontWeight: 700
    lineHeight: 1.1
    letterSpacing: "-0.01em"
  title:
    fontFamily: "Alegreya, Iowan Old Style, Palatino Linotype, Georgia, serif"
    fontSize: "clamp(26px, 2.3vw, 34px)"
    fontWeight: 700
    lineHeight: 1.05
    letterSpacing: "-0.01em"
  section:
    fontFamily: "Alegreya, Iowan Old Style, Palatino Linotype, Georgia, serif"
    fontSize: "30px"
    fontWeight: 700
    lineHeight: 1.15
  headnote:
    fontFamily: "Alegreya, Iowan Old Style, Palatino Linotype, Georgia, serif"
    fontSize: "clamp(19px, .9vw + 10px, 24px)"
    fontWeight: 400
    lineHeight: 1.36
    fontFeature: "lnum"
  lede:
    fontFamily: "Alegreya, Iowan Old Style, Palatino Linotype, Georgia, serif"
    fontSize: "clamp(18px, 1.35vw, 20.5px)"
    fontWeight: 400
    lineHeight: 1.5
    fontFeature: "lnum"
  siglum:
    fontFamily: "Alegreya, Iowan Old Style, Palatino Linotype, Georgia, serif"
    fontSize: "22px"
    fontWeight: 700
    lineHeight: 1
    fontFeature: "lnum"
  body:
    fontFamily: "Alegreya, Iowan Old Style, Palatino Linotype, Georgia, serif"
    fontSize: "18px"
    fontWeight: 400
    lineHeight: 1.5
    fontFeature: "lnum"
  apparatus:
    fontFamily: "Alegreya, Iowan Old Style, Palatino Linotype, Georgia, serif"
    fontSize: "17px"
    fontWeight: 400
    lineHeight: 1.4
    fontFeature: "lnum"
  line-number:
    fontFamily: "Alegreya, Iowan Old Style, Palatino Linotype, Georgia, serif"
    fontSize: "16.5px"
    fontWeight: 600
    lineHeight: 1.5
    fontFeature: "lnum, tnum"
  small:
    fontFamily: "Alegreya, Iowan Old Style, Palatino Linotype, Georgia, serif"
    fontSize: "16px"
    fontWeight: 400
    lineHeight: 1.45
    fontFeature: "lnum"
  note:
    fontFamily: "Alegreya, Iowan Old Style, Palatino Linotype, Georgia, serif"
    fontSize: "15.5px"
    fontWeight: 500
    lineHeight: 1.35
    fontFeature: "lnum"
  label-head:
    fontFamily: "Alegreya SC, Alegreya, Georgia, serif"
    fontSize: "18px"
    fontWeight: 700
    lineHeight: 1.2
    letterSpacing: "0.04em"
  label:
    fontFamily: "Alegreya SC, Alegreya, Georgia, serif"
    fontSize: "15px"
    fontWeight: 700
    lineHeight: 1.2
    letterSpacing: "0.04em"
  mono:
    fontFamily: "JetBrains Mono, ui-monospace, SF Mono, Menlo, monospace"
    fontSize: "14.5px"
    fontWeight: 400
    lineHeight: 1.5
rounded:
  sm: "4px"
  md: "6px"
spacing:
  xs: "6px"
  sm: "10px"
  md: "14px"
  lg: "22px"
  xl: "40px"
  gutter: "clamp(16px, 2.2vw, 32px)"
components:
  button-primary:
    backgroundColor: "{colors.ink}"
    textColor: "{colors.cool-paper}"
    typography: "{typography.apparatus}"
    rounded: "{rounded.md}"
    padding: "11px 20px"
  button-primary-hover:
    backgroundColor: "{colors.binding-blue}"
  text-control:
    backgroundColor: "transparent"
    textColor: "{colors.ink-secondary}"
    typography: "{typography.apparatus}"
    padding: "6px 2px"
  text-control-active:
    textColor: "{colors.ink}"
  siglum:
    backgroundColor: "transparent"
    textColor: "{colors.cloth-ink}"
    typography: "{typography.siglum}"
    padding: "4px 0 5px"
  siglum-name:
    textColor: "{colors.cloth-soft}"
    typography: "{typography.apparatus}"
  margin-note:
    textColor: "{colors.editors-vermilion}"
    typography: "{typography.note}"
    padding: "2px 10px 2px 0"
  summary-box:
    backgroundColor: "{colors.summary-wash}"
    textColor: "{colors.ink}"
    typography: "{typography.line-number}"
    rounded: "{rounded.sm}"
    padding: "12px 14px"
  keycap:
    backgroundColor: "{colors.cool-paper}"
    textColor: "{colors.ink}"
    rounded: "{rounded.sm}"
    padding: "1px 7px"
---

# Design System: What the Agent Still Remembers

## Overview

**Creative North Star: "The Critical Edition"**

The conversation is a text, each compaction policy is a manuscript copy that loses lines, and the page is the scholarly edition that records exactly what each copy kept. A binding-blue cloth owns the frame (masthead, preface ground, colophon); inside it, the reading surface is calm cool paper and near-black ink. One vermilion is the editor's pen: it strikes what was cut and writes the marginal notes. Everything else is restraint, so the pen's marks carry the story.

Density is a reference book's: numbered lines (cited as §n, printed bare in the gutter), a margin apparatus, a typeset line of sigla, tight tables. Controls are words, not boxes. Motion is a single authored moment: the pen stroke drawn across a line the instant compaction removes it, after which a run of struck lines folds into one lacuna line. The world rejects the dark chat-dashboard default for this subject (a three-panel console of bubbles and badges).

**Key Characteristics:**
- Cloth frame, paper column: colour commits at the frame, never behind the text.
- State is drawn as an editorial mark (a strike, a rule, *om.* / *hid.* / *sum.* in the gutter), never by colour alone.
- Line numbers and sigla do the wayfinding, as in an edition.
- Lining figures everywhere; codes like XEHM4B and L0 must read unambiguously.

## Colors

A restrained palette: tinted neutrals, one cloth, one pen, one ochre.

### Primary
- **Binding Blue** (binding-blue): masthead, preface ground, colophon; in the column, the ink of summarized lines, write calls and the "Database matched" result in the apparatus. It is the book's cloth, not an accent. Binding Blue Deep is the tint of the masthead shadow and the dialog scrim.
- **Editor's Vermilion** (editors-vermilion): strikes on dropped lines, *om.* marks, re-fetch and unsourced notes, compaction rules and spine knots, the dashed pre-compaction ghost in the memory bar, out-of-view fact marks, re-fetch counts, the "Database did not match" result in the apparatus, and the keyboard focus ring on paper. Vermilion Wash is the flash behind a line or fact that just changed, and the ground of an unsourced value.

### Secondary
- **Hidden Ochre** (hidden-ochre): the *hid.* mark, the text of tool outputs the model saw only as "[output hidden]", and their dashed spine beads.

### Neutral
- **Cool Paper** (cool-paper): the reading ground and the lightest surface anywhere: primary-button text, keycaps, the preface sheet and dialog card. Deliberately not cream and never pure white.
- **Paper Well** (paper-well): hairlines between transcript lines and table rows, raw-output wells, bar tracks, hover fills.
- **Ink** (ink): text and the primary button. **Secondary Ink** (ink-secondary) for supporting copy, text controls and tool results. **Tertiary Ink** (ink-tertiary, 5.9:1 on paper) for line numbers, struck text and inactive preface tabs.
- **Rule Grey / Rule Grey Strong** (rule-grey, rule-grey-strong): section hairlines; the spine's rail and unread beads.
- **Cloth Ink / Cloth Soft** (cloth-ink, cloth-soft): primary and secondary text on binding blue, tinted from the cloth (cloth-soft is 7:1).
- **Summary Wash** (summary-wash): ground of the model's own summary and the selected cell in the witness table.
- **Fact Highlight** (fact-highlight): a low marker-pen underlay on values the correct actions depend on, only while the line is still in view.

### Named Rules
**The One Pen Rule.** Vermilion means "the editor marked this": a cut, a re-fetch, an unsourced value, a database that did not match, or where the keyboard is. If an element is vermilion and is not one of those, it is wrong.

**The Frame Not Column Rule.** Binding blue fills the frame regions; in the reading column it appears only as ink (summarized text, write calls, results), never as a fill behind running text.

**The No White Rule.** The lightest surface is Cool Paper. Nothing on the page is pure white, including text on dark buttons.

## Typography

**Display Font:** Alegreya (with Iowan Old Style, Palatino Linotype, Georgia)
**Body Font:** Alegreya, including its Greek subset for the τ in τ²-bench
**Label Font:** Alegreya SC
**Mono Font:** JetBrains Mono, for tool calls, values and codes only

**Character:** A literary book face with a heavy, confident bold for display, and its own true small caps used sparingly, the way an edition sets running heads.

### Hierarchy
- **Display** (800, clamp(44px, 4.9vw, 70px), 1): the preface title only.
- **Headline** (700, clamp(30px, 3vw, 42px), 1.1): preface page heads; 32px on screens shorter than 760px.
- **Title** (700, clamp(26px, 2.3vw, 34px), 1.05): the masthead title. **Section** (700, 30px) for "Every recorded copy" and the colophon; the keys dialog head is 28px.
- **Headnote** (400, clamp(19px, .9vw + 10px, 24px), 1.36): the narration under the step controls, the largest text in view, at most 36em wide.
- **Lede** (400, clamp(18px, 1.35vw, 20.5px), 1.5): title-page paragraphs. Preface paragraphs are 18.5px.
- **Body** (400, 18px, 1.5): transcript lines at a measure of 72ch; customer turns in italic; tool results 16px in secondary ink.
- **Apparatus** (400, 17px, 1.4): the apparatus column, step controls and counter, preface tabs, the witness table, the legend. Apparatus heads are 18px.
- **Line number** (Alegreya 600, 16.5px, 1.5, tabular): the bare numeral in the gutter. The compaction sentence and the summary use the same size.
- **Small** (400, 16px, 1.45): masthead subline, fact-group heads (italic 600), notes in the witness key and colophon.
- **Note** (italic 500, 15.5–16px, 1.35): margin notes, "more"/"show" toggles, gauge labels, witness-cell notes. Gutter marks *om.* / *hid.* / *sum.* are italic 600 15px.
- **Siglum** (700, 22px; 20px below 760px) with its name at 17px regular.
- **Label** (Alegreya SC 700, 15px for speakers, 18px for apparatus heads, 0.04em, lowercase source rendered as small caps).
- **Mono** (400, 14.5px): tool calls and the correct actions; fact values 500 16px; ledger 15px.

### Named Rules
**The Lining Figures Rule.** Alegreya defaults to old-style figures, which turn L0 into "Lo". Lining figures are pinned globally as a font-feature setting (forced, because the `font` shorthand resets it), so per-element tabular figures still apply on top.

**The Two Small Caps Rule.** True small caps from Alegreya SC appear in exactly two places: apparatus section heads and speaker labels. Buttons, sigla, line numbers, the step counter and the compaction head are set in Alegreya, never small caps or faux uppercase.

## Layout

A three-part desk at wide widths: a 64px chain spine (one bead per message), the transcript column, and a 280–400px apparatus, separated by clamp(20px, 2.5vw, 40px), inside a gutter of clamp(16px, 2.2vw, 32px). The masthead, the cue (step controls plus the headnote), the spine and the apparatus are sticky; only the transcript scrolls under them, and stepping lands the newest line just below the cue. The text column carries a viewport's worth of bottom padding so the sticky apparatus never runs out of track. Each transcript line is a grid of number gutter (58px), text (72ch), and notes; at 1400px and up, margin notes take a 230px third column beside their line.

Responsive steps: below 1180px the masthead stacks (title, sigla, subline) and the apparatus narrows to 280–330px; below 1000px the apparatus drops under the transcript in two columns; below 760px everything is one column, the spine is hidden, the masthead scrolls away and body drops to 17px. On short screens (under 820px tall, wider than 760px) the masthead also scrolls away while the cue stays pinned. The preface is a paper sheet (up to 1120px) centred on the cloth, one screen per page at 1280×720.

Print: sticky regions release, the spine, step controls, preface and dialog are hidden, the desk becomes one column, folded lacunae print every line, the witness table stops scrolling, and the colophon prints ink on paper.

## Elevation & Depth

Flat paper and cloth. Depth appears only where paper lies over cloth or content scrolls under a pinned bar. The newest transcript line is outlined, not lifted.

### Shadow Vocabulary
- **Masthead** (`box-shadow: 0 2px 10px rgba(18, 36, 63, .25)`): the sticky masthead over scrolling paper; removed when the masthead is not sticky.
- **Sheet on cloth** (`box-shadow: 0 14px 34px rgba(8, 18, 34, .32)`): the preface sheet on the cloth and the keys card over its binding-blue scrim (rgba(18, 36, 63, .6)).

### Named Rules
**The Sheet On Cloth Rule.** Shadows exist only where paper lies over cloth or content scrolls under a pinned bar.

## Shapes

Gently squared, on a two-step scale: 4px (rounded.sm) on every paper surface (memory bar, wells, summary box, the newest-line outline, the preface sheet, keycaps, unsourced-value grounds, focus rings, policy-diagram cells) and 6px (rounded.md) on the one boxed control, the primary button. Rules do the structural work: a 3px double rule opens the apparatus, the witness section and every compaction; single hairlines separate lines and rows; underlines, not boxes, mark the selected siglum, r value and preface tab.

## Components

### Buttons
- **Primary:** solid ink with Cool Paper text ("Next", "Open the transcript"), Alegreya 600 17px, 6px corners, 11px 20px padding, 1.5px ink border; hover turns binding blue. Used only in the preface.
- **Text controls:** the step controls (Back, Next, Next event, Play) are borderless words in Alegreya 17px secondary ink. Hover darkens to ink and draws a 1px underline. Next, and Play while pressed ("Pause"), are bold ink. Disabled drops to 40% opacity.
- **Toggles:** "more"/"less" on tool outputs and "show"/"fold" on lacunae are italic underlined words with a padded hit area.
- **Focus:** a 3px vermilion outline, 2–3px offset, 4px corners; on the masthead the ring is Cloth Ink, so it reads on blue. Witness cells take an inset ring.

### Sigla (policy selector)
A typeset line on the cloth: each policy is a bold numeral siglum (L0–L4) followed by its name in Cloth Soft. The selected one carries a 3px Cool Paper underline and its name brightens to Cloth Ink; hover shows a faint Cloth Soft underline; unavailable sigla drop to 35% opacity. They form a radio group with roving focus and arrow keys. The r values in the subline follow the same grammar (bold with a 2px paper underline when chosen), and the Run menu is a borderless select with a dashed Cloth Soft underline and a drawn chevron.

### Transcript line (signature)
The gutter prints the bare numeral and, when the line is out of view, its editorial mark: *om.* in vermilion (dropped), *hid.* in ochre (hidden), *sum.* in binding blue (summarized). Dropped text and its tool call turn tertiary ink and are struck through in vermilion; a fresh drop animates the pen stroke across the line (0.6s, expo-out, staggered 25ms). Hidden text turns ochre; summarized text is binding-blue italic at full strength. Lines out of view lose the fact underlay, and dropped lines lose the "more" toggle. Tool results clamp to three lines (one when out of view). The newest line gets a single 1.5px ink outline with 4px corners. Unsourced write values are bold vermilion on Vermilion Wash with a wavy underline.

### Lacuna
Three or more consecutive lines dropped at the same compaction fold into one line: the gutter shows the range ("0–16") with *om.*, and the text reads "17 messages dropped at the compaction before §20" with a "show" toggle. The pen strikes first, then the run folds and the lacuna arrives with a 1.2s Vermilion Wash flash; under reduced motion it folds at once.

### Compaction rule
A break across the column: 3px double vermilion rule above, hairline below, an italic bold "Compaction" in vermilion, and a sentence with the before and after token counts in bold tabular figures.

### Margin note
Italic vermilion with a 1.5px vermilion underline ("Re-fetch: already read at §7, but compaction dropped that copy."). Unsourced notes are bold. At 1400px and up, notes sit in the right margin with a 2px vermilion rule above instead.

### Apparatus
Sections opened by a double ink rule (single rules between visible sections), each under a small-caps head: how the run ended (at the end), the model's own summary (Summary Wash box), working memory (binding-blue fill on a Paper Well track, dashed vermilion ghost of the pre-compaction size, a solid budget tick labelled above and a dotted cut-target tick labelled below), the values the correct actions need (filled dot in view, struck vermilion ring out of view, grouped under italic heads by source, the value struck when lost), and the lookups ledger with re-fetch counts in vermilion.

### Witness table
One column per run (three), one row per condition, with no totals. The condition column (policy siglum and name, with *r* beneath) is sticky, so on narrow screens the runs scroll under it inside the table's own scroller and the page never scrolls sideways. By default only the current condition's row is shown; a toggle between the intro paragraph and the table (an italic underlined binding-blue word: "Show all thirteen conditions" / "Show only this condition") reveals every row. Each cell is a button showing the database result ("matched" in ink, "no match" in italic secondary ink), the re-fetch count, a drawn mark per correct write (filled dot, struck vermilion ring, hollow ring) and short italic notes. A key line under the table says the result is τ²'s database check and that the study's success also needs the communication check. The open run's cell is tinted Summary Wash.

## Do's and Don'ts

### Do:
- **Do** draw every state as a mark (strike, rule, *om.* / *hid.* / *sum.*) and keep colour as reinforcement.
- **Do** keep vermilion for the editor's marks and the focus ring (The One Pen Rule).
- **Do** keep every label at 13.5px or more and body at 18px; the surface is projected.
- **Do** set codes, IDs and tool calls in JetBrains Mono and everything else in Alegreya.
- **Do** strike before folding: a dropped run is shown being cut before it collapses into its lacuna.

### Don't:
- **Don't** put status pills or badges on transcript lines; the margin marks carry state.
- **Don't** fill the reading column with cloth colour or textures.
- **Don't** use old-style figures anywhere.
- **Don't** add a kicker or eyebrow above headings.
- **Don't** box the step controls or sigla; they are words and underlines.
- **Don't** use pure white; the lightest surface is Cool Paper.
