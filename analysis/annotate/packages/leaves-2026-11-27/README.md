# Leaf annotation package (150 values), start here

This folder is everything you need to label the 150 gold values. Nothing else in the repo is
needed, and nothing needs installing: open the packets in a browser and edit your sheet in
Excel, Numbers, Google Sheets or a text editor.

**Due: Sunday 2026-11-30, 23:59 (proposed; see `docs/team/TEAM-PLAN.md`).**

## What is here

| File | What it is |
|---|---|
| `GUIDELINES.md` | The rules. Read "Rules for every job" and "Job 1: leaves" (about 15 min). Jobs 2 and 3 are not part of this round. |
| `leaves_sm.csv` | Sheet for Subhiksha Muthukrishnan |
| `leaves_syv.csv` | Sheet for Sidhartha Yadav Vadlakonda |
| `leaves_sks.csv` | Spare sheet for Sai Karthikeyan Sura (only if a third annotator is needed) |
| `packets/L001.html` … `packets/L150.html` | One page per value: the value, its write, the customer's instructions and every record the agent could read |

The three sheets are identical and blank (the packets call your sheet `sheet.csv`; it is the
file with your initials). Keep your sheet next to `packets/` so the links in its `packet`
column work.

## What to do

1. Read `GUIDELINES.md`, "Rules for every job" and "Job 1".
2. For each row of your sheet, open its packet and fill `label` (`user` / `tool` / `both` /
   `derived`) and `paraphrase` (`yes` / `no`). `gold_defect` and `notes` are optional.
3. **Work alone.** Do not discuss items with the other annotator until both sheets are
   handed in.
4. Save as CSV (UTF-8) with the same file name and send it to Kushal, or commit it to
   `analysis/annotate/labels/leaves/` on your own branch and open a PR.

About 2–3 minutes per value, so roughly 6 hours in total. Splitting it over two or three
sittings is fine.

## Stay blind

The sheets and packets hold no automatic label. Until your sheet is handed in, do **not**
open any of these in the repo: any `results/*/eval/` folder or `leaves.csv` file,
`analysis/annotate/labels/leaves/` (other than to commit your own sheet), or the other
annotator's sheet. The answer key (`key.csv`) is not in the repo. Reading the labeler's code
(`harness/evaluation/provenance.py`) before you finish is also best avoided: the guidelines
already state the matching rules.

## Provenance of this package

Generated on 2026-11-27 by `uv run python -m analysis.annotate leaves --out DIR` (seed
20261207, on fp4 76439cc plus the D59 edit to `GUIDELINES.md`). The command is deterministic: a
second run gave identical files. The SHA-256 of every file, and of the withheld `key.csv`,
is in `analysis/annotate/labels/leaves/SHA256SUMS`.
