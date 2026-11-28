# Message draft (not sent)

For the team's Discord channel. Attach the zip of
`analysis/annotate/packages/leaves-2026-11-27/`, or link the folder once the branch is pushed.

---

Hi all, two things for the final project, plus a proposal.

**1. Label check, ~6 hours each, due Sunday 11/30 at 23:59.**
Subhiksha and Sidhartha: could you each label 150 values by hand? Our code labels where every
argument of a correct ("gold") action comes from: the customer (`user`), a database record
(`tool`), both, or neither (`derived`). We need two people to label a sample blind, so we can
report how often the code is right (Cohen's κ).

- Open the attached folder and start with `README.md`, then `GUIDELINES.md` (Job 1 only).
- Your sheet: `leaves_sm.csv` (Subhiksha) or `leaves_syv.csv` (Sidhartha). Each row has an
  HTML page in `packets/` that shows everything you need. No install needed.
- Please work alone and don't compare answers until both sheets are in. Don't open
  `results/*/eval/` or any `leaves.csv` in the repo before you're done: they show the code's
  answers.
- Send the filled CSV back to me (or open a PR) by Sunday night.

Sai: there's a spare sheet (`leaves_sks.csv`) in case one of them can't finish. Nothing needed
from you on this unless I ask.

**2. One paper section and one code area each.**
For FP5 each of us presents a part, and in FP7 the TAs will ask each of us about the code. So
I'd like each of us to own one section of the paper and one part of the code, and be able to
explain it. Proposal (happy to swap):

- Subhiksha: Intro + Related work; the context policies (`harness/context_manager.py`,
  `summarizer.py`, `agent.py`).
- Sai: Method/setup; running the study (`harness/sweep.py`, `episode.py`, `tau2_adapter.py`,
  `slurm/`, `cloud/`).
- Sidhartha: Method/measures + Discussion; scoring (`harness/evaluation/`,
  `analysis/annotate/`). Please do the labelling before reading `provenance.py`.
- Me: Results + final edit; the analysis (`analysis/study/`).

Full plan, dates and how to prepare for the walkthrough: `docs/team/TEAM-PLAN.md`. Section
drafts by Wed 12/3, full draft Fri 12/5, submission Sun 12/7.

Can you reply with a yes, or the swap you'd prefer, by tomorrow? Thanks!
