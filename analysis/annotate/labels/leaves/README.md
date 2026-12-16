# Leaf labels: fixed sample record

Annotators: do not open this folder's files other than to add your own sheet (see
`analysis/annotate/packages/leaves-2026-11-27/README.md`).

## The sample is fixed before labelling

The 150-leaf sample was generated on 2026-11-27, before anyone labelled anything:

```bash
uv run python -m analysis.annotate leaves --out DIR      # seed 20261207 (default)
```

- **Population.** The sample is drawn from the effective gold writes of the 129 study tasks
  (`harness.episode.study_tasks` and `effective_gold_writes`, the same leaves `run_eval` scores),
  labelled by the instruction-level labeler (`harness/evaluation/provenance.instruction_labels`).
  It does not depend on any sweep trace, so the seed-1 and seed-2 sweeps do not change it, and
  it is the sample built on 2026-11-20: 1,163 leaves, 1,058 high-information, drawn paraphrase
  16, derived 14, user 14, both 46, tool-fetched 10, tool-preload 50 (`manifest.json`).
- **Determinism.** Two runs gave byte-identical files.
- **What was sent.** `analysis/annotate/packages/leaves-2026-11-27/`: the blind sheet (one copy
  per annotator, `leaves_<initials>.csv`, each byte-identical to the generated
  `annotators/sheet.csv`), `GUIDELINES.md` and the 150 packets.
- **What was withheld.** `key.csv` holds the labeler's label and the sampling stratum of each
  item. It is kept outside the repo (on the coordinator's machine, `~/ccb-annotation-key/
  leaves-2026-11-27/key.csv`) and is committed here only after both annotators' sheets are in.
  Its SHA-256, recorded before labelling, proves the key used for κ is the one fixed on
  2026-11-27:

  ```
  dc7a2eac063eeffe007f95167b922fafba0c55e9bad1a57766bea3c9cd13cc1b  key.csv
  ```

  `SHA256SUMS` lists every generated file (`key.csv`, `manifest.json`, `annotators/sheet.csv`,
  `annotators/GUIDELINES.md`, `annotators/packets/*.html`), relative to the output folder. To
  check a key folder or a regenerated sample:
  `cd DIR && shasum -a 256 -c <repo>/analysis/annotate/labels/leaves/SHA256SUMS`. A sample
  regenerated today fails only on `annotators/GUIDELINES.md`: the live copy dropped the spot-check
  job after packaging (D67); the packaged copy is in `packages/leaves-2026-11-27/`.

## When the sheets come back

Run `uv run python -m analysis.annotate kappa --labels A.csv B.csv --key key.csv --out DIR`; the
steps around it are in `analysis/annotate/GUIDELINES.md`. The κ < 0.8 rule is DEVIATIONS D59 (caveat and
sensitivity, no full hand-labelling).
