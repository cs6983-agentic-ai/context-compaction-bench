# Missing-write mechanism labels: fixed sample record (fp4-35k.35)

Coders: do not open this folder's files, except to add your own sheet
(`mechanism_<initials>.csv`). See `analysis/annotate/packages/mechanism-2026-11-28/README.md`.

**Exploratory** (PREREG §12). The pre-registered analysis does not include this coding.

## The sample is fixed before coding

```bash
uv run python -m analysis.annotate mechanism sample --out DIR \
    --key-dir ~/ccb-annotation-key/mechanism-2026-11-28      # seed 20261207 (default)
```

- **Population.** These are episodes of `results/2026-11-25-core-qwen3.5-9b-seed1-dtai` and
  `results/2026-11-25-core-qwen3.5-9b-seed2` with at least one missing gold write
  (`eval/episodes.csv` `n_missing >= 1`, which agrees with `eval/gold_writes.csv`). Every
  episode that `analysis/study/exclusions.json` drops is removed first, A2 blocks included
  (156 episodes). That leaves 998 eligible episodes.
- **Strata.** The main stratum is L1–L4, 30 airline + 30 retail, with quotas of 7 or 8 per
  domain × policy so that each policy has 15 (airline L1/L2 8, L3/L4 7; retail the reverse).
  The contrast stratum is 10 L0 episodes, 5 per domain. Within a cell, the draw is a simple
  random sample (`random.Random(20261207)`, pool sorted by `episode_id`). The ratio r and the
  seed are not stratified, so they enter in proportion to their share of the cell. Both domains
  have enough episodes in every cell for the 30/30 split, so no proportional fallback was needed.
  Airline L0 has the fewest: 5 drawn of the 8 eligible (`manifest.json` `cells`). A short cell
  would pass its shortfall to the same domain's cell with the most episodes left.
- **Result.** The draw is 70 episodes (60 main, 10 contrast), which hold 92 missing gold writes
  to code (78 main, 14 contrast). It spans 17 distinct airline tasks and 26 distinct retail
  tasks. The packets are shuffled and numbered E01–E70. Each item is `E##-<gold_index>`.
- **Weights.** Pooled L1–L4 shares weight each episode by its cell's population ÷ sample size
  (`key.csv` `weight`). Per-cell shares are unweighted.
- **Determinism.** Two runs gave byte-identical output.

## Blinding

The packets show the domain, the task, the customer's script and the full trajectory. They
never show the episode id, policy, r, seed, budget, token counts or the compaction rule.
Messages compacted in any way (removed, masked or summarized) are all marked the same way,
"hidden from call N". Blinding is partial by necessity, because the coder must see what the
agent saw:
- a summary block in a compaction row betrays L3/L4;
- tool results hidden while customer turns stay visible suggest L2;
- an episode with no compaction is L0, or a short L1–L4 run.

## What was sent and what was withheld

- **Sent.** `analysis/annotate/packages/mechanism-2026-11-28/`: `README.md`, `CODEBOOK.md`
  (sources: `analysis/annotate/README-mechanism.md`, `CODEBOOK-mechanism.md`), `sheet.csv`
  and `packets/E01–E70.html`.
- **Withheld.** `key.csv` maps each item to its episode, run, policy, r, seed, termination and
  sampling weight. It is kept outside the repo, at `~/ccb-annotation-key/mechanism-2026-11-28/
  key.csv` (directory mode 700, file mode 600), and is committed here only after both sheets
  are in. Its SHA-256, recorded before coding:

  ```
  b29ac1a4076a84d7ce650869642b66615334328d1c1d915433e22f8101778bc5  key.csv
  ```

  `SHA256SUMS` lists every generated file relative to the output folder. To check a key folder
  or a regenerated sample: `cd DIR && shasum -a 256 -c <repo>/analysis/annotate/labels/mechanism/SHA256SUMS`
  (the key folder holds only `key.csv`, `manifest.json` and `SHA256SUMS`).

## When the sheets come back

```bash
uv run python -m analysis.annotate mechanism kappa --labels mechanism_AA.csv mechanism_BB.csv \
    --key ~/ccb-annotation-key/mechanism-2026-11-28/key.csv --out OUT
# adjudicate OUT/adjudication.csv together, then:
uv run python -m analysis.annotate mechanism kappa ... --adjudicated OUT/adjudication.csv
```

Report κ on the primary code (all items, and L1–L4 only) next to every share, and label the
result exploratory.
