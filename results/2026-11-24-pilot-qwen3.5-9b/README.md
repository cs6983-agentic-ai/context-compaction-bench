# 2026-11-24-pilot-qwen3.5-9b

- 2026-11-28: `eval/` regenerated with `make eval RUN=results/2026-11-24-pilot-qwen3.5-9b` at code `1757d2d` (fp4-35k.46): `episodes.csv` gains `agent_length_cuts` and `summary_length_cuts` (D48/D49) and `exclusions.json` now records the current `analysis/study/exclusions.json` (sha256 `602d5422…`, was `bfc310de…`; 0 pilot episodes excluded before and after); every column present before is unchanged in all rows of all four CSVs, so gate G2 (`gates/g2.json`) is unaffected.
