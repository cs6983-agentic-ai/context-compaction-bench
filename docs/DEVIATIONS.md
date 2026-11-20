# Deviations

Every departure from the FP2 method (`paper/fp2/method.md`) or the FP4 spec
(`docs/superpowers/specs/2026-11-19-fp4-design.md`), dated, with its reason and its effect
on results. Planned FP2 deviations (spec §16) are added here when they take effect.

## D1 (2026-11-20): τ² installed from a pinned clone, not a git URL

- **Spec §8 planned:** depend on `tau2 @ git+https://github.com/sierra-research/tau2-bench@<sha>`.
- **Done instead:** `scripts/setup_tau2.sh` clones τ²-bench at
  `96a3ef92329baf908ffe9dfe188cea34e8701d2a` into `tau2bench/`. `pyproject.toml` installs it
  editable from that path (`[tool.uv.sources]`), and `uv sync` is the single install.
- **Why:** τ² finds its domain data relative to its source tree (`tau2/utils/utils.py`:
  `DATA_DIR = SOURCE_DIR / "data"`), so a wheel built from the git URL would have no tasks.
  The evaluator also reads the initial databases from the clone. The spec names this
  fallback.
- **Effect on results:** none.
