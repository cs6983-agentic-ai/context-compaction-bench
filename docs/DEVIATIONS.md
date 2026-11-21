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

## D2 (2026-11-20): Retail 110's address write is a no-op; preflight accepts it

- **Spec §6.5:** every effective gold write, replayed after the preload, returns error=False and changes the DB hash.
- **Done instead:** retail 110's `modify_user_address` sets the address the user already has, so it succeeds without changing the DB. It is listed in `NOOP_GOLD`, and preflight asserts exactly that behaviour (success, no change). The write stays an effective gold write, so the counts stay 49 + 174.
- **Effect:** an agent that notices the address is already current and skips the call still scores task success, but that gold write is labelled *missing*. That is one write out of 174.

## D3 (2026-11-20): Retail preload deduplicates products within each order

- **FP2 §2.2 / spec §6.5:** each order is followed by the product details of that order's products.
- **Done:** as specified. A product that appears in two orders is fetched after each of them. The FP3 harness and FP2's feasibility numbers deduplicated across orders, so FP2's preload table understates retail P.
- **Effect:** retail P (cl100k) median 8.6k → 9.4k and max 15.4k → 16.9k. Retail B rises with it, and so does the realism of the "other orders" distractors. The worst case P + pinned + 2·D_ref is 27.6k cl100k (≈33.6k Qwen estimate), under the 40,960 window. Preflight enforces this.

## D4 (2026-11-20): Defect 4 is fixed beside τ², not inside it; the clean-tree check ignores untracked files

- **Spec §4/§6.5:** gold replay must fail loudly; the τ² clone must be at the pinned SHA with a clean tree.
- **Done:** τ²'s evaluator still scores the episodes. It still swallows gold-action errors, and the pinned clone is not edited. `tau2_adapter.replay_gold` and preflight prove, once per DB and before any sweep, that every effective gold write succeeds and changes the DB, and that the excluded writes fail. The DB and gold are fixed, so this covers every episode. The clean-tree check uses `git status --untracked-files=no`, like `scripts/setup_tau2.sh`. The clone has an untracked `out/` directory.
- **Effect:** none on results.
