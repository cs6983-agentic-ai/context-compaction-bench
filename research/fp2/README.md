# FP2 supporting material

This folder holds the evidence behind `00-project/FP2_Group3_Related_Work_Method.{docx,pdf}`. The analysis was run on 2026-11-05.

## Literature reviews

- `lit-context-compaction.md`: themes 1.1–1.2 (context management; what compaction loses), plus a scoop check for papers posted since mid-October 2026. **Verdict: no substantial overlap.**
- `lit-evaluation-provenance.md`: themes 1.3–1.5 (evaluating user-facing agents; action-level and provenance evaluation; scope).
- Each paper's metadata and abstract was checked against arXiv, ACL Anthology or PMLR.
- Each file ends with an "Unverified" list. Do not cite anything from those lists without checking it first.

## Feasibility analysis

`tau2-feasibility.md` is an offline analysis of τ²-bench at commit `96a3ef9`, run without LLM calls. It covers:
- task inventory;
- why same-user chaining fails;
- gold replay of cross-customer chains;
- history lengths;
- provenance auto-labels;
- the compute estimate.

The analysis scripts are in `scripts/` and their JSON outputs in `out/`. These scripts are prototypes for the FP3 session builder and provenance labeler. The "Reproduce" section of `tau2-feasibility.md` gives the commands, which expect a local clone of tau2-bench at the pinned commit.

## Document sources

- `source/`: the Markdown sources for the document (`related_work.md`, `method.md`, `references.md`) and `build_docx.py`. The build script uses the FP1 .docx as a style template. It splits `method.md` at `### 2.3` into `method_part1.md` and `method_part2.md` and inserts the figure between them.
- `figure/`: Figure 1, as HTML source (`arch2.html`) and the rendered PNG. The PNG was rendered with headless Chrome at 2800×950.
