# FP2 paper sources

Sources for the FP2 deliverable, *Related Work and Method*. The submitted .docx/.pdf are in
`docs/submissions/FP2_Group3_Related_Work_Method.{docx,pdf}`.

Supporting evidence lives elsewhere in the repo:

- **Literature reviews**: `docs/literature/`
  - `lit-context-compaction.md`: themes 1.1–1.2 (context management; what compaction loses), plus a scoop check for papers posted since mid-October 2026. **Verdict: no substantial overlap.**
  - `lit-evaluation-provenance.md`: themes 1.3–1.5 (evaluating user-facing agents; action-level and provenance evaluation; scope).
  - Each paper's metadata and abstract was checked against arXiv, ACL Anthology or PMLR. Each file ends with an "Unverified" list. Do not cite anything from those lists without checking it first.
- **Feasibility analysis**: `analysis/feasibility/`. This is an offline analysis of τ²-bench at commit `96a3ef9`, with no LLM calls, run on 2026-11-05. It covers the task inventory, why same-user chaining fails, gold replay of cross-customer chains, history lengths, provenance auto-labels and the compute estimate. Its README has the reproduce commands.

## Files

- `related_work.md`, `method.md`, `references.md`: Markdown sources for the document.
- `figure/`: Figure 1, as HTML source (`arch2.html`) and the rendered PNG. The PNG was rendered with headless Chrome at 2800×950.
- `build_docx.py`: builds the .docx, using the FP1 .docx as a style template.

## Building the .docx

`build_docx.py` reads from a staging directory, not from this folder directly:

```
python build_docx.py <FP1 template .docx> <output .docx> <staging_dir>
```

`<staging_dir>` must contain `related_work.md`, `references.md`, `method_part1.md` and `method_part2.md` (made by splitting `method.md` at `### 2.3`), and `fig/arch2.png`, which is copied from `figure/`. The figure is inserted between the two method parts. Install `python-docx` to run it.
