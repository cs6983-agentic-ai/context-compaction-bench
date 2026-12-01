"""Run the agent under a context policy and save one record (trace) per episode; scores nothing.

One condition on one task (the flags are harness.run's own; see `python -m harness.run --help`):

    python run_eval.py --study --domain retail --task 0 --policy L0 --seed 1
    python run_eval.py --study --domain airline --task 7 --policy L3 --r 0.5 --seed 1 \\
        --model hosted_vllm/qwen3.5-9b --api-base http://127.0.0.1:8000/v1

A whole condition grid from a manifest (harness.sweep run; L0 + L1-L4 x r in {0.3, 0.5, 0.7}):

    python run_eval.py --manifest manifests/core-qwen3.5-9b.json --seeds 1 \\
        --out out/sweep --api-base http://127.0.0.1:8000/v1
    python run_eval.py sweep list --manifest manifests/core-qwen3.5-9b.json   # just list episodes

Records go to <out>/episodes/<id>.trace.jsonl.gz and <id>.sim.json.gz (one episode: default
--out out/; a manifest grid, i.e. `sweep run`: --out is required). Score
them with `python score_eval.py <run folder>`. Running episodes needs a model server (vLLM, or
Ollama for the default --model); no API keys.

This file only forwards its arguments: to harness.run.main (one episode, or a subcommand such as
`sweep`, `preflight`, `budgets`, `replay`), or, with --manifest and no subcommand, to
`harness.sweep run`. (Not to be confused with harness/evaluation/run_eval.py, which is the grader
that writes eval/*.csv; score_eval.py calls it.)
"""
from __future__ import annotations

import sys


def main(argv=None):
    argv = sys.argv[1:] if argv is None else list(argv)
    from harness import run, sweep

    if argv and argv[0] in run.SUBCOMMANDS:          # sweep / preflight / budgets / replay ...
        return run.main(argv)
    if "--manifest" in argv or any(a.startswith("--manifest=") for a in argv):
        return sweep.main(["run", *argv])            # a condition grid
    if argv in (["-h"], ["--help"]):
        print(__doc__)
    return run.main(argv)                            # one episode


if __name__ == "__main__":
    sys.exit(main())
