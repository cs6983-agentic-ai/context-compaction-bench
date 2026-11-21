"""python -m analysis.annotate {leaves,failures,spotcheck,kappa}: annotation sheets, HTML
context packets and agreement (spec §6.12; analysis/annotate/annotate.py, GUIDELINES.md).

  leaves     --out DIR [--seed N]            150-leaf provenance sample (needs the τ² clone)
"""
import argparse
import sys

from analysis.annotate import annotate as an


def _quiet():
    try:
        from loguru import logger     # τ² logs every tool call at DEBUG
        logger.remove()
    except ImportError:
        pass


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m analysis.annotate",
                                 description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    lv = sub.add_parser("leaves", help="stratified blind leaf sample + packets")
    lv.add_argument("--out", required=True, help="output directory")
    lv.add_argument("--seed", type=int, default=an.SEED)
    a = ap.parse_args(argv)
    _quiet()
    if a.cmd == "leaves":
        m = an.build_leaf_sample(a.out, seed=a.seed)
        print(f"{m['n_items']} leaves from {m['n_high_info']} high-information leaves of "
              f"{m['n_tasks']} tasks; drawn {m['drawn']}")
        print(f"send {a.out}/annotators/; keep {a.out}/key.csv")
    return 0


if __name__ == "__main__":
    sys.exit(main())
