"""python -m analysis.annotate {leaves,failures,spotcheck,kappa,mechanism}: annotation sheets,
HTML context packets and agreement (spec §6.12; analysis/annotate/annotate.py, GUIDELINES.md).

  leaves     --out DIR [--seed N]            150-leaf provenance sample (needs the τ² clone)
  failures   --run results/<run> --out DIR [--n 40] [--seed N] [--no-viewer]
                                             failed episodes for the error taxonomy
  spotcheck  --run results/<run> --out DIR [--n 20] [--seed N] [--no-viewer]
                                             simulator-error spot-check sheet
  kappa      --labels A.csv B.csv [--key key.csv] --out DIR
                                             Cohen's κ per category with 95% bootstrap CIs,
                                             D59 flags (κ < 0.8), adjudication sheet
             ... --key key.csv --adjudicated adjudication.csv [--manifest manifest.json]
                                             leaves, after adjudication: human_labels.csv
                                             (for analysis.study --human-labels) and the
                                             labeler's re-weighted error rates
  mechanism sample --out DIR [--runs R1 R2] [--seed N] [--key-dir DIR]
                                             missing-write mechanism sample (exploratory;
                                             analysis/annotate/mechanism.py, fp4-35k.35)
  mechanism kappa  --labels A.csv B.csv --key key.csv --out DIR [--adjudicated adj.csv]
                                             κ on the primary code, adjudication sheet, shares
"""
import argparse
import sys

from analysis.annotate import annotate as an
from analysis.annotate import mechanism as mech


def _quiet():
    try:
        from loguru import logger     # τ² logs every tool call at DEBUG
        logger.remove()
    except ImportError:
        pass


def _pct(x) -> str:
    return "n/a" if x is None else f"{x * 100:.1f}%"


def _kappas(flag: dict) -> str:
    """'aa-labeler 0.62 [0.41, 0.80] (3 undefined); ...' for a flag row."""
    out = []
    for pair, k in flag["kappas"].items():
        lo, hi = flag.get("ci", {}).get(pair, (None, None))
        und = flag.get("n_boot_undefined", {}).get(pair)
        ci = "" if lo is None else f" [{lo:.2f}, {hi:.2f}]"
        out.append(f"{pair} {'undefined' if k is None else f'{k:.2f}'}{ci}"
                   + (f" ({und} undefined replicates)" if und else ""))
    return "; ".join(out)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m analysis.annotate",
                                 description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    lv = sub.add_parser("leaves", help="stratified blind leaf sample + packets")
    lv.add_argument("--out", required=True, help="output directory")
    lv.add_argument("--seed", type=int, default=an.SEED)
    for name, n, text in (("failures", an.N_FAILURES, "failed episodes for the error taxonomy"),
                          ("spotcheck", an.N_SPOTCHECK, "simulator-error spot-check sheet")):
        sp = sub.add_parser(name, help=text)
        sp.add_argument("--run", required=True, help="results/<run> (holds eval/*.csv, episodes/)")
        sp.add_argument("--out", required=True, help="output directory")
        sp.add_argument("--n", type=int, default=n)
        sp.add_argument("--seed", type=int, default=an.SEED)
        sp.add_argument("--no-viewer", action="store_true", help="skip the viewer pages")
    kp = sub.add_parser("kappa", help="Cohen's κ with bootstrap CIs, D59 flags, adjudication")
    kp.add_argument("--labels", nargs="+", required=True, help="filled sheets (two annotators)")
    kp.add_argument("--key", help="leaves only: the sample's key.csv (adds the labeler)")
    kp.add_argument("--names", nargs="+", help="rater names (default: file stems)")
    kp.add_argument("--out", required=True, help="output directory")
    kp.add_argument("--adjudicated", help="leaves: the filled adjudication.csv (kept as is); "
                    "writes human_labels.csv and error_rates.csv")
    kp.add_argument("--manifest", help="leaves: the sample's manifest.json (sampling fractions; "
                    f"default {an.MANIFEST.relative_to(an.MANIFEST.parents[3])})")
    mc = sub.add_parser("mechanism", help="missing-write mechanism sample and agreement")
    msub = mc.add_subparsers(dest="mcmd", required=True)
    ms = msub.add_parser("sample", help="seeded sample, blind packets, sheet, key")
    ms.add_argument("--out", required=True, help="output directory")
    ms.add_argument("--runs", nargs="+", default=list(mech.DEFAULT_RUNS))
    ms.add_argument("--seed", type=int, default=mech.SEED)
    ms.add_argument("--key-dir", help="also copy key.csv here (mode 700 dir, 600 file)")
    mk = msub.add_parser("kappa", help="κ on the primary code, adjudication, shares")
    mk.add_argument("--labels", nargs=2, required=True, help="the two filled sheets")
    mk.add_argument("--key", required=True, help="the sample's key.csv")
    mk.add_argument("--names", nargs=2, help="rater names (default: file stems)")
    mk.add_argument("--adjudicated", help="adjudication.csv with adjudicated_primary_code")
    mk.add_argument("--out", required=True, help="output directory")
    a = ap.parse_args(argv)
    _quiet()
    if a.cmd == "leaves":
        m = an.build_leaf_sample(a.out, seed=a.seed)
        print(f"{m['n_items']} leaves from {m['n_high_info']} high-information leaves of "
              f"{m['n_tasks']} tasks; drawn {m['drawn']}")
        print(f"send {a.out}/annotators/; keep {a.out}/key.csv")
    elif a.cmd in ("failures", "spotcheck"):
        build = an.build_failure_sample if a.cmd == "failures" else an.build_spotcheck
        m = build(a.run, a.out, n=a.n, seed=a.seed, viewer=not a.no_viewer)
        print(f"{m['n_items']} {a.cmd} items by {m['stratified_by']}: drawn {m['drawn']} "
              f"of {m['available']}")
        print(f"send {a.out}/annotators/")
    elif a.cmd == "kappa":
        s = an.run_agreement(a.labels, a.out, key=a.key, names=a.names,
                             adjudicated=a.adjudicated, manifest=a.manifest)
        print(f"{s['kind']}: {s['n_items']} items, raters {', '.join(s['raters'])}; "
              f"{s['n_adjudication']} items to adjudicate"
              + ("" if a.adjudicated else f" ({a.out}/adjudication.csv)"))
        print(f"κ with 95% percentile bootstrap CIs ({s['ci']['n_boot']} replicates, seed "
              f"{s['ci']['seed']})")
        if s["flags"]:
            print(f"κ < {an.TARGET_KAPPA} or undefined against the labeler -> {an.D59_ACTION}:")
        for f in s["flags"]:
            print(f"  {f['column']} = {f['category']}  {_kappas(f)}")
        for f in s["low_agreement_between_annotators"]:
            print(f"  annotators below κ {an.TARGET_KAPPA}: {f['column']} = {f['category']}  "
                  f"{_kappas(f)}")
        for c, r in (s.get("error_rates") or {}).items():
            of = "" if c == an.ALL else f"; of the labeler's {c}: {_pct(r['false_rate'])} not {c}"
            print(f"  labeler error rate {c}: {_pct(r['error_rate'])} of {r['population']:g} "
                  f"leaves (re-weighted){of}; {r['n_disagree_sample']} sampled disagreements")
        print(f"{a.out}/kappa.csv" + (f", {a.out}/human_labels.csv, {a.out}/error_rates.csv"
                                      if a.adjudicated else ""))
    elif a.cmd == "mechanism" and a.mcmd == "sample":
        m = mech.build(a.out, runs=a.runs, seed=a.seed)
        print(f"{m['n_episodes']} episodes ({m['n_episodes_by_stratum']}), {m['n_items']} "
              f"missing writes to code, from {m['n_population']} eligible episodes")
        for cell, v in m["cells"].items():
            print(f"  {cell}: drawn {v['drawn']} of {v['available']} (quota {v['quota']})")
        if a.key_dir:
            print(f"key.csv sha256 {mech.write_key_dir(f'{a.out}/key.csv', a.key_dir)} "
                  f"-> {a.key_dir}")
        print(f"send {a.out}/annotators/; keep {a.out}/key.csv out of the repo")
    elif a.cmd == "mechanism":
        s = mech.run(a.labels, a.key, a.out, names=a.names, adjudicated=a.adjudicated)
        print(f"EXPLORATORY. {s['n_items']} missing writes, raters {', '.join(s['raters'])}: "
              f"κ(primary) = {s['kappa_primary']}, agreement {s['agree_primary']}; "
              f"{s['n_disagreements']} to adjudicate ({a.out}/adjudication.csv)")
        if s["final"]:
            print(mech.shares_table(s["share_rows"]))
        print(f"{a.out}/kappa.csv, {a.out}/shares.csv")
    return 0


if __name__ == "__main__":
    sys.exit(main())
