"""PREREG §8 item 8 (amendment A2): every verdict with the A2 (zero-call) blocks kept, and every
verdict that differs from the primary analysis stated.

Input: the two hypotheses.json files (hypotheses.to_json) of the primary (A2 applied) and the
sensitivity (A2 blocks kept, python -m analysis.study --keep-a2) runs. Output:
  tables/T13_a2_sensitivity.{csv,tex,md}  one row per hypothesis: both verdicts, differs (0/1)
  macros CompareAtwoVerdictsDiffer (count) and CompareAtwoVerdictChanges (text, "none" if no
    change); prefixed Compare in either variant, since only the run made second defines them
  report_line(...)   the sentence the report prints.
python -m analysis.study --compare-with <other variant's out> runs this on its own outputs;
    python -m analysis.study.compare PRIMARY_OUT SENSITIVITY_OUT [--out DIR]
writes the table on its own.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from analysis.study import figures as fg
from analysis.study import numbers as nb

COLUMNS = ["hypothesis", "verdict_primary", "verdict_a2_kept", "differs", "reason_primary",
           "reason_a2_kept"]


def side(variant: str, verdicts) -> dict:
    """{hypothesis: (verdict, reason)} of one variant's verdict document."""
    t = fg.verdict_rows(verdicts)
    return {"variant": variant,
            "verdicts": {h: (v, r) for h, v, r in zip(t["hypothesis"], t["verdict"], t["reason"])}}


def compare(primary: dict, sensitivity: dict) -> pd.DataFrame:
    """One row per hypothesis in either document (a hypothesis missing from one side differs)."""
    p, s = primary["verdicts"], sensitivity["verdicts"]
    rows = []
    for h in list(p) + [h for h in s if h not in p]:
        vp, rp_ = p.get(h, ("not run", ""))
        vs, rs = s.get(h, ("not run", ""))
        rows.append({"hypothesis": h, "verdict_primary": vp, "verdict_a2_kept": vs,
                     "differs": int(vp != vs), "reason_primary": rp_, "reason_a2_kept": rs})
    return pd.DataFrame(rows, columns=COLUMNS)


def n_differ(t: pd.DataFrame) -> int:
    return int(t["differs"].sum())


def changes(t: pd.DataFrame) -> list[str]:
    return [f"{r.hypothesis}: {r.verdict_primary} (A2 applied) vs {r.verdict_a2_kept} "
            f"(A2 blocks kept)" for r in t.itertuples() if r.differs]


def report_line(t: pd.DataFrame) -> str:
    ch = changes(t)
    if not ch:
        return "A2 sensitivity (PREREG §8 item 8): no verdict differs with the A2 blocks kept"
    return "A2 sensitivity (PREREG §8 item 8): verdicts that differ: " + "; ".join(ch)


def macros(t: pd.DataFrame) -> dict:
    sec = "A2 sensitivity (PREREG 8 item 8)"
    out: dict = {}
    nb._add(out, "CompareAtwoVerdictsDiffer", nb.count(n_differ(t)),
            "verdicts that differ between A2 applied and A2 blocks kept", sec)
    text = "; ".join(changes(t)) or "none"
    nb._add(out, "CompareAtwoVerdictChanges", text.replace("_", r"\_"),
            "each verdict that differs (A2 applied vs kept)", sec)
    return out


def write_table(t: pd.DataFrame, out_dir) -> pd.DataFrame:
    shown = pd.DataFrame({"Hypothesis": t["hypothesis"],
                          "A2 applied (primary)": t["verdict_primary"].str.capitalize(),
                          "A2 blocks kept": t["verdict_a2_kept"].str.capitalize(),
                          "Differs": t["differs"].map({0: "", 1: "yes"})})
    fg.write_table(t, out_dir, "T13_a2_sensitivity", display=shown,
                   caption="Verdicts with the zero-call (A2) blocks excluded (primary) and kept "
                           "(sensitivity, PREREG §8 item 8).")
    return t


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m analysis.study.compare",
                                 description=__doc__.split("\n")[0])
    ap.add_argument("primary", type=Path, help="output folder of the primary analysis")
    ap.add_argument("sensitivity", type=Path, help="output folder of the --keep-a2 analysis")
    ap.add_argument("--out", type=Path, help="table folder (default <sensitivity>/tables)")
    a = ap.parse_args(argv)
    docs = {}
    for name, d in (("primary", a.primary), ("sensitivity", a.sensitivity)):
        scope = json.loads((d / "scope.json").read_text())
        if scope.get("variant") != name:
            raise SystemExit(f"error: {d} holds the {scope.get('variant')} analysis, not {name}")
        docs[name] = side(name, json.loads((d / "hypotheses.json").read_text()))
    t = compare(docs["primary"], docs["sensitivity"])
    write_table(t, a.out or a.sensitivity / "tables")
    print(report_line(t))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
