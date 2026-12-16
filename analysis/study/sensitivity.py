"""PREREG A4 Change 3: task success without retail tasks 20, 21, 36, 37 and 100 (fp4-35k.10).

Why. τ²'s modify_pending_order_items (tau2bench/src/tau2/domains/retail/tools.py) checks every
(old, new) item pair in one loop, then writes the price and options of the LAST variant that
loop saw to every modified item. So the final database, and τ²'s db_reward (= success, PREREG
§3), depend on the order of the items in the call. Gold replays use the gold order; an agent
that lists the same pairs in another order gets reward 0 with every gold write right. Accuracy
(per-leaf argument scoring) does not depend on the order and is unaffected. The five retail
tasks with a multi-item gold modify are 20, 21, 36, 37 and 100. τ² is not patched (that would
break comparability with published τ² numbers); DEVIATIONS D60 records the defect.

What (descriptive only: no verdict, no Holm family, no change to any rule; PREREG A4):
  bug episodes   episodes on those tasks that make every gold write right, make no extra
                 write, end normally (user_stop or agent_stop: τ² gives 0 to any other end,
                 bug or not) and still have success 0. Counted per analysed seed.
  success        success (and agent tokens per success, F7) by condition, with and without
                 the five tasks, side by side.
  ratios         the success-based statistics a verdict reads (hypotheses.py): rho (H1a cost
                 arm: point <= 0.75 and CI hi < 1), rho4 (H4 cost arm: point <= 0.90 and CI hi
                 < 1) and kappa (H4 cost disconfirmation: CI lo > 1), with and without the
                 tasks, and whether each rule arm would flip. The arms are read from
                 hypotheses.evaluate run on the reduced table, so the thresholds are the
                 rules' own; rho4's best single policy is re-selected on the reduced table, as
                 the rule does. The other arms read accuracy, which the bug does not touch, and
                 are not reported here.

Machinery as everywhere else (PREREG §4): the analysis' own bootstrap W. The five tasks are
dropped from the table and treated like a block excluded in every seed: W keeps its matrix and
columns (the same replicates, so the two columns are paired; a dropped task's column
contributes 0) and its global task set loses them, so the whole-seed rule still holds.
Exclusions and the whole-seed rule are applied before this module sees the table.

Outputs: tables/T21_success_sensitivity (.csv, .tex, .md); numbers.tex macros TauBugEpisodes
(total over the analysed seeds), TauBugEpisodesSeedOne … SeedThree, SuccessSensitivityVerdict
(the descriptive statement), SuccessSensTasks, SuccessSensMaxChange and the three ratios;
scope.json "success_sensitivity".
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pandas as pd

from analysis.study import figures as fg
from analysis.study import hypotheses as hy
from analysis.study import stats

DOMAIN = "retail"
TASKS = ("20", "21", "36", "37", "100")
NORMAL_END = ("user_stop", "agent_stop")
BUG_COLUMNS = ("termination", "n_extra_writes", "n_correct", "n_gold_writes", "success")
TABLE = "T21_success_sensitivity"
SECTION = "Success sensitivity (PREREG A4 Change 3; fp4-35k.10)"
MACRO_SEEDS = (1, 2, 3)
# (Evaluation contrast key, hypothesis, rule arm, rule in words)
RATIOS = (
    ("rho", "H1a", "cost", "point <= 0.75 and CI hi < 1"),
    ("rho4", "H4", "cost", "point <= 0.90 and CI hi < 1"),
    ("kappa", "H4", "disconfirm_cost", "CI lo > 1"),
)
ARM_TEXT = {"cost": "cost arm", "disconfirm_cost": "cost disconfirmation"}
TEX_NAME = {"rho": r"$\rho$", "rho4": r"$\rho_4$", "kappa": r"$\kappa$"}


def tasks_text(tasks=TASKS) -> str:
    tasks = [str(t) for t in tasks]
    return tasks[0] if len(tasks) == 1 else ", ".join(tasks[:-1]) + " and " + tasks[-1]


def _on_tasks(df, domain, tasks) -> np.ndarray:
    return (
        (df["domain"] == domain) & df["task"].astype(str).isin([str(t) for t in tasks])
    ).to_numpy()


# --- bug episodes --------------------------------------------------------------------------------


def bug_episodes(df: pd.DataFrame, domain: str = DOMAIN, tasks=TASKS) -> pd.DataFrame | None:
    """Episodes on the tasks with every gold write right, no extra write, a normal end and
    success 0; None if the table lacks the evaluator's columns."""
    if any(c not in df.columns for c in BUG_COLUMNS):
        return None
    m = (
        _on_tasks(df, domain, tasks)
        & (df["n_correct"] == df["n_gold_writes"]).to_numpy()
        & (df["n_extra_writes"] == 0).to_numpy()
        & (df["success"] == 0).to_numpy()
        & df["termination"].isin(NORMAL_END).to_numpy()
    )
    cols = ["episode_id", "domain", "task", "seed", "policy", "r", "termination"]
    return df.loc[m, cols].reset_index(drop=True)


# --- the reduced table ---------------------------------------------------------------------------


def without_tasks(df: pd.DataFrame, W: stats.BootWeights, domain: str = DOMAIN, tasks=TASKS):
    """(table without the tasks, W with the same replicates whose task set lacks them)."""
    gone = {(domain, str(t)) for t in tasks}
    seeds = [int(s) for s in df["seed"].unique()]
    blocks = {(d, t, s) for d, t in gone if (d, t) in W.index for s in seeds}
    W2 = stats.BootWeights(
        W.matrix,
        W.tasks,
        W.seed,
        W.n_boot,
        W.excluded | blocks,
        None if W.expected is None else W.expected - gone,
    )
    return df[~_on_tasks(df, domain, tasks)], W2


def _seeded(df, W, conds):
    seeds = stats.complete_seeds(df, conds, W.excluded, W.expected)
    return df[df["seed"].isin(seeds)], ",".join(str(int(s)) for s in seeds)


def _n(df, c: stats.Cond) -> int:
    m = np.zeros(len(df), dtype=bool)
    for r in c.rs:
        m |= df["r"].isna().to_numpy() if r is None else np.isclose(df["r"], r)
    return int(((df["policy"] == c.policy).to_numpy() & m).sum())


def success_table(df, W, d2, W2) -> pd.DataFrame:
    """Success and agent tokens per success by condition, primary and without the tasks."""
    rows = []
    for c in fg.conditions(df):
        a, seeds = _seeded(df, W, [c])
        b, seeds2 = _seeded(d2, W2, [c])
        row = {
            "policy": c.policy,
            "r": c.r if isinstance(c.r, float) else np.nan,
            "seeds": seeds if seeds == seeds2 else f"{seeds} / {seeds2}",
        }
        for tag, d, w in (("primary", a, W), ("sens", b, W2)):
            s = stats.boot_mean(d, "success", c, w)
            row[f"success_{tag}"] = s.point
            row[f"success_{tag}_lo"], row[f"success_{tag}_hi"] = s.ci()
            row[f"tps_{tag}"] = stats.boot_ratio(d, "agent_tokens", "success", c, w).point
            row[f"n_episodes_{tag}"] = _n(d, c)
        row["change"] = row["success_sens"] - row["success_primary"]
        rows.append(row)
    return pd.DataFrame(rows)


def _has_columns(df) -> list[str]:
    return [c for c in dataclasses.astuple(hy.Columns()) if c not in df.columns]


def ratio_table(ev: hy.Evaluation, ev2: hy.Evaluation) -> pd.DataFrame:
    """rho, rho4, kappa and their rule arms, primary and without the tasks."""
    rows = []
    for key, h, arm, rule in RATIOS:
        row = {"key": key, "hypothesis": h, "arm": arm, "rule": rule}
        for tag, e in (("primary", ev), ("sens", ev2)):
            est = e.contrasts.get(key)
            row[tag] = np.nan if est is None else est.point
            row[f"{tag}_lo"] = np.nan if est is None else est.lo
            row[f"{tag}_hi"] = np.nan if est is None else est.hi
            row[f"arm_{tag}"] = e.results[h].arms.get(arm)
            row[f"seeds_{tag}"] = ",".join(str(s) for s in e.seeds.get(key, ()))
        row["crosses"] = (
            row["arm_primary"] is not None
            and row["arm_sens"] is not None
            and row["arm_primary"] != row["arm_sens"]
        )
        rows.append(row)
    return pd.DataFrame(rows)


# --- the descriptive statement -------------------------------------------------------------------


def verdict_text(ratios: pd.DataFrame | None, success: pd.DataFrame, tex: bool = False) -> str:
    """One sentence: whether any success-based rule arm would flip without the tasks, the
    ratios with their primary values, and the largest change of success in any condition."""

    def name(k):
        return TEX_NAME[k] if tex else k

    ch = success["change"].abs()
    most = f"{ch.max() * 100:.1f} pp" if ch.notna().any() else "n/a"
    tail = f"success changes by at most {most} in any condition"
    if ratios is None:
        return f"cost ratios not run; {tail}"
    vals = "; ".join(
        f"{name(r.key)} {r.sens:.2f} (primary {r.primary:.2f})" for r in ratios.itertuples()
    )
    flips = [r for r in ratios.itertuples() if r.crosses]
    if not flips:
        return f"no success-based threshold is crossed: {vals}; {tail}"
    said = "; ".join(
        f"the {r.hypothesis} {ARM_TEXT[r.arm]} would "
        f"{'hold' if r.arm_sens else 'fail'} without these tasks "
        f"({name(r.key)} {r.sens:.2f} (primary {r.primary:.2f}))"
        for r in flips
    )
    return f"{said}; descriptive only, no verdict changes (PREREG A4); {tail}"


# --- entry points --------------------------------------------------------------------------------


def compute(
    df: pd.DataFrame,
    W: stats.BootWeights,
    ev: hy.Evaluation | None = None,
    rules: hy.Rules = hy.DEFAULT_RULES,
    domain: str = DOMAIN,
    tasks=TASKS,
) -> dict:
    """{"episodes", "success", "ratios", "verdict", "verdict_tex", "seeds", "tasks", "skipped"}.
    ev: the primary Evaluation of (df, W) if already computed."""
    skipped = {}
    eps = bug_episodes(df, domain, tasks)
    if eps is None:
        skipped["episodes"] = "episodes.csv lacks " + ", ".join(
            c for c in BUG_COLUMNS if c not in df.columns
        )
    d2, W2 = without_tasks(df, W, domain, tasks)
    success = success_table(df, W, d2, W2)
    ratios = None
    missing = _has_columns(df)
    if missing:
        skipped["ratios"] = "episodes.csv lacks " + ", ".join(missing)
    else:
        ev = hy.evaluate(df, W, rules) if ev is None else ev
        ratios = ratio_table(ev, hy.evaluate(d2, W2, rules))
    return {
        "episodes": eps,
        "success": success,
        "ratios": ratios,
        "verdict": verdict_text(ratios, success),
        "verdict_tex": verdict_text(ratios, success, tex=True),
        "seeds": sorted(int(s) for s in df["seed"].unique()),
        "domain": domain,
        "tasks": tuple(str(t) for t in tasks),
        "skipped": skipped,
    }


def write_table(res: dict, out_dir, label: str = "") -> None:
    """T21_success_sensitivity: success rows (pp) then ratio rows; raw numbers in the .csv."""

    def pct(x):
        return "" if pd.isna(x) else f"{x * 100:.1f}"

    def rat(x):
        return "" if pd.isna(x) else f"{x:.2f}"

    def cond(p, r):
        return p if pd.isna(r) else f"{p} r={r:g}"

    s = res["success"]
    raw = [s.assign(block="success", statistic=[cond(p, r) for p, r in zip(s.policy, s.r)])]
    shown = [
        [
            cond(r.policy, r.r),
            "success (%)",
            f"{pct(r.success_primary)} [{pct(r.success_primary_lo)}, {pct(r.success_primary_hi)}]",
            f"{pct(r.success_sens)} [{pct(r.success_sens_lo)}, {pct(r.success_sens_hi)}]",
            f"{r.change * 100:+.1f}",
            "",
            r.seeds,
        ]
        for r in s.itertuples()
    ]
    t = res.get("ratios")
    if t is not None:
        raw.append(t.assign(block="ratio", statistic=t["key"]))
        arm = {True: "holds", False: "fails", None: "not run"}
        shown += [
            [
                f"{r.key} ({r.hypothesis} {ARM_TEXT[r.arm]}: {r.rule})",
                "ratio",
                f"{rat(r.primary)} [{rat(r.primary_lo)}, {rat(r.primary_hi)}] {arm[r.arm_primary]}",
                f"{rat(r.sens)} [{rat(r.sens_lo)}, {rat(r.sens_hi)}] {arm[r.arm_sens]}",
                "",
                "yes" if r.crosses else "",
                r.seeds_primary,
            ]
            for r in t.itertuples()
        ]
    display = pd.DataFrame(
        shown,
        columns=[
            "Statistic",
            "Unit",
            "Primary [95% CI]",
            f"Without {DOMAIN} {tasks_text(res['tasks'])} [95% CI]",
            "Change (pp)",
            "Arm flips",
            "Seeds",
        ],
    )
    tail = f" {label.rstrip('.')}." if label else ""
    fg.write_table(
        pd.concat(raw, ignore_index=True),
        out_dir,
        TABLE,
        display=display,
        caption=f"Success sensitivity (PREREG A4 Change 3; descriptive, no verdict): "
        f"task success by condition and the success-based cost ratios with "
        f"and without {DOMAIN} tasks {tasks_text(res['tasks'])}, whose "
        f"multi-item modify is hit by the tau2 modify_pending_order_items "
        f"bug (DEVIATIONS D60). Same bootstrap W, percentile 95% CIs." + tail,
    )


def run(df, W, ev, out_dir, label: str = "") -> dict:
    """compute() and write the table; prints the descriptive statement."""
    res = compute(df, W, ev)
    write_table(res, out_dir, label)
    eps = res["episodes"]
    n = "n/a" if eps is None else str(len(eps))
    print(
        f"success sensitivity (PREREG A4): without {DOMAIN} {tasks_text(res['tasks'])}, "
        f"{res['verdict']}; tau2 bug episodes {n} (tables/{TABLE})"
    )
    for k, why in res["skipped"].items():
        print(f"skip success sensitivity {k}: {why}")
    return res


def _bug_counts(res) -> dict | None:
    eps = res.get("episodes")
    if eps is None:
        return None
    out = {str(s): int((eps["seed"] == s).sum()) for s in res["seeds"]}
    out["total"] = len(eps)
    return out


def status(res: dict) -> dict:
    """The scope.json record."""
    eps = res.get("episodes")
    t = res.get("ratios")
    return {
        "tasks_excluded": [f"{res['domain']} {t_}" for t_ in res["tasks"]],
        "bug_episodes": _bug_counts(res),
        "bug_episode_ids": [] if eps is None else list(eps["episode_id"]),
        "crossings": []
        if t is None
        else [f"{r.hypothesis} {r.arm} ({r.key})" for r in t.itertuples() if r.crosses],
        "verdict": res["verdict"],
        "skipped": dict(res["skipped"]),
    }


def macros(res: dict | None, prefix: str = "") -> dict:
    """numbers.tex macros; the same names whatever the data hold, \\NA where not run."""
    from analysis.study import numbers as nb

    out: dict = {}

    def add(name, value, doc):
        nb._add(out, prefix + name, value, doc, SECTION)

    res = res or {}
    counts = _bug_counts(res) if res else None
    add(
        "TauBugEpisodes",
        nb.NA if counts is None else nb.count(counts["total"]),
        "episodes on retail 20/21/36/37/100: all gold writes right, no extra write, normal "
        "end, success 0 (tau2 modify_pending_order_items bug), analysed seeds",
    )
    for s in MACRO_SEEDS:
        v = None if counts is None else counts.get(str(s))
        add(
            nb.macro_name("TauBugEpisodesSeed", s),
            nb.NA if v is None else nb.count(v),
            f"tau2 bug episodes, seed {s} (n/a if not analysed)",
        )
    add(
        "SuccessSensTasks",
        tasks_text(res.get("tasks", TASKS)),
        "retail tasks dropped by the A4 success sensitivity",
    )
    add(
        "SuccessSensitivityVerdict",
        res.get("verdict_tex", nb.NA),
        "A4 success sensitivity, descriptive: does any success-based threshold flip",
    )
    s = res.get("success")
    add(
        "SuccessSensMaxChange",
        nb.NA if s is None else nb.pct(s["change"].abs().max()),
        "largest |success change| over conditions without the tasks, pp",
    )
    t = res.get("ratios")
    for key, *_ in RATIOS:
        row = None if t is None else t.set_index("key").loc[key]
        base = nb.macro_name("SuccessSens", key)
        add(
            base + "Point",
            nb.NA if row is None else nb.ratio(row["sens"]),
            f"{key} without the tasks",
        )
        add(
            base + "CI",
            nb.NA if row is None else nb.ci(row["sens_lo"], row["sens_hi"], nb.ratio),
            f"{key} without the tasks: 95% CI",
        )
    return out
