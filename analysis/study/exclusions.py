"""Pre-registered exclusions (PREREG §11 rules 1, 3 and 4; U14, U17; amendment A2), read by
run_eval and by python -m analysis.study. Pure Python: no τ², no pandas at import.

analysis/study/exclusions.json = {"exclusions": [entry, ...]} (17 rule-A2 blocks as of
2026-11-28: 4 in seed 1, 8 in seed 2, 5 in seed 3; no U17 entry, DEVIATIONS D61). Entry:
  domain     "airline" | "retail"
  task       τ² task id (str)
  rule       "preflight"  §11.1: the task failed a preflight check
             "U17"        §11.3: a gold defect confirmed by the two-person task-packet review
             "U14"        §11.4: infrastructure failures after 3 attempts
             "A2"         amendment A2 (zero-call blocks): in at least one condition of the
                          (task, seed) block, the user simulator's first message (its reply to
                          the fixed greeting, before any agent turn) is a τ² stop message
                          (UserSimulator.is_stop). Entries are generated, never hand-written:
                          python -m analysis.study.first_turn --run <run> ... --write
  scope      "task"        the whole task, every seed (rules preflight, U17)
             "gold_write"  only the task's gold writes of `tool` leave the effective gold (U17)
             "block"       one (task, seed) block (U14, A2)
  tool       write tool, scope "gold_write" only
  gold_index optional, scope "gold_write" only: int >= 0, one write to exclude instead of every
             write of `tool` (for a task with two writes of one tool, e.g. airline 7's two
             cancel_reservation calls). It is the write's position in the task's effective gold
             (harness.episode.effective_gold_writes: gold writes in gold order minus
             EXCLUDED_GOLD), i.e. its gold_writes.csv gold_index in an eval without gold_write
             exclusions; that write must be a call of `tool` (apply_gold_drops raises
             otherwise). The kept writes are renumbered 0.. in gold_writes.csv. Without
             gold_index every write of `tool` leaves the gold (an entry without it wins over
             one with it).
  seed       int, scope "block" only
  reason     evidence (str, required); date "YYYY-MM-DD" (required); deviation "D<n>" (optional)
No entry names a policy or r: every exclusion applies to every condition (PREREG §11.3).

The file also records which seeds rule A2 scanned (written by first_turn --write, i.e. make a2):
  "a2_scanned_seeds": {"<seed>": {"runs": [run folders], "complete_episodes": n}, ...}
An unscanned seed would otherwise look like a seed with no A2 block, so python -m analysis.study
refuses (check_a2_scanned) any seed in its data that is not listed, or that has more episodes
than the scan saw; a file without the record is refused too.

Rules in ANALYSIS_ONLY (A2) are not applied by run_eval: their episodes are evaluated, and
python -m analysis.study drops them (primary analysis) or keeps them (--keep-a2, the
sensitivity analysis). run_eval drops the other excluded episodes before evaluation, removes gold_write exclusions from the
effective gold, prints the counts and records them in <run>/eval/exclusions.json. The analysis
re-applies the episode-level entries to the CSVs (a no-op when run_eval applied them) and
refuses CSVs evaluated under different gold_write entries (they need make eval again).
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path

DEFAULT_PATH = Path(__file__).with_name("exclusions.json")
ROOT = Path(__file__).resolve().parents[2]
RULES = {"preflight": {"task"}, "U17": {"task", "gold_write"}, "U14": {"block"}, "A2": {"block"}}
ANALYSIS_ONLY = frozenset({"A2"})  # applied by the analysis (primary) or not (sensitivity)
DOMAINS = {"airline", "retail"}
_DATE = re.compile(r"\d{4}-\d{2}-\d{2}")


@dataclass(frozen=True)
class Exclusions:
    entries: tuple  # validated dicts, file order
    path: str
    sha256: str
    a2_scanned: dict | None = None  # {seed: {"runs", "complete_episodes"}}; None: no record

    def _match(self, domain, task) -> list:
        return [e for e in self.entries if e["domain"] == domain and e["task"] == str(task)]

    def drops_episode(self, domain: str, task, seed) -> dict | None:
        """The first entry that removes this episode (scope task, or block of its seed)."""
        for e in self._match(domain, task):
            if e["scope"] == "task" or (e["scope"] == "block" and e["seed"] == int(seed)):
                return e
        return None

    def gold_drops(self, domain: str, task) -> frozenset:
        """(tool, gold_index or None) of this task's scope-gold_write entries; None = every
        gold write of the tool. Apply with apply_gold_drops."""
        return frozenset(
            (e["tool"], e.get("gold_index"))
            for e in self._match(domain, task)
            if e["scope"] == "gold_write"
        )

    def without(self, rules) -> Exclusions:
        """The same file minus the entries of `rules` (e.g. ANALYSIS_ONLY for run_eval, or
        {"A2"} for the sensitivity analysis). path and sha256 still name the whole file."""
        rules = set(rules)
        return Exclusions(
            tuple(e for e in self.entries if e["rule"] not in rules),
            self.path,
            self.sha256,
            self.a2_scanned,
        )

    def blocks(self) -> frozenset:
        """(domain, task, seed) of every scope-"block" entry (U14, A2), for
        stats.weights(excluded=)."""
        return frozenset(
            (e["domain"], e["task"], e["seed"]) for e in self.entries if e["scope"] == "block"
        )

    @property
    def gold_write_entries(self) -> list:
        return [e for e in self.entries if e["scope"] == "gold_write"]

    def record(self) -> dict:
        """What run_eval writes to eval/exclusions.json (before its counts)."""
        return {"source": self.path, "sha256": self.sha256, "exclusions": list(self.entries)}


def _validate(i: int, e: dict) -> dict:
    where = f"exclusion {i}"
    if not isinstance(e, dict):
        raise ValueError(f"{where}: not an object")
    for k in ("domain", "task", "rule", "scope", "reason", "date"):
        if e.get(k) in (None, ""):
            raise ValueError(f"{where}: missing {k!r}")
    if e["domain"] not in DOMAINS:
        raise ValueError(f"{where}: unknown domain {e['domain']!r}")
    if e["rule"] not in RULES:
        raise ValueError(f"{where}: unknown rule {e['rule']!r} (one of {sorted(RULES)})")
    if e["scope"] not in RULES[e["rule"]]:
        raise ValueError(
            f"{where}: rule {e['rule']} allows scope {sorted(RULES[e['rule']])}, not {e['scope']!r}"
        )
    if not _DATE.fullmatch(str(e["date"])):
        raise ValueError(f"{where}: date must be YYYY-MM-DD")
    if (e["scope"] == "gold_write") != bool(e.get("tool")):
        raise ValueError(f"{where}: 'tool' is required for scope gold_write and only there")
    if "gold_index" in e:
        if e["scope"] != "gold_write":
            raise ValueError(f"{where}: 'gold_index' is allowed for scope gold_write only")
        gi = e["gold_index"]
        if not isinstance(gi, int) or isinstance(gi, bool) or gi < 0:
            raise ValueError(f"{where}: 'gold_index' must be an int >= 0, got {gi!r}")
    if (e["scope"] == "block") != (e.get("seed") is not None):
        raise ValueError(f"{where}: 'seed' is required for scope block and only there")
    if "policy" in e or "r" in e:
        raise ValueError(f"{where}: exclusions apply to every condition; no policy or r")
    out = {**e, "task": str(e["task"])}
    if out["scope"] == "block":
        out["seed"] = int(out["seed"])
    return out


def _scanned(p, rec) -> dict | None:
    """The validated "a2_scanned_seeds" record as {int seed: {...}} (None if absent)."""
    if rec is None:
        return None
    bad = f'{p}: a2_scanned_seeds must map seed -> {{"runs": [...], "complete_episodes": n}}'
    if not isinstance(rec, dict):
        raise ValueError(bad)
    out = {}
    for seed, v in rec.items():
        if not str(seed).isdigit() or not isinstance(v, dict):
            raise ValueError(f"{bad}; got {seed!r}")
        runs, n = v.get("runs"), v.get("complete_episodes")
        if not (isinstance(runs, list) and runs and all(isinstance(r, str) for r in runs)) or not (
            isinstance(n, int) and n >= 0
        ):
            raise ValueError(f"{bad}; got {seed!r}: {v!r}")
        out[int(seed)] = {"runs": runs, "complete_episodes": n}
    return out


def load(path=None) -> Exclusions:
    """Read and validate an exclusions file (default analysis/study/exclusions.json)."""
    p = Path(path) if path else DEFAULT_PATH
    raw = p.read_bytes()
    doc = json.loads(raw)
    if not isinstance(doc, dict) or not isinstance(doc.get("exclusions"), list):
        raise ValueError(f'{p}: expected {{"exclusions": [...]}}')
    entries = tuple(_validate(i, e) for i, e in enumerate(doc["exclusions"]))
    try:
        shown = str(p.resolve().relative_to(ROOT))
    except ValueError:
        shown = str(p)
    return Exclusions(
        entries, shown, hashlib.sha256(raw).hexdigest(), _scanned(p, doc.get("a2_scanned_seeds"))
    )


def check_a2_scanned(excl: Exclusions, episodes_by_seed: dict, runs) -> None:
    """Raise ValueError unless rule A2 scanned every seed in `episodes_by_seed` ({seed: episodes
    evaluated, including those run_eval dropped}) with at least that many complete episodes.
    PREREG A2 applies the rule to seeds 1, 2 and 3; without this an unscanned seed (seed 3 when
    it lands) would keep its zero-call blocks. `runs`: the analysed folders, for the fix."""
    fix = f'make a2 RUN="{" ".join(str(r) for r in runs)}" and commit {excl.path}'
    seeds = sorted(int(s) for s in episodes_by_seed)
    if excl.a2_scanned is None:
        raise ValueError(
            f"{excl.path} has no a2_scanned_seeds record (written before make a2 "
            f"recorded the seeds it scanned), so rule A2 cannot be shown to cover "
            f"seeds {seeds}: run {fix}"
        )
    missing = [s for s in seeds if s not in excl.a2_scanned]
    if missing:
        raise ValueError(
            f"rule A2 (zero-call blocks) was never scanned for seed "
            f"{', '.join(map(str, missing))} ({excl.path} records seeds "
            f"{sorted(excl.a2_scanned)}), so its zero-call blocks would stay in: "
            f"run {fix}"
        )
    for s in seeds:
        n, rec = int(episodes_by_seed[s]), excl.a2_scanned[s]
        if n > rec["complete_episodes"]:
            raise ValueError(
                f"seed {s} has {n} evaluated episodes but rule A2 scanned "
                f"{rec['complete_episodes']} (in {', '.join(rec['runs'])}): "
                f"episodes were added since; run {fix}"
            )


def check_gold_writes(excl: Exclusions, record: dict | None) -> None:
    """Raise ValueError if the CSVs (eval/exclusions.json `record`; None = no record, i.e. no
    gold_write exclusions) were evaluated under other gold_write entries than `excl`."""
    had = [e for e in (record or {}).get("exclusions", []) if e.get("scope") == "gold_write"]
    if had != excl.gold_write_entries:
        raise ValueError(
            f"eval/ was built with gold_write exclusions {had}, but {excl.path} "
            f"lists {excl.gold_write_entries}: run make eval again"
        )


def apply_gold_drops(effective: list, drops: frozenset, where: str = "task") -> list:
    """The effective gold writes ([{"name", ...}], gold order) minus Exclusions.gold_drops:
    (tool, None) removes every write of tool, (tool, i) the write at position i, which must be
    a call of tool. `where` names the task in errors."""
    whole = {tool for tool, i in drops if i is None}
    one = {}
    for tool, i in drops:
        if i is None:
            continue
        if i >= len(effective):
            raise ValueError(
                f"gold_write exclusion of {tool} at gold_index {i}: {where} has "
                f"{len(effective)} effective gold writes"
            )
        if effective[i]["name"] != tool:
            raise ValueError(
                f"gold_write exclusion at gold_index {i}: gold write {i} of {where} "
                f"is {effective[i]['name']}, not {tool}"
            )
        one[i] = tool
    return [w for i, w in enumerate(effective) if w["name"] not in whole and i not in one]


def filter_episodes(df, excl: Exclusions):
    """(kept rows, dropped episode_ids) of an episodes table under the episode-level entries."""
    import numpy as np

    mask = np.asarray(
        [
            excl.drops_episode(d, t, s) is not None
            for d, t, s in zip(df["domain"], df["task"], df["seed"])
        ],
        dtype=bool,
    )
    return df[~mask], list(df.loc[mask, "episode_id"])
