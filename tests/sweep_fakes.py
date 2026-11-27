"""Test helpers for the sweep: a fake run_one and fake harness.trace path rules.

The fakes follow the fixed interfaces (P2 merge): run_one writes
<out>/episodes/<id>.sim.json.gz and <id>.trace.jsonl.gz and returns a summary with
episode_id, termination, retryable and reward; trace.is_complete(path) is True once the
trace has its `end` record (here: a final "end" line)."""
import pathlib
import threading

from harness import sweep


def episode_paths(out_dir, eid):
    d = pathlib.Path(out_dir) / "episodes"
    return d / f"{eid}.sim.json.gz", d / f"{eid}.trace.jsonl.gz"


def is_complete(path):
    p = pathlib.Path(path)
    return p.exists() and p.read_text().endswith("end\n")


def record_kinds(path):
    """The fake trace holds one record kind per line ("meta", "end")."""
    return pathlib.Path(path).read_text().split()


def patch_trace(monkeypatch):
    monkeypatch.setattr(sweep.trace, "episode_paths", episode_paths, raising=False)
    monkeypatch.setattr(sweep.trace, "is_complete", is_complete, raising=False)
    monkeypatch.setattr(sweep.trace, "record_kinds", record_kinds, raising=False)


class FakeRunOne:
    """Like run_one: writes both episode files and returns a summary.
    plan[id] lists the outcome of each call:
    ok | infra | timeout | raise | partial | wrong_id | interrupt."""

    def __init__(self, plan=None):
        self.plan, self.calls, self._lock = plan or {}, [], threading.Lock()

    def __call__(self, cfg):
        eid = sweep.episode_id(cfg.domain, cfg.task_id, cfg.policy, cfg.r, cfg.seed)
        with self._lock:
            self.calls.append(eid)
            n = self.calls.count(eid)
        outcomes = self.plan.get(eid, ["ok"])
        outcome = outcomes[min(n, len(outcomes)) - 1]
        if outcome == "raise":
            raise RuntimeError("user simulator crashed")
        if outcome == "interrupt":
            raise KeyboardInterrupt
        sim, tr = episode_paths(cfg.out_dir, eid)
        sim.parent.mkdir(parents=True, exist_ok=True)
        sim.write_text("{}")
        tr.write_text("meta\n" + ("" if outcome == "partial" else "end\n"))
        (sim.parent / f"{eid}.result.json").write_text("{}")     # run_one writes it too
        termination = {"infra": "infrastructure_error", "timeout": "timeout"}.get(outcome,
                                                                                  "user_stop")
        return {"episode_id": "other" if outcome == "wrong_id" else eid,
                "termination": termination, "retryable": outcome == "infra",
                "reward": 0.0 if outcome == "timeout" else 1.0}
