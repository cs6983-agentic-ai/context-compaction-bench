"""PREREG A5 manifest (critique R1): the core tier's airline half at max_steps 88, seeds 4-6,
otherwise identical to the core manifest, so its step-44 re-score is comparable to seeds 1-3."""

import json
import pathlib

import pytest

pytest.importorskip("tau2")

from harness import sweep  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
CAP88 = ROOT / "manifests" / "airline-cap88-qwen3.5-9b.json"
CORE = ROOT / "manifests" / "core-qwen3.5-9b.json"
VARIED = {"name", "description", "max_steps", "domains", "seeds"}


def test_cap88_differs_from_core_only_in_cap_domain_and_seeds():
    cap, core = json.loads(CAP88.read_text()), json.loads(CORE.read_text())
    assert set(cap) == set(core)
    assert {k: v for k, v in cap.items() if k not in VARIED} == {
        k: v for k, v in core.items() if k not in VARIED
    }
    assert cap["name"] == CAP88.stem
    assert (cap["max_steps"], cap["domains"], cap["seeds"]) == (88, {"airline": "all"}, [4, 5, 6])
    assert core["domains"]["airline"] == "all" and not set(cap["seeds"]) & set(core["seeds"])


def test_cap88_expands_to_1014_new_airline_episodes_at_88_steps(tmp_path):
    m = sweep.load_manifest(CAP88)
    specs = sweep.expand(m)
    assert len(specs) == 26 * 13 * 3 == 1014 == len({s["id"] for s in specs})
    assert {s["domain"] for s in specs} == {"airline"}
    assert [len(sweep.select(specs, seeds=[s])) for s in (4, 5, 6)] == [338] * 3
    core_ids = {s["id"] for s in sweep.expand(sweep.load_manifest(CORE))}
    assert not {s["id"] for s in specs} & core_ids  # result folders never collide
    assert {sweep.run_config(m, s, tmp_path).max_steps for s in specs} == {88}


def test_cap88_passes_the_sweep_guard():
    """Same preflight report and frozen budgets file as the core run: the sweep will start (the
    budgets file's own cap stays 44; the manifest's max_steps overrides it per episode,
    tests/test_episode_budgets.py)."""
    m = sweep.load_manifest(CAP88)
    assert sweep.guard(m, sweep.expand(m))["budgets"]["max_steps"] == 44
