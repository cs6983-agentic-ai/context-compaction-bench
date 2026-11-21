"""Pilot manifests (spec §10, §13; PREREG.draft §9.1): L0 only, pilot seed 0, 10 airline +
10 retail tasks chosen by select_tasks(domain, 10, distinct_users=True), and the same
model, budgets and preflight pins as the model's core manifest."""
import json
import pathlib

import pytest

pytest.importorskip("tau2")

from harness import sweep  # noqa: E402
from harness.episode import select_tasks  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
PILOT = sorted((ROOT / "manifests").glob("pilot-*.json"))
PINS = ("profile", "agent", "user", "tokenizer", "budgets", "budgets_sha256", "preflight",
        "max_steps")


def test_one_pilot_manifest_per_candidate_model():
    assert [p.name for p in PILOT] == ["pilot-qwen3-8b.json", "pilot-qwen3.5-9b.json"]


@pytest.mark.parametrize("path", PILOT, ids=lambda p: p.stem)
def test_pilot_is_l0_seed0_on_the_prereg_tasks(path):
    m = sweep.load_manifest(path)
    assert m["name"] == path.stem
    assert m["seeds"] == [0]
    assert m["conditions"] == [{"policy": "L0"}]
    for domain in ("airline", "retail"):
        assert m["domains"][domain] == select_tasks(domain, 10, distinct_users=True)
    specs = sweep.expand(m)
    assert len(specs) == 20 == len({s["id"] for s in specs})
    assert {(s["policy"], s["r"], s["seed"]) for s in specs} == {("L0", 1.0, 0)}
    assert sum(s["domain"] == "airline" for s in specs) == 10
    assert specs[0]["id"] == "airline_7_L0_r1.0_s0"


@pytest.mark.parametrize("path", PILOT, ids=lambda p: p.stem)
def test_pilot_pins_equal_the_core_manifest(path):
    pilot = json.loads(path.read_text())
    core = json.loads((ROOT / "manifests" / path.name.replace("pilot-", "core-")).read_text())
    assert {k: pilot[k] for k in PINS} == {k: core[k] for k in PINS}
    assert 0 not in core["seeds"]                     # pilot seed never reused in the sweep


@pytest.mark.parametrize("path", PILOT, ids=lambda p: p.stem)
def test_pilot_runs_as_one_shard(path):
    specs = sweep.expand(sweep.load_manifest(path))
    assert sweep.select(specs, seeds=[0], shard=(0, 1)) == specs


@pytest.mark.parametrize("path", PILOT, ids=lambda p: p.stem)
def test_pilot_passes_the_sweep_guard(path):
    """Preflight report and frozen budgets file are the core ones: the sweep will start."""
    m = sweep.load_manifest(path)
    assert sweep.guard(m, sweep.expand(m))["budgets"]["max_steps"] == 44
