"""Sweep manifest (spec §2, §6.8): expansion to 3,354 episode specs, ids, order, shards.
Qwen3.5-9B also lists seed 3 (amendment A2, deviation D56): 5,031 specs."""
import json
import pathlib

import pytest

pytest.importorskip("tau2")

from harness import sweep, tokens  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
CORE = sorted((ROOT / "manifests").glob("core-*.json"))
SEEDS = {"core-qwen3-8b": [1, 2], "core-qwen3.5-9b": [1, 2, 3]}   # seed 3: A2 / D56


def write_manifest(tmp_path, **changes) -> pathlib.Path:
    m = json.loads(CORE[0].read_text())
    m.update(changes)
    p = tmp_path / "m.json"
    p.write_text(json.dumps(m))
    return p


def test_two_core_manifests_exist():
    assert [p.name for p in CORE] == ["core-qwen3-8b.json", "core-qwen3.5-9b.json"]


@pytest.mark.parametrize("path", CORE, ids=lambda p: p.stem)
def test_core_manifest_expands_to_3354_in_task_blocks(path):
    want = SEEDS[path.stem]
    specs = sweep.expand(sweep.load_manifest(path))
    assert len(specs) == 1677 * len(want) and 1677 == 13 * 129
    assert len({s["id"] for s in specs}) == len(specs)
    blocks = list(dict.fromkeys(s["block"] for s in specs))
    assert len(blocks) == 129 * len(want)
    first = specs[:13]
    assert {s["block"] for s in first} == {"airline_7_s1"}
    assert [(s["policy"], s["r"]) for s in first][:4] == [
        ("L0", 1.0), ("L1", 0.3), ("L1", 0.5), ("L1", 0.7)]
    seeds = [s["seed"] for s in specs]
    assert seeds == sorted(seeds)                         # seed 1 entirely before seed 2
    assert specs[0]["id"] == "airline_7_L0_r1.0_s1"
    assert specs[-1]["id"] == f"retail_113_L4_r0.7_s{want[-1]}"
    assert sum(s["domain"] == "airline" for s in specs) == 13 * 26 * len(want)
    assert len(sweep.select(specs, [1, 2])) == 3354


@pytest.mark.parametrize("path", CORE, ids=lambda p: p.stem)
def test_core_manifest_pins_match_the_repo(path):
    m = sweep.load_manifest(path)
    assert m["budgets_sha256"] == sweep.sha256_file(ROOT / m["budgets"])
    env = dict(line.split("=", 1) for line in
               (ROOT / "slurm" / "models" / f"{m['profile']}.env").read_text().splitlines()
               if "=" in line and not line.startswith("#"))
    for role in ("agent", "user"):
        assert m[role]["model"] == f"hosted_vllm/{env['SERVED_NAME']}"
        assert m[role]["hf_repo"] == env["HF_REPO"]
        assert tokens.PINNED[m["tokenizer"]] == f"hf:{env['HF_REPO']}@{m[role]['revision']}"
    assert m["preflight"] == f"preflight/{m['profile']}.json"
    assert m["seeds"] == SEEDS[path.stem]


def test_episode_id_format():
    assert sweep.episode_id("retail", "5", "L2", 0.5, 1) == "retail_5_L2_r0.5_s1"
    assert sweep.episode_id("airline", "7", "L0", 1, 2) == "airline_7_L0_r1.0_s2"


@pytest.mark.parametrize("conditions,msg", [
    ([{"policy": "L0", "r": [0.5]}], "L0 takes no r"),
    ([{"policy": "L5", "r": [0.5]}], "unknown policy"),
    ([{"policy": "L1"}], "needs r"),
    ([{"policy": "L1", "r": [1.0]}], "0 < r < 1"),
    ([{"policy": "L1", "r": [0.5, 0.5]}], "duplicate"),
])
def test_bad_conditions_are_rejected(tmp_path, conditions, msg):
    with pytest.raises(ValueError, match=msg):
        sweep.load_manifest(write_manifest(tmp_path, conditions=conditions))


def test_missing_keys_and_bad_seeds_are_rejected(tmp_path):
    p = write_manifest(tmp_path)
    m = json.loads(p.read_text())
    del m["budgets"]
    p.write_text(json.dumps(m))
    with pytest.raises(ValueError, match="budgets"):
        sweep.load_manifest(p)
    with pytest.raises(ValueError, match="seeds"):
        sweep.load_manifest(write_manifest(tmp_path, seeds=[1, 1]))


def test_explicit_task_lists(tmp_path):
    m = sweep.load_manifest(write_manifest(
        tmp_path, domains={"retail": ["5", 0]}, seeds=[0], conditions=[{"policy": "L0"}]))
    assert [s["id"] for s in sweep.expand(m)] == ["retail_5_L0_r1.0_s0", "retail_0_L0_r1.0_s0"]
    bad = sweep.load_manifest(write_manifest(tmp_path, domains={"retail": ["105"]}))
    with pytest.raises(ValueError, match="105"):
        sweep.expand(bad)


def test_parse_shard():
    assert sweep.parse_shard("3/10") == (3, 10)
    for text in ("10/10", "-1/4", "3", "a/b"):
        with pytest.raises(ValueError):
            sweep.parse_shard(text)


def test_shards_are_contiguous_whole_blocks():
    specs = sweep.expand(sweep.load_manifest(CORE[0]))
    seed1 = sweep.select(specs, seeds=[1])
    assert len(seed1) == 1677
    shards = [sweep.select(specs, seeds=[1], shard=(i, 10)) for i in range(10)]
    assert [s for sh in shards for s in sh] == seed1      # disjoint, in order, complete
    sizes = [len({s["block"] for s in sh}) for sh in shards]
    assert sum(sizes) == 129 and max(sizes) - min(sizes) <= 1
    for sh in shards:                                     # no block is split
        assert len(sh) % 13 == 0
    assert sweep.select(specs, seeds=[1], shard=(2, 10), limit=5) == shards[2][:5]


def test_select_rejects_seeds_outside_the_manifest():
    specs = sweep.expand(sweep.load_manifest(CORE[0]))
    with pytest.raises(ValueError, match="3"):
        sweep.select(specs, seeds=[3])
