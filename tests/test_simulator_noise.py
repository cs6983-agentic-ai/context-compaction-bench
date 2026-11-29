"""analysis/study/simulator_noise.py (T27) and harness/vllm_log.py (fp4-35k.33)."""
import json
from pathlib import Path

import pytest

from analysis.study import numbers as nb
from analysis.study import simulator_noise as sn
from harness import vllm_log
from tests.test_first_turn import CONDS, block, write_episode

ROOT = Path(__file__).resolve().parents[1]
A40_LOG = ROOT / "results/2026-11-24-core-qwen3.5-9b/logs/24488165_0/vllm.log"
GH200_LOG = ROOT / "results/2026-11-25-core-qwen3.5-9b-seed2/logs/3678714_0/vllm.log"


@pytest.mark.skipif(not (A40_LOG.exists() and GH200_LOG.exists()), reason="committed logs absent")
def test_engine_settings_from_the_committed_a40_and_gh200_logs():
    a40, gh = vllm_log.from_file(A40_LOG), vllm_log.from_file(GH200_LOG)
    assert set(a40) == set(gh) == set(vllm_log.KEYS)
    # what the GPU decides and the serve command does not pin
    assert (a40["max_num_batched_tokens"], gh["max_num_batched_tokens"]) == (2048, 8192)
    assert a40["max_num_batched_tokens_from"] == "compile_ranges_endpoints"   # no scheduler line
    assert gh["max_num_batched_tokens_from"] == "scheduler"
    assert (a40["max_decode_cudagraph_capture_requests"],
            gh["max_decode_cudagraph_capture_requests"]) == (256, 512)
    assert (a40["kv_cache_tokens"], gh["kv_cache_tokens"]) == (625_952, 1_815_387)
    assert gh["max_concurrency"] == 44.32 and gh["kv_cache_memory_gib"] == 66.09
    # what the serve command pins is the same on both
    for k in ("vllm_version", "seed", "max_seq_len", "enable_prefix_caching",
              "enable_chunked_prefill", "dtype", "attention_backend", "cudagraph_mode"):
        assert a40[k] == gh[k], k
    assert gh["seed"] == 0 and gh["max_seq_len"] == 40960 and gh["vllm_version"] == "0.34.0"
    assert gh["cudagraph_capture_sizes"][-1] == 512


def test_engine_settings_of_a_log_without_engine_lines_are_all_none():
    out = vllm_log.engine_settings("serve\nQwen/Qwen3-8B\n")
    assert set(out) == set(vllm_log.KEYS) and all(v is None for v in out.values())


def test_block_shares_cross_check_tables_and_macros(tmp_path):
    run = tmp_path / "run"
    block(run, "retail", "1", 1)                                          # all the same
    block(run, "retail", "2", 1, {("L3", 0.5): "Hello, I want to cancel."})   # differs
    block(run, "airline", "3", 1, {("L0", 1.0): "Hi.", ("L1", 0.3): "Hey."})  # differs
    write_episode(run, "retail", "4", 1, "L0", 1.0, "Hi.")                # incomplete block
    (run / "logs" / "j1").mkdir(parents=True)
    GH200 = (GH200_LOG.read_text(errors="replace") if GH200_LOG.exists() else "")
    (run / "logs" / "j1" / "vllm.log").write_text(GH200[:200_000])
    (run / "logs" / "j1" / "server.json").write_text(json.dumps({"gpu": "NVIDIA GH200 120GB"}))
    other = tmp_path / "a40"                                              # same ids, another GPU
    block(other, "retail", "1", 1, {("L2", 0.7): "Something else."})
    doc = sn.run([run], [1], n_conds=len(CONDS), cross_checks=[], log=lambda *_: None)
    b = doc["blocks"][0]
    assert (b["blocks"], b["differ"], b["incomplete_blocks"]) == (3, 2, 1)
    assert b["by_domain"] == {"airline": {"blocks": 1, "differ": 1},
                              "retail": {"blocks": 2, "differ": 1}}
    assert b["distinct_messages"] == {"1": 1, "2": 1, "3": 1}
    c = sn.cross_check(sn.first_messages(run), sn.first_messages(other))
    assert (c["episodes"], c["same"]) == (13, 12)
    doc["cross_checks"] = [{"reference": "run", "other": "a40", **c}]
    m = sn.macros(doc)
    assert m["FirstUserMsgDiffersSeedOne"].value == "2"
    assert m["FirstUserMsgBlocksSeedOne"].value == "3"
    assert m["FirstUserMsgDiffersShareSeedOne"].value == "66.7"
    assert m["FirstUserMsgDiffersSeedThree"].value == nb.NA      # seed 3 not analysed
    assert (m["FirstUserMsgCrossGPUSame"].value, m["FirstUserMsgCrossGPUEpisodes"].value) == \
        ("12", "13")
    if GH200:
        assert m["EngineBatchedTokens"].value == "8{,}192"
        assert m["EngineKVCacheTokens"].value == "1{,}815{,}387"
    assert m["CrossGPUBatchedTokens"].value == nb.NA
    files = sn.write(doc, tmp_path / "out", tmp_path / "out" / "tables")
    names = {p.name for p in files}
    assert {"simulator_noise.json", "T27_simulator_noise.csv", "T27_engine_settings.md"} <= names
    assert sn.status(doc)["blocks"] == [{"seed": 1, "blocks": 3, "differ": 2}]


def test_macros_without_a_document_are_na_and_prefixed():
    m = sn.macros(None, "KeepAtwo")
    assert m and all(k.startswith("KeepAtwo") and v.value == nb.NA for k, v in m.items())
    assert sn.write(None, "x", "y") == [] and sn.status(None) == "skipped"


def test_skipped_with_a_reason_when_there_are_no_episode_files(tmp_path):
    (tmp_path / "run" / "eval").mkdir(parents=True)        # CSVs only, no episodes/
    said = []
    assert sn.run([tmp_path / "run"], [1], cross_checks=[], log=said.append) is None
    assert said and said[0].startswith("skip T27")
