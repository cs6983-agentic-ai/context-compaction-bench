"""The sweep refuses to start (spec §6.5, §6.8): preflight, frozen budgets, served model."""
import json
import pathlib

import pytest

pytest.importorskip("tau2")

from harness import sweep  # noqa: E402
from harness.config import TAU2_SHA  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
CORE = ROOT / "manifests" / "core-qwen3-8b.json"


@pytest.fixture
def manifest(tmp_path):
    """core-qwen3-8b with a passing preflight report in tmp_path."""
    pre = tmp_path / "preflight.json"
    pre.write_text(json.dumps({"ok": True, "tau2_sha": TAU2_SHA, "tokenizer": "qwen3-8b"}))
    m = sweep.load_manifest(CORE)
    m["preflight"] = str(pre)
    return m


def specs_of(m):
    return sweep.expand(m)


def test_core_budgets_match(manifest):
    h = sweep.check_budgets(manifest, specs_of(manifest))
    assert h["model_slug"] == "qwen3-8b"


def test_budgets_sha_mismatch_refuses(manifest):
    manifest["budgets_sha256"] = "0" * 64
    with pytest.raises(SystemExit, match="frozen"):
        sweep.check_budgets(manifest, specs_of(manifest))


def test_budgets_tokenizer_mismatch_refuses(manifest):
    manifest["tokenizer"] = "qwen3.5-9b"
    with pytest.raises(SystemExit, match="tokenizer"):
        sweep.check_budgets(manifest, specs_of(manifest))


def test_budgets_missing_task_refuses(manifest, tmp_path):
    b = json.loads((ROOT / manifest["budgets"]).read_text())
    del b["tasks"]["retail"]["5"]
    path = tmp_path / "b.json"
    path.write_text(json.dumps(b))
    manifest["budgets"], manifest["budgets_sha256"] = str(path), sweep.sha256_file(path)
    with pytest.raises(SystemExit, match="retail 5"):
        sweep.check_budgets(manifest, specs_of(manifest))


def test_r_without_a_frozen_target_refuses(manifest):
    manifest["conditions"] = [{"policy": "L1", "r": [0.4]}]
    with pytest.raises(SystemExit, match="0.4"):
        sweep.check_budgets(manifest, specs_of(manifest))


def test_check_server():
    ids = lambda base: ["qwen3-8b"]  # noqa: E731
    assert sweep.check_server("http://h/v1", "hosted_vllm/qwen3-8b", ids) == ["qwen3-8b"]
    with pytest.raises(SystemExit, match="not 'qwen3.5-9b'"):
        sweep.check_server("http://h/v1", "hosted_vllm/qwen3.5-9b", ids)

    def down(base):
        raise ConnectionRefusedError("refused")
    with pytest.raises(SystemExit, match="not reachable"):
        sweep.check_server("http://h/v1", "hosted_vllm/qwen3-8b", down)


def test_check_revision(manifest):
    good = {"hf_repo": "Qwen/Qwen3-8B", "revision": manifest["agent"]["revision"]}
    sweep.check_revision(manifest, good)
    sweep.check_revision(manifest, None)
    with pytest.raises(SystemExit, match="revision"):
        sweep.check_revision(manifest, {**good, "revision": "f" * 40})
    with pytest.raises(SystemExit, match="Qwen3.5"):
        sweep.check_revision(manifest, {**good, "hf_repo": "Qwen/Qwen3.5-9B"})


def test_guard_passes_and_checks_both_endpoints(manifest):
    seen = []
    out = sweep.guard(manifest, specs_of(manifest), api_base="http://a/v1",
                      user_api_base="http://u/v1",
                      list_models=lambda base: seen.append(base) or ["qwen3-8b"])
    assert seen == ["http://a/v1", "http://u/v1"]
    assert out["preflight"]["ok"] and out["budgets"]["model_slug"] == "qwen3-8b"


def test_guard_refuses_without_preflight(manifest, tmp_path):
    manifest["preflight"] = str(tmp_path / "missing.json")
    with pytest.raises(SystemExit, match="not found"):
        sweep.guard(manifest, specs_of(manifest))


def test_guard_refuses_a_preflight_for_another_tokenizer(manifest):
    pathlib.Path(manifest["preflight"]).write_text(
        json.dumps({"ok": True, "tau2_sha": TAU2_SHA, "tokenizer": "cl100k"}))
    with pytest.raises(SystemExit, match="tokenizer"):
        sweep.guard(manifest, specs_of(manifest))


def test_guard_with_model_override_skips_the_revision_check(manifest):
    out = sweep.guard(manifest, specs_of(manifest), api_base="http://a/v1",
                      models=("hosted_vllm/qwen2.5:7b", "hosted_vllm/qwen2.5:7b"),
                      server={"hf_repo": "other", "revision": "x"},
                      list_models=lambda base: ["qwen2.5:7b"])
    assert out["budgets"]["model_slug"] == "qwen3-8b"
