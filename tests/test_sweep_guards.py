"""The sweep refuses to start (spec §6.5, §6.8): preflight, frozen budgets, served model."""
import json
import pathlib

import pytest

pytest.importorskip("tau2")

from harness import sweep  # noqa: E402
from harness.config import TAU2_SHA  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
CORE = ROOT / "manifests" / "core-qwen3.5-9b.json"


@pytest.fixture
def manifest(tmp_path):
    """core-qwen3.5-9b with a passing preflight report in tmp_path."""
    pre = tmp_path / "preflight.json"
    pre.write_text(json.dumps({"ok": True, "tau2_sha": TAU2_SHA, "tokenizer": "qwen3.5-9b"}))
    m = sweep.load_manifest(CORE)
    m["preflight"] = str(pre)
    return m


def specs_of(m):
    return sweep.expand(m)


def test_core_budgets_match(manifest):
    h = sweep.check_budgets(manifest, specs_of(manifest))
    assert h["model_slug"] == "qwen3.5-9b"


def test_budgets_sha_mismatch_refuses(manifest):
    manifest["budgets_sha256"] = "0" * 64
    with pytest.raises(SystemExit, match="frozen"):
        sweep.check_budgets(manifest, specs_of(manifest))


def test_budgets_tokenizer_mismatch_refuses(manifest):
    manifest["tokenizer"] = "qwen3-8b"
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
    ids = lambda base: ["qwen3.5-9b"]  # noqa: E731
    assert sweep.check_server("http://h/v1", "hosted_vllm/qwen3.5-9b", ids) == ["qwen3.5-9b"]
    with pytest.raises(SystemExit, match="not 'qwen3-8b'"):
        sweep.check_server("http://h/v1", "hosted_vllm/qwen3-8b", ids)

    def down(base):
        raise ConnectionRefusedError("refused")
    with pytest.raises(SystemExit, match="not reachable"):
        sweep.check_server("http://h/v1", "hosted_vllm/qwen3.5-9b", down)


def test_check_revision(manifest):
    good = {"hf_repo": "Qwen/Qwen3.5-9B", "revision": manifest["agent"]["revision"]}
    sweep.check_revision(manifest, good)
    sweep.check_revision(manifest, None)
    with pytest.raises(SystemExit, match="revision"):
        sweep.check_revision(manifest, {**good, "revision": "f" * 40})
    with pytest.raises(SystemExit, match="Qwen3-8B"):
        sweep.check_revision(manifest, {**good, "hf_repo": "Qwen/Qwen3-8B"})


def test_guard_passes_and_checks_both_endpoints(manifest):
    seen = []
    out = sweep.guard(manifest, specs_of(manifest), api_base="http://a/v1",
                      user_api_base="http://u/v1",
                      list_models=lambda base: seen.append(base) or ["qwen3.5-9b"])
    assert seen == ["http://a/v1", "http://u/v1"]
    assert out["preflight"]["ok"] and out["budgets"]["model_slug"] == "qwen3.5-9b"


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
    assert out["budgets"]["model_slug"] == "qwen3.5-9b"


# --------------------------------------------------------------------------- #
# server_responds: the hung-server health check (fp4-1ey.8 risk)
# --------------------------------------------------------------------------- #
import socket  # noqa: E402
import threading  # noqa: E402
from http.server import BaseHTTPRequestHandler, HTTPServer  # noqa: E402


@pytest.fixture
def chat_server():
    state = {"code": 200, "sleep": 0.0, "bodies": []}

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            state["bodies"].append(json.loads(self.rfile.read(int(self.headers["content-length"]))))
            threading.Event().wait(state["sleep"])
            body = b'{"choices": [{"message": {"content": "p"}}]}'
            try:
                self.send_response(state["code"])
                self.send_header("content-length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            except OSError:
                pass

        def log_message(self, *a):
            pass

    srv = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    state["base"] = f"http://127.0.0.1:{srv.server_port}/v1"
    yield state
    srv.shutdown()
    srv.server_close()


def test_server_responds(chat_server):
    assert sweep.server_responds(chat_server["base"], "hosted_vllm/qwen3.5-9b", timeout=2)
    sent = chat_server["bodies"][0]
    assert sent["model"] == "qwen3.5-9b" and sent["max_tokens"] == 1


def test_server_that_errors_or_hangs_does_not_respond(chat_server):
    chat_server["code"] = 500
    assert not sweep.server_responds(chat_server["base"], "hosted_vllm/m", timeout=2)
    chat_server["code"], chat_server["sleep"] = 200, 1.5
    assert not sweep.server_responds(chat_server["base"], "hosted_vllm/m", timeout=0.3)


def test_refused_connection_does_not_respond():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    assert not sweep.server_responds(f"http://127.0.0.1:{port}/v1", "hosted_vllm/m", timeout=2)
