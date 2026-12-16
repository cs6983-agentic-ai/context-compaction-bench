"""History token counting (spec §6.2): tokenizer selection and chat-format rendering."""

import hashlib
import json
import pathlib

import pytest

from harness import tokens
from harness.tokens import count_tokens

FIXTURES = pathlib.Path(__file__).parent / "fixtures" / "chat_templates"


@pytest.fixture(autouse=True)
def _default_tokenizer():
    tokens.reset()
    yield
    tokens.reset()


def call(cid, name, args, content=None):
    return {
        "role": "assistant",
        "content": content,
        "tool_calls": [
            {
                "id": cid,
                "type": "function",
                "function": {"name": name, "arguments": json.dumps(args)},
            }
        ],
    }


# A history with every rendering case: preload calls, greeting, padded user text, text plus
# two parallel calls (nested, list, bool, float, None arguments), an empty result, unicode.
HISTORY = [
    call("p1", "get_user_details", {"user_id": "yusuf_rossi_9620"}),
    {
        "role": "tool",
        "tool_call_id": "p1",
        "name": "get_user_details",
        "content": '{"user_id": "yusuf_rossi_9620", "orders": ["#W2378156"]}',
    },
    {
        "role": "assistant",
        "content": "Hi, thank you for calling our support line. How can I help you today?",
    },
    {"role": "user", "content": "  I want to exchange my keyboard – café edition.  "},
    {
        "role": "assistant",
        "content": "Let me check both.",
        "tool_calls": [
            {
                "id": "c1",
                "type": "function",
                "function": {
                    "name": "get_order_details",
                    "arguments": json.dumps({"order_id": "#W2378156"}),
                },
            },
            {
                "id": "c2",
                "type": "function",
                "function": {
                    "name": "exchange_delivered_order_items",
                    "arguments": json.dumps(
                        {
                            "order_id": "#W1",
                            "item_ids": ["1", "2"],
                            "options": {"a": 1},
                            "flag": True,
                            "n": 2.5,
                            "x": None,
                        }
                    ),
                },
            },
        ],
    },
    {
        "role": "tool",
        "tool_call_id": "c1",
        "name": "get_order_details",
        "content": '{"status": "delivered"}\n',
    },
    {
        "role": "tool",
        "tool_call_id": "c2",
        "name": "exchange_delivered_order_items",
        "content": "Error: not found",
    },
    call("c3", "think", {}, content=""),
    {"role": "tool", "tool_call_id": "c3", "name": "think", "content": ""},
    {"role": "user", "content": "thanks"},
]


def test_empty_history_is_zero():
    assert count_tokens([]) == 0


def test_counts_grow_with_content():
    short = [{"role": "user", "content": "hi"}]
    long = [{"role": "user", "content": "hello " * 100}]
    assert count_tokens(long) > count_tokens(short) > 0


def test_counts_tool_calls_and_results():
    msgs = HISTORY[:2]
    assert count_tokens(msgs) > count_tokens(msgs[1:]) > 0


def test_default_is_cl100k_and_counts_the_chat_wrapper():
    assert tokens.current()["spec"] == "cl100k"
    assert count_tokens([{"role": "user", "content": "hi"}]) == tokens.count_text(
        "<|im_start|>user\nhi<|im_end|>\n"
    )


def test_tool_message_name_is_not_counted():
    a = {"role": "tool", "tool_call_id": "c1", "name": "get_order_details", "content": "x"}
    b = dict(a, name="a_much_longer_tool_name_that_would_cost_tokens")
    assert count_tokens([a]) == count_tokens([b])


def test_consecutive_tool_results_share_one_user_block():
    one, two, three = HISTORY[4:7]
    joined = "".join(tokens.render([one, two, three], family="qwen3"))
    assert joined.count("<|im_start|>user") == 1 and joined.count("<|im_end|>") == 2


def test_sha_identifies_the_tokenizer():
    a = tokens.tokenizer_sha256()
    assert len(a) == 64 and a == tokens.tokenizer_sha256()


def test_hf_spec_must_pin_a_full_commit():
    with pytest.raises(ValueError, match="40-character"):
        tokens.configure("hf:Qwen/Qwen3.5-9B@main")


def test_unknown_family_is_rejected():
    with pytest.raises(ValueError, match="family"):
        tokens.configure("cl100k", family="llama")


def _tiny_tokenizer(path: pathlib.Path) -> pathlib.Path:
    """A word-level tokenizer that knows the ChatML markers (no download)."""
    from tokenizers import Tokenizer, models, pre_tokenizers

    tok = Tokenizer(models.WordLevel({"[UNK]": 0, "hi": 1, "user": 2}, unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    tok.add_special_tokens(["<|im_start|>", "<|im_end|>"])
    path.parent.mkdir(parents=True, exist_ok=True)
    tok.save(str(path))
    return path


def test_local_tokenizer_file(tmp_path):
    path = _tiny_tokenizer(tmp_path / "qwen3.5-tiny" / "tokenizer.json")
    tokens.configure(str(path))  # family inferred from the path
    assert tokens.current()["family"] == "qwen3.5"
    assert tokens.tokenizer_sha256() == hashlib.sha256(path.read_bytes()).hexdigest()
    # <|im_start|> user hi <|im_end|> = 4 tokens; the trailing newline is whitespace
    assert count_tokens([{"role": "user", "content": "hi"}]) == 4


def test_hf_spec_loads_the_pinned_revision(tmp_path, monkeypatch):
    import huggingface_hub

    path = _tiny_tokenizer(tmp_path / "tokenizer.json")
    seen = {}

    def fake_download(repo_id, filename, revision):
        seen.update(repo_id=repo_id, filename=filename, revision=revision)
        return str(path)

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", fake_download)
    tokens.configure("qwen3-8b")
    assert seen == {
        "repo_id": "Qwen/Qwen3-8B",
        "filename": "tokenizer.json",
        "revision": "b968826d9c46dd6066d109eabc6255188de91218",
    }
    assert tokens.current()["family"] == "qwen3"
    assert tokens.slug(tokens.current()["spec"]) == "qwen3-8b"


def test_committed_templates_are_the_pinned_ones():
    for name, src in json.loads((FIXTURES / "sources.json").read_text()).items():
        assert hashlib.sha256((FIXTURES / name).read_bytes()).hexdigest() == src["sha256"], name


@pytest.mark.parametrize(
    "family,template", [("qwen3", "qwen3-8b.jinja"), ("qwen3.5", "qwen3.5-9b.jinja")]
)
def test_rendering_matches_the_chat_template(family, template):
    pytest.importorskip("jinja2")
    from tests.chat_template_util import render_history

    assert "".join(tokens.render(HISTORY, family=family)) == render_history(template, HISTORY)


def test_configure_swaps_the_state_atomically():
    # fp4-1ey.8 #6: configure used to clear the shared state and refill it, so a counting
    # thread could see it empty (and configure the default tokenizer) or half filled.
    # Now the new state is built in full and swapped in: a reader never sees a mixture.
    tokens.configure("cl100k", family="qwen3.5")
    held = tokens._ensure()
    snapshot = dict(held)
    tokens.configure("cl100k", family="qwen3")
    assert held == snapshot  # the state a reader holds is untouched
    assert tokens.current()["family"] == "qwen3"
    tokens.reset()
    assert held == snapshot


def test_concurrent_counts_never_see_a_missing_state():
    import sys
    import threading

    errors, stop = [], threading.Event()

    def read():
        while not stop.is_set():
            try:
                s = tokens.current()
                assert s["spec"] == "cl100k" and s["family"] in ("qwen3", "qwen3.5")
            except Exception as e:  # noqa: BLE001
                errors.append(repr(e))
                return

    tokens.configure("cl100k", family="qwen3.5")
    old = sys.getswitchinterval()
    sys.setswitchinterval(1e-6)
    readers = [threading.Thread(target=read) for _ in range(4)]
    try:
        for t in readers:
            t.start()
        for i in range(10):
            tokens.configure("cl100k", family=("qwen3", "qwen3.5")[i % 2])
    finally:
        stop.set()
        for t in readers:
            t.join()
        sys.setswitchinterval(old)
    assert errors == []
