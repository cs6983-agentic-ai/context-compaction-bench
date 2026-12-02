"""History token counts in the agent model's chat format (spec §6.2, FP2 §2.4).

`configure(spec, family)` selects the tokenizer once per process:
  "cl100k"                  tiktoken cl100k_base (the default; tests and laptop runs)
  "<path>/tokenizer.json"   a local Hugging Face tokenizer file
  "hf:<repo>@<sha>"         tokenizer.json of <repo> at commit <sha>, from the HF cache
                            (on Delta: download on the login node, then HF_HUB_OFFLINE=1)
`family` picks how a message is rendered before it is tokenized, exactly as the model's
chat template renders it inside a conversation:
  "qwen3"    Qwen3 template: tool calls as JSON inside <tool_call> tags
  "qwen3.5"  Qwen3.5 template: tool calls as <function=...><parameter=...> XML; content trimmed
Consecutive tool results share one `<|im_start|>user` block, as in both templates. A tool
message's `name` is never rendered by either template, so it is not counted.

Scope is the caller's: pass history only (preload, dialogue), never the pinned system prompt.
Known gap: the Qwen3.5 template prefixes assistant turns after the last user turn with an
empty `<think>` block (4 tokens each); per-message counting omits it. The calibration
test bounds the total error at 1%.
"""

import functools
import hashlib
import json
import os

FAMILIES = ("qwen3", "qwen3.5")
DEFAULT_SPEC = "cl100k"
DEFAULT_FAMILY = "qwen3.5"
# Revisions downloaded to Delta on 2026-11-20 (docs/setup/delta.md §5); also valid as specs.
PINNED = {
    "qwen3.5-9b": "hf:Qwen/Qwen3.5-9B@c202236235762e1c871ad0ccb60c8ee5ba337b9a",
    "qwen3-8b": "hf:Qwen/Qwen3-8B@b968826d9c46dd6066d109eabc6255188de91218",
}

# The active tokenizer. Never mutated: configure() builds a new dict and rebinds the name
# (one atomic store), so a thread counting tokens never sees it empty or half filled.
_state: dict = {}


def _infer_family(spec: str) -> str:
    s = spec.lower()
    if "qwen3.5" in s:
        return "qwen3.5"
    if "qwen3" in s:
        return "qwen3"
    raise ValueError(f"cannot infer the chat family from {spec!r}; pass family=")


def _hf_tokenizer_path(spec: str) -> str:
    """'hf:<repo>@<sha>' -> local path of tokenizer.json (cache, or download unless offline)."""
    body = spec[len("hf:") :]
    repo, sep, rev = body.partition("@")
    if not sep or len(rev) != 40:
        raise ValueError(f"{spec!r}: pin the full 40-character commit, hf:<repo>@<sha>")
    from huggingface_hub import hf_hub_download

    return hf_hub_download(repo_id=repo, filename="tokenizer.json", revision=rev)


def configure(spec: str, family: str | None = None) -> None:
    """Select the tokenizer and chat family used by every count in this process."""
    global _state
    spec = PINNED.get(spec, spec)
    if family is not None and family not in FAMILIES:
        raise ValueError(f"family must be one of {FAMILIES}, got {family!r}")
    cur = _state
    if cur and cur["spec"] == spec and (family is None or cur["family"] == family):
        return
    if spec == "cl100k":
        import tiktoken

        enc = tiktoken.get_encoding("cl100k_base")
        h = hashlib.sha256()
        for tok, _rank in sorted(enc._mergeable_ranks.items(), key=lambda kv: kv[1]):
            h.update(tok + b"\n")

        def encode_len(text: str) -> int:
            return len(enc.encode(text, disallowed_special=()))

        sha, fam = h.hexdigest(), family or DEFAULT_FAMILY
    else:
        path = _hf_tokenizer_path(spec) if spec.startswith("hf:") else spec
        if not os.path.isfile(path):
            raise FileNotFoundError(f"tokenizer file not found: {path}")
        from tokenizers import Tokenizer

        tok = Tokenizer.from_file(path)
        with open(path, "rb") as f:
            sha = hashlib.sha256(f.read()).hexdigest()

        def encode_len(text: str) -> int:
            return len(tok.encode(text, add_special_tokens=False).ids)

        fam = family or _infer_family(spec)
    _state = {
        "spec": spec,
        "family": fam,
        "sha": sha,
        "encode_len": functools.lru_cache(maxsize=200_000)(encode_len),
    }


def reset() -> None:
    """Forget the configured tokenizer (tests); the next count uses the default."""
    global _state
    _state = {}


def slug(spec: str) -> str:
    """Short name for file names: 'hf:Qwen/Qwen3.5-9B@<sha>' -> 'qwen3.5-9b'."""
    for name, pinned in PINNED.items():
        if spec in (name, pinned):
            return name
    if spec.startswith("hf:"):
        return spec[3:].split("@")[0].split("/")[-1].lower()
    return (
        os.path.basename(os.path.dirname(os.path.abspath(spec))).lower()
        if spec.endswith(".json")
        else spec
    )


def _ensure() -> dict:
    s = _state
    if not s:
        configure(DEFAULT_SPEC)
        s = _state
    return s


def current() -> dict:
    """{'spec', 'family', 'sha256'} of the active tokenizer (for trace and budget headers)."""
    s = _ensure()
    return {"spec": s["spec"], "family": s["family"], "sha256": s["sha"]}


def tokenizer_sha256() -> str:
    return _ensure()["sha"]


def count_text(s: str) -> int:
    """Tokens in a bare string (no chat wrapping), e.g. a summary body."""
    return _ensure()["encode_len"](s or "")


# --------------------------------------------------------------------------- #
# Rendering: one message as the chat template renders it inside a conversation
# --------------------------------------------------------------------------- #
def _content(m: dict) -> str:
    c = m.get("content")
    return c if isinstance(c, str) else ""


def _arguments(fn: dict):
    """vLLM parses OpenAI-style JSON-string arguments into a dict before templating."""
    a = fn.get("arguments")
    if isinstance(a, str):
        try:
            return json.loads(a) if a.strip() else {}
        except json.JSONDecodeError:
            return a
    return a if a is not None else {}


def _tojson(x) -> str:
    return json.dumps(x, ensure_ascii=False)  # transformers' tojson filter defaults


def _tool_calls_qwen3(m: dict, content: str) -> str:
    out = []
    for i, tc in enumerate(m.get("tool_calls") or []):
        fn = tc.get("function", tc)
        if (i == 0 and content) or i > 0:
            out.append("\n")
        args = _arguments(fn)
        out.append(
            '<tool_call>\n{"name": "'
            + fn.get("name", "")
            + '", "arguments": '
            + (args if isinstance(args, str) else _tojson(args))
            + "}\n</tool_call>"
        )
    return "".join(out)


def _tool_calls_qwen35(m: dict, content: str) -> str:
    out = []
    for i, tc in enumerate(m.get("tool_calls") or []):
        fn = tc.get("function", tc)
        name = fn.get("name", "")
        if i == 0:
            out.append(
                ("\n\n" if content.strip() else "") + "<tool_call>\n<function=" + name + ">\n"
            )
        else:
            out.append("\n<tool_call>\n<function=" + name + ">\n")
        args = _arguments(fn)
        if isinstance(args, dict):
            for k, v in args.items():
                val = _tojson(v) if isinstance(v, (dict, list)) else str(v)
                out.append("<parameter=" + k + ">\n" + val + "\n</parameter>\n")
        out.append("</function>\n</tool_call>")
    return "".join(out)


def render_message(m: dict, prev_role: str | None, next_role: str | None, family: str) -> str:
    """Text of message `m` inside a conversation, given its neighbours' roles."""
    role = m.get("role")
    content = _content(m)
    if family == "qwen3.5":
        content = content.strip()
    if role == "tool":
        head = "" if prev_role == "tool" else "<|im_start|>user"
        tail = "" if next_role == "tool" else "<|im_end|>\n"
        return head + "\n<tool_response>\n" + content + "\n</tool_response>" + tail
    if role == "assistant":
        calls = (
            _tool_calls_qwen35(m, content) if family == "qwen3.5" else _tool_calls_qwen3(m, content)
        )
        return "<|im_start|>assistant\n" + content + calls + "<|im_end|>\n"
    # user, or a non-leading system message
    return "<|im_start|>" + str(role) + "\n" + content + "<|im_end|>\n"


def render(messages: list[dict], family: str | None = None) -> list[str]:
    fam = family or _ensure()["family"]
    roles = [m.get("role") for m in messages]
    return [
        render_message(
            m, roles[i - 1] if i > 0 else None, roles[i + 1] if i + 1 < len(roles) else None, fam
        )
        for i, m in enumerate(messages)
    ]


def count_tokens(messages: list[dict]) -> int:
    """History tokens of `messages` in the configured model's chat format."""
    if not messages:
        return 0
    enc = _ensure()["encode_len"]
    return sum(enc(s) for s in render(messages))


def fetch(names=tuple(PINNED)) -> None:
    """Download the pinned tokenizer.json files into the HF cache (login node / laptop)."""
    for name in names:
        print(name, "->", _hf_tokenizer_path(PINNED[name]))


if __name__ == "__main__":
    import sys

    if sys.argv[1:2] != ["fetch"]:
        sys.exit("usage: python -m harness.tokens fetch [qwen3.5-9b] [qwen3-8b]")
    fetch(sys.argv[2:] or tuple(PINNED))
