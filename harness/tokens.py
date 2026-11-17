import json
import tiktoken

_ENC = tiktoken.get_encoding("cl100k_base")  # proxy; swap to Qwen tokenizer for FP4

def _message_text(m: dict) -> str:
    parts = [m.get("role", ""), m.get("name", "") or "", m.get("content") or ""]
    for tc in m.get("tool_calls") or []:
        fn = tc.get("function", {})
        parts.append(fn.get("name", ""))
        parts.append(fn.get("arguments", "") or "")
    return "\n".join(p if isinstance(p, str) else json.dumps(p) for p in parts)

def count_tokens(messages: list[dict]) -> int:
    if not messages:
        return 0
    return sum(len(_ENC.encode(_message_text(m))) for m in messages)
