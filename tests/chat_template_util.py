"""Render a committed Hugging Face chat template the way transformers/vLLM do (test helper)."""

import copy
import json
import pathlib

from jinja2.ext import loopcontrols
from jinja2.sandbox import ImmutableSandboxedEnvironment

TEMPLATES = pathlib.Path(__file__).parent / "fixtures" / "chat_templates"
SYSTEM = "You are a customer service agent."


def _tojson(x, ensure_ascii=False, indent=None, separators=None, sort_keys=False):
    return json.dumps(
        x, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys
    )


def _raise(msg):
    raise ValueError(msg)


def render_history(template_file: str, history: list[dict]) -> str:
    """Template text for [system] + history, minus the leading system block."""
    env = ImmutableSandboxedEnvironment(
        trim_blocks=True, lstrip_blocks=True, extensions=[loopcontrols]
    )
    env.filters["tojson"] = _tojson
    env.globals["raise_exception"] = _raise
    tmpl = env.from_string((TEMPLATES / template_file).read_text())
    msgs = copy.deepcopy(history)
    for m in msgs:  # vLLM parses JSON-string arguments into dicts before templating
        for tc in m.get("tool_calls") or []:
            if isinstance(tc["function"].get("arguments"), str):
                tc["function"]["arguments"] = json.loads(tc["function"]["arguments"])
    full = tmpl.render(
        messages=[{"role": "system", "content": SYSTEM}, *msgs],
        add_generation_prompt=False,
        enable_thinking=False,
    )
    head = "<|im_start|>system\n" + SYSTEM + "<|im_end|>\n"
    assert full.startswith(head), full[:200]
    return full[len(head) :]
