"""Calibration (spec §6.2): our history count is within ±1% of the real chat template.

Integration: needs the pinned Qwen tokenizer.json in the Hugging Face cache (no network at
test time) and the τ² clone. Skips with a reason when the tokenizer is not cached.
  Mac:   uv run python -m harness.tokens fetch      (one-time download, ~25 MB)
  Delta: already cached by docs/setup/delta.md §5; run with HF_HUB_OFFLINE=1
Run:     uv run pytest -m integration tests/test_tokens_calibration.py -v
"""

import pytest

pytestmark = pytest.mark.integration
pytest.importorskip("tau2")
pytest.importorskip("jinja2")

from harness import budgets, tokens  # noqa: E402
from harness import tau2_adapter as t  # noqa: E402
from tests.chat_template_util import render_history  # noqa: E402

CASES = [("qwen3.5-9b", "qwen3.5-9b.jinja"), ("qwen3-8b", "qwen3-8b.jinja")]


def _cached_tokenizer(name: str) -> str:
    from huggingface_hub import hf_hub_download

    repo, rev = tokens.PINNED[name][3:].split("@")
    try:
        return hf_hub_download(
            repo_id=repo, filename="tokenizer.json", revision=rev, local_files_only=True
        )
    except Exception:
        pytest.skip(
            f"{repo}@{rev[:7]} tokenizer.json not cached; run: uv run python -m harness.tokens fetch"
        )


def _histories():
    """Retail task 0: preload + each reference trial, whole and cut mid tool loop."""
    preload = budgets._build_preload("retail", "0")
    pre = budgets.strip_idx(t.to_dicts(preload))
    out = []
    for trial in budgets.reference_trials("retail")["0"]:
        live = budgets.live_dialogue(trial, set(), drop_refetch=False)
        out.append(pre + live)
        cut = next(i for i, m in enumerate(live) if m["role"] == "tool" and i > 4)
        out.append(pre + live[: cut + 1])  # a view as the agent sees it before a call
    return out


@pytest.fixture(autouse=True)
def _reset():
    yield
    tokens.reset()


@pytest.mark.parametrize("name,template", CASES)
def test_history_count_within_one_percent_of_chat_template(name, template):
    from tokenizers import Tokenizer

    path = _cached_tokenizer(name)
    tokens.configure(name)
    tok = Tokenizer.from_file(path)
    for hist in _histories():
        ref = len(tok.encode(render_history(template, hist), add_special_tokens=False).ids)
        ours = tokens.count_tokens(hist)
        assert abs(ours - ref) <= 0.01 * ref, (name, ours, ref)
