"""harness/viewer.py on real scripted traces (spec §14 style): gold-replay episodes through
run_one with a small B (tests/test_trace_reconstruction.run_scripted), then the CLI renders
the trace with its sim. The page must show every call and round, the right row kinds per
policy, view totals equal to the logged token counts, and every gold write correct.
No LLM calls."""

import re

import pytest

pytest.importorskip("tau2")

from harness import episode, tokens, viewer  # noqa: E402
from harness.trace import episode_paths  # noqa: E402
from tests.test_trace_reconstruction import run_scripted  # noqa: E402


@pytest.fixture(autouse=True)
def _cl100k():
    tokens.reset()
    yield
    tokens.reset()


def _section(page, sid):
    return page.split(f'id="{sid}"')[1].split("</section>")[0]


def _render(monkeypatch, tmp_path, policy, B=2000, sim_flag=False):
    if policy in ("L3", "L4"):
        from harness.summarizer import FakeSummarizer

        monkeypatch.setattr(episode, "build_summarizer", lambda cfg: FakeSummarizer())
    summary, records, _ = run_scripted(monkeypatch, tmp_path, "retail", "64", policy, B)
    sim_path, trace_path = episode_paths(str(tmp_path), summary["episode_id"])
    argv = [trace_path, "-o", str(tmp_path / "page.html")] + (
        ["--sim", sim_path] if sim_flag else []
    )
    out = viewer.main(argv)
    return records, open(out, encoding="utf-8").read()


ROW_KINDS = {"L1": {"dropped"}, "L2": {"masked"}, "L3": {"summarized", "summary"}}


@pytest.mark.parametrize("policy", ["L0", "L1", "L2", "L3"])
def test_scripted_episode_page(monkeypatch, tmp_path, policy):
    records, page = _render(monkeypatch, tmp_path, policy)
    end = records[-1]
    for sid in ("episode", "sparkline", "timeline", "compactions", "writes", "records"):
        assert f'id="{sid}"' in page, sid
    header = _section(page, "episode")
    assert f"retail_64_{policy}_r0.5_s0" in header and "user_stop" in header
    assert _section(page, "timeline").count('<tr class="call') == end["model_calls"]
    # The viewer shows every compaction record; end["rounds"] counts only compacting ones.
    assert page.count('class="round"') == (
        end["rounds"] + end.get("noop_rounds", 0) + end.get("cut_rounds", 0)
    )
    if policy == "L0":
        assert end["rounds"] == 0 and "No compaction" in _section(page, "compactions")
    else:
        assert end["rounds"] >= 2
        for kind in ROW_KINDS[policy]:
            assert f'class="msg {kind}"' in page, kind
        # each view's per-message tokens add up to the manager's logged count
        totals = re.findall(r"total \(logged (\d+)\)</td><td class=\"total\">(\d+)</td>", page)
        assert len(totals) == 2 * end["rounds"]
        assert all(logged == ours for logged, ours in totals), totals
    if policy == "L3":
        assert "fake summary" in _section(page, "compactions")
    writes = _section(page, "writes")
    n_gold = writes.count('<tr class="gold"')
    assert n_gold > 0 and writes.count('class="badge correct"') == n_gold
    assert f"{n_gold} correct, 0 wrong-argument, 0 missing, 0 extra" in writes


def test_explicit_sim_flag(monkeypatch, tmp_path):
    _, page = _render(monkeypatch, tmp_path, "L1", sim_flag=True)
    assert 'class="msg dropped"' in page and 'class="badge correct"' in page


def test_trace_tokenizer_unavailable_offline_falls_back_to_cl100k():
    note = viewer.use_tokenizer("hf:nobody/no-such-model@" + "0" * 40)
    assert tokens.current()["spec"] == "cl100k" and "not available offline" in note
    assert viewer.use_tokenizer("cl100k") == "cl100k"
