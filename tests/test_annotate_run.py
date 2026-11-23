"""Failure and simulator spot-check sheets from a run's eval CSVs (spec §6.12; FP2 §2.6, §2.7),
on the fake run of tests/run_eval_fakes.py (scripted episodes, real run_one + run_eval).
No LLM calls."""
import pytest

from analysis.annotate import annotate as an


def ep(i, policy, domain="retail", success=0):
    return {"episode_id": f"{domain}_{i}_{policy}_r0.5_s1", "domain": domain, "task": str(i),
            "seed": "1", "policy": policy, "r": "" if policy == "L0" else "0.5",
            "success": str(success), "termination": "user_stop"}


def test_failure_sample_is_even_over_policies_and_seeded():
    rows = [ep(i, p) for p in an.POLICIES for i in range(20)]
    rows += [ep(100 + i, "L3", success=1) for i in range(20)]
    s = an.sample_failures(rows, n=40, seed=5)
    assert len(s) == 40 and all(r["success"] == "0" for r in s)
    assert {p: sum(r["policy"] == p for r in s) for p in an.POLICIES} == dict.fromkeys(
        an.POLICIES, 8)
    assert [r["item_id"] for r in s] == [f"E{i:02d}" for i in range(1, 41)]
    assert s == an.sample_failures(list(reversed(rows)), n=40, seed=5)
    assert s != an.sample_failures(rows, n=40, seed=6)


def test_failure_sample_moves_shortfall_to_other_policies():
    rows = [ep(i, "L1") for i in range(30)] + [ep(100 + i, "L2") for i in range(3)]
    s = an.sample_failures(rows, n=10, seed=1)
    assert len(s) == 10
    # L2 keeps its quota of 2; the 6 missing from L0, L3, L4 go to L1 (most left)
    assert sum(r["policy"] == "L2" for r in s) == 2 and sum(r["policy"] == "L1" for r in s) == 8


def test_spotcheck_sample_is_half_per_domain():
    rows = [ep(i, p, d, success=i % 2) for d in ("airline", "retail") for p in an.POLICIES
            for i in range(6)]
    s = an.sample_spotcheck(rows, n=20, seed=2)
    assert len(s) == 20
    assert sum(r["domain"] == "airline" for r in s) == 10
    assert [r["item_id"] for r in s] == [f"P{i:02d}" for i in range(1, 21)]


def test_transcript_escapes_and_folds_tool_outputs():
    hist = [{"role": "assistant", "content": None, "tool_calls": [
                {"function": {"name": "get_x", "arguments": '{"a": "<b>"}'}}]},
            {"role": "tool", "name": "get_x", "content": '{"k": "<script>"}'},
            {"role": "user", "content": "I said <script>alert(1)</script>"},
            {"role": "assistant", "content": "ok & done"}]
    h = an.transcript_html(hist)
    assert "<script" not in h and "&lt;script&gt;" in h
    assert h.count("<details") == 1 and "get_x" in h and "ok &amp; done" in h


# --------------------------------------------------------------------------- #
# On the fake run
# --------------------------------------------------------------------------- #
pytest.importorskip("tau2")


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    from harness import tokens
    from harness.evaluation import run_eval
    from tests.run_eval_fakes import build_run

    out = tmp_path_factory.mktemp("run")
    build_run(out)
    run_eval._TASKS.clear()
    assert run_eval.main(["--run", str(out)]) == 0
    run_eval._TASKS.clear()
    tokens.reset()
    return out


FAILED = ["airline_7_L1_r0.5_s1", "airline_7_L2_r0.5_s1", "retail_20_L2_r0.5_s1",
          "retail_88_L1_r0.5_s1"]


@pytest.fixture(scope="module")
def failures(run, tmp_path_factory):
    from analysis.annotate.__main__ import main

    out = tmp_path_factory.mktemp("failures")
    assert main(["failures", "--run", str(run), "--out", str(out)]) == 0
    return out


def test_failures_cli_writes_blind_sheet_packets_and_viewer_pages(failures):
    sheet = an.read_csv(failures / "annotators" / "sheet.csv")
    assert list(sheet[0]) == an.FAILURE_SHEET_COLUMNS
    assert sorted(r["episode_id"] for r in sheet) == FAILED          # fewer than 40: all
    for r in sheet:
        assert all(r[c] == "" for c in ("code", "secondary_code", "context_loss",
                                        "gold_defect", "notes"))
        packet = (failures / "annotators" / r["packet"]).read_text()
        assert r["viewer"] == f"viewer/{r['episode_id']}.html"
        assert (failures / "annotators" / r["viewer"]).exists()
        assert f'href="../{r["viewer"]}"' in packet
        for sec in ("episode", "instructions", "writes", "agent-writes", "transcript"):
            assert f'id="{sec}"' in packet
        assert "<script" not in packet.lower()
    by_id = {r["episode_id"]: r for r in sheet}
    swapped = (failures / "annotators" / by_id["retail_20_L2_r0.5_s1"]["packet"]).read_text()
    assert "paypal_3798357" in swapped and "wrong-argument" in swapped
    man = an.read_json(failures / "manifest.json")
    assert man["available"] == {"L0": 0, "L1": 2, "L2": 2, "L3": 0, "L4": 0}
    assert man["n_items"] == 4 and man["n_episodes"] == 12
    assert (failures / "annotators" / "GUIDELINES.md").exists()


def test_failures_cli_is_deterministic_and_takes_n(run, failures, tmp_path):
    from analysis.annotate.__main__ import main

    assert main(["failures", "--run", str(run), "--out", str(tmp_path / "a")]) == 0
    for rel in ("annotators/sheet.csv", "manifest.json", "annotators/packets/E01.html"):
        assert (tmp_path / "a" / rel).read_bytes() == (failures / rel).read_bytes(), rel
    assert main(["failures", "--run", str(run), "--out", str(tmp_path / "b"), "--n", "3",
                 "--no-viewer"]) == 0
    sheet = an.read_csv(tmp_path / "b" / "annotators" / "sheet.csv")
    assert len(sheet) == 3 and all(r["viewer"] == "" for r in sheet)


def test_spotcheck_cli(run, tmp_path):
    from analysis.annotate.__main__ import main

    assert main(["spotcheck", "--run", str(run), "--out", str(tmp_path), "--n", "4"]) == 0
    sheet = an.read_csv(tmp_path / "annotators" / "sheet.csv")
    assert list(sheet[0]) == an.SPOTCHECK_SHEET_COLUMNS
    assert sorted(r["domain"] for r in sheet) == ["airline", "airline", "retail", "retail"]
    page = (tmp_path / "annotators" / sheet[0]["packet"]).read_text()
    assert 'id="instructions"' in page and 'id="transcript"' in page
    assert "Hi, I need help" in page
    assert (tmp_path / "annotators" / sheet[0]["viewer"]).exists()
